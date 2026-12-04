//! A **POSIX personality** as an embedder host capability (POSIX.md, §7).
//!
//! The "host provides libc as a capability; the §7 named-import mechanism carries it" story — the
//! same shape as the WASI named-import shim (the `wasi_named_imports` test), generalized from a WASI
//! subset to the POSIX/libc surface a
//! fork-less shell (BusyBox `ash` → Bash) links against. [`resolve`] binds libc symbol names to a
//! single [`temen_interp::cap_id::HOST_PROC`] capability; [`handler`] implements the ops over the guest
//! window. All libc *semantics* live **here** — outside the interp escape-TCB — reached only through a
//! granted, masked, type-checked handle (DESIGN.md §7).
//!
//! **State model (POSIX.md §3):** the bytes a libc call touches — a `malloc`'d buffer, a `write`
//! source — live in the **guest window** (native-speed access; `malloc` returns a window offset). The
//! *bookkeeping* — the allocator's cursor, captured stdout/stderr, the stdin cursor — lives host-side
//! in [`World`]/[`Proc`], never in the guest's address space, so the guest cannot corrupt it.
//!
//! Scope: `write` / `read` / `malloc` / `free` / `exit`, plus `open` / `close` / `lseek` / `unlink`
//! over an in-memory filesystem (a `path → bytes` memfs) with a host-side fd table, and
//! `getcwd` / `chdir` / `getenv` / `setenv` over a host-side cwd + environment. `malloc` is a
//! first-fit free list over a configured window-heap region. A minimal **`exec` surface** (STAGE1.md
//! §5) lets a shell on this personality launch an external command: `exec_lookup` resolves a name
//! against a `name → Module` PATH registry and `exec_stdout` hands back the `Stream` to forward — the
//! spawn itself is the shell's own `Instantiator` `call.cap` (op 13), not a personality op. Still to
//! come (POSIX.md §6): signals and `fork`/`clone`. Pure computation (`strlen`, `snprintf`, `math`, …)
//! is **guest code**, not a cap — it needs no authority (POSIX.md §1).
#![forbid(unsafe_code)]

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use temen_interp::put_results;
use temen_interp::{
    cap_id, CapState, ForkedProc, GuestMem, Host, HostBuffer, HostCharge, HostProc, HostProcFork,
    HostProcGrant, NamedCapGrant, NodeRef, OpParks, ProcHandler, SignalSource, Trap, TABLE_ENTRY,
};
use temen_ir::ResolvedCap;

mod runtime;
mod state;
pub use runtime::{net_cap_handler, PosixCapHandler, PosixHooks};
pub use state::StateError;

/// Op numbers on the shared `HOST_PROC` handle; [`resolve`] maps libc names to these.
pub const OP_WRITE: u32 = 0;
pub const OP_READ: u32 = 1;
pub const OP_MALLOC: u32 = 2;
pub const OP_FREE: u32 = 3;
pub const OP_EXIT: u32 = 4;
pub const OP_OPEN: u32 = 5;
pub const OP_CLOSE: u32 = 6;
pub const OP_LSEEK: u32 = 7;
pub const OP_UNLINK: u32 = 8;
pub const OP_GETCWD: u32 = 9;
pub const OP_CHDIR: u32 = 10;
pub const OP_GETENV: u32 = 11;
pub const OP_SETENV: u32 = 12;
pub const OP_STAT: u32 = 13;
pub const OP_OPENDIR: u32 = 14;
pub const OP_READDIR: u32 = 15;
pub const OP_CLOSEDIR: u32 = 16;
pub const OP_ARGC: u32 = 17;
pub const OP_ARGV: u32 = 18;
/// **Personality `exec` surface** (STAGE1.md §5) — how a shell running on this personality launches an
/// external command. `exec_lookup(name_ptr, name_len) -> module_handle | -1` resolves a command name
/// against the [`World::commands`] PATH registry (a `name → Module` handle map the embedder seeds); the
/// shell then drives `Instantiator.instantiate_module_named` (op 13) + `join` on the returned handle.
/// `exec_stdout() -> stream_handle` returns the `Stream` the shell should re-grant to the child under
/// the name `"stdout"` so the command's `write(1, …)` reaches the shell's sink. `exec_stdin(ptr, len)
/// -> stream_handle` is the input counterpart (a **filter** command): the personality pushes the
/// `[ptr, len)` bytes — the shell's current input, e.g. a `< file` redirect it drained — into a
/// read-only pipe FIFO and returns the read end for the shell to re-grant as `"stdin"`, so the
/// command's `read(0, …)` drains them (then `0` = EOF). Neither op *is* the spawn — op 13 is a guest
/// `call.cap` (the compiled shell holds the `Instantiator`); the personality only supplies the registry
/// lookup and the forwardable stdout/stdin handles.
pub const OP_EXEC_LOOKUP: u32 = 19;
pub const OP_EXEC_STDOUT: u32 = 20;
pub const OP_EXEC_STDIN: u32 = 21;
/// `exec_win(module_handle) -> size_log2`: the granted command `Module`'s declared window, so the shell
/// carves each spawn to match it (a §14 child's carve must equal its declared memory, and commands vary
/// in size). Returns `-1` for an unregistered handle. The embedder records it in [`Posix::register_command`].
pub const OP_EXEC_WIN: u32 = 22;

/// **POSIX process/fd surface** (STAGE1.md slice 1 — the ABI a real shell links against, replacing the
/// hand-shell's bespoke `open`/`close` fd juggling). `pipe(fds_ptr) -> 0` creates an in-personality byte
/// FIFO and stores `[read_fd, write_fd]` (two `i32`s) at `fds_ptr`. `dup2(oldfd, newfd) -> newfd`
/// re-points `newfd` at `oldfd`'s object (closing whatever `newfd` was), the primitive a shell uses to
/// wire a redirect (`dup2(pipe_w, 1)`) before launching a command. `dup(oldfd) -> fd` clones `oldfd`
/// onto the lowest free fd. `fcntl(fd, cmd, arg)` covers `F_DUPFD`/`F_DUPFD_CLOEXEC` (dup ≥ `arg`) and
/// accepts `F_GETFD`/`F_SETFD`/`F_GETFL`/`F_SETFL` as no-ops (there is no exec-in-place, so `FD_CLOEXEC`
/// has nothing to act on yet). These are **intra-personality** pipes: a single guest's write end and read
/// end share one buffer, non-blocking (an empty pipe reads `0`/EOF). A pipe a live process waits on is
/// a core pipe ([`OP_PIPE_ADOPT`]).
pub const OP_PIPE: u32 = 23;
pub const OP_DUP2: u32 = 24;
pub const OP_DUP: u32 = 25;
pub const OP_FCNTL: u32 = 26;

/// **POSIX wait surface** (STAGE1.md slice 2). `waitpid(pid, status_ptr, options) -> pid | -errno`: reap
/// `pid` (or any child if `pid == -1`), writing the wait-encoded status (`WEXITSTATUS` in bits 8–15) to
/// `status_ptr` when non-null; `-ECHILD` for an unknown pid. `wait(status_ptr)` is
/// `waitpid(-1, status_ptr, 0)`. A child is a fork twin ([`OP_FORK`]) or a spawned process
/// ([`OP_PSPAWN`]).
pub const OP_WAITPID: u32 = 28;
pub const OP_WAIT: u32 = 29;

/// `getpid() -> pid` (#863 slice 2): this process's own pid — `1` for the root, the scheduler
/// `TaskId` (= the parent's `fork()` return) for a fork twin, a personality-allocated pid for a
/// re-grant clone (slice 3). One pid space with `kill(pid)`/`waitpid(pid)`: the value is
/// meaningful to both.
pub const OP_GETPID: u32 = 44;

/// **Job control — the process-group surface** (#798 slice 1). `setpgid(pid, pgid) -> 0 | -errno`:
/// move process `pid` (`0` = self) into group `pgid` (`0` = `pid`'s own id — become a leader), by
/// the process table; the target must be the caller or a live table entry. POSIX's exec/session
/// restrictions are not modeled (one world ≈ one session, #798).
pub const OP_SETPGID: u32 = 45;
/// `getpgid(pid) -> pgid | -errno`: process `pid`'s (`0` = self) group id, from the table.
pub const OP_GETPGID: u32 = 46;
/// `tcgetpgrp(fd) -> pgid | -errno`: the **foreground process group** of the terminal `fd` refers
/// to. Until the TTY layer (#797) the personality's captured stdio is the one proto-terminal: any
/// stdio-sentinel fd names it, anything else is `-ENOTTY`. Foreground starts as the root's group
/// (`1`), so nothing changes for a guest that never calls `tcsetpgrp`.
pub const OP_TCGETPGRP: u32 = 47;
/// `tcsetpgrp(fd, pgid) -> 0 | -errno`: make `pgid` the terminal's foreground process group
/// (`-EINVAL` non-positive, `-EPERM` if no live process is in it, `-ENOTTY` off-terminal). A
/// background process's terminal I/O then rings its `SIGTTOU`/`SIGTTIN` doorbell (see
/// [`OP_WRITE`]/[`OP_READ`]) — the L0 approximation of stop-on-background-I/O until #798 slice 2
/// brings real stop/continue.
pub const OP_TCSETPGRP: u32 = 48;

/// `isatty(fd) -> 1 | 0` (#800): is `fd` the terminal? Until the TTY layer (#797) the captured
/// stdio is the one proto-terminal (the same convention as `tcgetpgrp`/`tcsetpgrp`): the stdio
/// fds 0/1/2 answer `1`, everything else `0`. Bash probes `isatty(0)`/`isatty(2)` to decide
/// interactive mode — this is the op that decision rides on.
pub const OP_ISATTY: u32 = 49;
/// `getppid() -> pid` (#800): the parent's pid — the pid of the process whose `fork` (or whose
/// re-grant, for a spawned clone) minted this one; `0` only for the root (init-like, no parent).
/// Bash exports it as `$PPID`.
pub const OP_GETPPID: u32 = 50;
/// `fork() -> pid | 0 | -errno` (#799): **return-twice fork through the personality** — no offer
/// topology, no manager. The op fires the core's caller-request door ([`ParkEvent::ForkSelf`])
/// and returns a `-ENOSYS` placeholder: a parkable route discards it, runs the core's fork engine
/// (private window copy, duplicated powerbox — which runs this personality's own fork factory, so
/// the twin is table-registered with its pid and full doors at birth), and re-admits the parent
/// with the twin's pid and the twin with `0`. A refused fork re-admits `-EAGAIN` (retryable — the
/// `while ((pid = fork()) < 0)` idiom); a route or tier without the door keeps `-ENOSYS` (fork
/// unavailable — an error a shell surfaces, never an infinite retry).
pub const OP_FORK: u32 = 51;

/// #972 slice 1 — **adopt two core pipe-end handles into the fd table** (`pipe_adopt(read_h,
/// write_h, fds_ptr) -> 0 | -errno`). The unification's mint path: the guest mints its own
/// counted pipe with the `CAP_SELF_PIPE` self-op (`__vm_pipe` — synchronous, its own powerbox,
/// no host authority), then this op records the two handles as [`FdEntry::CorePipe`] entries and
/// writes `[read_fd, write_fd]` at `fds_ptr`. The personality gains **no authority**: it stores
/// handle *numbers* as bookkeeping — it cannot exercise them (INVARIANTS.md #3; the handles never
/// leave the guest's powerbox), and a garbage handle simply fails the guest's own later cap-call.
pub const OP_PIPE_ADOPT: u32 = 52;

/// #801 slice A — **`exec_resolve(path_ptr, path_len) -> module_handle | -errno`**: the
/// execve-of-a-file resolver. A path registered through [`Posix::register_executable`] returns its
/// pre-granted `Module` handle (the exec_lookup discipline: minting happened at registration on
/// the embedder's side, so this dispatch is pure bookkeeping); a memfs file that is NOT a
/// registered executable is `-EACCES` (a real file without the exec bit); anything else is
/// `-ENOENT`. The guest libc's `execve` follows a hit with the `CAP_SELF_EXEC` self-op
/// (`__vm_exec_module`) — the core image-replace — so the personality adds no exec mechanism,
/// only the path→module policy (INVARIANTS #4).
pub const OP_EXEC_RESOLVE: u32 = 53;

/// #1609 — **`execve(path, argv, envp)`**: become the program at `path`. The one op a guest needs
/// to replace its own image, for guests that have no `exec.c` to do it themselves — nimony's
/// `std/os` inlines the fork/execve/waitpid trio rather than routing through a single interceptable
/// `system()`, so a no-C nim program reaches this leaf directly.
///
/// **What a guest may become** is decided in one place, shared with [`OP_EXEC_RESOLVE`]: a command
/// someone registered, or (#763) a program the process built — a memfs file holding a runnable
/// module's encoding, which the engine promotes through the process's `ModuleLoader` (PROCESS.md:
/// `cc x.c && ./a.out`). Authority cannot broaden either way: the new image gets only what the
/// caller holds, and a process without a loader cannot run what it builds. The mechanism is
/// unchanged and unduplicated: the op packs argv/envp into the powerbox args region and fires
/// [`temen_interp::ParkEvent::ExecSelf`], which lands on the very same `build_exec_req` the
/// `CAP_SELF_EXEC` route uses. The personality adds policy, not mechanism (INVARIANTS #4).
///
/// **Success does not return.** Every failure is a probeable negative errno with the caller still
/// running, as POSIX requires: `-ENOENT` for nothing at the path, `-EACCES` for a file that is not
/// a program or a built program without a loader, `-ENOEXEC` for one whose bytes do not decode and
/// verify, `-E2BIG` when argv+envp overflow the args region or the image's window exceeds the
/// caller's reservation (**checked and refused, never truncated**), `-EFAULT` for an unreadable pointer,
/// `-EINVAL` for a non-UTF-8 path or an image-replace the engine refuses, `-ENOSYS` on a route with
/// no request door (a fiber, the explorer).
///
/// **C-ABI-shaped, deliberately.** The personality ABI is otherwise explicit-length `(ptr, len)`,
/// but nim declares `execve(path: cstring, argv, envp: cstringArray)` and there is no length to
/// pass — the same reason `getcwd`/`getenv` already speak C's NUL-terminated convention here. The
/// walks are bounded ([`EXECVE_MAX_VEC`], [`EXECVE_MAX_STR`]) so "no unbounded window scan" still
/// holds.
pub const OP_EXECVE: u32 = 60;

/// #1609 — **`wait4(pid, status, options, rusage)`**: [`OP_WAITPID`] with the Linux syscall's
/// fourth argument. nimony binds `wait4` rather than `waitpid` deliberately — "there is no
/// `waitpid` Linux syscall — it is libc sugar for `wait4` with a NULL `rusage`", so its
/// `std/posix` provides `waitpid` as an inline wrapper and `wait4` is the only symbol that
/// reaches a host. Binding `wait4` to the 3-arg `OP_WAITPID` would be an arity mismatch and a
/// bind-time refusal (#1524), so it gets its own row.
///
/// `rusage` must be NULL: this personality keeps no resource accounting, and quietly leaving a
/// caller's `struct rusage` untouched would report zeros as though they were measured. A non-NULL
/// pointer is `-EINVAL` — fail closed (invariant 9), and nothing nimony does passes one.
pub const OP_WAIT4: u32 = 61;

/// **`pspawn(req) -> pid | -errno`**: POSIX `posix_spawn`, a new process running the program at a
/// path with its file actions applied, without copying the caller's window or its continuation. It
/// is what a `fork` followed at once by an `execve` does, and what a caller that forks only to exec
/// should use: a fork copies the whole window, needs the Cranelift JIT to reify its caller's frames
/// (FORK.md §9.5), and cannot be taken from emitted wasm code at all (#1964).
///
/// `req` is one record of five words (a request fits the on-ramp's four payload slots):
/// `{path, argv, envp, actions, nactions}`. `path`, `argv` and `envp` are [`OP_EXECVE`]'s.
/// `actions` points at `nactions` file actions of four words each, `{op, fd, arg, path}`, applied
/// in order to the new process's copy of the caller's fd table before its program starts:
/// [`PSPAWN_CLOSE`] `fd` (closing a closed fd is no error), [`PSPAWN_DUP2`] `fd` onto `arg`, and
/// [`PSPAWN_CHDIR`] to `path`. A relative `path` resolves against the working directory the actions
/// leave.
///
/// The new process is a fork twin in all but its image: its pid is a core `TaskId` its parent reaps
/// with [`OP_WAIT4`], it inherits what [`Proc::fork`] gives a twin, and its program starts at its
/// entry in a fresh window of its declared memory, as an `execve` would start it. The op resolves
/// and stages, then asks through [`temen_interp::ParkEvent::SpawnSelf`]; the engine mints the
/// process and builds its image with the one exec builder. A program the engine cannot start once
/// the process exists (its bytes do not verify, or it imports what nothing serves) makes a child
/// that exits `127`, the status POSIX gives a spawned child whose exec failed. A host command runs
/// to completion inside this op, as it would inside the child's `execve`, and the child is then a
/// zombie with its status.
///
/// Errors, with nothing created: [`OP_EXECVE`]'s `-ENOENT`, `-EACCES`, `-E2BIG`, `-EFAULT` and
/// `-EINVAL`; `-EBADF` for a `dup2` from a closed fd; `-EINVAL` for an unknown action or more than
/// [`PSPAWN_MAX_ACTIONS`]; `-EAGAIN` when the engine can start no more processes; and `-ENOSYS` on
/// a route with no request door.
pub const OP_PSPAWN: u32 = 62;

/// [`OP_PSPAWN`] file action: close `fd`.
pub const PSPAWN_CLOSE: u64 = 1;
/// [`OP_PSPAWN`] file action: `dup2(fd, arg)`.
pub const PSPAWN_DUP2: u64 = 2;
/// [`OP_PSPAWN`] file action: change the working directory to `path`.
pub const PSPAWN_CHDIR: u64 = 3;
/// The most file actions one [`OP_PSPAWN`] takes.
pub const PSPAWN_MAX_ACTIONS: u64 = 256;

/// [`OP_EXECVE`] — the most argv/envp entries the pointer-array walk will follow, and the longest
/// single string it will read. Bounds, not policy: the args region (16 KiB) refuses anything near
/// these with `-E2BIG` long before they bite. They exist so a forged `char**` cannot walk the
/// window.
const EXECVE_MAX_VEC: u64 = 4096;
const EXECVE_MAX_STR: u64 = 16384;

/// #797 — the **termios control surface** as named ops (the libc `ioctl()`/`tcgetattr` shims
/// multiplex onto these, keeping the vtable's signature checking meaningful). The personality's
/// `struct termios` is a deliberately minimal 32 bytes: `{ i64 c_lflag; u8 c_cc[8] (packed i64);
/// i64 c_vmin; i64 c_vtime }` — the lflag bits (Linux values: `ISIG 0o1`, `ICANON 0o2`,
/// `ECHO 0o10`) and cc slots (`[VINTR, VQUIT, VERASE, VKILL, VEOF, VSUSP, 0, 0]`) the discipline
/// honors; unknown bits round-trip uninterpreted (POSIX.md: extended by consumer demand).
pub const OP_TCGETATTR: u32 = 54;
/// #797 — `tcsetattr(fd, attr_ptr)` (the `when` is a shim concern; the personality applies
/// immediately — TCSANOW; a shell's drain semantics are a follow-up).
pub const OP_TCSETATTR: u32 = 55;
/// #797 — `tcgetwinsize(fd, ws_ptr)`: `{ i32 row; i32 col }` (8 bytes), the `TIOCGWINSZ` shape.
pub const OP_TCGETWINSIZE: u32 = 56;
/// #797 — `ttyname_r(fd, buf, buflen) -> 0 | -errno`: the controlling terminal's name. Writes the
/// proto-terminal's fixed name (`/dev/tty\0`) to `buf` when `fd` is the terminal (the same
/// duplicated-sentinel test `isatty` uses), `-ENOTTY` off it, `-ERANGE` when `buf` is too small.
/// The `isatty` companion — real programs (`tty(1)`, `getlogin`, ncurses) call it; bash's shim used
/// to fake `/dev/tty` unconditionally, which is wrong for a non-terminal fd.
pub const OP_TTYNAME: u32 = 57;

/// `fstat(fd, buf) -> 0 | -errno`: the **by-fd** twin of [`OP_STAT`], filling a real Linux/amd64
/// `struct stat` at `buf`.
///
/// Unlike [`OP_STAT`], whose 16-byte `{mode, size}` is a Temen-private convention its own callers
/// agree on, this writes the **ABI layout the guest's own headers declare** — 144 bytes, `st_mode`
/// (u32) at 24 and `st_size` (i64) at 48, per nimony's `std/posix/posix.nim` ("Linux/amd64 `struct
/// stat`"). It has to: `memfiles.open` declares `Stat` itself and reads `stat.st_size` at *its*
/// offset, so a convenient short struct would be read as a garbage size rather than rejected.
///
/// Added for #1595 — nim's `memfiles.open` is `open` + `fstat` + `mmap`, and with `fstat` stubbed
/// fail-closed to `0` every mapped file looked **empty**.
pub const OP_FSTAT: u32 = 58;

/// `statp(path_ptr, path_len, buf) -> 0 | -errno`: the **by-path** twin of [`OP_FSTAT`], writing the
/// same Linux/amd64 `struct stat` that the guest's own headers declare.
///
/// Distinct from [`OP_STAT`] only in its **result layout**, not its behaviour — both resolve a memfs
/// path to the same `(st_mode, st_size)` through [`Posix::stat_of_path`], and this one writes it
/// through the same [`write_linux_stat`] `fstat` uses. `OP_STAT`'s short `{mode, size}` is the
/// convention the Rust-std port (`rust-temen/temen-pal.rs`) already reads, so it stays; a C caller
/// that declares `Stat` itself needs the declared offsets or it reads garbage.
///
/// Added for #1595: nimony's `fileExists` is `stat(path, res) >= 0 and S_ISREG(res.st_mode)`, so with
/// the `stat` leaf answering fail-closed, **every** file the compiler looked for was missing —
/// nimsem's first act on a real module is `cannot find <input>`.
pub const OP_STATP: u32 = 59;

/// #972 slice 1 — the **handle-carrying tag** returned by `read`/`write`/`close` on a
/// [`FdEntry::CorePipe`] fd: `PX_TAG_BASE - handle`. A **personality ↔ shim private convention**,
/// never interpreted by the core (INVARIANTS.md #5/#11 discipline): every tag is `<= PX_TAG_BASE`,
/// every real errno is `> -4096`, so the ranges can never alias; no top-byte semantics — plain
/// negative i64 values on the existing sign-tested `count | -errno` returns. The shim decodes
/// `handle = PX_TAG_BASE - tag` and follows with the core cap-call (`__vm_read`/`__vm_write`/
/// `__vm_close`) — the blocking/EINTR/EOF/`-EPIPE` path. A caller that is not our shim sees a
/// large negative "error" and fails closed: no bytes moved, no fd state changed.
pub const PX_TAG_BASE: i64 = -(1 << 20);

/// **POSIX signal surface — L0 doorbell** (STAGE1.md slice 3 / PROCESS.md §9). A signal a shell traps
/// (SIGINT/SIGTERM/…) becomes a **pending bit** the guest polls at a safe point (a command boundary) and
/// dispatches itself — no asynchronous interruption of running guest code (that is L1/L2, parked). This
/// is exact for `trap`: a *caught* signal (a handler installed) is delivered; an *ignored* one is dropped;
/// a *default*-disposition one is dropped in L0 (default actions — terminate a running loop — are L1/L2).
///
/// `signal(signum, handler) -> prev_handler | -errno`: record the disposition for `signum` (`SIG_DFL = 0`,
/// `SIG_IGN = 1`, else a guest handler pointer), returning the previous. `kill(pid, sig) -> 0 | -errno`
/// raises `sig` (sets its pending bit; `pid` is advisory in this single-process model — `raise(s)` is the
/// guest one-liner `kill(0, s)`). `sigcheck(_) -> handler | 0`: the doorbell poll — clear and return the
/// handler pointer of the lowest-numbered pending **caught** signal (skipping/dropping ignored and default
/// ones), or `0` when none is deliverable, so the guest runtime runs `((void(*)(void))handler)()` at its
/// safe point. The embedder raises an external signal (a terminal `^C`) via [`Posix::raise_signal`].
pub const OP_SIGNAL: u32 = 30;
pub const OP_KILL: u32 = 31;
pub const OP_SIGCHECK: u32 = 32;
/// `clock(clock_id) -> nanos` (POSIX.md — the `Clock` surface; `std::time` reaches it via the temen
/// `std` PAL). `clock_id == 1` is monotonic (nanos since this personality started), anything else is
/// realtime (nanos since the Unix epoch). An embedder/test can pin the value with [`Posix::set_clock`]
/// for determinism (the differential harness wants a reproducible clock).
pub const OP_CLOCK: u32 = 33;
/// `getenv_r(name, nlen, buf, cap) -> nbytes | -1` — a **buffer-writing** `getenv` for callers that
/// own the destination (Rust's `std::env::var` copies into an `OsString`), unlike op 11 which
/// materializes a stable `char*` in the personality arena. Returns the value's byte length (writing it
/// into `[buf, cap)` when it fits — the two-call size-then-fetch shape of `getcwd`/`readdir`), or `-1`
/// if unset. Because it writes into guest-owned memory it needs **no arena**, so it never contends
/// with the guest's own heap — the reason the temen `std` PAL uses it.
pub const OP_GETENV_R: u32 = 34;
/// `unsetenv(name, nlen) -> 0` — remove an environment variable (`std::env::remove_var`). Absent name
/// is a success no-op; a non-UTF-8 name is `-EINVAL`.
pub const OP_UNSETENV: u32 = 35;
/// `environ(index, buf, cap) -> len | -1` — enumerate the environment for `std::env::vars`. Writes the
/// `index`-th `KEY=VALUE` (keys **sorted**, so the order is deterministic) into `[buf, cap)` and
/// returns its byte length (size-then-fetch like `getenv_r`); `-1` once `index` is past the last var.
pub const OP_ENVIRON: u32 = 36;
/// `mkdir(path, plen, mode) -> 0 | -errno` — create an explicit **empty** directory (`std::fs::create_dir`).
/// The memfs otherwise infers dirs from file prefixes, so an empty dir needs recording. `mode` is
/// ignored (no perm model). `-EEXIST` if the path already exists (file or dir), `-ENOENT` if the parent
/// isn't a directory, `-EINVAL` for a non-UTF-8 path.
pub const OP_MKDIR: u32 = 37;
/// `rename(old, olen, new, nlen) -> 0 | -errno` — rename a file or directory (`std::fs::rename`). A file
/// key moves (overwriting any existing target file); a directory re-keys every file/subdir under it.
/// `-ENOENT` if `old` doesn't exist, `-EINVAL` for a non-UTF-8 path.
pub const OP_RENAME: u32 = 38;
/// `rmdir(path, plen) -> 0 | -errno` — remove an **empty** directory (`std::fs::remove_dir`). `-ENOTDIR`
/// if the path is a file, `-ENOENT` if it isn't a directory, `-ENOTEMPTY` if it still has children,
/// `-EINVAL` for the root or a non-UTF-8 path.
pub const OP_RMDIR: u32 = 39;
/// `sigprocmask(how, set, oldset) -> 0 | -errno` (#796 — PROCESS.md §9) — examine/change the blocked
/// signal set. `how` is `SIG_BLOCK`(0) / `SIG_UNBLOCK`(1) / `SIG_SETMASK`(2); `set`/`oldset` (either may be
/// null) point at an 8-byte `sigset_t` in this personality's ABI — a `u64` bitset, signal `s` = bit `s`.
/// A pending **blocked** signal is held (not delivered by `sigcheck`) until unblocked. `SIGKILL`/`SIGSTOP`
/// can never be blocked. Bad `how` (with a non-null `set`) is `-EINVAL`.
pub const OP_SIGPROCMASK: u32 = 40;
/// `sigaction(signum, act, oldact) -> 0 | -errno` (#796) — the richer `signal`. `act`/`oldact` (either may
/// be null) point at a 24-byte `struct sigaction` in this personality's ABI: `{ sa_handler: i64@0,
/// sa_mask: u64@8, sa_flags: i64@16 }`. Records the disposition (like op 30 `signal`) plus `sa_mask` and
/// `sa_flags` for round-trip fidelity. Out-of-range `signum` is `-EINVAL`.
pub const OP_SIGACTION: u32 = 41;
/// `sigaltstack(sp, size) -> 0` (#796 L2 async signals) — register the guest's dedicated **signal-handler
/// stack**: the data-stack pointer an async handler runs on. The interp can't reuse the interrupted
/// frame's stack (a frame's size is baked into the IR, not known to the interp), so async delivery
/// requires this. `sp == 0` disables it (poll-only — the safe default). `size` is advisory (window masking
/// bounds every access anyway). This simplified ABI takes two `long`s, not POSIX's `stack_t*` structs.
pub const OP_SIGALTSTACK: u32 = 42;

/// **`net` capability ops** (POSIX.md §5a) — a **separate named handle** (`"net"`), not entries in the
/// libc table above: authority is its own granted capability (the WASI 0.2 lesson), while the data
/// plane rides the ordinary fd `read`/`write`/`close`/`dup2` ops. `connect`/`bind` take a socket-address
/// **blob** — `[family u8 (4|6), port u16 LE, addr 4|16 bytes]` — and write the resulting local/bound
/// address back through an out-blob. Loopback is served by the in-personality **memnet**; anything
/// beyond routes to the embedder's [`NetDelegate`] ([`Posix::set_net`]) or fails closed.
pub const NET_CONNECT: u32 = 1;
pub const NET_BIND: u32 = 2;
pub const NET_ACCEPT: u32 = 3;
pub const NET_SHUTDOWN: u32 = 4;
pub const NET_RESOLVE: u32 = 5;

/// `signal` dispositions (the low, non-pointer handler values): default action, or ignore.
const SIG_DFL: i64 = 0;
const SIG_IGN: i64 = 1;
/// `sigprocmask` `how` values (Linux ABI, so a guest's `<signal.h>` agrees).
const SIG_BLOCK: i64 = 0;
const SIG_UNBLOCK: i64 = 1;
const SIG_SETMASK: i64 = 2;
/// The signals POSIX forbids blocking — `SIGKILL` (9) and `SIGSTOP` (19). Cleared out of any requested
/// mask so a guest can never wedge them.
const UNMASKABLE: u64 = (1 << 9) | (1 << 19);

/// Negative errnos this personality returns — the one shared table ([`temen_ir::errno`], Linux
/// values, so a guest's `<errno.h>` agrees).
use temen_ir::errno::*;

/// #798 — the job-control signal numbers (Linux values, like every signum here).
const SIGCHLD: i32 = 17; // a child stopped, continued, or exited (#802 rung 3 — now generated)
const SIGCONT: i32 = 18; // continue a stopped process (also deliverable if caught)
const SIGSTOP: i32 = 19; // unconditional stop (uncatchable)
const SIGTSTP: i32 = 20; // the terminal ^Z — stop unless caught/ignored
const SIGTTIN: i32 = 21; // background read from the terminal
const SIGTTOU: i32 = 22; // background write to the terminal

/// #1198 — `c_lflag` bit `TOSTOP` (Linux `0o400`): when set, a background write to the terminal
/// raises `SIGTTOU` (stop); when clear — the default, and what bash leaves it — a background write
/// proceeds silently. Only the write side gates on it; a background *read* always `SIGTTIN`-stops.
const TOSTOP: i64 = 0o400;

/// #796 default actions — `SIGKILL` (uncatchable, unmaskable terminate).
const SIGKILL: i32 = 9;
/// #796 — `sigaction` `sa_flags` bit: restart an interrupted blocking call instead of `-EINTR`
/// (Linux value, so a guest's `<signal.h>` agrees).
const SA_RESTART: i64 = 0x10000000;
/// #796 default actions — the signals whose `SIG_DFL` action is **ignore** (Linux: CHLD/URG/WINCH).
/// Everything else outside the job-control set above defaults to **terminate**.
/// #802 — map the `/dev/fd/N` and `/dev/std{in,out,err}` pseudo-paths to the fd they alias, or
/// `None` for an ordinary path. `open` treats a hit as a `dup` of that fd (bash's `HAVE_DEV_FD`
/// process-substitution path). Only these exact forms — a `/dev/fd/` with trailing junk is not a
/// valid fd and falls through to the memfs (→ `ENOENT`), matching Linux.
fn dev_fd_target(path: &str) -> Option<i64> {
    match path {
        "/dev/stdin" => Some(0),
        "/dev/stdout" => Some(1),
        "/dev/stderr" => Some(2),
        _ => path
            .strip_prefix("/dev/fd/")
            .and_then(|n| n.parse::<i64>().ok()),
    }
}

fn default_ignored(sig: i32) -> bool {
    matches!(
        sig,
        17 /* SIGCHLD */ | 23 /* SIGURG */ | 28 /* SIGWINCH */
    )
}

/// #798 slice 2 — `waitpid` option bits (Linux values).
const WNOHANG: i64 = 1; // never block (#799 — the poll everyone implicitly had before)
const WUNTRACED: i64 = 2; // also report a freshly-stopped child
const WCONTINUED: i64 = 8; // also report a freshly-continued child

/// `fcntl` commands this personality serves (Linux `<fcntl.h>` values). `F_DUPFD`/`F_DUPFD_CLOEXEC`
/// duplicate to the lowest free fd `>= arg`; `F_GETFD`/`F_SETFD`/`F_GETFL`/`F_SETFL` are accepted no-ops
/// (there is no exec-in-place here, so `FD_CLOEXEC` and status flags have nothing to gate yet).
const F_DUPFD: i64 = 0;
const F_GETFD: i64 = 1;
const F_SETFD: i64 = 2;
const F_GETFL: i64 = 3;
const F_SETFL: i64 = 4;
const F_DUPFD_CLOEXEC: i64 = 1030;

/// `struct stat` **mode** bits this personality reports (Linux `<sys/stat.h>` `S_IFMT` values). The
/// personality's `struct stat` is a deliberately minimal **`{ i64 st_mode; i64 st_size; }`** (16
/// bytes) — the two fields a shell actually reads (`S_ISDIR`/`S_ISREG` on `st_mode`, `st_size`); a
/// guest `<sys/stat.h>` agrees on that layout (POSIX.md §5). A memfs file is a regular file; a path
/// that is a prefix of some file key (or `"/"`) is a directory.
const S_IFREG: i64 = 0o100000; // regular file (| 0o644 perms)
const S_IFDIR: i64 = 0o040000; // directory (| 0o755 perms)
const S_IFIFO: i64 = 0o010000; // FIFO/pipe — what a non-file fd stats as

/// An embedder-supplied path as a memfs key: absolute, since every key is. A leading `/` is
/// optional for the caller's convenience — `"g"` and `"/g"` are the same file — which is what lets
/// a seed and the guest's own `open` of the same name meet in one entry.
fn rooted(path: &str) -> String {
    if path.starts_with('/') {
        path.to_string()
    } else {
        format!("/{path}")
    }
}

/// Linux/amd64 `struct stat` geometry, as the **guest's own** headers declare it (nimony
/// `std/posix/posix.nim`): 144 bytes, `st_mode` (u32) at 24, `st_size` (i64) at 48. Used by
/// [`OP_FSTAT`] and [`OP_STATP`], which must match the caller's layout exactly — [`OP_STAT`]'s short
/// `{mode, size}` is a separate, Temen-private convention and is *not* this.
const STAT_SIZE: usize = 144;
const STAT_MODE_OFF: usize = 24;
const STAT_SIZE_OFF: usize = 48;
/// `st_mtim.tv_sec`; `tv_nsec` is the 8 bytes after it.
const STAT_MTIME_OFF: usize = 88;

/// Write `(mode, size, mtime)` into the guest's `buf` as a Linux/amd64 `struct stat`. Every other
/// field is zero: that is what the callers on this route read, and a zero is honest for what a flat
/// memfs has no answer for — an invented inode would be a plausible-looking lie.
///
/// `mtime` is **not** one of those. It is the memfs's own write-clock tick (see [`World::fs_clock`]),
/// written to `st_mtim.tv_sec` with a zero `tv_nsec` — the order the files were written in, which the
/// memfs genuinely knows, rather than a wall clock it is granted no access to.
///
/// The one place these offsets are applied, shared by the by-fd ([`OP_FSTAT`]) and by-path
/// ([`OP_STATP`]) entries, so the two can never drift apart.
fn write_linux_stat(
    mem: &mut dyn GuestMem,
    buf: u64,
    mode: i64,
    size: i64,
    mtime: i64,
) -> Result<(), Trap> {
    let mut out = vec![0u8; STAT_SIZE];
    out[STAT_MODE_OFF..STAT_MODE_OFF + 4].copy_from_slice(&(mode as u32).to_le_bytes());
    out[STAT_SIZE_OFF..STAT_SIZE_OFF + 8].copy_from_slice(&size.to_le_bytes());
    out[STAT_MTIME_OFF..STAT_MTIME_OFF + 8].copy_from_slice(&mtime.to_le_bytes());
    mem.write_bytes(buf, &out).ok_or(Trap::Malformed)?;
    Ok(())
}

/// One memfs file: its bytes and the write-clock tick they were last written at. The two live
/// together so a write cannot update one and forget the other — every mutation goes through
/// [`World::file_put`] or [`World::file_mut`], which stamp it.
/// #1609 — read a **NUL-terminated** guest string at `ptr`, without the NUL. `None` when the
/// pointer is unreadable or no terminator appears within [`EXECVE_MAX_STR`].
///
/// The personality ABI is explicit-length `(ptr, len)` precisely to avoid an unbounded window
/// scan; `execve` has no length to be given (nim declares `cstring`/`cstringArray`), so the scan
/// is bounded instead. It reads in chunks rather than byte at a time so a long path does not cost
/// one dispatch per character, and never reads past the window (`read_bytes` bounds-checks and the
/// chunk shrinks at the end).
fn read_guest_cstr(mem: &dyn GuestMem, ptr: u64) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut at = ptr;
    while (out.len() as u64) < EXECVE_MAX_STR {
        // Shrink the chunk until it is inside the window, so a string ending near the top still
        // reads (a fixed 256-byte probe would `None` on a path in the last 100 bytes).
        let mut want = 256.min(EXECVE_MAX_STR - out.len() as u64);
        let chunk = loop {
            match mem.read_bytes(at, want) {
                Some(c) => break c,
                None if want > 1 => want /= 2,
                None => return None,
            }
        };
        match chunk.iter().position(|&b| b == 0) {
            Some(i) => {
                out.extend_from_slice(&chunk[..i]);
                return Some(out);
            }
            None => {
                out.extend_from_slice(&chunk);
                at += chunk.len() as u64;
            }
        }
    }
    None
}

/// #1609 — read a **NULL-terminated array of guest pointers** to NUL-terminated strings (C's
/// `char **`, nim's `cstringArray`), returning the strings. `None` on an unreadable pointer or a
/// vector longer than [`EXECVE_MAX_VEC`]. A NULL array pointer is an empty vector, matching C's
/// `execv(path, NULL)` and `execve(..., NULL)`.
fn read_guest_cstr_vec(mem: &dyn GuestMem, ptr: u64) -> Option<Vec<Vec<u8>>> {
    if ptr == 0 {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
    for i in 0..EXECVE_MAX_VEC {
        let w = mem.read_bytes(ptr + i * 8, 8)?;
        let sp = u64::from_le_bytes(w.try_into().ok()?);
        if sp == 0 {
            return Some(out);
        }
        out.push(read_guest_cstr(mem, sp)?);
    }
    None
}

/// A NUL-terminated guest path ([`read_guest_cstr`]): `-EFAULT` when it cannot be read, `-EINVAL`
/// when it is not UTF-8.
fn read_guest_path(mem: &dyn GuestMem, ptr: u64) -> Result<String, i64> {
    let bytes = read_guest_cstr(mem, ptr).ok_or(EFAULT)?;
    String::from_utf8(bytes).map_err(|_| EINVAL)
}

/// `n` little-endian words at `ptr`; `None` when any of them cannot be read.
fn read_guest_words(mem: &dyn GuestMem, ptr: u64, n: u64) -> Option<Vec<u64>> {
    if n == 0 {
        return Some(Vec::new());
    }
    let bytes = mem.read_bytes(ptr, n.checked_mul(8)?)?;
    Some(
        bytes
            .chunks_exact(8)
            .map(|w| u64::from_le_bytes(w.try_into().expect("an 8-byte chunk")))
            .collect(),
    )
}

/// Guest strings as the personality keeps its argv: UTF-8, lossily.
fn lossy_strings(v: &[Vec<u8>]) -> Vec<String> {
    v.iter()
        .map(|a| String::from_utf8_lossy(a).into_owned())
        .collect()
}

/// A memfs file: its bytes, charged to the personality's payer as they grow (#2306), and its write
/// stamp.
#[derive(Default)]
struct MemFile {
    bytes: HostBuffer,
    mtime: i64,
}

/// #2306 — the most descriptors one process holds: Linux's default soft `RLIMIT_NOFILE`. A `dup2`
/// or `F_DUPFD` past it is refused, as an `open` that would need one is (`-EMFILE`), so a guest's
/// descriptor numbers never size the host's table.
const FD_MAX: usize = 1024;

/// #2345 — the most processes the personality's table holds, live and unreaped together: Linux's
/// default `pid_max`. A zombie stays until its parent reaps it, so a `fork` or `posix_spawn` past it
/// is `-EAGAIN`, as one past a user's process limit is.
const PID_MAX: usize = 32768;

/// #2306 — the most connections a listener holds unaccepted: Linux's `SOMAXCONN`. A loopback
/// `connect` past them is refused (`-ECONNREFUSED`).
const SOMAXCONN: usize = 4096;

/// #2306 — the most one `read` of a delegate-backed socket asks the embedder for.
const RECV_CHUNK: usize = 64 << 10;

/// #2306 — what `names` cost the host as a table entry each ([`TABLE_ENTRY`]).
fn names_cost<'a>(names: impl IntoIterator<Item = &'a String>) -> u64 {
    names
        .into_iter()
        .map(|n| TABLE_ENTRY + n.len() as u64)
        .sum()
}

/// What a registered command runs.
#[derive(Clone)]
enum Command {
    /// A granted command `Module`: its handle and its declared window.
    Module { handle: i32, win_log2: u8 },
    /// A pre-compiled `temen-runtime` engine registered via [`Posix::register_runtime_executable`].
    Compiled {
        engine: temen_runtime::Engine,
        win_log2: u8,
    },
    /// A host-registered IR [`temen_ir::Module`] compiled on demand into `temen-runtime`'s
    /// `CodeCache` (`Posix::register_executable_module`), and optionally granted onto a legacy
    /// `TreeWalk` [`temen_interp::Host`] via [`Posix::grant_registered_modules`].
    IrModule {
        module: Arc<temen_ir::Module>,
        win_log2: u8,
        host_handle: Option<i32>,
    },
    /// A command the embedder implements natively ([`Posix::register_host_command`]).
    Host(HostCommand),
}

/// A command the embedder implements natively ([`Posix::register_host_command`]). A process that
/// execs it runs it to completion over the files that process sees, then exits with the status it
/// returns, as `exit` would. It gets the arguments the `execve` passed, `argv[0]` first. It runs
/// inside that `execve`, holding the personality's state, so no other process's op is served until
/// it returns.
pub type HostCommand = Arc<dyn Fn(&[String], &mut dyn CommandFiles) -> i32 + Send + Sync>;

/// The files a [`HostCommand`] reaches: the memfs, a relative path resolved against the working
/// directory of the process that ran it.
pub trait CommandFiles {
    fn read(&mut self, path: &str) -> Option<Vec<u8>>;
    fn write(&mut self, path: &str, bytes: &[u8]) -> bool;
}

/// What [`Ctx::stage_exec`] staged: the image-replace to ask the engine for, or a host command,
/// which is the caller's to run with its argv.
enum Staged {
    Image(temen_interp::ExecCmd),
    Compiled(temen_runtime::Engine),
    IrModule(Arc<temen_ir::Module>, Option<i32>),
    Host(HostCommand, Vec<String>),
}

/// What an `execve` path resolves to ([`Ctx::resolve_exec_path`]).
enum ExecTarget {
    /// A registered command: the granted `Module` handle the registry names it by.
    Command(i32),
    /// A pre-compiled `temen-runtime` engine.
    Compiled(temen_runtime::Engine),
    /// A host-registered IR module compiled on demand into `temen-runtime`'s `CodeCache`, with an
    /// optional legacy `Host` module handle for the `TreeWalk` oracle.
    IrModule(Arc<temen_ir::Module>, Option<i32>),
    /// A command the embedder implements natively.
    Host(HostCommand),
    /// #763 — a program the process built: the bytes of a memfs file holding a runnable module's
    /// encoding, which the engine promotes through the process's `ModuleLoader`
    /// ([`temen_interp::ExecCmd::Staged`]).
    Image(Arc<[u8]>),
}

// The ABI is **explicit-length**, syscall-style: a string argument is `(ptr, len)`, not a
// NUL-terminated `char*`. This avoids an unbounded window scan (safer) and matches `read`/`write`;
// a thin guest libc adapts C's NUL-terminated conventions to it (POSIX.md §4, "one ABI, two
// bindings" — the shim is guest code). `getcwd`/`getenv` *write* NUL-terminated results (C's
// contract) since the caller consumes them as `char*`.

/// `open` flags (Linux `<fcntl.h>` values). The low two bits are the access mode.
const O_ACCMODE: i64 = 3;
const O_WRONLY: i64 = 1;
const O_RDWR: i64 = 2;
const EACCES: i64 = -13;
const ENOTTY: i64 = -25; // #797: not a terminal // #801: a memfs file without the executable registration
/// #802 rung-3 tail — the **restart sentinel** (Linux's kernel-internal `ERESTART`): a terminal
/// read that just STOPPED its caller (SIGTTIN) returns this instead of minting the input tag, and
/// the guest read wrappers re-issue the op in a loop — the stop lands at the re-issued dispatch's
/// safepoint poll, so the reader is benched BEFORE it can touch the input pipe. Mirrors the
/// kernel's stop-then-transparently-restart contract; without it a `bg`-continued background
/// reader raced its own stop and STOLE the next typed line from the foreground shell.
const ERESTART: i64 = -85;
const O_CREAT: i64 = 0o100;
const O_TRUNC: i64 = 0o1000;
const O_APPEND: i64 = 0o2000;

/// `lseek` whence values (`SEEK_SET`/`SEEK_CUR`/`SEEK_END`).
const SEEK_SET: i64 = 0;
const SEEK_CUR: i64 = 1;
const SEEK_END: i64 = 2;

/// One open **memfs file** entry: which file it refers to, the current offset, and whether it was opened
/// for writing. Independent offsets per fd, shared file contents (POSIX file semantics).
struct OpenFile {
    path: String,
    pos: usize,
    writable: bool,
}

/// A shared, in-personality **pipe buffer** — a byte FIFO both ends of a `pipe()` hold via `Arc`.
/// Non-blocking: a `read` on an empty buffer returns `0` (EOF). A pipe a process waits on is a core
/// pipe ([`OP_PIPE_ADOPT`]); this type gives the fd surface its buffering. #2306: what it holds is
/// charged to the personality's payer, and a write it has no room for is `-ENOMEM`.
type PipeBuf = Arc<Mutex<HostBuffer>>;

// ---- net (POSIX.md §5a): the memnet + the embedder delegate ------------------------------------

/// A socket address, parsed from / encoded to the wire blob `[family u8 (4|6), port u16 LE,
/// addr 4|16 bytes]` — sized so an address fits the 4-arg host-call ABI as one `(ptr, len)`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NetAddr {
    pub v6: bool,
    pub port: u16,
    /// The address bytes; a v4 address uses the first 4.
    pub addr: [u8; 16],
}

impl NetAddr {
    /// The loopback address for `port` (v4 `127.0.0.1`).
    pub fn loopback(port: u16) -> NetAddr {
        let mut addr = [0u8; 16];
        addr[0] = 127;
        addr[3] = 1;
        NetAddr {
            v6: false,
            port,
            addr,
        }
    }

    fn parse(blob: &[u8]) -> Option<NetAddr> {
        let (&family, rest) = blob.split_first()?;
        let port = u16::from_le_bytes(rest.get(0..2)?.try_into().ok()?);
        let mut addr = [0u8; 16];
        match family {
            4 => addr[..4].copy_from_slice(rest.get(2..6)?),
            6 => addr.copy_from_slice(rest.get(2..18)?),
            _ => return None,
        }
        Some(NetAddr {
            v6: family == 6,
            port,
            addr,
        })
    }

    fn encode(&self) -> Vec<u8> {
        let n = if self.v6 { 16 } else { 4 };
        let mut out = Vec::with_capacity(3 + n);
        out.push(if self.v6 { 6 } else { 4 });
        out.extend_from_slice(&self.port.to_le_bytes());
        out.extend_from_slice(&self.addr[..n]);
        out
    }

    fn is_loopback(&self) -> bool {
        if self.v6 {
            self.addr[..15] == [0; 15] && self.addr[15] == 1
        } else {
            self.addr[0] == 127
        }
    }
}

/// The embedder's **network delegate** — the authority for anything beyond the loopback memnet
/// (POSIX.md §5a). The personality itself holds no network
/// authority: absent a delegate, a non-loopback `connect` is `-ECONNREFUSED` and `resolve` of a
/// non-`localhost` name is `-ENOENT` — fail closed. Policy (allowlists, remapping, scripting)
/// lives here, host-side; the guest never sees a raw socket.
pub trait NetDelegate: Send {
    /// Connect to a non-loopback destination; return a live byte stream, or a negative errno
    /// (e.g. `-ECONNREFUSED`).
    fn connect(&mut self, addr: &NetAddr) -> Result<Box<dyn NetStream>, i64>;

    /// Resolve a host name (no port) to addresses. Default: refuse (`-ENOENT`).
    fn resolve(&mut self, _host: &str) -> Result<Vec<NetAddr>, i64> {
        Err(ENOENT)
    }
}

/// One delegate-backed connected stream (the embedder owns the real I/O). `recv` **may block
/// host-side** — the guest is suspended inside the host call, like a spawn running its child.
/// Return the byte count, `0` for EOF, or a negative errno.
pub trait NetStream: Send {
    fn send(&mut self, buf: &[u8]) -> i64;
    fn recv(&mut self, buf: &mut [u8]) -> i64;
    fn shutdown(&mut self, _how: i64) -> i64 {
        0
    }
}

/// A memnet write-side liveness token: dropped when the **last** fd-table entry holding this end
/// (the original plus every `dup`) closes, flipping the peer's empty reads from `-EAGAIN` ("no data
/// *yet*") to `0` (EOF). `shutdown(SHUT_WR)` sets the flag directly, ahead of the drop.
struct WriteToken {
    closed: Arc<AtomicBool>,
}

impl Drop for WriteToken {
    fn drop(&mut self) {
        self.closed.store(true, Ordering::Release);
    }
}

/// One end of a memnet connection: crosswise-shared byte FIFOs (my `tx` is the peer's `rx`) plus the
/// liveness flags that give reads correct EOF-vs-would-block semantics. `Clone` shares everything —
/// a `dup` is another reference to the same connection end.
#[derive(Clone)]
struct MemSock {
    rx: PipeBuf,
    tx: PipeBuf,
    /// Set when the **peer's** write side is gone (its token dropped or it shut down writing):
    /// an empty `rx` then reads `0` (EOF) instead of `-EAGAIN`.
    peer_write_closed: Arc<AtomicBool>,
    /// Set by our own `shutdown(SHUT_RD)`: reads return `0` regardless of buffered data.
    read_shut: Arc<AtomicBool>,
    /// Our write-side token (shared by dups) — see [`WriteToken`].
    write_token: Arc<WriteToken>,
    local: NetAddr,
    peer: NetAddr,
}

/// A memnet listener: the bound address and the queue of not-yet-accepted server-side ends
/// (each pushed by a `connect` to this port). `Clone` shares the queue (`dup`).
#[derive(Clone)]
struct MemListener {
    addr: NetAddr,
    pending: Arc<Mutex<VecDeque<MemSock>>>,
}

/// Build a connected memnet pair for `client_addr → server_addr`: two FIFOs wired crosswise, with
/// each side's write-liveness flag observed by the other, charged to `payer` (#2306). Returns
/// `(client_end, server_end)`.
fn mem_pair(
    client_addr: NetAddr,
    server_addr: NetAddr,
    payer: Option<NodeRef>,
) -> (MemSock, MemSock) {
    let c2s: PipeBuf = Arc::new(Mutex::new(HostBuffer::new(payer.clone())));
    let s2c: PipeBuf = Arc::new(Mutex::new(HostBuffer::new(payer)));
    let client_wclosed = Arc::new(AtomicBool::new(false));
    let server_wclosed = Arc::new(AtomicBool::new(false));
    let client = MemSock {
        rx: Arc::clone(&s2c),
        tx: Arc::clone(&c2s),
        peer_write_closed: Arc::clone(&server_wclosed),
        read_shut: Arc::new(AtomicBool::new(false)),
        write_token: Arc::new(WriteToken {
            closed: Arc::clone(&client_wclosed),
        }),
        local: client_addr,
        peer: server_addr,
    };
    let server = MemSock {
        rx: c2s,
        tx: s2c,
        peer_write_closed: client_wclosed,
        read_shut: Arc::new(AtomicBool::new(false)),
        write_token: Arc::new(WriteToken {
            closed: server_wclosed,
        }),
        local: server_addr,
        peer: client_addr,
    };
    (client, server)
}

/// One entry in the host-side fd table. The three stdio streams start as sentinels (`Stdin`/`Stdout`/
/// `Stderr`) so `dup2`/`dup`/`close` treat fds `0`/`1`/`2` uniformly with the rest; `open` adds `File`;
/// `pipe` adds a `PipeRead`/`PipeWrite` pair sharing one [`PipeBuf`]. Every entry is a reference to a
/// **shared open-file description** (#863): `dup`/`dup2` clone the reference, so dups share the offset
/// (POSIX), and [`Proc::fork`]'s entry-wise table copy shares descriptions across processes the same
/// way. Descriptions lock innermost (World → Proc → description; see [`World`]).
enum FdEntry {
    Stdin,
    Stdout,
    Stderr,
    File(Arc<Mutex<OpenFile>>),
    PipeRead(PipeBuf),
    PipeWrite(PipeBuf),
    /// A connected memnet socket end (loopback; POSIX.md §5a).
    NetSock(MemSock),
    /// A delegate-backed connected stream (beyond loopback; the embedder owns the I/O).
    NetStream(Arc<Mutex<Box<dyn NetStream>>>),
    /// A memnet listener (`bind`+listen folded); `accept` pops its pending queue.
    NetListener(MemListener),
    /// #972 slice 1 — a **core pipe-end handle** adopted into the table ([`OP_PIPE_ADOPT`]): the fd
    /// is a view over a counted core pipe end living in the guest's own powerbox. `read`/`write`/
    /// `close` on it return a [`PX_TAG_BASE`] tag redirecting the shim to the core cap-call path
    /// (blocking, EINTR, true EOF, `-EPIPE`). The `Arc` token counts **intra-process dups only**:
    /// `dup`/`dup2`/`F_DUPFD` share it, and the last `close` (strong count 1) tags "release the
    /// handle" so the shim's `__vm_close` fires the powerbox count decrement (EOF/EPIPE wakes).
    /// [`Proc::fork`] re-splits tokens per process — the twin's powerbox is a *duplicate* with its
    /// own end-counts, so its release decisions must be its own (sharing the token across the fork
    /// would let the parent's last close swallow the twin's release, or vice versa).
    CorePipe(Arc<CorePipeToken>),
}

/// The shared token behind every intra-process dup of one adopted core pipe-end fd
/// ([`FdEntry::CorePipe`]): the handle number, plus the `Arc` itself as the dup count. Atomic
/// (#972): the exec-remap hook re-points it when the image-replace renumbers the carried end.
struct CorePipeToken {
    handle: std::sync::atomic::AtomicI32,
}

impl CorePipeToken {
    fn new(h: i32) -> Self {
        CorePipeToken {
            handle: std::sync::atomic::AtomicI32::new(h),
        }
    }
    fn get(&self) -> i32 {
        self.handle.load(Ordering::Relaxed)
    }
}

impl FdEntry {
    /// Clone this entry for `dup`/`dup2` (and [`Proc::fork`]'s table copy): every non-sentinel arm
    /// shares its description via `Arc` clone — a dup'd or fork-inherited file fd shares the offset,
    /// pipe ends share the buffer, per POSIX.
    fn dup_clone(&self) -> FdEntry {
        match self {
            FdEntry::Stdin => FdEntry::Stdin,
            FdEntry::Stdout => FdEntry::Stdout,
            FdEntry::Stderr => FdEntry::Stderr,
            FdEntry::File(of) => FdEntry::File(Arc::clone(of)),
            FdEntry::PipeRead(p) => FdEntry::PipeRead(Arc::clone(p)),
            FdEntry::PipeWrite(p) => FdEntry::PipeWrite(Arc::clone(p)),
            // Socket ends and listeners share their connection state (`Arc` clones throughout) —
            // a dup is another reference to the same socket, and the write-liveness token's
            // last-drop EOF accounts for every dup.
            FdEntry::NetSock(s) => FdEntry::NetSock(s.clone()),
            FdEntry::NetStream(d) => FdEntry::NetStream(Arc::clone(d)),
            FdEntry::NetListener(l) => FdEntry::NetListener(l.clone()),
            // Intra-process dup: share the token, so only the last close releases the handle.
            // Fork does NOT use this arm for CorePipe — see [`Proc::fork`]'s re-split.
            FdEntry::CorePipe(t) => FdEntry::CorePipe(Arc::clone(t)),
        }
    }
}

/// #2345 — a process's environment. POSIX `fork` copies it, so a twin shares its parent's until
/// either writes, and the writer's own copy is made then: a fork copies nothing. Each copy is
/// charged to the personality's payer as `channel`, a [`TABLE_ENTRY`] and its bytes per variable, so
/// a `setenv` past the ceiling, or a write needing a copy there is no room for, is `-ENOMEM`.
#[derive(Default)]
struct Env {
    vars: HashMap<String, String>,
    room: HostCharge,
}

impl Env {
    /// What `name=value` costs.
    fn cost(name: &str, value: &str) -> u64 {
        TABLE_ENTRY + (name.len() + value.len()) as u64
    }

    /// `env` to write, its own copy charged to `payer` when a fork still shares it: `None`, with
    /// nothing changed, when the payer has no room for the copy. `force` charges past any ceiling:
    /// what the embedder sets.
    fn own(env: &mut Arc<Env>, payer: Option<NodeRef>, force: bool) -> Option<&mut Env> {
        if Arc::get_mut(env).is_none() {
            let mut room = HostCharge::new(payer);
            match force {
                true => room.force(env.room.bytes()),
                false if !room.resize(env.room.bytes()) => return None,
                false => {}
            }
            *env = Arc::new(Env {
                vars: env.vars.clone(),
                room,
            });
        }
        Arc::get_mut(env)
    }

    /// Set `name` to `value` in `env`: `false`, its variables unchanged, when `payer` has no room.
    fn set(
        env: &mut Arc<Env>,
        payer: Option<NodeRef>,
        force: bool,
        name: String,
        value: String,
    ) -> bool {
        let Some(e) = Env::own(env, payer, force) else {
            return false;
        };
        let old = e.vars.get(&name).map_or(0, |v| Env::cost(&name, v));
        let held = e.room.bytes() - old + Env::cost(&name, &value);
        match force {
            true => e.room.force(held),
            false if !e.room.resize(held) => return false,
            false => {}
        }
        e.vars.insert(name, value);
        true
    }

    /// Unset `name` in `env`: `false` when it must be copied first and `payer` has no room.
    fn remove(env: &mut Arc<Env>, payer: Option<NodeRef>, name: &str) -> bool {
        if !env.vars.contains_key(name) {
            return true;
        }
        let Some(e) = Env::own(env, payer, false) else {
            return false;
        };
        if let Some(value) = e.vars.remove(name) {
            e.room.resize(e.room.bytes() - Env::cost(name, &value));
        }
        true
    }

    /// An environment of `vars`, charged to `payer` past any ceiling: what a restore rebuilt.
    fn forced(vars: HashMap<String, String>, payer: Option<NodeRef>) -> Env {
        let mut room = HostCharge::new(payer);
        room.force(vars.iter().map(|(n, v)| Env::cost(n, v)).sum());
        Env { vars, room }
    }
}

/// One open directory stream: the immediate child names under the opened path, snapshotted at
/// `opendir` (so a concurrent `open`/`unlink` during iteration doesn't perturb it — POSIX permits
/// either), plus the `readdir` cursor. #2306: the snapshot is charged to the personality's payer,
/// a [`TABLE_ENTRY`] and its name each, until it is closed.
struct DirStream {
    entries: Vec<String>,
    pos: usize,
    held: HostCharge,
}

impl DirStream {
    /// A stream over `entries`, charged to `payer` past any ceiling: one that existed before (a
    /// restore's).
    fn forced(entries: Vec<String>, pos: usize, payer: Option<&NodeRef>) -> DirStream {
        let mut held = HostCharge::new(payer.cloned());
        held.force(TABLE_ENTRY + names_cost(&entries));
        DirStream { entries, pos, held }
    }
}

impl DirStream {
    /// #2428 — a fork twin's copy of this stream, charged to the same payer within every limit:
    /// `None`, charging nothing, when it has no room.
    fn copied(&self) -> Option<DirStream> {
        let mut held = HostCharge::new(self.held.payer().cloned());
        held.resize(self.held.bytes()).then(|| DirStream {
            entries: self.entries.clone(),
            pos: self.pos,
            held,
        })
    }
}

/// The allocator's alignment (bytes). 16 covers `max_align_t` (doubles / SIMD) so a `malloc`'d buffer
/// is suitably aligned for anything the guest stores into it.
const ALIGN: u64 = 16;

/// #797 — the controlling terminal's state (see [`World::terminal`]). Termios subset: the
/// lflag bits and cc slots the discipline honors; everything else round-trips.
struct Terminal {
    /// `c_lflag` (Linux bit values; default `ISIG | ICANON | ECHO`).
    lflag: i64,
    /// Packed cc: `[VINTR, VQUIT, VERASE, VKILL, VEOF, VSUSP, 0, 0]`.
    cc: [u8; 8],
    vmin: i64,
    vtime: i64,
    /// Winsize (`{row, col}`), reported by op 56; updated by [`Posix::set_winsize`].
    rows: i32,
    cols: i32,
    /// The input pipe: the guest-facing read handle (`read(0)`'s tag target), the backing the
    /// feed deposits into, the held writer count (`^D` on an empty line drops it to 0 — true
    /// EOF, one-shot, the rung-1 decision), and the pipe id for the wake door.
    input_handle: i32,
    input_backing: Arc<Mutex<VecDeque<u8>>>,
    input_writers: Arc<std::sync::atomic::AtomicUsize>,
    input_pipe: u32,
    /// The canonical-mode line under construction (flushed to the backing on `\n`/`VEOF`).
    canon_buf: Vec<u8>,
    /// Stage 2c (`#3202`): `true` when driven directly by `temen-runtime` (`WaitIndex`) rather
    /// than legacy `temen-interp` pipe tag redirects.
    rt_mode: bool,
    /// Stage 2c (`#3202`): `WaitableId` notified (`WakeReason::Ready`) on data/EOF arrival in
    /// `feed_terminal` so parked terminal readers wake cleanly without `-EINTR`.
    rt_waitable: temen_kernel::WaitableId,
}

/// #1496 — the `TERM` name an interactive embedder exports alongside [`TERMCAP_ENTRY`]. Not `dumb`:
/// readline treats that name as "no capabilities" whatever `TERMCAP` says.
pub const TERM_NAME: &str = "temen";

/// #1496 — the termcap entry describing this terminal to a termcap consumer (readline in bash),
/// exported as the **value of `TERMCAP`**: GNU termcap takes a `TERMCAP` that does not start with
/// `/` as the entry itself when `TERM` matches its name, so no `/etc/termcap` lives in-guest. The
/// capabilities are exactly what [`Posix::enable_terminal`]'s 80×24 terminal and the playground's
/// pane implement: carriage return, backspace, cursor right/up, clear-to-end-of-line. Deliberately
/// **no `am`/`xn`** (auto-margin): readline then assumes a non-wrapping terminal, keeps its rows at
/// 79 columns and moves down with an explicit `\n\r`, so no embedder has to emulate the autowrap
/// glitch semantics. The oracle side of a transcript differential exports the same pair — the
/// entry is fixed, not "real", so that comparison stays byte-for-byte.
pub const TERMCAP_ENTRY: &str = "temen:co#80:li#24:cr=^M:le=^H:nd=\\E[C:up=\\E[A:ce=\\E[K:";

impl Terminal {
    fn default_termios() -> (i64, [u8; 8]) {
        // ISIG | ICANON | ECHO; VINTR=^C VQUIT=^\ VERASE=DEL VKILL=^U VEOF=^D VSUSP=^Z.
        (0o1 | 0o2 | 0o10, [3, 28, 127, 21, 4, 26, 0, 0])
    }
}

/// #863 — state **all processes of one personality share**: the "kernel side" of the split. One
/// per world, behind one `Arc<Mutex<World>>` every process's handler holds. POSIX draws the line:
/// the filesystem, the network, the registered commands, the embedder delegates, and the captured
/// stdio *descriptions* are world-shared; everything a `fork()` copies lives in [`Proc`].
///
/// **Lock order: `World` before `Proc`, always.** Every op that needs both takes the world lock
/// first ([`handler`] takes both at dispatch top); a proc-only path ([`SignalDoor`],
/// [`Posix::raise_signal`]) may lock its `Proc` alone but must never then take the world lock.
/// Open-file descriptions ([`OpenFile`]) nest innermost: World → Proc → description.
struct World {
    stdout: HostBuffer,
    /// The **interleaved terminal transcript** (the interactive differential harness, #802 rung 3):
    /// when armed ([`Posix::enable_transcript`]) every byte that would reach a real terminal — fd-1
    /// writes, fd-2 writes (bash's prompt), and the line discipline's echo — is ALSO appended here,
    /// in arrival order, so a `bash -i` session can be compared byte-for-byte with native bash
    /// driven under a pty (whose master stream is exactly this interleaving). `None` = off (the
    /// separate `stdout`/`stderr` captures are unchanged either way).
    transcript: Option<HostBuffer>,
    /// When set, fd-1 writes go **here** instead of [`World::stdout`], and [`Posix::stdout`] reads it
    /// back. This unifies the shell's own output with a spawned child's: the embedder points it at the
    /// `Host`'s shared stdout sink (`Host::shared_stdout`), the same buffer a re-granted `Stream` writes
    /// to, so the shell's `write(1, …)` and the command's `write(1, …)` interleave in one stream
    /// (STAGE1.md §5). `None` keeps the self-contained captured-`Vec` behaviour (unchanged for every
    /// existing embedder).
    stdout_sink: Option<Arc<Mutex<HostBuffer>>>,
    stderr: HostBuffer,
    /// Preloaded standard input; `read(0, …)` drains it from `stdin_pos`. World-shared: the stdin
    /// **description** (bytes + offset) is one open file description all processes' fd-0 sentinels
    /// point at — POSIX fork shares the offset.
    stdin: Vec<u8>,
    stdin_pos: usize,
    /// The **in-memory filesystem**: path → contents. A memfs keeps the personality self-contained and
    /// deterministic (the playground has no disk); a native embedder routing to a real `fs` cap is a
    /// follow-up. Shared file bytes; per-fd offsets live in each fd's [`OpenFile`] description.
    files: HashMap<String, MemFile>,
    /// The memfs **write clock**: a monotone logical tick, bumped on every write and stamped into
    /// the written file's `st_mtim`. Not a wall clock — the personality is granted no ambient time
    /// (`clock_gettime` writes a zero timespec for exactly that reason, #1422) — but the memfs does
    /// genuinely know the ORDER its files were written in, and that order is the whole of what a
    /// build tool's freshness check asks: is the output newer than its input. Reporting zero for
    /// every file answered "no" to that question for every pair of files, so nimony's `execNifler`
    /// re-parsed a dependency whose `.p.nif` was already sitting next to it (#1609).
    fs_clock: i64,
    /// Explicitly-created **empty** directories (`mkdir`). The memfs otherwise infers directories as
    /// prefixes of file keys, which can't represent a dir with no files under it; this set carries those.
    /// A path is a directory if it is the root, appears here, or is a proper prefix of some file key.
    explicit_dirs: HashSet<String>,
    /// Loopback memnet listeners: bound port → the pending-connection queue its `accept` pops and a
    /// loopback `connect` pushes into. (The queue is shared with the listener's `FdEntry`; this index
    /// exists so `connect` can find it by port and `bind` can detect `-EADDRINUSE`.)
    net_listeners: HashMap<u16, Arc<Mutex<VecDeque<MemSock>>>>,
    /// The next ephemeral port a `bind :0` (or a connect's synthesized source) is assigned from.
    net_next_port: u16,
    /// The embedder's network delegate ([`Posix::set_net`]) — authority beyond loopback. `None` ⇒
    /// non-loopback fails closed.
    net_delegate: Option<Box<dyn NetDelegate>>,
    /// The monotonic-clock base — `clock(1)` reports nanos elapsed since this. Captured at creation.
    /// wasm32 (the browser playground) has **no std time source** — `Instant::now`/`SystemTime::now`
    /// PANIC on wasm32-unknown-unknown, and this field's initializer took the whole personality
    /// `grant` down before the guest ran one op (found by the #1080 bash card, the first wasm test
    /// to actually exercise the post-#800 grant). There the personality serves a deterministic
    /// strictly-increasing tick instead — the core `Binding::Clock` shape.
    #[cfg(not(target_arch = "wasm32"))]
    clock_base: std::time::Instant,
    /// The wasm32 twin of `clock_base`: the next nanos `clock()` serves, bumped per read so time
    /// always advances (a guest's `$SECONDS`/timestamps need monotonicity, not wall truth).
    #[cfg(target_arch = "wasm32")]
    clock_tick: std::sync::atomic::AtomicI64,
    /// A pinned clock value (`Some(nanos)`) for determinism: when set, `clock(_)` returns it verbatim
    /// so a differential run is reproducible. `None` reads the real host clock.
    clock_fixed: Option<i64>,
    /// The **PATH registry** (STAGE1.md §5): command name → what it runs ([`Command`]).
    /// `exec_lookup` returns a module's handle; `exec_win` its size_log2 (so the shell carves each
    /// spawn to the command's own window). The embedder seeds it with [`Posix::register_command`] after
    /// granting each command `Module`, or [`Posix::register_host_command`]. A plain `Vec` (a shell's
    /// PATH is short); first match wins.
    commands: Vec<(String, Command)>,
    /// #801 — paths registered as **executables** ([`Posix::register_executable`]): the exec-bit
    /// set `stat` consults (mode `0o755` vs a plain file's `0o644`) and the `exec_resolve` gate
    /// (a memfs file outside this set is `-EACCES`).
    executables: HashSet<String>,
    /// The `Stream` handle `exec_stdout` returns — the stdout the shell re-grants to a spawned child
    /// under the name `"stdout"`. Set by [`Posix::set_exec_stdout`]; `0` until then (a shell that never
    /// spawns never reads it).
    exec_stdout_handle: i32,
    /// The read-only-pipe handle `exec_stdin` returns (the child's `"stdin"`) and its shared FIFO. Set
    /// by [`Posix::set_exec_stdin`] from [`Host::grant_input_pipe`]; `exec_stdin(ptr, len)` pushes the
    /// guest bytes into `fifo` and returns `handle`. `None`/`0` until set (a shell with no filter
    /// commands never calls it). The FIFO is fully drained by the child before the synchronous spawn
    /// returns, so it is empty and ready for the next command.
    exec_stdin_handle: i32,
    exec_stdin_fifo: Option<Arc<Mutex<VecDeque<u8>>>>,
    /// #863 slice 2 — the **process table**: `pid → entry`, ONE pid space for every process this
    /// world knows. A **fork twin**'s pid is its scheduler `TaskId` (the value the parent's `fork()`
    /// returned), registered at mint by [`fork_factory`], and a spawned process's likewise; a spawn of
    /// a host command (already run to completion) sits as a [`ProcEntry::Zombie`] holding its
    /// wait-encoded status until `waitpid` reaps it. `kill(pid, sig)` and `waitpid(pid)` are lookups
    /// here; the root is pid `1`.
    procs: HashMap<i32, ProcEntry>,
    /// The next pid the personality allocates itself ([`World::mint_pid`]). Starts at `1000` and
    /// skips occupied pids (fork twins occupy their `TaskId`s in the same table — one space, no
    /// collisions).
    next_pid: i32,
    /// #1644 — the **most recent fork twin this personality minted**, `(pid, its Proc)`.
    ///
    /// `Host::fork_powerbox` runs a fork factory once per `host_procs` entry, so a personality
    /// spread over several entries is asked for the same twin once per entry (see
    /// [`fork_factory`]). Every ask must land on ONE process, or the twin gets an fd table per
    /// entry and a park door on only one of them (#1635). This is that memo — personality-wide, so
    /// it works across every factory built from this `World`, since those are all one personality.
    ///
    /// Deliberately **not** a `procs` lookup by pid: that table is shared, pids are minted in
    /// another crate, and `crates/temen-interp/src/lib.rs` documents a latent overlap with the
    /// 1000+ spawn-clone band — so a lookup would answer a colliding pid with an *unrelated live
    /// process's* state, turning a bookkeeping bug into a cross-process leak. One slot, matched by
    /// exact pid, can only ever re-offer the twin this personality just made.
    ///
    /// This and #1648 cover different halves, and together they are exhaustive. **One** personality
    /// over several entries lands here: every ask after the first re-offers the same `Proc` and
    /// declines the per-process extras, so exactly one door is claimed and the fork proceeds.
    /// **Two** personalities each mint their own, so two doors reach `Host::fork_powerbox` and it
    /// refuses the fork closed — a domain cannot have two signal sources. #1645 (one entry per
    /// personality) is what keeps the first case rare; this is what keeps it correct.
    last_fork_mint: Option<(i32, Arc<Mutex<Proc>>)>,
    /// #798 — the proto-terminal's **foreground process group** (`tcsetpgrp`/`tcgetpgrp`; the
    /// captured stdio stands in for the pty until #797). Init `1` — the root's group — so every
    /// pre-job-control guest is foreground and nothing rings. A background process's terminal
    /// I/O rings its `SIGTTOU`/`SIGTTIN` doorbell.
    fg_pgid: i32,
    /// #797 — the **controlling terminal**, wired by [`Posix::enable_terminal`] (`None` = the
    /// preloaded-stdin world, unchanged). Input is a held-writer core pipe the embedder feeds
    /// ([`Posix::feed_terminal`]) with the **line discipline running at feed time**; `read(0)`
    /// tag-redirects to `input_handle` (the #972 park/EINTR/EOF path). Output echo goes to the
    /// stdout sink. The discipline is pure personality policy (INVARIANTS 4/12).
    terminal: Option<Terminal>,
    /// #2306 — what the memfs's names cost ([`World::tables_cost`]), charged to the personality's
    /// payer: the domain it was granted to ([`Posix::bind`]), who pays for its files' bytes, its
    /// pipes' and sockets' queues, its captured output and its directory streams too. Until then,
    /// nobody: a personality an embedder holds for itself.
    tables: HostCharge,
}

impl World {
    /// A pid the personality allocates itself (a spawn of a host command, an anonymous fork mint):
    /// the next past every pid the table knows. Fork twins occupy their `TaskId`s in the same
    /// table, the root holds `1`, so the space is one.
    fn mint_pid(&mut self) -> i32 {
        while self.procs.contains_key(&self.next_pid) {
            self.next_pid += 1;
        }
        let pid = self.next_pid;
        self.next_pid += 1;
        pid
    }

    /// Register `name` in the PATH registry. A later registration of the same name shadows the
    /// earlier (last wins), matching a `PATH` re-export.
    fn register(&mut self, name: &str, command: Command) {
        self.commands.retain(|(n, _)| n != name);
        self.commands.push((name.to_string(), command));
    }

    /// Register `path` as a filesystem executable running `command` ([`Posix::register_executable`]):
    /// the registry entry, a marker file at the path so `stat`/`glob`/`open` see a real file, and
    /// the exec bit. The path is [`rooted`], as a file seed's is.
    fn register_executable(&mut self, path: &str, command: Command) {
        let path = rooted(path);
        self.register(&path, command);
        self.executables.insert(path.clone());
        if !self.files.contains_key(&path) {
            self.file_put(path, b"\x7fTEMEN".to_vec());
        }
    }

    /// Replace `path`'s contents, stamping it with the next tick of the write clock. Creating a
    /// file and truncating one are both writes, so both come here. #2306: the embedder's way (a
    /// seeded file, a host command's output), so the bytes and a name it creates are charged to the
    /// payer past any ceiling; a guest makes a file with [`Self::file_create`], which can refuse.
    fn file_put(&mut self, path: String, bytes: Vec<u8>) {
        if !self.files.contains_key(&path) {
            self.tables
                .force(self.tables.bytes() + TABLE_ENTRY + path.len() as u64);
        }
        self.fs_clock += 1;
        let mtime = self.fs_clock;
        let bytes = HostBuffer::forced(self.payer(), bytes);
        self.files.insert(path, MemFile { bytes, mtime });
    }

    /// #2306 — make `path` an empty file, as `O_CREAT`/`O_TRUNC` does: `false`, with nothing
    /// changed, when the payer has no room for a name it creates.
    fn file_create(&mut self, path: String) -> bool {
        if !self.files.contains_key(&path) && !self.table(&path) {
            return false;
        }
        self.fs_clock += 1;
        let mtime = self.fs_clock;
        let bytes = HostBuffer::new(self.payer());
        self.files.insert(path, MemFile { bytes, mtime });
        true
    }

    /// `path`'s bytes for in-place mutation, stamped with the next tick: `None` when it is absent
    /// and the payer has no room for its name. Creates the file if absent. Only call it when the
    /// caller is about to write: it restamps unconditionally.
    fn file_mut(&mut self, path: &str) -> Option<&mut HostBuffer> {
        if !self.files.contains_key(path) && !self.file_create(path.to_string()) {
            return None;
        }
        self.fs_clock += 1;
        let mtime = self.fs_clock;
        let f = self.files.get_mut(path).expect("just made");
        f.mtime = mtime;
        Some(&mut f.bytes)
    }

    /// #2306 — remove `path`'s name, handing back what it cost: its file, if one was there.
    fn file_remove(&mut self, path: &str) -> Option<MemFile> {
        let f = self.files.remove(path)?;
        self.untable(path);
        Some(f)
    }

    /// #2306 — charge the name `name`: `false`, charging nothing, when the payer has no room.
    fn table(&mut self, name: &str) -> bool {
        self.grow_tables(TABLE_ENTRY + name.len() as u64)
    }

    /// #2306 — hand back the cost of the name `name`.
    fn untable(&mut self, name: &str) {
        let n = TABLE_ENTRY + name.len() as u64;
        self.tables.resize(self.tables.bytes().saturating_sub(n));
    }

    /// #2306 — charge `n` more to [`Self::tables`]: `false`, charging nothing, when the payer has no
    /// room.
    fn grow_tables(&mut self, n: u64) -> bool {
        self.tables.resize(self.tables.bytes() + n)
    }

    /// #2306 — append `data` to the captured stdout, or to the shared sink when one is set
    /// ([`Posix::set_stdout_sink`]): `false` when its payer has no room for it.
    fn put_stdout(&mut self, data: &[u8]) -> bool {
        match &self.stdout_sink {
            Some(sink) => sink.lock().unwrap_or_else(|e| e.into_inner()).push(data),
            None => self.stdout.push(data),
        }
    }

    /// #2306 — who pays for the personality's state.
    fn payer(&self) -> Option<NodeRef> {
        self.tables.payer().cloned()
    }

    /// #2306 — what the memfs's names cost: a [`TABLE_ENTRY`] and the name, for each file and each
    /// empty directory. [`Self::tables`] holds it, kept current as each op changes them.
    fn tables_cost(&self) -> u64 {
        names_cost(self.files.keys()) + names_cost(&self.explicit_dirs)
    }

    /// The process-table entry the guest's `pid` names (#2353). A pid past `i32` names none: cut
    /// down, it would name another process, the caller's own among them, whose `Proc` its op holds,
    /// so locking that would deadlock the host.
    fn proc_at(&self, pid: i64) -> Option<&ProcEntry> {
        self.procs.get(&i32::try_from(pid).ok()?)
    }

    /// `path`'s length, or 0 when it does not exist — the read half, which never stamps.
    fn file_len(&self, path: &str) -> usize {
        self.files.get(path).map_or(0, |f| f.bytes.len())
    }
}

/// The process group a negative pid names: `-pid` in `kill(-pgid)` and `waitpid(-pgid)` (#2353).
/// A group is named by a pid, an `i32`, so a pid whose negation is past that names none.
fn named_group(pid: i64) -> Option<i32> {
    i32::try_from(pid.checked_neg()?).ok()
}

/// #863 slice 2 — a [`World::procs`] process-table entry.
enum ProcEntry {
    /// A live process: its [`Proc`], so `kill(pid, sig)` can set **its** pending bit (and wake
    /// **its** run). The root (pid `1`) and every fork twin (pid = scheduler `TaskId`) live here.
    Live(Arc<Mutex<Proc>>),
    /// A process that has exited — a fork twin or a spawned process whose exit hook retired it, or a
    /// spawn of a host command, born one: its wait-encoded exit status, held until `waitpid`/`wait`
    /// reaps it.
    Zombie {
        /// The wait-encoded status `waitpid` serves.
        status: i32,
        /// #799 — the pgid at exit, retained so `waitpid(-pgid)` can group-reap a zombie whose
        /// `Proc` (the live pgid's home) is already gone.
        pgid: i32,
        /// #1080 pipeline rung — the ppid at exit, retained so `waitpid(-1)`/`waitpid(-pgid)` reap
        /// only the CALLER's OWN children (POSIX), never a sibling's zombie. Without it a bash
        /// pipeline stage's `waitpid(-1)` steals the reap the shell is blocked waiting for, wedging
        /// `echo | cat`. The root's pid is `1`, so a root child carries `ppid == 1`.
        ppid: i32,
    },
}

/// #863 — **per-process** state: what POSIX `fork()` copies (and what `exec` will one day reset).
/// One per process domain; a `fork()` twin gets [`Proc::fork`]'s clone — fd *table* copied
/// entry-wise over shared descriptions, cwd/env/args copied, allocator copied (paired with the
/// twin's private window copy), signal dispositions/mask copied with **pending cleared**. See
/// [`World`] for the shared side and the lock order.
struct Proc {
    /// This process's own pid (#863 slice 2): `1` for the root (init-like), the scheduler `TaskId`
    /// for a fork twin (stamped by [`fork_factory`] at mint — the same value the parent's `fork()`
    /// returned), or a personality-allocated pid for a re-grant clone (slice 3 — a spawned child is
    /// wired before any `TaskId` exists, so it draws from the spawn allocator instead; every
    /// process is table-addressable). `getpid` reports it, and `kill(own pid)` short-circuits to
    /// the self path on it.
    pid: i32,
    /// #800 `getppid` — the minting process's pid, recorded in [`Proc::fork`] (twins and
    /// re-grant clones alike); `0` only for the root.
    ppid: i32,
    /// #798 — this process's **process group** (`setpgid`/`getpgid`): the unit `kill(-pgid)`
    /// sweeps and `tcsetpgrp` foregrounds. The root leads group `1`; a `fork` twin **inherits**
    /// its parent's (POSIX — unlike the core's `Twin.pgid`, which defaults to own-id and feeds
    /// only the core reap's `-pgid` filter; the personality's is authoritative for personality
    /// ops, and the two unify when blocking `waitpid` lands, #799).
    pgid: i32,
    /// #801 — the heap **re-base** a committed exec applies (POSIX: `brk` is per-image state,
    /// re-based at exec — the caller's heap placement was chosen for the caller's image, and the
    /// command's data/stack may extend right across it). Stashed by a successful `exec_resolve`
    /// as the command's own convention — heap in the top quarter of ITS registered window, the
    /// same split embedders use for roots — and consumed by the exec-remap hook, which the core
    /// fires only on a COMMITTED image-replace, so a refused exec leaves the live heap untouched.
    pending_exec_heap: Option<(u64, u64)>,
    /// High-water mark: the window offset fresh (never-freed) allocations bump upward from.
    heap_next: u64,
    /// One past the last window byte the allocator may hand out.
    heap_end: u64,
    /// Live allocations, `ptr → size` — so `free` knows a block's length (the size header lives
    /// host-side, out of the guest's reach, rather than in a window prefix the guest could clobber).
    allocated: HashMap<u64, u64>,
    /// Freed blocks available for reuse (`offset, size`), first-fit. No coalescing yet — adjacent
    /// frees stay separate (a fragmentation follow-up, POSIX.md §6); reuse of a same-or-larger block
    /// works regardless.
    free_list: Vec<(u64, u64)>,
    /// #2373 — what this process's host-side tables cost ([`Proc::tables_cost`]), kept as they
    /// change: a [`TABLE_ENTRY`] for each heap block `allocated` and `free_list` record and each
    /// descriptor slot, its arguments (a [`TABLE_ENTRY`] and the bytes of each), its working
    /// directory, the `getenv` copies it caches (a [`TABLE_ENTRY`] and the name of each), and an exec
    /// staged on it.
    held: u64,
    /// #2373 — the room [`Proc::held`] is charged as, to the personality's payer. It grows by
    /// doubling and shrinks below a quarter ([`HostCharge::grow_to`]), as a buffer's does, so most
    /// changes never reach the budget tree. Past a ceiling a change is refused: a `malloc` or a
    /// `getenv` answers `NULL`, a new descriptor slot `-EMFILE`, a `chdir` or an `execve` `-ENOMEM`,
    /// and a fork `-EAGAIN`.
    tables: HostCharge,
    /// The host-side fd **table** (indexed by fd) — per-process, POSIX: a fork copies the table, a
    /// child's `close`/`dup2` never disturbs its parent's numbering. Entries point at **shared**
    /// descriptions (an [`OpenFile`] `Arc`, a pipe buffer, a socket), so offsets and liveness are
    /// shared where POSIX shares them. Seeded with the three stdio sentinels at `0`/`1`/`2`
    /// (`FdEntry::Stdin`/`Stdout`/`Stderr`); `open`/`pipe`/`dup` allocate the lowest free slot.
    fds: Vec<Option<FdEntry>>,
    /// Open directory streams (`opendir`/`readdir`/`closedir`), indexed by the `DIR*`-analog handle
    /// `opendir` returns. Each holds the immediate child names snapshotted at `opendir` time and a
    /// read cursor. Separate from [`Proc::fds`] (a directory stream is not a file fd here).
    dirs: Vec<Option<DirStream>>,
    /// The program's argument vector (`args[0]` is the program name), delivered **host-side** — the
    /// symmetric analogue of the environment: `argc`/`argv` read it, the embedder sets it. This is how
    /// a personality program gets `sh -c "…"` without the window args buffer (POSIX.md §5); a guest
    /// crt that wants a standard `main(int, char**)` builds `argv[]` from these ops.
    args: Vec<String>,
    /// The current working directory `getcwd` reports and `chdir` updates — per-process (a subshell's
    /// `cd` must not move its parent). A plain string — the memfs is flat (paths are used as-given),
    /// so `cwd` is not validated against it; path normalization/resolution is a follow-up (POSIX.md §6).
    cwd: String,
    /// The environment: `name → value` — per-process (POSIX fork copies it; a child's `setenv` is
    /// invisible to the parent). `getenv`/`setenv` read and update it; host-side, out of the guest's
    /// reach, like the rest of the bookkeeping (POSIX.md §3). #2345: shared with a fork twin until
    /// either writes, and charged ([`Env`]).
    env: Arc<Env>,
    /// Cache of `getenv` results already materialized into the window: `name → ptr`. C's `getenv`
    /// returns a stable `char*` into libc-owned storage, so a repeated `getenv("X")` must return the
    /// **same** pointer; we allocate a NUL-terminated copy in the arena once and reuse it. `setenv`
    /// invalidates the entry so the next `getenv` re-materializes the new value. Per-process (the
    /// pointers land in this process's own window arena).
    env_ptrs: HashMap<String, u64>,
    /// **Pending signals** — the L0 doorbell. Bit `s` set ⇒ signal `s` has been raised (`kill`/
    /// [`Posix::raise_signal`]) and not yet polled. Signals are `1..=63` (one `u64`). Per-process, and
    /// **cleared** in a fork twin (POSIX: the child starts with no pending signals).
    sig_pending: u64,
    /// **Signal dispositions**: `signum → handler` (`SIG_DFL`/`SIG_IGN`/a guest handler pointer), set by
    /// `signal`/`sigaction`. Absent ⇒ `SIG_DFL`. `sigcheck` consults this to deliver caught signals and
    /// drop the rest. Copied into a fork twin (POSIX: dispositions are inherited).
    sig_handler: HashMap<i32, i64>,
    /// **Signal mask** — the blocked set (`sigprocmask`, #796). Bit `s` set ⇒ signal `s` is blocked: a
    /// pending blocked signal is held (not delivered by `sigcheck`) until unblocked. `SIGKILL`/`SIGSTOP`
    /// are never blockable, so those bits stay clear. Copied into a fork twin.
    sig_mask: u64,
    /// **Per-signal `sigaction` extras** (`sa_mask` / `sa_flags`), kept for round-trip fidelity (`oldact`).
    /// The poll model does not yet auto-block `sa_mask` while a handler runs, nor act on `SA_RESTART` —
    /// those land with the L2 async-delivery / L1 EINTR slices of #796.
    sig_action_mask: HashMap<i32, u64>,
    sig_action_flags: HashMap<i32, i64>,
    /// #796 L2 — the guest's registered **signal-handler stack** base (`sigaltstack`), the data-SP an async
    /// handler runs on. `0` ⇒ no stack ⇒ async delivery is off (poll-only). Distinct from the guest's normal
    /// stack because the interp can't compute where the interrupted frame's stack ends. Copied into a
    /// fork twin (POSIX: the signal stack settings are inherited; the twin's window is a private copy,
    /// so the base points at the twin's own copy of the stack).
    sig_stack_base: u64,
    /// #796 L2 — the **armed** flag shared with the interp ([`Host::sig_armed`]): set when a caught,
    /// unmasked signal may be deliverable, so the interp's per-op poll knows to ask [`SignalSource`]. The
    /// same `Arc` is handed to the `Host` at grant time. A fork twin gets a **fresh** flag (its door is
    /// its own).
    sig_armed: Arc<AtomicBool>,
    /// #799 L1 (embedder `^C`) — the interp's **scheduler-wake** closure, installed at run start via
    /// [`SignalSource::set_wake`] and cleared to a no-op at teardown. [`Posix::raise_signal`] invokes it
    /// after raising a **deliverable** signal, so an embedder `^C` interrupts a parked blocking syscall
    /// even when every fiber is parked (no per-op safepoint to notice the arm). `None` until a run installs
    /// it (and between runs); a fork twin / spawned child gets its own installed at mint/admission
    /// (#863 slice 3 — the core hands every door a domain-scoped weak wake, so reachability is
    /// independent of nesting depth and fork history; weak ⇒ a post-run fire is a no-op).
    wake: Option<Arc<dyn Fn() + Send + Sync>>,
    /// #1213 — the run's **child-transition nudge** ([`SignalSource::set_chld_wake`], installed
    /// beside the wake): a clean re-scan of the parent's blocked `waitpid` parks, fired by
    /// [`Ctx::notify_parent_chld`] when a child transitions. Distinct from `wake` — that injects
    /// `-EINTR` (right for a caught signal, wrong for a plain reap on a child's stop/continue).
    chld_wake: Option<Arc<dyn Fn() + Send + Sync>>,
    /// #797 — the run's **pipe-reader wake** door ([`SignalSource::set_pipe_wake`]): how a
    /// host-side `feed_terminal` wakes a reader parked on the terminal's input pipe.
    pipe_wake: Option<Arc<dyn Fn(u32) + Send + Sync>>,
    /// #798 slice 2 — the core's **stop/continue closure** for this process's domain
    /// ([`SignalSource::set_stop`], installed beside the wake): `f(true)` parks the domain at its
    /// next per-op poll, `f(false)` resumes it. `None` (a driver without the mechanism — the
    /// bytecode driver, a bare unit test) degrades to bookkeeping-only stops: the table records
    /// the stop, `WUNTRACED` reports it, but the process keeps running (the L0 posture).
    stop: Option<Arc<dyn Fn(bool) + Send + Sync>>,
    /// #1259 — the **inline** half of `stop`: the reorder-critical scheduler-flag write
    /// (`stop_depth ± 1`), fired synchronously in program order under this `Proc`'s lock the instant a
    /// stop/continue is decided, so a program-order stop→continue cannot latch as continue→stop (the
    /// #1213 reorder). `None` on engines that keep no mirror (the cooperative driver reads `stopped_sig`
    /// directly) or degrade to bookkeeping-only. See [`SignalSource::set_stop_apply`].
    stop_apply: Option<Arc<dyn Fn(bool) + Send + Sync>>,
    /// #798 slice 2 — the signal this process is currently **stopped** by (`None` = running).
    /// Set by the delivery gate on a default-action stop signal; cleared by `SIGCONT`.
    stopped_sig: Option<i32>,
    /// #798 slice 2 — a stop not yet reported through `waitpid(WUNTRACED)` (report-once).
    stop_fresh: bool,
    /// #798 slice 2 — a continue not yet reported through `waitpid(WCONTINUED)` (report-once).
    cont_fresh: bool,
    /// #1171 — a **one-shot** "a child of mine transitioned (stop/continue)" edge, set on this
    /// (parent) process when a child stops or continues (beside the run-wake). The cooperative
    /// driver's all-parked sweep reads-and-clears it via [`SignalSource::reap_pending`] to re-admit
    /// this process's blocked `waitpid(WUNTRACED/WCONTINUED)` even when it has no async SIGCHLD
    /// delivery armed (bash: no sigaltstack) — the parked reap park is not woken by a poll-only
    /// SIGCHLD, and a foreground job stopped on a parked read never enters the core stop-park that
    /// would drain the reap waiters. One-shot so the re-admitted `waitpid` (report-once via
    /// `stop_fresh`/`cont_fresh`) cannot re-trigger itself into a spin.
    reap_wake: bool,
    /// #796 default actions — the core's **terminate closure** for this process's domain
    /// ([`SignalSource::set_kill`], installed beside the wake/stop pair): firing it kills the
    /// domain at its next per-op poll. `None` (a driver without the mechanism) degrades to
    /// bookkeeping-only termination: `term_sig` is recorded (so `waitpid` reports it if the
    /// process exits by other means) but the process keeps running — the L0 posture, same
    /// degradation as `stop`.
    kill: Option<Arc<dyn Fn() + Send + Sync>>,
    /// #1259 — the **inline** half of `kill`: the reorder-critical scheduler-flag write
    /// (`term_flag ← true`), fired synchronously under this `Proc`'s lock the instant a terminate
    /// becomes actionable, so the flag is set before the deferred `kill` wake runs. `None` on engines
    /// that keep no mirror. See [`SignalSource::set_kill_apply`].
    kill_apply: Option<Arc<dyn Fn() + Send + Sync>>,
    /// #796 default actions — the signal that terminated this process (`SIG_DFL` terminate
    /// action). Read by the exit hook at retire time: set ⇒ the zombie's wait status is the
    /// `WIFSIGNALED` shape (`sig` in the low 7 bits) instead of the exit-code encode.
    term_sig: Option<i32>,
    /// #796 block-during-handler — the pre-delivery masks of the **live async handler frames**,
    /// innermost last: [`SignalDoor::take_deliverable`] pushes the current mask and blocks the
    /// delivered signal + its `sa_mask` for the handler's duration (POSIX);
    /// [`SignalDoor::handler_returned`] pops and restores. LIFO per process — with `thread.spawn`
    /// siblings sharing one process, interleaved cross-fiber returns restore in push order (a
    /// documented approximation: POSIX masks are per-thread, ours is per-process).
    handler_mask_stack: Vec<u64>,
    /// #796 `SA_RESTART` — whether the most recent caught delivery's action carried `SA_RESTART`,
    /// answered to the core through [`SignalDoor::syscall_restart`] when an interrupt reaches a
    /// parked blocking call. Last delivery wins (the documented approximation of POSIX's
    /// per-interrupting-handler rule for near-simultaneous mixed-flag deliveries).
    restart_ok: bool,
    /// #799 — the core's **park-request closure** ([`SignalSource::set_park_request`], installed
    /// beside the wake/stop/kill doors): `waitpid` fires it with `ParkEvent::TaskExit(child)` to
    /// ask that the calling vCPU be benched until the child exits, then returns the `-ECHILD`
    /// placeholder (which doubles as the degraded poll answer on any route that cannot park).
    /// `None` (a driver without the door — a bare unit `Ctx`, an engine that serves no caller
    /// requests) keeps today's poll everywhere — same degradation family as `stop`/`kill`.
    park_req: Option<Arc<dyn Fn(temen_interp::ParkEvent) + Send + Sync>>,
    /// #1768 — an `execve` **staged, not yet committed**: the args blob the new image reads at
    /// `module_args_base` and the argv [`OP_ARGC`]/[`OP_ARGV`] will answer. The op only stages them
    /// and requests the image-replace; the engine collects them through
    /// [`SignalDoor::exec_commit`] when it commits. A refused exec never reaches the commit, so the
    /// caller's args region and argv are exactly as they were (POSIX: a failed `execve` leaves the
    /// calling image unchanged). The next `execve` replaces a stale entry.
    pending_exec: Option<(Vec<u8>, Vec<String>)>,
    /// #763 — the image a staged `execve` of a built program asked for ([`ExecTarget::Image`]): the
    /// file's bytes as the exec read them, which the engine promotes through the process's
    /// `ModuleLoader` ([`SignalDoor::exec_image`]). Cleared by every `execve` and by the commit.
    pending_exec_image: Option<Arc<[u8]>>,
    /// A `pspawn` **staged, not yet started** ([`OP_PSPAWN`]): the new process as the spawn defines
    /// it, which is this process's fork with the file actions applied and its exec staged. The
    /// engine takes it in the request's own lock scope ([`SignalDoor::spawn_take`]), so it never
    /// outlives the op that staged it, and hands it to the process it mints
    /// ([`SignalDoor::spawn_commit`]).
    pending_spawn: Option<Box<Proc>>,
    /// #799 — this process's pid **is a core scheduler `TaskId`** (a fork twin registered by the
    /// factory with the core-minted pid) — exactly the processes whose exit the core's
    /// twin-completion wake covers, so exactly the ones a blocking `waitpid` may bench on.
    /// `false` for the root and for spawn/re-grant clones (personality-allocated pids).
    core_task: bool,
    /// #797 interactive rung 2 — this process's OWN handle on the terminal input pipe (the
    /// world's [`Terminal::input_handle`] is the ROOT namespace's; handle values are per-powerbox,
    /// so every process needs its own). Seeded at [`Posix::enable_terminal`] (root), cloned by
    /// [`Proc::fork`] (the twin's cloned table keeps the value valid), and re-pointed by
    /// [`exec_remap_hook`] when an exec carries the end into a fresh powerbox — exactly the
    /// [`CorePipeToken`] discipline the fd table's adopted pipe ends follow. `None` = fall back
    /// to the world handle (a pre-terminal process).
    term_in: Option<CorePipeToken>,
    /// Stage 2c (`#3202`): `temen-runtime` domain control handle for this process (replaces the
    /// legacy `SignalSource` closure bag on the `temen-runtime` path).
    rt_ctl: Option<temen_kernel::DomainControl>,
    /// Stage 2c (`#3202`): `WaitableId` notified (`WakeReason::Ready`) whenever any child of this
    /// process exits, stops (`WUNTRACED`), or continues (`WCONTINUED`).
    chld_waitable: temen_kernel::WaitableId,
    /// Stage 2c (`#3202`): active blocking `waitpid(pid, opts)` filter while this process is
    /// parked on `chld_waitable` (consulted by `PosixCapHandler::still_waiting`).
    waiting_waitpid: Option<(i64, i64)>,
}

/// One dispatch's view over the two personality lock domains — the shared [`World`] and the calling
/// process's [`Proc`], both locked at dispatch top ([`handler`]) in the canonical order (world,
/// then proc; see [`World`]). The op bodies are methods here; pure-`Proc` signal helpers
/// ([`Proc::arm_signals`], [`Proc::deliverable_now`]) live on [`Proc`] so proc-only doors reach
/// them without the world lock.
struct Ctx<'a> {
    w: &'a mut World,
    p: &'a mut Proc,
    /// #863 slice 2 — scheduler wakes to fire **after** this dispatch's locks are released.
    /// `kill` pushes one per target the signal is deliverable to (a `-pgid` group kill may have
    /// several, #798): the wake closures take the scheduler lock, and the fork factory takes the
    /// world lock *under* the scheduler lock, so firing while still holding the world lock would
    /// deadlock (scheduler → world vs world → scheduler). [`handler`] fires them once the guards
    /// are dropped.
    wake_after: Vec<Arc<dyn Fn() + Send + Sync>>,
}

/// The files a [`HostCommand`] sees: the memfs, as the process that ran it does.
struct ProcessFiles<'c, 'a>(&'c mut Ctx<'a>);

impl CommandFiles for ProcessFiles<'_, '_> {
    fn read(&mut self, path: &str) -> Option<Vec<u8>> {
        let file = self.0.resolve(path);
        self.0.w.files.get(&file).map(|f| f.bytes.to_vec())
    }

    fn write(&mut self, path: &str, bytes: &[u8]) -> bool {
        let file = self.0.resolve(path);
        if self.0.is_dir(&file) {
            return false;
        }
        self.0.w.file_put(file, bytes.to_vec());
        true
    }
}

/// A handle to a granted POSIX personality's state — read the captured output after a run, stage
/// the memfs/env, raise embedder signals. Cheap to clone (shares the `Arc`s). #863: holds the
/// shared [`World`] plus the **root process's** [`Proc`] — the proc-side setters (`set_env`,
/// `set_args`, `cwd`, `raise_signal`) address the root process, matching the pre-split embedder
/// semantics (per-child addressing is #863 slice 2's process table).
#[derive(Clone)]
pub struct Posix {
    world: Arc<Mutex<World>>,
    root: Arc<Mutex<Proc>>,
}

impl Posix {
    /// True if `self` and `other` point to the same underlying POSIX personality [`World`].
    pub fn is_same(&self, other: &Posix) -> bool {
        Arc::ptr_eq(&self.world, &other.world)
    }

    /// #1894 — this personality's guest-visible state as the bytes a freeze carries: the memfs, the
    /// root process's fd table, allocator, cwd, environment and signal state (see [`state`]).
    pub fn capture_state(&self) -> Vec<u8> {
        let w = self.world.lock().unwrap_or_else(|e| e.into_inner());
        let p = self.root.lock().unwrap_or_else(|e| e.into_inner());
        state::capture(&w, &p)
    }

    /// #1894 — put [`Posix::capture_state`]'s bytes back, leaving the embedder's configuration and the
    /// run's doors as they are. Nothing changes when the bytes are refused.
    pub fn restore_state(&self, bytes: &[u8]) -> Result<(), StateError> {
        let mut w = self.world.lock().unwrap_or_else(|e| e.into_inner());
        let mut p = self.root.lock().unwrap_or_else(|e| e.into_inner());
        state::restore(&mut w, &mut p, bytes)
    }

    /// #1894 — a personality rebuilt from a freeze's captured state, for a thaw's registrar: bind it
    /// to the node the registrar is handed ([`Posix::bind`]), grant it with [`named_grant`], then
    /// [`install`] its doors on the thawed host. The embedder re-applies its own configuration
    /// (commands, sinks, delegates) as it did for the frozen run.
    pub fn from_state(bytes: &[u8]) -> Result<Posix, StateError> {
        let posix = new_posix(0, 0, Vec::new());
        posix.restore_state(bytes)?;
        Ok(posix)
    }

    /// #2306 — make the domain whose node `payer` is pay for this personality: for all it holds now,
    /// past any ceiling (an embedder's seeded files, or what a restore rebuilt, are the grantee's
    /// from its grant on), and for what its guests grow it by, refused past a ceiling — `-ENOSPC`
    /// from its memfs, `-ENOMEM` from its pipes, sockets and captured output. A personality pays to
    /// the first domain it is bound to, as a memfs store does; every grant of it binds it.
    pub fn bind(&self, payer: &NodeRef) {
        let mut w = self.world.lock().unwrap_or_else(|e| e.into_inner());
        if w.tables.payer().is_some() {
            return;
        }
        w.tables.bind(payer);
        let w = &mut *w;
        let files = w.files.values_mut().map(|f| &mut f.bytes);
        for buf in files
            .chain([&mut w.stdout, &mut w.stderr])
            .chain(&mut w.transcript)
        {
            buf.bind(payer);
        }
        let mut p = self.root.lock().unwrap_or_else(|e| e.into_inner());
        for e in p.fds.iter().flatten() {
            let queues = match e {
                FdEntry::PipeRead(q) | FdEntry::PipeWrite(q) => vec![q],
                FdEntry::NetSock(s) => vec![&s.rx, &s.tx],
                _ => continue,
            };
            for q in queues {
                q.lock().unwrap_or_else(|e| e.into_inner()).bind(payer);
            }
        }
        for d in p.dirs.iter_mut().flatten() {
            d.held.bind(payer);
        }
        p.tables.bind(payer);
        if let Some(env) = Arc::get_mut(&mut p.env) {
            env.room.bind(payer);
        }
    }

    /// The signal whose default action terminated this personality's root process, if one did
    /// (POSIX `WTERMSIG` for the root). A root killed that way ends its run as a trap — the engine's
    /// kill is signal-blind — so this is how an embedder tells "bash died of SIGINT, as bash does"
    /// from an engine fault (#1803).
    pub fn term_signal(&self) -> Option<i32> {
        self.root.lock().unwrap_or_else(|e| e.into_inner()).term_sig
    }

    /// Bytes the guest `write`-to-fd-1'd — from the shared sink when one is set ([`Posix::set_stdout_sink`]),
    /// else the personality's own captured buffer.
    pub fn stdout(&self) -> Vec<u8> {
        let st = self.world.lock().unwrap_or_else(|e| e.into_inner());
        match &st.stdout_sink {
            Some(sink) => sink.lock().unwrap_or_else(|e| e.into_inner()).to_vec(),
            None => st.stdout.to_vec(),
        }
    }
    /// Bytes the guest `write`-to-fd-2'd.
    pub fn stderr(&self) -> Vec<u8> {
        self.world
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stderr
            .to_vec()
    }

    /// Arm the **interleaved terminal transcript** ([`World::transcript`]): from now on fd-1 writes,
    /// fd-2 writes, and the terminal's echo are appended to one buffer in arrival order — what a pty
    /// master would carry. Read it back with [`Posix::transcript`]. Idempotent; the separate
    /// `stdout`/`stderr` captures keep working unchanged.
    pub fn enable_transcript(&self) {
        let mut w = self.world.lock().unwrap_or_else(|e| e.into_inner());
        if w.transcript.is_none() {
            w.transcript = Some(HostBuffer::new(w.payer()));
        }
    }
    /// The interleaved terminal transcript so far (empty when [`Posix::enable_transcript`] was never
    /// called).
    pub fn transcript(&self) -> Vec<u8> {
        self.world
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .transcript
            .as_deref()
            .map_or_else(Vec::new, <[u8]>::to_vec)
    }

    /// Seed (or overwrite) a memfs file — how an embedder/test stages the filesystem a guest `open`s.
    /// The path is [`rooted`]: `"g"` and `"/g"` name the same file, as they do on a real filesystem.
    pub fn write_file(&self, path: &str, bytes: &[u8]) {
        self.world
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .file_put(rooted(path), bytes.to_vec());
    }

    /// Read a memfs file back — how an embedder/test inspects what the guest wrote. [`rooted`], so
    /// it finds the file whichever spelling the guest created it under.
    pub fn read_file(&self, path: &str) -> Option<Vec<u8>> {
        self.world
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .files
            .get(&rooted(path))
            .map(|f| f.bytes.to_vec())
    }

    /// Every memfs path that currently exists, sorted — how an embedder/test sees what the guest
    /// **actually** produced, rather than only whether one guessed-at path is there.
    ///
    /// The difference matters when a guest writes nothing to stdout or stderr and the expected
    /// output file is absent: "wrote no `X`" cannot distinguish "wrote nothing" from "wrote it
    /// somewhere else", and those point at different bugs.
    pub fn file_names(&self) -> Vec<String> {
        let st = self.world.lock().unwrap_or_else(|e| e.into_inner());
        let mut names: Vec<String> = st.files.keys().cloned().collect();
        names.sort();
        names
    }

    /// Every memfs path, in the order its contents were last written: the order of the `st_mtim`
    /// stamps the write clock gives them. A build tool's freshness check compares those stamps, so
    /// an embedder that saves a build's outputs and seeds them into a later memfs, after the sources
    /// they were made from and in this order, seeds outputs the tool finds up to date.
    pub fn file_names_by_write(&self) -> Vec<String> {
        let st = self.world.lock().unwrap_or_else(|e| e.into_inner());
        let mut files: Vec<(i64, &String)> = st.files.iter().map(|(k, f)| (f.mtime, k)).collect();
        files.sort();
        files.into_iter().map(|(_, k)| k.clone()).collect()
    }

    /// #2099 — continue in `from`'s directory tree: its memfs moves here, each file with its bytes
    /// and its write stamp, and its empty directories with it. A build tool that runs here finds
    /// what ran there up to date, as it does in a directory it builds in again. This personality's
    /// write clock continues after `from`'s, so whatever is written from now on is newer than all of
    /// it. `from` is left with no files.
    pub fn adopt_files(&self, from: &Posix) {
        if Arc::ptr_eq(&self.world, &from.world) {
            return;
        }
        let mut src = from.world.lock().unwrap_or_else(|e| e.into_inner());
        let mut dst = self.world.lock().unwrap_or_else(|e| e.into_inner());
        // #2306 — what moves is paid for here from now on.
        let payer = dst.payer();
        for (path, mut f) in std::mem::take(&mut src.files) {
            let bytes = HostBuffer::forced(payer.clone(), f.bytes.take());
            let mtime = f.mtime;
            dst.files.insert(path, MemFile { bytes, mtime });
        }
        dst.explicit_dirs
            .extend(std::mem::take(&mut src.explicit_dirs));
        dst.fs_clock = dst.fs_clock.max(src.fs_clock);
        let (left, moved) = (src.tables_cost(), dst.tables_cost());
        src.tables.resize(left);
        dst.tables.force(moved);
    }

    /// Remove a memfs file, as a host deletes one before running a tool there. Returns whether it
    /// was there.
    pub fn remove_file(&self, path: &str) -> bool {
        self.world
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .file_remove(&rooted(path))
            .is_some()
    }

    /// [`Posix::write_file`], unless `path` already holds `bytes`: an unchanged file keeps its write
    /// stamp, so a build tool's freshness check finds it unchanged, as an editor that saves an
    /// unmodified file leaves it alone. Returns whether it wrote.
    pub fn write_file_if_changed(&self, path: &str, bytes: &[u8]) -> bool {
        let mut w = self.world.lock().unwrap_or_else(|e| e.into_inner());
        let path = rooted(path);
        if w.files.get(&path).is_some_and(|f| *f.bytes == *bytes) {
            return false;
        }
        w.file_put(path, bytes.to_vec());
        true
    }

    /// Seed (or overwrite) an environment variable — how an embedder/test stages the environment a
    /// guest `getenv`s. Invalidates any cached `getenv` pointer for the name.
    pub fn set_env(&self, name: &str, value: &str) {
        let payer = self.world.lock().unwrap_or_else(|e| e.into_inner()).payer();
        let mut st = self.root.lock().unwrap_or_else(|e| e.into_inner());
        st.uncache_env(name);
        // The embedder's, charged past any ceiling (#2345).
        Env::set(
            &mut st.env,
            payer,
            true,
            name.to_string(),
            value.to_string(),
        );
    }

    /// Pin the clock to a fixed `nanos` value (all `clock(_)` calls return it) — how a test makes
    /// `std::time` deterministic. Passing a value makes a differential run reproducible.
    pub fn set_clock(&self, nanos: i64) {
        self.world
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clock_fixed = Some(nanos);
    }

    /// The current working directory — how an embedder/test observes a guest `chdir`.
    pub fn cwd(&self) -> String {
        self.root
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .cwd
            .clone()
    }

    /// Set the working directory the program starts in — how an embedder/test stages where its
    /// relative paths resolve, the `cd` before a command. [`rooted`], as the file seeds are.
    pub fn set_cwd(&self, dir: &str) {
        let mut p = self.root.lock().unwrap_or_else(|e| e.into_inner());
        p.cwd = rooted(dir);
        p.recharge_tables();
    }

    /// Set the program's argument vector (`args[0]` is conventionally the program name) — how an
    /// embedder hands a personality program its `argv` (e.g. `["sh", "-c", "echo hi"]`), read back by
    /// the guest through the `argc`/`argv` ops.
    pub fn set_args(&self, args: &[&str]) {
        let mut p = self.root.lock().unwrap_or_else(|e| e.into_inner());
        p.args = args.iter().map(|s| s.to_string()).collect();
        p.recharge_tables();
    }

    /// Route fd-1 (`stdout`) writes to a **shared sink** instead of the personality's own buffer, so a
    /// spawned child's re-granted `Stream` output and the shell's own output land in one stream
    /// (STAGE1.md §5). Pass the `Host`'s shared stdout (`Host::shared_stdout()`). [`Posix::stdout`] then
    /// reads this sink back.
    /// #797 — wire the **controlling terminal** (opt-in; without it the preloaded-stdin world is
    /// unchanged): mints the held-writer input pipe on `host` and installs the terminal state
    /// with default termios (`ISIG | ICANON | ECHO`) and an 80×24 winsize. `read(0)` then
    /// tag-redirects to the input pipe (park on empty, the #972 path); the embedder delivers
    /// keystrokes with [`Self::feed_terminal`].
    pub fn enable_terminal(&self, host: &mut Host) {
        let (h, backing, writers, pipe) = host.grant_terminal_input();
        let (lflag, cc) = Terminal::default_termios();
        let mut w = self.world.lock().unwrap_or_else(|e| e.into_inner());
        w.terminal = Some(Terminal {
            lflag,
            cc,
            vmin: 1,
            vtime: 0,
            rows: 24,
            cols: 80,
            input_handle: h,
            input_backing: backing,
            input_writers: writers,
            input_pipe: pipe,
            canon_buf: Vec::new(),
            rt_mode: false,
            rt_waitable: runtime::alloc_posix_waitable(),
        });
        // #797 interactive rung 2 — the ROOT's own terminal token (`h` was minted in its
        // powerbox); forks clone it, execs re-point it (see [`Proc::term_in`]).
        drop(w);
        self.root.lock().unwrap_or_else(|e| e.into_inner()).term_in = Some(CorePipeToken::new(h));
    }

    /// #797 — deliver keystrokes to the terminal: the **line discipline runs here**, at feed
    /// time, host-side. Raw mode (`!ICANON`) deposits bytes immediately; canonical mode buffers
    /// with `VERASE`/`VKILL` editing and flushes completed lines (newline, or a mid-line `VEOF`);
    /// `VEOF` on an empty line drops the held writer count, so the next read of the empty pipe
    /// returns EOF, once (the rung-1 decision; the core restores the count when a read takes the
    /// EOF, #1926). `ECHO` mirrors input to the stdout sink (`VERASE` echoes
    /// backspace-space-backspace). `ISIG` chars never enter the stream: they fire the #798 group
    /// machinery at the foreground pgid (`VINTR`→SIGINT, `VQUIT`→SIGQUIT, `VSUSP`→SIGTSTP) via
    /// [`Self::kill_pid`] per member, after every lock is released. A parked reader is woken
    /// through the pipe-wake door — data arrival, never a signal interrupt.
    pub fn feed_terminal(&self, bytes: &[u8]) {
        let mut kills: Vec<(i32, i32)> = Vec::new();
        type PipeWake = Arc<dyn Fn(u32) + Send + Sync>;
        let mut wake: Option<(PipeWake, u32)> = None;
        let mut rt_wake: Option<(temen_kernel::DomainControl, temen_kernel::WaitableId)> = None;
        {
            let mut w = self.world.lock().unwrap_or_else(|e| e.into_inner());
            let fg = w.fg_pgid;
            let Some(mut term) = w.terminal.take() else {
                return;
            };
            let isig = term.lflag & 0o1 != 0;
            let icanon = term.lflag & 0o2 != 0;
            let echo = term.lflag & 0o10 != 0;
            let mut out: Vec<u8> = Vec::new(); // echo bytes
            let mut deposit: Vec<u8> = Vec::new(); // bytes for the backing
            let mut eof = false;
            for &b in bytes {
                if isig && (b == term.cc[0] || b == term.cc[1] || b == term.cc[5]) {
                    let sig = if b == term.cc[0] {
                        2 // SIGINT
                    } else if b == term.cc[1] {
                        3 // SIGQUIT
                    } else {
                        20 // SIGTSTP
                    };
                    // Sweep the foreground group after the locks drop.
                    for (pid, e) in w.procs.iter() {
                        if let ProcEntry::Live(p) = e {
                            if p.lock().unwrap_or_else(|er| er.into_inner()).pgid == fg {
                                kills.push((*pid, sig));
                            }
                        }
                    }
                    continue;
                }
                if !icanon {
                    deposit.push(b);
                    if echo {
                        out.push(b);
                    }
                    continue;
                }
                if b == term.cc[2] {
                    // VERASE
                    if term.canon_buf.pop().is_some() && echo {
                        out.extend_from_slice(b"\x08 \x08");
                    }
                } else if b == term.cc[3] {
                    // VKILL
                    for _ in 0..term.canon_buf.len() {
                        if echo {
                            out.extend_from_slice(b"\x08 \x08");
                        }
                    }
                    term.canon_buf.clear();
                } else if b == term.cc[4] {
                    // VEOF: empty line = one-shot EOF; mid-line = flush without newline.
                    if term.canon_buf.is_empty() {
                        eof = true;
                    } else {
                        deposit.append(&mut term.canon_buf);
                    }
                } else if b == b'\n' {
                    term.canon_buf.push(b);
                    deposit.append(&mut term.canon_buf);
                    if echo {
                        out.push(b'\n');
                    }
                } else {
                    term.canon_buf.push(b);
                    if echo {
                        out.push(b);
                    }
                }
            }
            let deposit_was_empty = deposit.is_empty();
            if !deposit.is_empty() {
                term.input_backing
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .extend(deposit);
            }
            if eof {
                // #797 — drop the writer so the next read of the empty pipe returns 0 (EOF). It is
                // one-shot: the read that returns it restores the writer (#1926), so after a `^D`
                // ends a foreground `cat`, the shell's prompt read blocks again.
                term.input_writers
                    .store(0, std::sync::atomic::Ordering::SeqCst);
            }
            if !out.is_empty() {
                // An echo the payer has no room for is dropped, as a full terminal drops input.
                w.put_stdout(&out);
                if let Some(t) = w.transcript.as_mut() {
                    t.push(&out);
                }
            }
            let pipe = term.input_pipe;
            let rt_waitable = term.rt_waitable;
            // The data wake fires only when something changed for a reader — a deposit or the
            // EOF close. A pure-signal feed (`^C` alone) must NOT wake the park: the reader
            // would re-admit, find nothing, and re-park — racing the kill's EINTR sweep into a
            // window where nothing is parked. Signal delivery does its own waking.
            let should_wake = !deposit_was_empty || eof;
            w.terminal = Some(term);
            drop(w);
            if should_wake {
                let p = self.root.lock().unwrap_or_else(|e| e.into_inner());
                if let Some(pw) = p.pipe_wake.as_ref() {
                    wake = Some((Arc::clone(pw), pipe));
                }
                if let Some(ctl) = p.rt_ctl.as_ref() {
                    rt_wake = Some((ctl.clone(), rt_waitable));
                }
            }
        }
        if let Some((pw, pipe)) = wake {
            pw(pipe); // data arrival (or the EOF close): re-admit parked readers
        }
        if let Some((ctl, waitable)) = rt_wake {
            ctl.notify_object_all(waitable, temen_kernel::WakeReason::Ready);
        }
        for (pid, sig) in kills {
            self.kill_pid(pid, sig);
        }
    }

    /// #797 — update the terminal's winsize and fire **SIGWINCH** (28) at the foreground group.
    pub fn set_winsize(&self, rows: i32, cols: i32) {
        let mut kills: Vec<i32> = Vec::new();
        {
            let mut w = self.world.lock().unwrap_or_else(|e| e.into_inner());
            let fg = w.fg_pgid;
            if let Some(t) = w.terminal.as_mut() {
                t.rows = rows;
                t.cols = cols;
                for (pid, e) in w.procs.iter() {
                    if let ProcEntry::Live(p) = e {
                        if p.lock().unwrap_or_else(|er| er.into_inner()).pgid == fg {
                            kills.push(*pid);
                        }
                    }
                }
            }
        }
        for pid in kills {
            self.kill_pid(pid, 28);
        }
    }

    pub fn set_stdout_sink(&self, sink: Arc<Mutex<HostBuffer>>) {
        self.world
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stdout_sink = Some(sink);
    }

    /// Append `data` to the captured stdout (or shared sink if set), letting a sibling capability
    /// handler share the personality's stdout buffer without importing `HostBuffer`.
    pub fn push_stdout(&self, data: &[u8]) {
        self.world
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .put_stdout(data);
    }

    /// Register a command in the PATH registry (STAGE1.md §5): `name → module_handle`, where
    /// `module_handle` is the handle a granted command `Module` has in the shell's cap table. The
    /// shell's `exec_lookup(name)` returns it (or `-1` when absent). A later registration of the same
    /// name shadows the earlier (last wins), matching a `PATH` re-export.
    pub fn register_command(&self, name: &str, module_handle: i32, win_log2: u8) {
        let command = Command::Module {
            handle: module_handle,
            win_log2,
        };
        self.world
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .register(name, command);
    }

    /// #801 — register a **filesystem executable**: `path → module_handle` in the same registry
    /// [`Self::register_command`] feeds (a path is just a name with `/`), plus the userland
    /// presentation — a memfs marker file at `path` (so `stat`/`glob`/`open` see a real file) and
    /// the exec bit (`stat` reports mode `0o755`; `exec_resolve` refuses unregistered files with
    /// `-EACCES`). The `Module` was granted on the shell's `Host` by the embedder — authority
    /// arrived down the grant graph (invariant 3); this records the path view over it. The path is
    /// [`rooted`], as a file seed's is: an executable is a file, and an `execve` finds it where
    /// every file op finds a file.
    pub fn register_executable(&self, path: &str, module_handle: i32, win_log2: u8) {
        let command = Command::Module {
            handle: module_handle,
            win_log2,
        };
        self.world
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .register_executable(path, command);
    }

    /// Grant `module` on `host` and register it as a filesystem executable at each of `paths`
    /// ([`Self::register_executable`]): one command of a run's command registry. It is granted once,
    /// however many paths name it, so every path runs the one copy of its code (#1883).
    pub fn grant_executable<S: AsRef<str>>(
        &self,
        host: &mut temen_interp::Host,
        module: &temen_interp::PreparedModule,
        paths: &[S],
    ) {
        let handle = host.grant_prepared(module);
        let win_log2 = module.module().memory.map_or(0, |mc| mc.size_log2);
        for path in paths {
            self.register_executable(path.as_ref(), handle, win_log2);
        }
    }

    /// Grant every IR module registered via [`Self::register_executable_module`] onto a legacy
    /// `TreeWalk` [`temen_interp::Host`], caching its handle alongside the module so `execve` /
    /// `pspawn` / `exec_resolve` work identically across `TreeWalk`, `Bytecode`, and `Jit` without
    /// a `Host`-coupled setup closure.
    pub fn grant_registered_modules(&self, host: &mut temen_interp::Host) {
        let mut w = self.world.lock().unwrap_or_else(|e| e.into_inner());
        for (_, cmd) in &mut w.commands {
            if let Command::IrModule {
                module,
                host_handle,
                ..
            } = cmd
            {
                *host_handle = Some(host.grant_module(module));
            }
        }
    }

    /// Register a filesystem executable the embedder implements natively ([`HostCommand`]), with the
    /// presentation [`Self::register_executable`] gives a module: a file at `path` with the exec
    /// bit. A process that execs `path` runs `command` instead of replacing its image. It suits a
    /// command whose implementation the embedder already carries, so that running it as a guest
    /// would only interpret code the host could run: the self-hosted nim toolchain's `temen-link`
    /// is `temen_leng::link_command` either way (#958).
    pub fn register_host_command(&self, path: &str, command: HostCommand) {
        self.world
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .register_executable(path, Command::Host(command));
    }

    /// Set the `Stream` handle the shell re-grants to a spawned child as its `"stdout"` — what
    /// `exec_stdout()` returns. Grant the `Stream` on the same `Host`, routed to the shared sink
    /// (`set_stdout_sink`), so the child's output joins the shell's (STAGE1.md §5).
    pub fn set_exec_stdout(&self, handle: i32) {
        self.world
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .exec_stdout_handle = handle;
    }

    /// Set the read-only-pipe `Stream` + FIFO the shell re-grants to a **filter** command as `"stdin"`
    /// — the input twin of [`Self::set_exec_stdout`]. `handle` and `fifo` come from one
    /// [`Host::grant_input_pipe`] call on the same `Host`; `exec_stdin(ptr, len)` pushes the guest bytes
    /// into `fifo` and returns `handle`, so the child's `read(0, …)` drains them (then EOF).
    pub fn set_exec_stdin(&self, handle: i32, fifo: Arc<Mutex<VecDeque<u8>>>) {
        let mut st = self.world.lock().unwrap_or_else(|e| e.into_inner());
        st.exec_stdin_handle = handle;
        st.exec_stdin_fifo = Some(fifo);
    }

    /// Wire the **network delegate** — the authority for anything beyond the loopback memnet
    /// (POSIX.md §5a). Until one is set, a non-loopback `connect`
    /// is `-ECONNREFUSED` and a non-`localhost` `resolve` is `-ENOENT` — fail closed. The delegate
    /// is where policy lives: a real socket, a scripted table, an allowlisting proxy.
    pub fn set_net(&self, delegate: impl NetDelegate + 'static) {
        self.world
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .net_delegate = Some(Box::new(delegate));
    }

    /// Raise a signal from the **embedder** — how a terminal `^C` (SIGINT) or a `kill(1)` reaches the
    /// guest (the L0 doorbell's external door, the twin of the guest's own `kill` op). Sets the pending
    /// bit; the guest delivers it at its next `sigcheck` poll if it has a handler installed. Out-of-range
    /// `signum` (`< 1` or `> 63`) is ignored.
    pub fn raise_signal(&self, signum: i32) {
        if !(1..=63).contains(&signum) {
            return;
        }
        // Set pending + arm under the lock, then decide (still the personality's policy) whether this is
        // *deliverable* — a caught, unmasked signal with async delivery on. If so, grab the interp's
        // scheduler-wake closure and invoke it **after releasing the lock** (it locks the scheduler + the
        // parked vCPUs' hosts, a distinct lock order), so a blocked syscall parked with no running fiber to
        // notice the arm gets interrupted → `-EINTR` (#799 L1, the terminal `^C`). An ignored/masked
        // signal is not deliverable, so `wake` stays untouched and nothing is interrupted.
        let wake = {
            let mut st = self.root.lock().unwrap_or_else(|e| e.into_inner());
            // The delivery gate (#798 slice 2): an embedder ^Z (SIGTSTP) stops the root, an
            // embedder SIGCONT resumes it — same policy as every in-world raise.
            st.deliver_signal(signum)
        };
        if let Some(w) = wake {
            w();
        }
    }

    /// #863 slice 3 — the embedder's **pid-targeted** signal: [`Posix::raise_signal`]'s semantics
    /// (pending + arm + wake-if-deliverable, disposition-gated by the TARGET's own state) routed
    /// through the process table instead of pinned to the root. This is how a terminal `^C` reaches
    /// the *right* process when the world has several — e.g. a spawned shell (a slice-3 re-grant
    /// clone, pid from the personality allocator) or a fork twin (pid = its `TaskId`). The wake it
    /// fires is the target's own domain-scoped run-wake, so only that process's blocked syscalls
    /// return `-EINTR` (INVARIANTS.md #12). Returns `0`, `-ESRCH` for an unknown pid, `-EINVAL`
    /// for a bad signal. Locks world → target proc (the canonical order), releases both, then wakes.
    pub fn kill_pid(&self, pid: i32, signum: i32) -> i64 {
        if !(1..=63).contains(&signum) {
            return EINVAL;
        }
        let (wake, transitioned) = {
            let w = self.world.lock().unwrap_or_else(|e| e.into_inner());
            match w.procs.get(&pid) {
                Some(ProcEntry::Live(t)) => {
                    let mut tp = t.lock().unwrap_or_else(|e| e.into_inner());
                    // The delivery gate (#798 slice 2): pending, stop, or continue by the
                    // target's dispositions; fired below, after the locks drop.
                    let was_stopped = tp.stopped_sig.is_some();
                    let f = tp.deliver_signal(signum);
                    // #802 rung 3 — stopped or continued: SIGCHLD its parent (below, unlocked).
                    let trans = (was_stopped != tp.stopped_sig.is_some()).then_some(tp.ppid);
                    (f, trans)
                }
                Some(ProcEntry::Zombie { .. }) => (None, None), // unreaped; takes no signal
                None => return ESRCH,
            }
        };
        if let Some(f) = wake {
            f();
        }
        if let Some(ppid) = transitioned {
            self.chld_to(ppid);
        }
        0
    }

    /// #802 rung 3 — deliver `SIGCHLD` to table process `ppid` (a child of theirs transitioned),
    /// firing the returned wake after the locks drop. The embedder-path twin of
    /// [`Ctx::notify_parent_chld`]; an absent, dead, or handler-less parent is a no-op.
    fn chld_to(&self, ppid: i32) {
        // #1171 — grab BOTH the (maybe-`None`) async SIGCHLD delivery wake AND the parent's clean
        // child-transition re-scan. A child's stop/continue transition must wake a parent blocked in
        // `waitpid(WUNTRACED/WCONTINUED)` even when the parent has no async SIGCHLD delivery armed
        // (bash: no sigaltstack), so its blocked `waitpid` re-runs and reports the fresh stop. #1213 —
        // the re-scan (`chld_wake`), not the EINTR `wake`, so a plain reap is not spuriously interrupted.
        let (wake, run_wake, rt_chld) = {
            let w = self.world.lock().unwrap_or_else(|e| e.into_inner());
            match w.procs.get(&ppid) {
                Some(ProcEntry::Live(t)) => {
                    let mut tp = t.lock().unwrap_or_else(|e| e.into_inner());
                    tp.reap_wake = true; // #1171 — one-shot reap re-check edge for the coop sweep
                    let rt_c = tp.rt_ctl.clone().map(|c| (c, tp.chld_waitable));
                    (tp.deliver_signal(SIGCHLD), tp.chld_wake.clone(), rt_c)
                }
                _ => (None, None, None),
            }
        };
        if let Some(f) = wake {
            f();
        }
        if let Some(w) = run_wake {
            w();
        }
        if let Some((ctl, waitable)) = rt_chld {
            ctl.notify_object_all(waitable, temen_kernel::WakeReason::Ready);
        }
    }
}

/// A program's import of this personality **by its own name** — `__px_<op>`, exactly as
/// [`cap_vtable`] publishes it — to the capability + op that serves it. This is the one spelling a
/// program's POSIX imports take whatever compiled it (#1668): a chibicc command and a nimony program
/// link against the same names, so the same lookup binds both at root, and the vtable binds both in an
/// `execve`'d image. `None` for anything else, so binding fails closed.
pub fn resolve_import(name: &str) -> Option<ResolvedCap> {
    resolve(name.strip_prefix("__px_")?)
}

/// The §7 import-name policy for the POSIX subset: maps libc symbol names to the
/// [`cap_id::HOST_PROC`] capability + op — the name vocabulary [`bind`] installs as slot bindings.
/// Unknown names return `None`, so binding fails closed. Both bare (`"write"`) and `"posix."`-
/// prefixed names resolve, so it works whether the frontend emits raw libc symbols or namespaced ones.
pub fn resolve(name: &str) -> Option<ResolvedCap> {
    let bare = name.strip_prefix("posix.").unwrap_or(name);
    let op = match bare {
        "write" => OP_WRITE,
        "read" => OP_READ,
        "malloc" => OP_MALLOC,
        "free" => OP_FREE,
        "exit" | "_exit" | "_Exit" => OP_EXIT,
        "open" => OP_OPEN,
        "close" => OP_CLOSE,
        "lseek" => OP_LSEEK,
        "unlink" | "remove" => OP_UNLINK,
        "mkdir" => OP_MKDIR,
        "rename" => OP_RENAME,
        "rmdir" => OP_RMDIR,
        "getcwd" => OP_GETCWD,
        "chdir" => OP_CHDIR,
        "getenv" => OP_GETENV,
        "setenv" => OP_SETENV,
        "getenv_r" => OP_GETENV_R,
        "unsetenv" => OP_UNSETENV,
        "environ" => OP_ENVIRON,
        "clock_gettime" | "clock" => OP_CLOCK,
        "stat" | "lstat" => OP_STAT,
        "fstat" => OP_FSTAT,
        // The memfs has no symlinks, so `lstat == stat` on this route too.
        "statp" | "lstatp" => OP_STATP,
        "opendir" => OP_OPENDIR,
        "readdir" => OP_READDIR,
        "closedir" => OP_CLOSEDIR,
        // Personality extensions (not standard libc functions): the host-side argument vector, the
        // symmetric analogue of `getenv`/`environ`. A guest crt reads these to build `main`'s argv.
        "argc" => OP_ARGC,
        "argv" => OP_ARGV,
        // Personality `exec` surface (STAGE1.md §5): PATH lookup + the forwardable stdout handle, so a
        // shell on this personality can spawn an external command via `Instantiator` op 13.
        "exec_lookup" => OP_EXEC_LOOKUP,
        "exec_stdout" => OP_EXEC_STDOUT,
        "exec_stdin" => OP_EXEC_STDIN,
        "exec_win" => OP_EXEC_WIN,
        "pipe" => OP_PIPE,
        "pipe_adopt" => OP_PIPE_ADOPT,
        "exec_resolve" => OP_EXEC_RESOLVE,
        // #1609 — the whole-`execve` leaf. The nim link's POSIX edge retains this name as an import
        // instead of binding it to the compute shim's fail-closed stub, so a no-C nim program's
        // `execve` reaches the registry rather than returning `-1`.
        "execve" => OP_EXECVE,
        "tcgetattr" => OP_TCGETATTR,
        "tcsetattr" => OP_TCSETATTR,
        "tcgetwinsize" => OP_TCGETWINSIZE,
        "ttyname" | "ttyname_r" => OP_TTYNAME,
        "dup2" => OP_DUP2,
        "dup" => OP_DUP,
        "fcntl" => OP_FCNTL,
        "getpid" => OP_GETPID,
        "setpgid" => OP_SETPGID,
        "getpgid" => OP_GETPGID,
        "tcgetpgrp" => OP_TCGETPGRP,
        "tcsetpgrp" => OP_TCSETPGRP,
        "isatty" => OP_ISATTY,
        "getppid" => OP_GETPPID,
        "fork" => OP_FORK,
        "waitpid" => OP_WAITPID,
        "wait4" => OP_WAIT4,
        "pspawn" => OP_PSPAWN,
        "wait" => OP_WAIT,
        "signal" => OP_SIGNAL,
        "kill" => OP_KILL,
        "sigcheck" => OP_SIGCHECK,
        "sigprocmask" => OP_SIGPROCMASK,
        "sigaction" => OP_SIGACTION,
        "sigaltstack" => OP_SIGALTSTACK,
        _ => return None,
    };
    Some(ResolvedCap {
        type_id: cap_id::HOST_PROC,
        op,
    })
}

/// Bind a manifest module's import slots to this personality (IMPORTS.md): each import name maps
/// through [`resolve`] to its `(HOST_PROC, op)` on the granted personality `handle`, installed as
/// instance bindings ([`Host::set_import_bindings`]) — the module bytes are never modified and its
/// `call.import`s dispatch through the slots. The guest declares plain libc signatures and never
/// threads a handle argument; the import section is its capability manifest. Returns `false`
/// (nothing installed, fail-closed) on a non-POSIX import name. Call **after** [`grant`]
/// (binding needs the granted handle — the §7 "binding happens once, at instantiation" ordering).
pub fn bind(m: &temen_ir::Module, host: &mut Host, handle: i32) -> bool {
    bind_with_fork(m, host, handle, None)
}

/// FORK.md PR 5 — [`bind`] plus the **`fork` endpoint**: an import named `fork` (or `posix.fork`)
/// binds not to the shared libc `HOST_PROC` handle but to the supplied **live fork offer**
/// `(type_id, handle)` — an offer the domain's personality-provider/parent wired over its own serve
/// export, whose handler calls `clone_caller(0)` (pid mode: the caller's `fork()` returns the twin's
/// id in the parent copy and `0` in the child copy; `-EAGAIN` if the domain is not forkable). The
/// provider-side contract is exactly the interp's pid-mode `clone_caller`; this function is only the
/// name-binding half. A module importing `fork` with no offer supplied fails the bind closed.
pub fn bind_with_fork(
    m: &temen_ir::Module,
    host: &mut Host,
    handle: i32,
    fork: Option<(u32, i32)>,
) -> bool {
    let mut binds = Vec::with_capacity(m.imports.len());
    for i in &m.imports {
        let bare = i.name.strip_prefix("posix.").unwrap_or(&i.name);
        if bare == "fork" {
            let Some((tid, fh)) = fork else { return false };
            binds.push(temen_interp::BoundImport::required(tid, 0, fh));
        } else {
            let Some(c) = resolve(&i.name) else {
                return false;
            };
            binds.push(temen_interp::BoundImport::required(c.type_id, c.op, handle));
        }
    }
    host.set_import_bindings(binds);
    true
}

/// Grant a POSIX personality on `host`, returning the `HOST_PROC` handle and a [`Posix`] handle to its
/// captured state. `heap_base`/`heap_end` bound the window region `malloc` hands out (both window
/// offsets, `heap_base <= heap_end`, within the guest window and clear of the guest's static
/// data/stack). `stdin` preloads standard input for `read(0, …)`. Every libc import in a linked module
/// shares this **one** handle (temen-wasm/chibicc thread a single capability handle); the op number
/// distinguishes the call, so pass the handle as the entry's leading argument.
/// #796 L2 — the interp-facing async-signal door: the [`SignalSource`] the `Host` holds. It locks
/// **its own process's** [`Proc`] on demand (the interp holds no personality lock at a safepoint; a
/// proc-only lock, never the world — see [`World`]'s lock order) and returns the next deliverable
/// handler, keeping POSIX signal *policy* (dispositions, mask, pending) inside this personality
/// while the interp only performs the *mechanism* (the safepoint redirect, invariant 4). #863: one
/// door per process — a fork twin's door locks the twin's `Proc`, so its signals are its own. It holds
/// the shared [`World`] too, which only [`SignalSource::import_parks`] reads — at an exec, where no
/// personality lock is held, taking the world before the process as every op does (#1896).
struct SignalDoor(Arc<Mutex<Proc>>, Arc<Mutex<World>>);

/// #1896 — single shared classification of how a POSIX op `import` can park the process, used by
/// both `SignalDoor` (`temen-interp`) and `PosixCapHandler` (`temen-runtime`) per Invariant 15.
pub(crate) fn classify_import_parks(
    world: &Arc<Mutex<World>>,
    proc_: &Arc<Mutex<Proc>>,
    import: &str,
) -> Option<temen_runtime::OpParks> {
    let op = resolve_import(import)?.op;
    if NEVER_PARKS.contains(&op) {
        return Some(temen_runtime::OpParks::Never);
    }
    if op == OP_WAIT4 || op == OP_PSPAWN {
        return Some(temen_runtime::OpParks::OnChildren);
    }
    if op != OP_READ && op != OP_WRITE {
        return Some(temen_runtime::OpParks::Otherwise);
    }
    let terminal = world
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .terminal
        .is_some();
    let p = proc_.lock().unwrap_or_else(|e| e.into_inner());
    let blocks = p.fds.iter().flatten().any(|f| match f {
        FdEntry::File(_) | FdEntry::CorePipe(_) => false,
        FdEntry::Stdin | FdEntry::Stdout | FdEntry::Stderr => terminal,
        _ => true,
    });
    Some(if blocks {
        temen_runtime::OpParks::Otherwise
    } else {
        temen_runtime::OpParks::Never
    })
}

/// #1896 — the ops that never park a process, whatever it holds: the file, directory, environment
/// and identity ops, and adopting a pipe's ends. [`SignalDoor::import_parks`] answers `read`/`write`
/// by what the process holds, and `wait4` and `pspawn` park only on children. Every op not here — a
/// `fork`, a signal, job control, a terminal — may park otherwise.
const NEVER_PARKS: &[u32] = &[
    OP_MALLOC,
    OP_FREE,
    OP_EXIT,
    OP_OPEN,
    OP_CLOSE,
    OP_LSEEK,
    OP_UNLINK,
    OP_GETCWD,
    OP_CHDIR,
    OP_GETENV,
    OP_SETENV,
    OP_STAT,
    OP_OPENDIR,
    OP_READDIR,
    OP_CLOSEDIR,
    OP_ARGC,
    OP_ARGV,
    OP_DUP2,
    OP_DUP,
    OP_FCNTL,
    OP_CLOCK,
    OP_GETENV_R,
    OP_UNSETENV,
    OP_ENVIRON,
    OP_MKDIR,
    OP_RENAME,
    OP_RMDIR,
    OP_GETPID,
    OP_GETPGID,
    OP_ISATTY,
    OP_GETPPID,
    OP_FSTAT,
    OP_STATP,
    OP_PIPE_ADOPT,
];

impl SignalSource for SignalDoor {
    fn take_deliverable(&self) -> Option<(i32, i32, u64)> {
        let mut st = self.0.lock().unwrap_or_else(|e| e.into_inner());
        // #798 slice 2 — a STOPPED process handles its signals at continue, not while stopped
        // (POSIX): hold everything pending. Also closes the stop-fire race — the bookkeeping stop
        // is synchronous under this lock, the domain flag lands a beat later, and in between the
        // process must not consume a signal it should sleep on.
        if st.stopped_sig.is_some() {
            st.sig_armed.store(false, Ordering::Relaxed);
            return None;
        }
        // No signal stack registered ⇒ async delivery is off (poll-only): leave pending signals for the
        // guest's own `sigcheck` loop, and disarm so the interp stops asking.
        if st.sig_stack_base == 0 {
            st.sig_armed.store(false, Ordering::Relaxed);
            return None;
        }
        let sp = st.sig_stack_base;
        loop {
            let deliverable = st.sig_pending & !st.sig_mask;
            if deliverable == 0 {
                st.sig_armed.store(false, Ordering::Relaxed);
                return None; // nothing pending, or all pending signals blocked (held)
            }
            let s = deliverable.trailing_zeros() as i32;
            st.sig_pending &= !(1u64 << s);
            let handler = st.sig_handler.get(&s).copied().unwrap_or(SIG_DFL);
            if handler > SIG_IGN {
                // A caught handler: deliver it. #796 block-during-handler — push the current mask
                // and block the delivered signal + its `sa_mask` for the handler's duration
                // (POSIX; `handler_returned` restores). This is also what makes NESTED delivery
                // safe: a further signal may interrupt the handler, but never this same one.
                st.note_delivery_flags(s); // #796 SA_RESTART (the safepoint dispatch also sweeps parks)
                let saved = st.sig_mask;
                st.handler_mask_stack.push(saved);
                let sa = st.sig_action_mask.get(&s).copied().unwrap_or(0);
                st.sig_mask = (saved | (1u64 << s) | sa) & !UNMASKABLE;
                // Re-arm iff another signal is deliverable UNDER THE HANDLER MASK, so the interp
                // returns for it (a nested delivery) or picks it up at the handler's return.
                let more = (st.sig_pending & !st.sig_mask) != 0;
                st.sig_armed.store(more, Ordering::Relaxed);
                return Some((handler as i32, s, sp));
            }
            // SIG_DFL / SIG_IGN: nothing to run async — ignored signals are discarded at generation
            // and default-terminate fires through the kill door (#796), so anything still here is a
            // stale pending bit; drop it and keep scanning for a caught one.
        }
    }

    /// #799 L1 — store the interp's scheduler-wake closure so [`Posix::raise_signal`] can interrupt a
    /// parked blocking syscall on an embedder `^C`. Installed at run start, cleared to a no-op at teardown.
    fn set_pipe_wake(&self, wake: Arc<dyn Fn(u32) + Send + Sync>) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).pipe_wake = Some(wake);
    }

    fn set_wake(&self, wake: Arc<dyn Fn() + Send + Sync>) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).wake = Some(wake);
    }

    /// #1213 — store the core's clean child-transition re-scan closure for this process's domain.
    fn set_chld_wake(&self, wake: Arc<dyn Fn() + Send + Sync>) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).chld_wake = Some(wake);
    }

    /// #798 slice 2 — store the core's stop/continue closure for this process's domain.
    fn set_stop(&self, stop: Arc<dyn Fn(bool) + Send + Sync>) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).stop = Some(stop);
    }

    /// #1259 — store the core's **inline** stop/continue mirror-apply closure (the reorder-critical
    /// `stop_depth` write, fired synchronously in program order; see [`SignalSource::set_stop_apply`]).
    ///
    /// #1894 — a process already stopped when its run installs the mirror (a thawed stopped job)
    /// publishes its stop at once, so the engine parks it at its first op rather than run it.
    fn set_stop_apply(&self, apply: Arc<dyn Fn(bool) + Send + Sync>) {
        let mut p = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if p.stopped_sig.is_some() {
            apply(true);
        }
        p.stop_apply = Some(apply);
    }

    /// #796 default actions — store the core's terminate closure for this process's domain.
    fn set_kill(&self, kill: Arc<dyn Fn() + Send + Sync>) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).kill = Some(kill);
    }

    /// #1259 — store the core's **inline** terminate mirror-apply closure (the reorder-critical
    /// `term_flag` write, fired synchronously; see [`SignalSource::set_kill_apply`]).
    fn set_kill_apply(&self, apply: Arc<dyn Fn() + Send + Sync>) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).kill_apply = Some(apply);
    }

    /// #799 — store the core's park-request closure for this process's domain.
    fn set_park_request(&self, req: Arc<dyn Fn(temen_interp::ParkEvent) + Send + Sync>) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).park_req = Some(req);
    }

    /// #1768 — the engine is committing this process's staged `execve`: replace the argv and hand
    /// over the args blob for the new image's args region. See [`Proc::pending_exec`].
    fn exec_commit(&self) -> Option<Vec<u8>> {
        let mut p = self.0.lock().unwrap_or_else(|e| e.into_inner());
        p.pending_exec_image = None;
        let (blob, argv) = p.pending_exec.take()?;
        p.args = argv;
        p.recharge_tables();
        Some(blob)
    }

    /// #763 — the built program a staged `execve` asked for.
    fn exec_image(&self) -> Option<Arc<[u8]>> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending_exec_image
            .clone()
    }

    /// A staged `pspawn`, taken in the request's own lock scope. See [`Proc::pending_spawn`].
    fn spawn_take(&self) -> Option<temen_interp::SpawnPlan> {
        let staged = self
            .0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pending_spawn
            .take()?;
        Some(temen_interp::SpawnPlan(staged))
    }

    /// The engine minted the process a `pspawn` asked for, and this is its door. It is the spawning
    /// process's fork ([`fork_factory`]); it becomes the process the spawn staged: its descriptors
    /// after the file actions, its working directory, and the exec it starts with.
    fn spawn_commit(&self, plan: temen_interp::SpawnPlan) {
        let Ok(staged) = plan.0.downcast::<Proc>() else {
            return;
        };
        let staged = *staged;
        let mut p = self.0.lock().unwrap_or_else(|e| e.into_inner());
        p.fds = staged.fds;
        p.cwd = staged.cwd;
        p.pending_exec = staged.pending_exec;
        p.pending_exec_image = staged.pending_exec_image;
        p.pending_exec_heap = staged.pending_exec_heap;
        // #2373 — what the staged process held was charged to it, which hands it back as it goes:
        // this one holds it from now on.
        p.recharge_tables();
    }

    /// The pipe ends this process reaches: through its descriptors, and its terminal input end.
    fn exec_keeps(&self) -> Option<Vec<i32>> {
        let p = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let fds = p.fds.iter().flatten().filter_map(|e| match e {
            FdEntry::CorePipe(t) => Some(t.get()),
            _ => None,
        });
        Some(fds.chain(p.term_in.as_ref().map(|t| t.get())).collect())
    }

    /// #1896 — how this personality's op `import` can park the process. Delegates to the single
    /// shared [`classify_import_parks`] table used by both `temen-interp` and `temen-runtime`.
    fn import_parks(&self, import: &str) -> Option<OpParks> {
        Some(match classify_import_parks(&self.1, &self.0, import)? {
            temen_runtime::OpParks::Never => OpParks::Never,
            temen_runtime::OpParks::OnChildren => OpParks::OnChildren,
            temen_runtime::OpParks::OnHost => OpParks::OnHost,
            temen_runtime::OpParks::Otherwise => OpParks::Otherwise,
        })
    }

    /// #796 `SA_RESTART` — answer the park sites: does the delivery behind the just-consumed
    /// interrupt want the blocking call restarted?
    fn syscall_restart(&self) -> bool {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).restart_ok
    }

    /// #796 slice D — the pre-park pending check: a deliverable (caught, unmasked, async-on,
    /// not-stopped) signal is pending right now, so an about-to-insert interruptible park should
    /// complete `-EINTR` instead of blocking through it.
    fn interrupt_pending(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .deliverable_now()
    }

    /// #1171 — read-and-clear the one-shot child-transition edge (set by [`Ctx::notify_parent_chld`]
    /// / [`Posix::chld_to`] on this process when a child of it stopped or continued).
    fn reap_pending(&self) -> bool {
        let mut p = self.0.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut p.reap_wake)
    }

    /// #1171 — is this process stopped (`stopped_sig` set, before `SIGCONT`)? Gates the read re-admit.
    fn stopped(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .stopped_sig
            .is_some()
    }

    /// #1215 — has a `SIG_DFL` terminate-action delivery set this domain's `term_sig` (SIGKILL, or a
    /// SIGTERM/SIGINT default that was actionable — not held while stopped/masked)? The cooperative
    /// driver finalizes a killed domain from this. `deliver_signal` sets `term_sig` only when the
    /// terminate actually fires (SIGKILL always; others when neither stopped nor masked), so this is
    /// exactly "should die now".
    fn killed(&self) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .term_sig
            .is_some()
    }

    /// #796 block-during-handler — an injected handler frame returned: restore the pre-delivery
    /// mask pushed by [`SignalDoor::take_deliverable`], then act on what the unblocking exposes —
    /// a now-deliverable caught signal re-arms (the running vCPU picks it up at its next per-op
    /// poll, no wake needed), and a held **fatal** signal runs its default action (the kill fire,
    /// invoked here directly: the interp holds no locks at this call, and the fire's scheduler
    /// work is safe from a running vCPU).
    fn handler_returned(&self) {
        let kill_fire = {
            let mut st = self.0.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(saved) = st.handler_mask_stack.pop() {
                st.sig_mask = saved & !UNMASKABLE;
            }
            st.arm_signals();
            st.dispatch_default_actions()
        };
        if let Some(f) = kill_fire {
            f();
        }
    }
}

/// #801 — the personality's published **op vtable**: `(names, sigs)` indexed by op number, the
/// machine-checked form of this file's op table (POSIX.md §4's "pin the ABI", enforced at bind).
/// Names are the guest-manifest names verbatim (`__px_` + the [`resolve`] name); signatures are
/// the **manifest** shapes chibicc emits: the `int cap` dummy becomes the call's HANDLE OPERAND
/// (IMPORTS.md §2.5) and is NOT part of the import signature, and every remaining arg widens to
/// `i64` — so op `k` with `n` real args is `(i64 × n) -> (i64)` (`exit` alone is `(i64) -> ()`).
/// A command
/// whose declared shim signature drifts from this table is refused at bind — a clean `-EINVAL`
/// from `execve`, never a runtime misdispatch.
fn px_vtable() -> (Vec<String>, Vec<temen_ir::FuncType>) {
    // The table and its shapes live in `temen-posix-abi`, the vocabulary a linker binds against; the
    // order must agree with `resolve` — a drift is a bind-time refusal in every vtable consumer, so
    // pin it eagerly too.
    for (op, (name, _)) in temen_posix_abi::OPS.iter().enumerate() {
        let want = (!name.is_empty()).then_some(op as u32);
        debug_assert_eq!(resolve(name).map(|c| c.op), want, "op {op}: {name:?}");
    }
    temen_posix_abi::vtable()
}

pub fn grant(host: &mut Host, heap_base: u64, heap_end: u64, stdin: Vec<u8>) -> (i32, Posix) {
    let posix = new_posix(heap_base, heap_end, stdin);
    posix.bind(&host.own_node());
    // FORK.md PR 5 / #863 — grant **forkable**: the factory clones the per-process side by POSIX's
    // rules ([`Proc::fork`]) and shares the [`World`], so a `fork()` twin gets its own fd table /
    // cwd / env / signal state over the shared memfs and open-file descriptions — real POSIX fork
    // semantics. `Host::fork_powerbox` calls this factory to carry libc into the twin, instead of
    // failing closed on an opaque closure.
    let handle = host.grant_host_proc(named_grant(&posix).grant);
    install(host, &posix, handle);
    (handle, posix)
}

/// A fresh personality: its world, and its root process as pid 1 of the process table (so a child
/// can `kill(1, sig)` its init-like parent; `kill` short-circuits to the self path when the root
/// signals itself, #863 slice 2).
fn new_posix(heap_base: u64, heap_end: u64, stdin: Vec<u8>) -> Posix {
    let world = Arc::new(Mutex::new(new_world(stdin)));
    let root = Arc::new(Mutex::new(new_proc(heap_base, heap_end)));
    world
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .procs
        .insert(1, ProcEntry::Live(Arc::clone(&root)));
    Posix { world, root }
}

/// #1894 — the personality as a host capability: its handler, its fork factory and its state,
/// which a freeze captures and an in-session rewind restores. [`grant`] grants it; a thaw's
/// registrar returns it for a personality rebuilt with [`Posix::from_state`].
pub fn named_grant(posix: &Posix) -> NamedCapGrant {
    NamedCapGrant {
        grant: HostProcGrant::new(
            ProcHandler::Sync(handler(Arc::clone(&posix.world), Arc::clone(&posix.root))),
            captured(posix),
        )
        .forkable(fork_factory(
            Arc::clone(&posix.world),
            Arc::clone(&posix.root),
        )),
        process: None,
    }
}

/// #1688 — a thaw's registrar for the personality. The root's entry rebuilds it from its state
/// ([`Posix::from_state`]), every live process in it; then each fork twin's entry, restored after
/// the root's, re-binds to its process there, with the process's doors, as its fork minted them.
/// An embedder answers its personality's name with [`Thaw::grant`] and installs the root's doors on
/// the thawed host with [`install`], over [`Thaw::posix`].
#[derive(Default)]
pub struct Thaw {
    posix: Option<Posix>,
}

impl Thaw {
    /// Re-grant one entry of the personality from its carried `state`, paid for by `payer`'s node.
    /// `None` refuses the restore: the bytes are not the personality's, or a twin's entry names a
    /// process the root's state does not hold.
    pub fn grant(&mut self, state: &[u8], payer: &NodeRef) -> Option<NamedCapGrant> {
        if let Some(pid) = state::twin_of(state) {
            return twin_grant(self.posix.as_ref()?, pid);
        }
        let posix = Posix::from_state(state).ok()?;
        posix.bind(payer);
        let g = named_grant(&posix);
        self.posix = Some(posix);
        Some(g)
    }

    /// The personality the root's entry rebuilt, once it has.
    pub fn posix(&self) -> Option<Posix> {
        self.posix.clone()
    }
}

/// #1688 — a thawed fork twin's personality entry, over its restored process `pid` in `posix`'s
/// world: what [`fork_factory`] minted at the fork, but over the process the thaw put back.
fn twin_grant(posix: &Posix, pid: i32) -> Option<NamedCapGrant> {
    let proc_ = match posix
        .world
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .procs
        .get(&pid)
    {
        Some(ProcEntry::Live(p)) => Arc::clone(p),
        _ => return None,
    };
    let (signal, exit, exec_remap) = process_doors(&posix.world, &proc_, pid);
    Some(NamedCapGrant {
        grant: HostProcGrant::new(
            ProcHandler::Sync(handler(Arc::clone(&posix.world), Arc::clone(&proc_))),
            twin_state(pid),
        )
        .forkable(fork_factory(Arc::clone(&posix.world), Arc::clone(&proc_))),
        process: Some(temen_interp::ProcessDoors {
            signal: Some(signal),
            exit: Some(exit),
            exec_remap: Some(exec_remap),
            vtable: Some(px_vtable()),
        }),
    })
}

/// #1688 — a fork twin's entry state: which process it is. Its process rides with the world, in the
/// root's entry, so there is nothing to put back here on a rewind.
fn twin_state(pid: i32) -> CapState {
    CapState::Captured {
        capture: Box::new(move || state::twin_marker(pid)),
        restore: Box::new(|_| {}),
    }
}

/// #863, #1688 — the doors of process `child`, `pid` in `world`'s table: its signal door, the hook
/// that retires it into a zombie when it ends, and its exec remap. A fork mints them with the new
/// process, and a thaw again for the process it puts back.
#[allow(clippy::type_complexity)]
fn process_doors(
    world: &Arc<Mutex<World>>,
    child: &Arc<Mutex<Proc>>,
    pid: i32,
) -> (
    (Arc<dyn SignalSource + Send + Sync>, Arc<AtomicBool>),
    Arc<dyn Fn(i64) + Send + Sync>,
    temen_interp::ExecRemapHook,
) {
    let armed = child
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .sig_armed
        .clone();
    // #863 hygiene — the twin's exit retires its table entry: the core fires this with the
    // raw exit status when the twin's task completes, and the process becomes a reapable
    // zombie (`waitpid` then serves fork twins exactly like spawn children). Wait-encoding is
    // OUR policy — WEXITSTATUS in bits 8–15; a crashed
    // twin arrives as the core's crash status (128, already shell-`$?`-shaped) and encodes
    // like any exit code. #796 default actions: a twin the delivery gate terminated
    // (`term_sig` set — the core's kill is signal-blind, only this bookkeeping knows why)
    // retires in the `WIFSIGNALED` shape instead: the signal in the low 7 bits.
    let exit_world = Arc::clone(world);
    let exit_child = Arc::clone(child);
    let exit = Arc::new(move |status: i64| {
        let (term, pgid, ppid) = {
            let c = exit_child.lock().unwrap_or_else(|e| e.into_inner());
            (c.term_sig, c.pgid, c.ppid)
        };
        let encoded = match term {
            Some(sig) => sig & 0x7f,
            None => ((status & 0xff) << 8) as i32,
        };
        let mut w = exit_world.lock().unwrap_or_else(|e| e.into_inner());
        w.procs.insert(
            pid,
            ProcEntry::Zombie {
                status: encoded,
                pgid,
                ppid,
            },
        );
        // #802 rung 3 — the exit is a child transition: pend SIGCHLD in the parent, ARM
        // ONLY (the returned fire is deliberately dropped — this hook runs under the core's
        // scheduler lock, and the parent's run-wake would re-take it). A parent benched in
        // a blocking `waitpid` is woken by the core's own twin-completion drain; a parent
        // parked elsewhere consumes the pending signal at its next delivery point.
        if let Some(ProcEntry::Live(t)) = w.procs.get(&ppid) {
            let _ = t
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .deliver_signal(SIGCHLD);
        }
    });
    let signal: Arc<dyn SignalSource + Send + Sync> =
        Arc::new(SignalDoor(Arc::clone(child), Arc::clone(world)));
    ((signal, armed), exit, exec_remap_hook(Arc::clone(child)))
}

/// #1894 — the personality's [`CapState`]: a capture and a restore over its root process and world.
fn captured(posix: &Posix) -> CapState {
    let (c, r) = (posix.clone(), posix.clone());
    CapState::Captured {
        capture: Box::new(move || c.capture_state()),
        // An in-session rewind hands back bytes this personality wrote, so a refusal is not reachable.
        restore: Box::new(move |bytes| {
            let _ = r.restore_state(bytes);
        }),
    }
}

/// Wire the personality granted at `handle` into `host`: the async-signal door, the op vtable and the
/// root process's exec-remap hook. [`grant`] does this; a thaw does it once its registrar has
/// re-granted the personality.
pub fn install(host: &mut Host, posix: &Posix, handle: i32) {
    // #796 L2 — install the async-signal source + the shared `armed` flag (the *same* `Arc` the
    // personality mutates), so the interp can redirect into a handler at a safepoint (PROCESS.md §9 L2).
    let (source, armed) = cap_signal_source(posix);
    host.set_signal_source(source, armed);
    // #801 — publish the op vtable on the grant: what lets an exec'd/spawned `__px_`-linked
    // image's manifest bind through the §3.5 coverage walk, signature-checked, with no external
    // resolver — the op knowledge travels with the grant.
    let (names, sigs) = px_vtable();
    host.set_host_proc_vtable(handle, names, sigs);
    // #972 — the root process's exec-remap hook: an execve from the root re-points its adopted
    // pipe fds at the carried ends' new handles (fork twins get theirs from the factory).
    host.push_exec_remap_hook(exec_remap_hook(Arc::clone(&posix.root)));
}

/// #863 — the self-replicating fork factory over one process: mints a `fork()` twin's handler +
/// signal door over a fresh [`Proc::fork`] clone (world shared), and a **replacement factory** over
/// the twin's own `Proc` — so fork-of-fork clones the twin's state, not the grandparent's.
///
/// Slice 2: the twin is born with its **pid** (the scheduler `TaskId` the parent's `fork()`
/// returns — the factory's argument) and registered in the world's process table, so `kill(pid)`
/// can target it from anywhere in the world. Pid `0` is an **anonymous** mint (the spawned-child
/// re-grant path, where no `TaskId` exists yet); slice 3 gives such a clone a pid from the
/// personality's own allocator instead — every process is table-addressable, so an embedder
/// ([`Posix::kill_pid`]) or a sibling can signal a spawned shell just like a fork twin.
/// #972 — the **exec remap hook** over one process: the core's image-replace carried the
/// process's pipe ends into fresh powerbox slots and reports the `(old, new)` handle pairs; walk
/// the fd table and re-point every [`CorePipeToken`] naming an old handle (dup groups share one
/// token — the atomic store covers the group). Policy here, mechanism in the core (invariant 4).
fn exec_remap_hook(proc_: Arc<Mutex<Proc>>) -> temen_interp::ExecRemapHook {
    Arc::new(move |pairs: &[(i32, i32)]| {
        let mut p = proc_.lock().unwrap_or_else(|e| e.into_inner());
        // #801 — a committed exec re-bases the heap to the new image's own convention (the old
        // image's allocations died with it; POSIX brk is per-image).
        if let Some((base, end)) = p.pending_exec_heap.take() {
            p.heap_next = base;
            p.heap_end = end;
            p.free_list.clear();
            p.allocated.clear();
            // The copies `getenv` handed out lived in that heap.
            p.env_ptrs.clear();
            p.recharge_tables();
        }
        // #2345 — the old image's handler frames are gone with it, so none can return to restore
        // the mask it saved: an exec from inside a handler left its entry behind for good. The mask
        // itself survives the exec, as POSIX keeps it.
        p.handler_mask_stack.clear();
        // Every adopted pipe end re-points to its new handle — and so does the terminal input end
        // (#797 interactive rung 2), which rides the same exec carry as a PipeEnd binding, so an
        // exec'd child's `read(0)` still taps the terminal. Each token moves **once, from the
        // handle it had before the exec**: `pairs` is a renaming, whose new numbers can be other
        // ends' old ones, and dup'd fds share one token, so re-pointing fd by fd moved a shared
        // token twice — the child's stdout, dup'd onto a pipe, landed on another end.
        let tokens = p
            .fds
            .iter()
            .flatten()
            .filter_map(|e| match e {
                FdEntry::CorePipe(t) => Some(t.as_ref()),
                _ => None,
            })
            .chain(p.term_in.as_ref());
        let moves: Vec<(&CorePipeToken, i32)> = tokens
            .filter_map(|t| {
                let cur = t.get();
                let (_, nh) = pairs.iter().find(|(o, _)| *o == cur)?;
                Some((t, *nh))
            })
            .collect();
        for (t, nh) in moves {
            t.handle.store(nh, Ordering::Relaxed);
        }
    })
}

fn fork_factory(world: Arc<Mutex<World>>, proc_: Arc<Mutex<Proc>>) -> HostProcFork {
    Arc::new(move |pid: u64| {
        let asked = pid; // `pid` is shadowed by the resolved i32 below; only a real ask is deduped
                         // World before Proc — the canonical order. (This runs under the core's scheduler lock;
                         // no dispatch fires a scheduler wake while holding the world lock — see [`Ctx::wake_after`]
                         // — so scheduler → world here cannot cross a world → scheduler hold.)
        let mut w = world.lock().unwrap_or_else(|e| e.into_inner());
        // #1644 — a repeat ask for the twin this personality just minted (one `host_procs` entry
        // per ask; see [`World::last_fork_mint`]). Re-mint a handler over the SAME `Proc` and
        // decline the per-process extras — door, exit hook, exec-remap — so the core installs
        // each exactly once instead of once per entry.
        if pid != 0 {
            if let Some(existing) = w
                .last_fork_mint
                .as_ref()
                .filter(|(p, _)| *p == pid as i32)
                .map(|(_, c)| Arc::clone(c))
            {
                drop(w);
                return Some(ForkedProc {
                    handler: ProcHandler::Sync(handler(Arc::clone(&world), Arc::clone(&existing))),
                    signal: None,
                    refork: Some(fork_factory(Arc::clone(&world), existing)),
                    exit: None,
                    exec_remap: None,
                    state: twin_state(pid as i32),
                    abandon: None,
                });
            }
        }
        // #2373, #2428 — the twin's copies are charged before anything registers it: refused, the
        // fork fails with nothing to undo here.
        let mut child = proc_.lock().unwrap_or_else(|e| e.into_inner()).fork()?;
        // #799 — a non-zero pid IS the twin's scheduler TaskId: exactly the processes the core's
        // twin-completion wake covers, so exactly the ones blocking `waitpid` may bench on.
        child.core_task = pid != 0;
        let pid = if pid != 0 { pid as i32 } else { w.mint_pid() };
        child.pid = pid;
        let child = Arc::new(Mutex::new(child));
        w.procs.insert(pid, ProcEntry::Live(Arc::clone(&child)));
        // #1644 — remember it for a repeat ask from a sibling powerbox entry. Only a **named** ask
        // is recorded: an anonymous mint (`pid == 0` on the way in) allocates its own pid and each
        // one is its own process, so recording it could only ever serve a later named ask that
        // reused that number — the aliasing this net exists to avoid.
        if asked != 0 {
            w.last_fork_mint = Some((pid, Arc::clone(&child)));
        }
        drop(w);
        let (signal, exit, exec_remap) = process_doors(&world, &child, pid);
        // #2373 — a fork refused after this mint (another provider had no room) never runs the
        // twin: it leaves the table, as if never registered, rather than as a zombie to reap.
        let abandon_world = Arc::clone(&world);
        let abandon: Box<dyn FnOnce() + Send> = Box::new(move || {
            let mut w = abandon_world.lock().unwrap_or_else(|e| e.into_inner());
            w.procs.remove(&pid);
            if w.last_fork_mint.as_ref().is_some_and(|(p, _)| *p == pid) {
                w.last_fork_mint = None;
            }
        });
        Some(ForkedProc {
            handler: ProcHandler::Sync(handler(Arc::clone(&world), Arc::clone(&child))),
            signal: Some(signal),
            refork: Some(fork_factory(Arc::clone(&world), Arc::clone(&child))),
            exit: Some(exit),
            exec_remap: Some(exec_remap),
            // #1688 — a fork twin's process rides the root's capture, and its own entry names it.
            // An anonymous mint, a detached child's own process, does not ride yet (#1894).
            state: if asked != 0 {
                twin_state(pid)
            } else {
                CapState::Uncaptured
            },
            abandon: Some(abandon),
        })
    })
}

/// Build the personality as a re-grantable **capability factory** for the powerbox model (temen-run's
/// `HostCap`), instead of granting it on a specific `Host` by name binding like [`grant`]. Returns a
/// shared [`Posix`] handle (read captured output, register executables, `raise_signal`) and a `make` closure that
/// produces the `HostProc` handler over the *same* shared state each time it is called (once per backend,
/// so the interp and JIT hosts share one personality state). This is how the **LLVM on-ramp** reaches
/// the personality: the embedder wraps `make` in a `HostCap` at [`cap_id::HOST_PROC`] and grants it under a
/// name (e.g. `"posix"`), and an on-ramp guest calls `__vm_host_call(__vm_cap_resolve("posix"), op, …)`.
///
/// Each mint comes with its [`CapState`]: `Uncaptured` (#1699) — the process's fd table, cwd, env
/// and signal state are guest-observable, and nothing serializes them yet.
pub fn cap(
    heap_base: u64,
    heap_end: u64,
    stdin: Vec<u8>,
) -> (
    Posix,
    impl Fn() -> (HostProc, CapState) + Send + Sync + 'static,
) {
    let posix = new_posix(heap_base, heap_end, stdin);
    // Per-backend mint over the SAME world+proc: the interp and JIT hosts are two engines of one
    // process, so they share both sides (unlike a fork, which clones the proc side).
    let p = posix.clone();
    let make = move || {
        (
            handler(Arc::clone(&p.world), Arc::clone(&p.root)),
            captured(&p),
        )
    };
    (posix, make)
}

/// #863 — the [`fork_factory`] over an existing [`cap`]/[`grant`] personality's **root process**,
/// for embedders that grant the personality through the powerbox path (`HostCap`) and want real
/// POSIX fork semantics there too (temen-run's `posix_cap`).
pub fn cap_fork_factory(posix: &Posix) -> HostProcFork {
    fork_factory(Arc::clone(&posix.world), Arc::clone(&posix.root))
}

/// The interp-facing **async-signal door** (+ its shared `armed` flag) over an existing
/// personality's root process — what [`grant`] installs via `Host::set_signal_source` on the
/// name-binding path, exposed so the powerbox path (`HostCap` — temen-run's `posix_cap`) can wire
/// the same thing. Without it the lane has no async delivery AND no **caller-request door**
/// (#799: `set_park_request` rides the signal source), so `fork` (op 51) returns `-ENOSYS` —
/// bash's fork-retry loop then spins forever (#802 slice 4 found it exactly this way).
pub fn cap_signal_source(
    posix: &Posix,
) -> (
    Arc<dyn SignalSource + Send + Sync>,
    Arc<std::sync::atomic::AtomicBool>,
) {
    let armed = posix
        .root
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .sig_armed
        .clone();
    (
        Arc::new(SignalDoor(
            Arc::clone(&posix.root),
            Arc::clone(&posix.world),
        )),
        armed,
    )
}

/// The #972 **exec-remap hook** over an existing personality's root process (see
/// [`exec_remap_hook`]) — the powerbox-path counterpart of the install [`grant`] does.
pub fn cap_exec_remap_hook(posix: &Posix) -> temen_interp::ExecRemapHook {
    exec_remap_hook(Arc::clone(&posix.root))
}

/// The #801 op **vtable** (names + signatures, op-ordered) — what [`grant`] publishes via
/// `Host::set_host_proc_vtable` so an exec'd image's `__px_*` manifest binds through the §3.5
/// coverage walk. Exposed for the powerbox path.
pub fn cap_vtable() -> (Vec<String>, Vec<temen_ir::FuncType>) {
    px_vtable()
}

/// The **`net` capability** as a factory over an existing personality (POSIX.md §5a) — the same
/// shape as [`cap`], granted under its **own name** (e.g. `"net"`). Each call produces a `HostProc`
/// over the *same* shared state, so the socket fds it mints live in the same fd table the libc
/// `read`/`write`/`close`/`dup2` ops serve — the data plane needs no new surface.
pub fn net_cap_factory(posix: &Posix) -> impl Fn() -> (HostProc, CapState) + Send + Sync + 'static {
    let world = Arc::clone(&posix.world);
    let root = Arc::clone(&posix.root);
    // The process's sockets live in the world it shares with the personality: `Uncaptured`.
    move || {
        (
            net_handler(Arc::clone(&world), Arc::clone(&root)),
            CapState::Uncaptured,
        )
    }
}

pub(crate) fn net_dispatch(
    world: &Arc<Mutex<World>>,
    proc_: &Arc<Mutex<Proc>>,
    op: u32,
    args: &[i64],
    mem: Option<&mut dyn GuestMem>,
) -> Result<i64, Trap> {
    let mut w = world.lock().unwrap_or_else(|e| e.into_inner());
    let mut p = proc_.lock().unwrap_or_else(|e| e.into_inner());
    let mut st = Ctx {
        w: &mut w,
        p: &mut p,
        wake_after: Vec::new(),
    };
    match op {
        NET_CONNECT => st.net_connect(args, mem),
        NET_BIND => st.net_bind(args, mem),
        NET_ACCEPT => st.net_accept(args, mem),
        NET_SHUTDOWN => Ok(st.net_shutdown(args)),
        NET_RESOLVE => st.net_resolve(args, mem),
        _ => Err(Trap::CapFault),
    }
}

/// Build the `net` capability's [`HostProc`] handler over shared `inner`: the tiny authority surface
/// (connect / bind / accept / shutdown / resolve). An unknown op is a clean `CapFault`.
fn net_handler(world: Arc<Mutex<World>>, proc_: Arc<Mutex<Proc>>) -> HostProc {
    Box::new(
        move |op, args, out, mem, _minter: Option<&mut dyn temen_interp::RegionMinter>| {
            let r = net_dispatch(&world, &proc_, op, args, mem)?;
            put_results(out, &[r])
        },
    )
}

/// A fresh shared [`World`]: preloaded `stdin`, empty memfs, no delegates. Shared by [`grant`] and
/// [`cap`]; every process of the personality shares this one.
fn new_world(stdin: Vec<u8>) -> World {
    World {
        stdout: HostBuffer::default(),
        transcript: None,
        stdout_sink: None,
        stderr: HostBuffer::default(),
        stdin,
        stdin_pos: 0,
        files: HashMap::new(),
        fs_clock: 0,
        explicit_dirs: HashSet::new(),
        net_listeners: HashMap::new(),
        net_next_port: 49152, // the IANA ephemeral range start
        net_delegate: None,
        #[cfg(not(target_arch = "wasm32"))]
        clock_base: std::time::Instant::now(),
        #[cfg(target_arch = "wasm32")]
        clock_tick: std::sync::atomic::AtomicI64::new(0),
        clock_fixed: None,
        commands: Vec::new(),
        executables: HashSet::new(),
        terminal: None,
        exec_stdout_handle: 0,
        exec_stdin_handle: 0,
        exec_stdin_fifo: None,
        procs: HashMap::new(),
        next_pid: 1000,
        last_fork_mint: None,
        fg_pgid: 1,
        tables: HostCharge::default(),
    }
}

/// A fresh [`Proc`]: the window-heap arena bounded by `[heap_base, heap_end)`, the three stdio
/// sentinels seeded in the fd table, default signal state.
fn new_proc(heap_base: u64, heap_end: u64) -> Proc {
    let mut p = Proc {
        pid: 1,  // the root process — init-like; fork twins get their TaskId stamped by the factory
        ppid: 0, // no recorded parent (#800 getppid)
        pgid: 1, // the root leads process group 1
        pending_exec_heap: None,
        heap_next: heap_base,
        heap_end,
        allocated: HashMap::new(),
        free_list: Vec::new(),
        held: 0,
        tables: HostCharge::default(),
        fds: vec![
            Some(FdEntry::Stdin),
            Some(FdEntry::Stdout),
            Some(FdEntry::Stderr),
        ],
        dirs: Vec::new(),
        args: Vec::new(),
        cwd: "/".to_string(),
        env: Arc::default(),
        env_ptrs: HashMap::new(),
        sig_pending: 0,
        sig_handler: HashMap::new(),
        sig_mask: 0,
        sig_action_mask: HashMap::new(),
        sig_action_flags: HashMap::new(),
        sig_stack_base: 0,
        sig_armed: Arc::new(AtomicBool::new(false)),
        wake: None,
        chld_wake: None,
        pipe_wake: None,
        stop: None,
        stop_apply: None,
        stopped_sig: None,
        stop_fresh: false,
        cont_fresh: false,
        reap_wake: false,
        kill: None,
        kill_apply: None,
        term_sig: None,
        handler_mask_stack: Vec::new(),
        restart_ok: false,
        park_req: None,
        pending_exec: None,
        pending_exec_image: None,
        pending_spawn: None,
        core_task: false,
        term_in: None,
        rt_ctl: None,
        chld_waitable: runtime::alloc_posix_waitable(),
        waiting_waitpid: None,
    };
    // Unbound until the personality is: what it holds is charged at its grant ([`Posix::bind`]).
    p.recharge_tables();
    p
}

/// Whether `TEMEN_PX_TRACE` asks for a trace of every syscall: read once, since each lookup takes the
/// process's environment lock and the handler asked twice a call (#2319).
fn px_trace() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("TEMEN_PX_TRACE").is_some())
}

impl Ctx<'_> {
    /// Unified single-path POSIX syscall dispatch shared by BOTH `temen-runtime`
    /// ([`runtime::PosixCapHandler`]) and the legacy `temen-interp` shim ([`handler`]) per
    /// Invariant 15.
    fn dispatch_common(
        &mut self,
        op: u32,
        args: &[i64],
        mem: Option<&mut dyn GuestMem>,
    ) -> Result<i64, Trap> {
        match op {
            OP_WRITE => self.write(args, mem),
            OP_READ => self.read(args, mem),
            OP_MALLOC => Ok(self.malloc(args)),
            OP_FREE => {
                self.free(args);
                Ok(0)
            }
            OP_EXIT => Err(Trap::Exit(args.first().copied().unwrap_or(0) as i32)),
            OP_OPEN => self.open(args, mem),
            OP_CLOSE => Ok(self.close(args)),
            OP_LSEEK => Ok(self.lseek(args)),
            OP_UNLINK => self.unlink(args, mem),
            OP_MKDIR => self.mkdir(args, mem),
            OP_RENAME => self.rename(args, mem),
            OP_RMDIR => self.rmdir(args, mem),
            OP_STAT => self.stat(args, mem),
            OP_FSTAT => self.fstat(args, mem),
            OP_STATP => self.statp(args, mem),
            OP_OPENDIR => self.opendir(args, mem),
            OP_READDIR => self.readdir(args, mem),
            OP_CLOSEDIR => Ok(self.closedir(args)),
            OP_ARGC => Ok(self.p.args.len() as i64),
            OP_ARGV => self.argv(args, mem),
            OP_EXEC_LOOKUP => self.exec_lookup(args, mem),
            OP_EXEC_STDOUT => Ok(self.w.exec_stdout_handle as i64),
            OP_EXEC_STDIN => self.exec_stdin(args, mem),
            OP_EXEC_WIN => self.exec_win(args),
            OP_PIPE => self.pipe(args, mem),
            OP_PIPE_ADOPT => self.pipe_adopt(args, mem),
            OP_EXEC_RESOLVE => self.exec_resolve(args, mem),
            OP_EXECVE => self.execve(args, mem),
            OP_WAIT4 => self.wait4(args, mem),
            OP_PSPAWN => self.pspawn(args, mem),
            OP_TCGETATTR => self.tcgetattr(args, mem),
            OP_TCSETATTR => self.tcsetattr(args, mem),
            OP_TCGETWINSIZE => self.tcgetwinsize(args, mem),
            OP_TTYNAME => self.ttyname(args, mem),
            OP_DUP2 => Ok(self.dup2(args)),
            OP_DUP => Ok(self.dup(args)),
            OP_FCNTL => Ok(self.fcntl(args)),
            OP_WAITPID => self.waitpid(args, mem),
            OP_WAIT => self.waitpid(&[-1, *args.first().unwrap_or(&0), 0], mem),
            OP_SIGNAL => Ok(self.signal(args)),
            OP_KILL => Ok(self.kill(args)),
            OP_SIGCHECK => Ok(self.sigcheck()),
            OP_SIGPROCMASK => self.sigprocmask(args, mem),
            OP_SIGACTION => self.sigaction(args, mem),
            OP_SIGALTSTACK => Ok(self.sigaltstack(args)),
            OP_GETCWD => self.getcwd(args, mem),
            OP_CHDIR => self.chdir(args, mem),
            OP_GETENV => self.getenv(args, mem),
            OP_SETENV => self.setenv(args, mem),
            OP_GETENV_R => self.getenv_r(args, mem),
            OP_UNSETENV => self.unsetenv(args, mem),
            OP_ENVIRON => self.environ(args, mem),
            OP_CLOCK => Ok(self.clock(args)),
            OP_GETPID => Ok(self.p.pid as i64),
            OP_SETPGID => Ok(self.setpgid(args)),
            OP_GETPGID => Ok(self.getpgid(args)),
            OP_TCGETPGRP => Ok(self.tcgetpgrp(args)),
            OP_TCSETPGRP => Ok(self.tcsetpgrp(args)),
            OP_ISATTY => Ok(self.isatty(args)),
            OP_GETPPID => Ok(self.p.ppid as i64),
            OP_FORK => Ok(self.fork_request()),
            _ => Err(Trap::CapFault),
        }
    }
}

/// Build the POSIX [`HostProc`] handler for one process: the shared [`World`] + this process's
/// [`Proc`]. Dispatches on the op number; an unknown op on this handle is a `CapFault` (as for any
/// capability). Both locks are taken at dispatch top in the canonical order (world, then proc — see
/// [`World`]), exactly the blanket-lock scope the pre-split single mutex had.
fn handler(world: Arc<Mutex<World>>, proc_: Arc<Mutex<Proc>>) -> HostProc {
    Box::new(
        move |op, args, out, mem, _minter: Option<&mut dyn temen_interp::RegionMinter>| {
            let mut w = world.lock().unwrap_or_else(|e| e.into_inner());
            let mut p = proc_.lock().unwrap_or_else(|e| e.into_inner());
            let mut st = Ctx {
                w: &mut w,
                p: &mut p,
                wake_after: Vec::new(),
            };
            if px_trace() {
                if op == OP_WRITE {
                    let txt = mem
                        .as_ref()
                        .and_then(|m| {
                            m.read_bytes(
                                args.get(1).copied().unwrap_or(0) as u64,
                                args.get(2).copied().unwrap_or(0).max(0) as u64,
                            )
                        })
                        .map(|b| String::from_utf8_lossy(&b).into_owned())
                        .unwrap_or_default();
                    eprintln!(
                        "[px] op=0 fd={} {:?}",
                        args.first().copied().unwrap_or(-1),
                        txt
                    );
                } else {
                    eprintln!("[px] op={op} args={args:?}");
                }
            }
            let res = st.dispatch_common(op, args, mem);
            if px_trace() && op == OP_READ {
                eprintln!("[px] read -> {res:?}");
            }
            // Fire a deferred cross-process wake (see [`Ctx::wake_after`]) only after both guards
            // drop — and from a **detached thread**: the interp invoked this handler while holding
            // our domain's `Host` lock, the wake takes the scheduler lock, and scheduler-lock
            // holders lock `Host`s (fork mints, park interrupts) — a same-stack fire could close a
            // host ↔ scheduler cycle. Cross-process signals are human-frequency, so a short-lived
            // thread is the boring, provably-unentangled choice. (The embedder paths —
            // [`Posix::raise_signal`], [`Posix::kill_pid`] — hold no `Host` lock and fire inline.)
            let wakes = std::mem::take(&mut st.wake_after);
            drop(p);
            drop(w);
            if !wakes.is_empty() {
                // Both guards are dropped, so no `Host`/scheduler lock is held here. On a
                // multi-threaded driver (the tree-walker's threads, the parallel driver) a same-stack
                // fire could still close a host ↔ scheduler cycle *via another thread*, so we detach
                // (cross-process signals are human-frequency — a short-lived thread is the boring,
                // provably-unentangled choice). wasm32 has no `thread::spawn` and is always
                // single-threaded (the cooperative `drive` or the tree-walker), where the wake
                // closures only ring a dedicated doorbell mutex the pump never holds across an interp
                // step — so there fire inline. Without this a guest `kill(SIGCONT)` from bash's `fg`
                // (or its stopped-job exit sweep) panicked the engine to a bare `unreachable` (#1171).
                #[cfg(target_arch = "wasm32")]
                for wk in wakes {
                    wk();
                }
                #[cfg(not(target_arch = "wasm32"))]
                std::thread::spawn(move || {
                    for wk in wakes {
                        wk();
                    }
                });
            }
            put_results(out, &[res?])
        },
    )
}

impl Proc {
    /// #796 L2 — nudge the interp's per-op poll to check for delivery: set the shared `armed` flag when
    /// async delivery is *possible* (a signal stack is registered). `SignalSource::take_deliverable` is
    /// #798 slice 2 — **the one signal-delivery gate**: every raise aimed at this process (`kill`
    /// self/table/table-sweep, [`Posix::kill_pid`], [`Posix::raise_signal`], the TTOU/TTIN
    /// terminal check) routes here, so the job-control actions live in one place:
    ///
    /// - `SIGCONT`: clear a stop (mark it for `WCONTINUED`) and return the **continue** fire; a
    ///   caught `SIGCONT` also pends (POSIX: the handler runs after the continue).
    /// - `SIGSTOP`: stop, unconditionally (uncatchable, unignorable).
    /// - `SIGTSTP`/`SIGTTIN`/`SIGTTOU`: default disposition ⇒ **stop** (mark for `WUNTRACED`);
    ///   ignored ⇒ dropped; caught ⇒ the ordinary pending path.
    /// - anything else: pending + arm, the wake when deliverable (the pre-slice behavior).
    ///
    /// Returns the deferred fire — the target's run-wake, or its stop/continue closure wrapped to
    /// the right direction — for the caller to run **after its locks drop** ([`Ctx::wake_after`] /
    /// the embedder paths). A missing stop closure degrades to bookkeeping-only (see
    /// [`Proc::stop`]).
    fn stop_fire(&self, stopped: bool) -> Option<Arc<dyn Fn() + Send + Sync>> {
        if let Some(ctl) = self.rt_ctl.clone() {
            return Some(Arc::new(move || {
                ctl.set_paused(stopped);
            }));
        }
        self.stop
            .clone()
            .map(|f| -> Arc<dyn Fn() + Send + Sync> { Arc::new(move || f(stopped)) })
    }

    fn kill_fire(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        if let Some(ctl) = self.rt_ctl.clone() {
            return Some(Arc::new(move || {
                ctl.kill();
            }));
        }
        self.kill.clone()
    }

    fn upcall_wake_fire(&self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        if let Some(ctl) = self.rt_ctl.clone() {
            return Some(Arc::new(move || {
                ctl.arm_upcall();
                ctl.interrupt_parks();
            }));
        }
        self.wake.clone()
    }

    fn deliver_signal(&mut self, sig: i32) -> Option<Arc<dyn Fn() + Send + Sync>> {
        let disposition = |p: &Proc, s: i32| p.sig_handler.get(&s).copied().unwrap_or(SIG_DFL);
        match sig {
            SIGCONT => {
                let was_stopped = self.stopped_sig.take().is_some();
                if was_stopped {
                    self.cont_fresh = true;
                    self.stop_fresh = false; // an unreported stop superseded by the continue
                                             // #1259 — publish the continue to the scheduler mirror SYNCHRONOUSLY (in program
                                             // order with the matching stop's inline apply), before the deferred wake below.
                    self.fire_stop_apply(false);
                }
                if disposition(self, SIGCONT) > SIG_IGN {
                    self.sig_pending |= 1 << SIGCONT;
                    self.note_delivery_flags(SIGCONT); // #796 SA_RESTART
                }
                if was_stopped || disposition(self, SIGCONT) > SIG_IGN {
                    self.arm_signals();
                }
                if was_stopped {
                    // #796 default actions — a fatal signal held while stopped runs its action at
                    // the continue (POSIX): the kill fire subsumes the continue fire (it wakes the
                    // stopped domain itself, and death beats stop at the poll).
                    if let Some(kf) = self.dispatch_default_actions() {
                        return Some(kf);
                    }
                    self.stop_fire(false)
                } else if self.deliverable_now() {
                    self.upcall_wake_fire()
                } else {
                    None
                }
            }
            SIGSTOP => self.enter_stop(SIGSTOP),
            SIGTSTP | SIGTTIN | SIGTTOU => match disposition(self, sig) {
                SIG_DFL => self.enter_stop(sig),
                SIG_IGN => None,
                _ => {
                    self.sig_pending |= 1 << sig;
                    self.note_delivery_flags(sig); // #796 SA_RESTART
                    self.arm_signals();
                    if self.deliverable_now() {
                        self.upcall_wake_fire()
                    } else {
                        None
                    }
                }
            },
            _ => {
                let disp = disposition(self, sig);
                // #796 default actions. Ignored — explicitly (`SIG_IGN`) or by default
                // (CHLD/URG/WINCH) — is discarded at generation (POSIX). This replaces the L0
                // posture of pending such signals forever.
                if disp == SIG_IGN || (disp == SIG_DFL && default_ignored(sig)) {
                    return None;
                }
                if disp == SIG_DFL {
                    // Default action: TERMINATE. Masked or stopped ⇒ held pending — the action
                    // runs at unblock (`sigprocmask`) / continue (`SIGCONT`), not at raise.
                    // `SIGKILL` alone can never be held (unmaskable, kills a stopped process).
                    if sig != SIGKILL
                        && (self.stopped_sig.is_some() || (1u64 << sig) & self.sig_mask != 0)
                    {
                        self.sig_pending |= 1 << sig;
                        return None;
                    }
                    self.term_sig = Some(sig);
                    // #1259 — publish the terminate to the scheduler mirror SYNCHRONOUSLY (term_flag),
                    // so it is set before the deferred `kill` wake runs; the wake only pokes vCPUs to
                    // observe the already-set flag.
                    self.fire_kill_apply();
                    return self.kill_fire();
                }
                // Caught: pend + arm. A stopped process holds delivery until continued
                // ([`SignalDoor::take_deliverable`]'s gate).
                self.sig_pending |= 1 << sig;
                self.note_delivery_flags(sig); // #796 SA_RESTART
                self.arm_signals();
                if self.deliverable_now() {
                    self.upcall_wake_fire()
                } else {
                    None
                }
            }
        }
    }

    /// #796 `SA_RESTART` — record whether `sig`'s action wants interrupted blocking calls
    /// restarted, at every point a caught delivery can fire a park interrupt. Plain `signal()`
    /// installs leave `sa_flags` at 0 (the SysV flavor: no restart) — only a `sigaction` with
    /// `SA_RESTART` opts in.
    fn note_delivery_flags(&mut self, sig: i32) {
        self.restart_ok = (self.sig_action_flags.get(&sig).copied().unwrap_or(0) & SA_RESTART) != 0;
    }

    /// #796 default actions — run the default action for a pending, unmasked, `SIG_DFL`
    /// **terminate**-action signal (lowest number first; POSIX leaves the order unspecified):
    /// consume it, record it as this process's terminating signal, and hand back the core's
    /// terminate fire for the caller's deferred-wake path. Job-control signals are excluded
    /// (their default actions have their own arms in [`Proc::deliver_signal`]); a stopped
    /// process holds everything until continued. Called wherever a held fatal signal can
    /// become actionable: unblock (`sigprocmask`), continue (`SIGCONT`), and a disposition
    /// reset to `SIG_DFL` (`signal`/`sigaction`).
    fn dispatch_default_actions(&mut self) -> Option<Arc<dyn Fn() + Send + Sync>> {
        if self.stopped_sig.is_some() {
            return None;
        }
        let mut cand = self.sig_pending & !self.sig_mask;
        while cand != 0 {
            let s = cand.trailing_zeros() as i32;
            cand &= !(1u64 << s);
            if matches!(s, SIGCONT | SIGSTOP | SIGTSTP | SIGTTIN | SIGTTOU) || default_ignored(s) {
                continue;
            }
            if self.sig_handler.get(&s).copied().unwrap_or(SIG_DFL) == SIG_DFL {
                self.sig_pending &= !(1u64 << s);
                self.term_sig = Some(s);
                self.fire_kill_apply(); // #1259 — publish term_flag synchronously before the deferred wake
                return self.kill_fire();
            }
        }
        None
    }

    /// The stop half of the gate: record the stopping signal (report-once for `WUNTRACED`) and
    /// return the domain-stop fire. Already-stopped ⇒ nothing new to do or report.
    fn enter_stop(&mut self, sig: i32) -> Option<Arc<dyn Fn() + Send + Sync>> {
        if self.stopped_sig.is_some() {
            return None;
        }
        self.stopped_sig = Some(sig);
        self.stop_fresh = true;
        self.cont_fresh = false;
        // #1259 — publish the stop to the engine's scheduler mirror SYNCHRONOUSLY, in program order,
        // before returning the deferred wake. The apply is a lock-free atomic store, so it is safe
        // under this `Proc` lock even while the engine holds the domain's `Host` lock; the reorder that
        // wedged #1213 came from deferring this store onto a per-call thread.
        self.fire_stop_apply(true);
        self.stop_fire(true)
    }

    /// #1259 — fire the inline stop/continue mirror-apply (`stop_depth ± 1`) synchronously, if the
    /// engine installed one. No-op on engines that keep no mirror (the cooperative driver).
    fn fire_stop_apply(&self, stopped: bool) {
        if let Some(a) = self.stop_apply.clone() {
            a(stopped);
        }
    }

    /// #1259 — fire the inline terminate mirror-apply (`term_flag ← true`) synchronously, if installed.
    fn fire_kill_apply(&self) {
        if let Some(a) = self.kill_apply.clone() {
            a();
        }
    }

    /// authoritative and disarms if nothing is actually deliverable, so an over-eager arm costs only one
    /// no-op poll. Called wherever a signal may become deliverable (raise / unblock / install a handler /
    /// register a stack).
    fn arm_signals(&self) {
        if self.sig_stack_base != 0 {
            self.sig_armed.store(true, Ordering::Relaxed);
        }
        if let Some(ref ctl) = self.rt_ctl {
            if self.deliverable_now() {
                ctl.arm_upcall();
            } else {
                ctl.disarm_upcall();
            }
        }
    }

    /// #799 L1 — is a signal **deliverable right now**? Non-destructive twin of [`SignalDoor::
    /// take_deliverable`]'s gate: a caught (`> SIG_IGN`), unmasked, pending signal with async delivery on
    /// (a signal stack registered). This is the personality's *policy* the embedder-`^C` path consults
    /// before poking the interp: an ignored or masked signal is **not** deliverable, so it never interrupts
    /// a blocked syscall.
    fn deliverable_now(&self) -> bool {
        if self.stopped_sig.is_some() {
            return false; // #798 slice 2 — a stopped process delivers at continue, never before
        }
        if self.sig_stack_base == 0 {
            return false; // async delivery off (poll-only)
        }
        let mut d = self.sig_pending & !self.sig_mask;
        while d != 0 {
            let s = d.trailing_zeros() as i32;
            d &= !(1u64 << s);
            if self.sig_handler.get(&s).copied().unwrap_or(SIG_DFL) > SIG_IGN {
                return true;
            }
        }
        false
    }

    /// #863 — POSIX `fork()` of the per-process state, in one place so the rules are auditable:
    /// the fd **table** is copied entry-wise over **shared** descriptions ([`FdEntry::dup_clone`] —
    /// offsets and pipe liveness stay shared, POSIX fork-shares-open-file-descriptions), cwd / env /
    /// args are copied, the allocator bookkeeping is copied (it describes the twin's private window
    /// copy equally), signal dispositions / mask / `sigaction` extras / the signal stack are copied,
    /// and **pending signals are cleared** (POSIX: a child starts with none). The twin gets a fresh
    /// `armed` flag (its door is its own) and no wake (each run installs its own).
    ///
    /// #2373, #2428 — the twin's copies of its tables and directory streams are charged to the
    /// personality's payer as it is made: `None`, with nothing charged, when the payer has no room.
    fn fork(&self) -> Option<Proc> {
        let dirs = self
            .dirs
            .iter()
            .map(|d| d.as_ref().map_or(Some(None), |d| d.copied().map(Some)))
            .collect::<Option<Vec<_>>>()?;
        let mut twin = Proc {
            pid: 0, // stamped by [`fork_factory`]: the twin's TaskId, or an allocated pid (re-grant)
            ppid: self.pid, // #800 getppid — the forking process is the parent
            pgid: self.pgid, // POSIX: a fork twin inherits its parent's process group
            pending_exec_heap: self.pending_exec_heap,
            heap_next: self.heap_next,
            heap_end: self.heap_end,
            allocated: self.allocated.clone(),
            free_list: self.free_list.clone(),
            held: 0,
            tables: HostCharge::new(self.tables.payer().cloned()),
            fds: {
                // #972 — entry-wise copy over shared descriptions, EXCEPT CorePipe tokens, which
                // re-split per process: the twin's duplicated powerbox has its own end-counts, so
                // its last-close release decision must be its own. Intra-process dup groups are
                // preserved (one fresh token per distinct parent token).
                let mut split: HashMap<*const CorePipeToken, Arc<CorePipeToken>> = HashMap::new();
                self.fds
                    .iter()
                    .map(|s| {
                        s.as_ref().map(|e| match e {
                            FdEntry::CorePipe(t) => FdEntry::CorePipe(Arc::clone(
                                split
                                    .entry(Arc::as_ptr(t))
                                    .or_insert_with(|| Arc::new(CorePipeToken::new(t.get()))),
                            )),
                            other => other.dup_clone(),
                        })
                    })
                    .collect()
            },
            dirs,
            args: self.args.clone(),
            cwd: self.cwd.clone(),
            env: Arc::clone(&self.env), // shared until either writes (#2345)
            env_ptrs: self.env_ptrs.clone(),
            sig_pending: 0,
            sig_handler: self.sig_handler.clone(),
            sig_mask: self.sig_mask,
            sig_action_mask: self.sig_action_mask.clone(),
            sig_action_flags: self.sig_action_flags.clone(),
            sig_stack_base: self.sig_stack_base,
            sig_armed: Arc::new(AtomicBool::new(false)),
            wake: None,
            chld_wake: None,
            pipe_wake: None,
            stop: None, // the twin's own domain gets its closure at mint (like the wake)
            stop_apply: None, // ditto — the twin's own inline mirror-apply lands at mint (#1259)
            stopped_sig: None,
            stop_fresh: false,
            cont_fresh: false,
            reap_wake: false,
            kill: None,       // ditto — the twin's own terminate closure lands at mint
            kill_apply: None, // ditto (#1259)
            term_sig: None,
            handler_mask_stack: self.handler_mask_stack.clone(), // forked mid-handler: the twin restores on its inherited return (POSIX fork copies signal state)
            restart_ok: self.restart_ok,
            park_req: None, // the twin's own door lands at mint, like the wake/stop/kill
            pending_exec: None,
            pending_exec_image: None,
            pending_spawn: None,
            core_task: false, // stamped by [`fork_factory`] beside the pid
            // #797 — the twin's own terminal token: same handle value (the twin's cloned
            // powerbox table keeps it valid), its own cell (an exec re-points per-process).
            term_in: self.term_in.as_ref().map(|t| CorePipeToken::new(t.get())),
            rt_ctl: None,
            chld_waitable: runtime::alloc_posix_waitable(),
            waiting_waitpid: None,
        };
        twin.held = twin.tables_cost();
        twin.tables.resize(twin.held).then_some(twin)
    }

    /// #2373 — what this process's tables cost the host ([`Proc::tables`]).
    fn tables_cost(&self) -> u64 {
        let entries = self.allocated.len() + self.free_list.len() + self.fds.len();
        entries as u64 * TABLE_ENTRY
            + args_cost(&self.args)
            + staged_cost(self.pending_exec.as_ref())
            + self.cwd.len() as u64
            + names_cost(self.env_ptrs.keys())
    }

    /// #2373 — the tables hold `n` more: `false`, charging nothing, when the payer has no room.
    fn grow_tables(&mut self, n: u64) -> bool {
        let fits = self.tables.grow_to(self.held + n);
        if fits {
            self.held += n;
        }
        fits
    }

    /// #2373 — the tables hold `n` less.
    fn shrink_tables(&mut self, n: u64) {
        self.held -= n;
        self.tables.shrink_to(self.held);
    }

    /// #2373 — part of the tables that cost `was` costs `now`: `false`, charging nothing, when it grew
    /// and the payer has no room.
    fn retable(&mut self, was: u64, now: u64) -> bool {
        if now > was {
            return self.grow_tables(now - was);
        }
        self.shrink_tables(was - now);
        true
    }

    /// #2373 — move to `cwd`, its bytes charged first: `false`, unchanged, when the payer has no
    /// room.
    fn chdir(&mut self, cwd: String) -> bool {
        let moved = self.retable(self.cwd.len() as u64, cwd.len() as u64);
        if moved {
            self.cwd = cwd;
        }
        moved
    }

    /// #2373 — drop the `getenv` copy of `name` cached here, handing its entry back.
    fn uncache_env(&mut self, name: &str) {
        if self.env_ptrs.remove(name).is_some() {
            self.shrink_tables(TABLE_ENTRY + name.len() as u64);
        }
    }

    /// #2373 — charge what the tables cost now, past any ceiling: after a change its embedder made or
    /// its engine committed, or one that only shrank them.
    fn recharge_tables(&mut self) {
        self.held = self.tables_cost();
        self.tables.force(self.held);
    }
}

/// #2373 — what an argument vector costs the host: a [`TABLE_ENTRY`] and the bytes of each.
fn args_cost(args: &[String]) -> u64 {
    args.iter().map(|a| TABLE_ENTRY + a.len() as u64).sum()
}

/// #2373 — what an exec staged on a process costs the host: its packed arguments and its vector.
fn staged_cost(staged: Option<&(Vec<u8>, Vec<String>)>) -> u64 {
    staged.map_or(0, |(blob, argv)| blob.len() as u64 + args_cost(argv))
}

impl Ctx<'_> {
    /// `write(fd, buf, len) -> n | -errno`: the `Stdout`/`Stderr` sentinels append to the captured
    /// stdout/stderr; a `File` fd writes into its memfs file at the offset (extending it), advancing it;
    /// a `PipeWrite` fd appends to its shared buffer. `Stdin`, a `PipeRead`, a read-only file, and an
    /// unopened fd are `-EBADF`.
    fn write(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let fd = *args.first().ok_or(Trap::Malformed)?;
        let buf = *args.get(1).ok_or(Trap::Malformed)? as u64;
        let len = (*args.get(2).ok_or(Trap::Malformed)?).max(0) as u64;
        if len == 0 {
            return Ok(0);
        }
        let data = mem.read_bytes(buf, len).ok_or(Trap::Malformed)?;
        Ok(self.sink_write(fd, &data))
    }

    /// Write `data` to fd `fd`'s current binding, returning the count or `-EBADF`: the `Stdout`/`Stderr`
    /// sentinels append to captured stdout/stderr, a `File` writes at its offset, a `PipeWrite` appends to
    /// its shared buffer. Factored out of [`Ctx::write`] so `spawn` can route a child's captured stdout
    /// to *whatever the caller's fd 1 currently is* (the fd-inheritance path). Empty `data` is a `0` no-op.
    fn sink_write(&mut self, fd: i64, data: &[u8]) -> i64 {
        if data.is_empty() {
            return 0;
        }
        // Decide the sink first (cloning the pipe `Arc`) so we don't hold a borrow of `self.p.fds` while
        // mutating `self.w.stdout`/`self.w.stderr`/the memfs.
        enum Sink {
            Stdout,
            Stderr,
            File,
            Pipe(PipeBuf),
            Net(MemSock),
            NetDelegate(Arc<Mutex<Box<dyn NetStream>>>),
            Bad,
        }
        let sink = match self.fd(fd) {
            Some(FdEntry::Stdout) => Sink::Stdout,
            Some(FdEntry::Stderr) => Sink::Stderr,
            Some(FdEntry::File(_)) => Sink::File,
            Some(FdEntry::PipeWrite(p)) => Sink::Pipe(Arc::clone(p)),
            Some(FdEntry::NetSock(s)) => Sink::Net(s.clone()),
            Some(FdEntry::NetStream(d)) => Sink::NetDelegate(Arc::clone(d)),
            // #972 — an adopted core pipe end: redirect the shim to the core cap-call write
            // (backpressure park, `-EPIPE`; the shim raises SIGPIPE per disposition). Note this
            // also surfaces to `spawn`'s fd-1 routing — a CorePipe stdout for a spawn child is
            // out of slice-1 scope (exec carry, #972 slice 2) and fails closed here.
            Some(FdEntry::CorePipe(t)) => return PX_TAG_BASE - t.get() as i64,
            _ => Sink::Bad,
        };
        // #798 — a background write to the proto-terminal rings SIGTTOU (doorbell; the write still
        // proceeds until slice 2's stop). Unconditional pending TOSTOP: termios lands with #797.
        if matches!(sink, Sink::Stdout | Sink::Stderr) {
            self.tty_background_check(SIGTTOU);
        }
        // The interleaved transcript (when armed) sees terminal-bound bytes in arrival order.
        if matches!(sink, Sink::Stdout | Sink::Stderr) {
            if let Some(t) = self.w.transcript.as_mut() {
                t.push(data);
            }
        }
        // #2306 — what a write leaves buffered is charged to the personality's payer: a write it has
        // no room for is `-ENOMEM`.
        let fits = match sink {
            Sink::Stdout => self.w.put_stdout(data),
            Sink::Stderr => self.w.stderr.push(data),
            Sink::File => return self.file_write(fd as usize, data),
            Sink::Pipe(p) => p.lock().unwrap_or_else(|e| e.into_inner()).push(data),
            // A memnet write appends to the peer-facing FIFO; a shut-down write side is `-EPIPE`,
            // matching a closed peer.
            Sink::Net(s) => {
                if s.write_token.closed.load(Ordering::Acquire) {
                    return EPIPE;
                }
                s.tx.lock().unwrap_or_else(|e| e.into_inner()).push(data)
            }
            Sink::NetDelegate(d) => {
                return d.lock().unwrap_or_else(|e| e.into_inner()).send(data);
            }
            Sink::Bad => return EBADF,
        };
        if fits {
            data.len() as i64
        } else {
            ENOMEM
        }
    }

    /// `read(fd, buf, len) -> n | -errno`: the `Stdin` sentinel drains preloaded stdin; a `File` fd reads
    /// its memfs file from the offset, advancing it (`0` at EOF); a `PipeRead` fd drains its shared buffer
    /// (`0` when empty). `Stdout`/`Stderr`, a `PipeWrite`, and an unopened fd are `-EBADF`.
    fn read(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let fd = *args.first().ok_or(Trap::Malformed)?;
        let buf = *args.get(1).ok_or(Trap::Malformed)? as u64;
        let len = (*args.get(2).ok_or(Trap::Malformed)?).max(0) as usize;
        // #797 — with the terminal enabled, fd 0 IS the terminal: tag-redirect to the input
        // pipe (park on empty, EINTR, one-shot ^D EOF — the #972 path). The Stdin sentinel
        // stays the preloaded-stdin world's binding.
        if fd == 0 && self.w.terminal.is_some() && matches!(self.fd(fd), Some(FdEntry::Stdin)) {
            // #798/#802 interactive rung 3 — a BACKGROUND read from the terminal rings SIGTTIN
            // (default action: STOP) before the tag mints, mirroring the write-side SIGTTOU
            // doorbell.
            self.tty_background_check(SIGTTIN);
            // Rung-3 tail — if that delivery STOPPED us (or a stop was already pending), the tag
            // must NOT mint: return the restart sentinel so the guest wrapper re-issues the op
            // and the stop lands at that dispatch's safepoint poll. The previously-documented
            // "park on the empty pipe, stop before the rewound read" ordering was a race: a
            // `bg`-continued reader whose stop fire lagged one dispatch consumed the next typed
            // line before parking (POSIX stops BEFORE the I/O; the `bg` probe caught the steal).
            if self.p.stopped_sig.is_some() {
                return Ok(ERESTART);
            }
            // #797 interactive rung 2 — mint the tag from THIS process's own token (handle
            // values are per-powerbox; the world's is the root namespace's). A process without
            // one (pre-terminal) keeps the world handle.
            let h = self
                .p
                .term_in
                .as_ref()
                .map(|t| t.get())
                .unwrap_or_else(|| self.w.terminal.as_ref().unwrap().input_handle);
            return Ok(PX_TAG_BASE - h as i64);
        }
        enum Src {
            Stdin,
            File,
            Pipe(PipeBuf),
            Net(MemSock),
            NetDelegate(Arc<Mutex<Box<dyn NetStream>>>),
            Bad,
        }
        let src = match self.fd(fd) {
            Some(FdEntry::Stdin) => Src::Stdin,
            Some(FdEntry::File(_)) => Src::File,
            Some(FdEntry::PipeRead(p)) => Src::Pipe(Arc::clone(p)),
            Some(FdEntry::NetSock(s)) => Src::Net(s.clone()),
            Some(FdEntry::NetStream(d)) => Src::NetDelegate(Arc::clone(d)),
            // #972 — an adopted core pipe end: redirect the shim to the core cap-call read
            // (blocking/EINTR/EOF). No bytes move here; a non-shim caller sees a large negative
            // "error" and fails closed.
            Some(FdEntry::CorePipe(t)) => return Ok(PX_TAG_BASE - t.get() as i64),
            _ => Src::Bad,
        };
        let chunk: Vec<u8> = match src {
            Src::Stdin => {
                // #798 — a background read from the proto-terminal rings SIGTTIN (doorbell; the
                // read still proceeds until slice 2's stop).
                self.tty_background_check(SIGTTIN);
                let avail = &self.w.stdin[self.w.stdin_pos.min(self.w.stdin.len())..];
                let n = len.min(avail.len());
                self.w.stdin_pos += n;
                avail[..n].to_vec()
            }
            Src::File => match self.file_read(fd as usize, len) {
                Ok(c) => c,
                Err(e) => return Ok(e),
            },
            Src::Pipe(p) => {
                let mut g = p.lock().unwrap_or_else(|e| e.into_inner());
                let chunk = g[..len.min(g.len())].to_vec();
                g.consume(chunk.len());
                chunk
            }
            // Memnet read: drain what's buffered; on empty, EOF (`0`) once the peer's write side is
            // gone or our read side is shut, else `-EAGAIN` (blocking would deadlock a cooperative
            // guest waiting on itself — POSIX.md §5a).
            Src::Net(s) => {
                if s.read_shut.load(Ordering::Acquire) {
                    Vec::new()
                } else {
                    let mut g = s.rx.lock().unwrap_or_else(|e| e.into_inner());
                    let chunk = g[..len.min(g.len())].to_vec();
                    if chunk.is_empty() && !s.peer_write_closed.load(Ordering::Acquire) {
                        return Ok(EAGAIN);
                    }
                    g.consume(chunk.len());
                    chunk
                }
            }
            // A delegate-backed recv may block host-side (the embedder owns the real I/O). #2306:
            // at most a [`RECV_CHUNK`] at a time — a short read, as a socket's may be — so the
            // guest's length never sizes the host's buffer.
            Src::NetDelegate(d) => {
                let mut tmp = vec![0u8; len.min(RECV_CHUNK)];
                let n = d.lock().unwrap_or_else(|e| e.into_inner()).recv(&mut tmp);
                if n < 0 {
                    return Ok(n);
                }
                tmp.truncate(n as usize);
                tmp
            }
            Src::Bad => return Ok(EBADF),
        };
        mem.write_bytes(buf, &chunk).ok_or(Trap::Malformed)?;
        Ok(chunk.len() as i64)
    }

    /// Borrow the entry at `fd` if it is a valid, open fd (`fd >= 0` and the slot is `Some`).
    fn fd(&self, fd: i64) -> Option<&FdEntry> {
        if fd < 0 {
            return None;
        }
        self.p.fds.get(fd as usize).and_then(|s| s.as_ref())
    }

    /// `open(path_ptr, path_len, flags) -> fd | -errno`: open (or `O_CREAT`) a memfs file, returning a
    /// fresh fd. `O_TRUNC` clears it, `O_APPEND` seeks to the end; a missing file without `O_CREAT` is
    /// `-ENOENT`, a non-UTF-8 path `-EINVAL`.
    fn open(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let plen = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let flags = *args.get(2).ok_or(Trap::Malformed)?;
        let bytes = mem.read_bytes(ptr, plen).ok_or(Trap::Malformed)?;
        let Ok(path) = String::from_utf8(bytes) else {
            return Ok(EINVAL);
        };
        let path = self.resolve(&path);
        // #802 language differential — `/dev/fd/N` and `/dev/std{in,out,err}` (bash builds with
        // `HAVE_DEV_FD`): process substitution `<(cmd)`/`>(cmd)` substitutes `/dev/fd/N` for the
        // pipe end it set up, and the consumer `open`s it. This is a path-driven `dup`: alias the
        // existing fd (sharing its description — an `Arc` clone of a CorePipe/pipe token, so the
        // refcount and last-close EOF stay correct). An unopened target is `-EBADF`, as on Linux.
        if let Some(target) = dev_fd_target(&path) {
            let dup = match self.fd(target) {
                Some(entry) => entry.dup_clone(),
                None => return Ok(EBADF),
            };
            return Ok(self.alloc_fd(dup));
        }
        let exists = self.w.files.contains_key(&path);
        if !exists && flags & O_CREAT == 0 {
            return Ok(ENOENT);
        }
        if !self.fd_room() {
            return Ok(EMFILE); // before the open creates or truncates anything
        }
        // Creating a file and truncating one are both writes, and only those two: opening an
        // existing file for reading must not restamp its mtime, or every `stat` would report the
        // last *reader* instead of the last writer. #2306: a name the payer has no room for is
        // refused, as a full disk refuses one.
        if (!exists || flags & O_TRUNC != 0) && !self.w.file_create(path.clone()) {
            return Ok(ENOSPC);
        }
        let pos = if flags & O_APPEND != 0 {
            self.w.file_len(&path)
        } else {
            0
        };
        let acc = flags & O_ACCMODE;
        let writable = acc == O_WRONLY || acc == O_RDWR;
        Ok(self.alloc_fd(FdEntry::File(Arc::new(Mutex::new(OpenFile {
            path,
            pos,
            writable,
        })))))
    }

    /// `close(fd) -> 0 | -errno`: release any open fd (a file, a pipe end, or a stdio sentinel — a shell
    /// closes and reuses `0`/`1`/`2` freely). An out-of-range / already-closed fd is `-EBADF`.
    fn close(&mut self, args: &[i64]) -> i64 {
        let fd = *args.first().unwrap_or(&-1);
        if fd >= 0 {
            if let Some(slot) = self.p.fds.get_mut(fd as usize) {
                if let Some(entry) = slot.take() {
                    // Closing a memnet listener releases its port — but only if the registry still
                    // points at *this* listener's queue (a stale dup must not evict a later binder).
                    if let FdEntry::NetListener(l) = &entry {
                        if self
                            .w
                            .net_listeners
                            .get(&l.addr.port)
                            .is_some_and(|q| Arc::ptr_eq(q, &l.pending))
                        {
                            self.w.net_listeners.remove(&l.addr.port);
                        }
                    }
                    // #972 — the LAST close of an adopted core pipe end (no other dup holds the
                    // token) tags "release the handle": the shim's `__vm_close` then decrements
                    // the powerbox end-count, firing the EOF/EPIPE wakes. A non-last close is a
                    // plain 0 — the description stays open through its dups (POSIX).
                    if let FdEntry::CorePipe(t) = &entry {
                        if Arc::strong_count(t) == 1 {
                            return PX_TAG_BASE - t.get() as i64;
                        }
                    }
                    return 0;
                }
            }
        }
        EBADF
    }

    /// `lseek(fd, offset, whence) -> new_offset | -errno`: reposition a `File` fd (`SEEK_SET`/`CUR`/`END`).
    /// A negative result or bad whence is `-EINVAL`; a pipe/stdio fd is `-ESPIPE`; an unopened fd `-EBADF`.
    /// Join a relative guest path onto the process's `cwd`, folding `.` and `..`. An absolute path
    /// is returned unchanged. `..` above the root clamps to the root rather than escaping, which is
    /// the confinement-shaped answer as well as POSIX's for `/..`.
    fn join_cwd(&self, path: &str) -> String {
        if path.starts_with('/') {
            return path.to_string();
        }
        let joined = format!("{}/{}", self.p.cwd.trim_end_matches('/'), path);
        let mut out: Vec<&str> = Vec::new();
        for seg in joined.split('/') {
            match seg {
                "" | "." => {}
                ".." => {
                    out.pop();
                }
                s => out.push(s),
            }
        }
        format!("/{}", out.join("/"))
    }

    /// Resolve a guest path against the working directory (#1596) — the **only** way a path becomes
    /// a memfs key.
    ///
    /// Every key is absolute, so this is just [`Self::join_cwd`]. It used to be a *fallback*: take
    /// the path verbatim when it already named something, join against the cwd only when it did not.
    /// That was written to preserve relative keys that seeds had already created, and it left `"g"`
    /// and `"/g"` able to coexist as distinct entries — an anomaly its own doc named, with
    /// "canonicalizing keys at creation is the real answer" as the deferred fix.
    ///
    /// It came due. A path that names **nothing yet** matches neither key, so a create always took
    /// the verbatim branch: `lengc c nimcache/x.x.nif` from cwd `/` wrote `nimcache/x.c`, reported
    /// success, and the 436 KB it had just generated was invisible to anything asking for
    /// `/nimcache/x.c`. A pipeline where one tool writes relative and the next reads absolute — which
    /// is every nimony phase — could not hand a file along.
    ///
    /// The seeds that motivated the fallback are canonical now too ([`Posix::write_file`] roots its
    /// path), so both spellings still reach the same file and the special case is simply gone.
    fn resolve(&self, path: &str) -> String {
        self.join_cwd(path)
    }

    fn lseek(&mut self, args: &[i64]) -> i64 {
        let fd = *args.first().unwrap_or(&-1);
        let offset = *args.get(1).unwrap_or(&0);
        let whence = *args.get(2).unwrap_or(&-1);
        let desc = match self.fd(fd) {
            Some(FdEntry::File(of)) => Arc::clone(of),
            Some(_) => return ESPIPE,
            None => return EBADF,
        };
        let mut of = desc.lock().unwrap_or_else(|e| e.into_inner());
        let size = self.w.file_len(&of.path) as i64;
        let newpos = match whence {
            SEEK_SET => Some(offset),
            SEEK_CUR => (of.pos as i64).checked_add(offset),
            SEEK_END => size.checked_add(offset),
            _ => return EINVAL,
        };
        // Before the start, past what an offset holds, or past what this host can address.
        let Some(pos) = newpos.and_then(|p| usize::try_from(p).ok()) else {
            return EINVAL;
        };
        of.pos = pos;
        pos as i64
    }

    /// `pipe(fds_ptr) -> 0 | -errno`: create an in-personality byte FIFO and store the read and write fds
    /// (`[i32; 2]`, little-endian) at `fds_ptr`. Both ends share one [`PipeBuf`]; the write end is the
    /// higher fd, matching Linux (which allocates the read end first). Non-blocking (see [`PipeBuf`]).
    fn pipe(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let buf: PipeBuf = Arc::new(Mutex::new(HostBuffer::new(self.w.payer())));
        let rfd = self.alloc_fd(FdEntry::PipeRead(Arc::clone(&buf)));
        if rfd < 0 {
            return Ok(rfd);
        }
        let wfd = self.alloc_fd(FdEntry::PipeWrite(buf));
        if wfd < 0 {
            self.p.fds[rfd as usize] = None;
            return Ok(wfd);
        }
        let mut out = Vec::with_capacity(8);
        out.extend_from_slice(&(rfd as i32).to_le_bytes());
        out.extend_from_slice(&(wfd as i32).to_le_bytes());
        mem.write_bytes(ptr, &out).ok_or(Trap::Malformed)?;
        Ok(0)
    }

    /// #797 — `tcgetattr(fd, attr_ptr) -> 0 | -errno`: fill the 32-byte personality termios
    /// (`{lflag, cc[8], vmin, vtime}` as 4 LE i64s) for a terminal fd (stdio, with the terminal
    /// enabled); `-ENOTTY` otherwise.
    fn tcgetattr(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let fd = *args.first().ok_or(Trap::Malformed)?;
        let ptr = *args.get(1).ok_or(Trap::Malformed)? as u64;
        // A dup'd tty fd (bash parks the terminal at fd 255) is the terminal too — the same
        // duplicated-sentinel rule `isatty`/`tcgetpgrp` follow, not a literal 0..=2.
        let is_term = self.fd_is_terminal(fd);
        let Some(t) = self.w.terminal.as_ref().filter(|_| is_term) else {
            return Ok(ENOTTY);
        };
        let mut out = Vec::with_capacity(32);
        out.extend_from_slice(&t.lflag.to_le_bytes());
        out.extend_from_slice(&t.cc);
        out.extend_from_slice(&t.vmin.to_le_bytes());
        out.extend_from_slice(&t.vtime.to_le_bytes());
        mem.write_bytes(ptr, &out).ok_or(Trap::Malformed)?;
        Ok(0)
    }

    /// #797 — `tcsetattr(fd, attr_ptr) -> 0 | -errno`: apply the 32-byte termios immediately
    /// (TCSANOW; drain/flush `when` semantics are a shim concern for now). A line buffered in
    /// canonical mode stays buffered across a switch to raw — it flushes with the next feed.
    fn tcsetattr(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let fd = *args.first().ok_or(Trap::Malformed)?;
        let ptr = *args.get(1).ok_or(Trap::Malformed)? as u64;
        let bytes = mem.read_bytes(ptr, 32).ok_or(Trap::Malformed)?;
        // A dup'd tty fd (bash parks the terminal at fd 255) is the terminal too — the same
        // duplicated-sentinel rule `isatty`/`tcgetpgrp` follow, not a literal 0..=2.
        let is_term = self.fd_is_terminal(fd);
        let Some(t) = self.w.terminal.as_mut().filter(|_| is_term) else {
            return Ok(ENOTTY);
        };
        t.lflag = i64::from_le_bytes(bytes[0..8].try_into().unwrap());
        t.cc.copy_from_slice(&bytes[8..16]);
        t.vmin = i64::from_le_bytes(bytes[16..24].try_into().unwrap());
        t.vtime = i64::from_le_bytes(bytes[24..32].try_into().unwrap());
        Ok(0)
    }

    /// #797 — `tcgetwinsize(fd, ws_ptr) -> 0 | -errno`: `{i32 row; i32 col}` (the `TIOCGWINSZ`
    /// shape); `-ENOTTY` off-terminal. Updated by the embedder's [`Posix::set_winsize`], which
    /// also fires SIGWINCH at the foreground group.
    fn tcgetwinsize(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let fd = *args.first().ok_or(Trap::Malformed)?;
        let ptr = *args.get(1).ok_or(Trap::Malformed)? as u64;
        // A dup'd tty fd (bash parks the terminal at fd 255) is the terminal too — the same
        // duplicated-sentinel rule `isatty`/`tcgetpgrp` follow, not a literal 0..=2.
        let is_term = self.fd_is_terminal(fd);
        let Some(t) = self.w.terminal.as_ref().filter(|_| is_term) else {
            return Ok(ENOTTY);
        };
        let mut out = Vec::with_capacity(8);
        out.extend_from_slice(&t.rows.to_le_bytes());
        out.extend_from_slice(&t.cols.to_le_bytes());
        mem.write_bytes(ptr, &out).ok_or(Trap::Malformed)?;
        Ok(0)
    }

    /// #972 — `pipe_adopt(read_h, write_h, fds_ptr) -> 0 | -errno`: record two guest-minted core
    /// pipe-end handles (`__vm_pipe`'s output) as [`FdEntry::CorePipe`] fds and store
    /// `[read_fd, write_fd]` (`i32`×2, read end first — POSIX order) at `fds_ptr`. Pure
    /// bookkeeping: the handles are numbers to this table (never exercised here — a garbage
    /// handle fails the guest's own later cap-call, not this op). Negative handles are `-EINVAL`.
    fn pipe_adopt(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let rh = *args.first().ok_or(Trap::Malformed)?;
        let wh = *args.get(1).ok_or(Trap::Malformed)?;
        let ptr = *args.get(2).ok_or(Trap::Malformed)? as u64;
        if rh < 0 || wh < 0 || rh > i32::MAX as i64 || wh > i32::MAX as i64 {
            return Ok(EINVAL);
        }
        let rfd = self.alloc_fd(FdEntry::CorePipe(Arc::new(CorePipeToken::new(rh as i32))));
        let wfd = self.alloc_fd(FdEntry::CorePipe(Arc::new(CorePipeToken::new(wh as i32))));
        let mut out = Vec::with_capacity(8);
        out.extend_from_slice(&(rfd as i32).to_le_bytes());
        out.extend_from_slice(&(wfd as i32).to_le_bytes());
        mem.write_bytes(ptr, &out).ok_or(Trap::Malformed)?;
        Ok(0)
    }

    /// `dup2(oldfd, newfd) -> newfd | -errno`: re-point `newfd` at `oldfd`'s object, closing whatever
    /// `newfd` referred to. `dup2(fd, fd)` is a no-op returning `fd` (POSIX). `oldfd` must be open;
    /// `newfd` must be non-negative. This is the redirect primitive (`dup2(pipe_w, 1)` before a spawn).
    fn dup2(&mut self, args: &[i64]) -> i64 {
        let oldfd = *args.first().unwrap_or(&-1);
        let newfd = *args.get(1).unwrap_or(&-1);
        let Some(entry) = self.fd(oldfd) else {
            return EBADF;
        };
        if !(0..FD_MAX as i64).contains(&newfd) {
            return EBADF;
        }
        if oldfd == newfd {
            return newfd;
        }
        let dup = entry.dup_clone();
        let n = newfd as usize;
        if !self.fd_slots(n) {
            return EMFILE;
        }
        self.p.fds[n] = Some(dup);
        newfd
    }

    /// `dup(oldfd) -> fd | -errno`: clone `oldfd` onto the lowest free fd. `oldfd` must be open.
    fn dup(&mut self, args: &[i64]) -> i64 {
        let oldfd = *args.first().unwrap_or(&-1);
        match self.fd(oldfd) {
            Some(entry) => {
                let dup = entry.dup_clone();
                self.alloc_fd(dup)
            }
            None => EBADF,
        }
    }

    /// `fcntl(fd, cmd, arg) -> result | -errno`: `F_DUPFD`/`F_DUPFD_CLOEXEC` clone `fd` onto the lowest
    /// free fd `>= arg`; `F_GETFD`/`F_GETFL` return `0`, `F_SETFD`/`F_SETFL` accept and return `0` (no
    /// exec-in-place here, so `FD_CLOEXEC`/status flags have nothing to gate). `fd` must be open.
    fn fcntl(&mut self, args: &[i64]) -> i64 {
        let fd = *args.first().unwrap_or(&-1);
        let cmd = *args.get(1).unwrap_or(&-1);
        let arg = *args.get(2).unwrap_or(&0);
        let Some(entry) = self.fd(fd) else {
            return EBADF;
        };
        match cmd {
            F_DUPFD | F_DUPFD_CLOEXEC if !(0..FD_MAX as i64).contains(&arg) => EINVAL,
            F_DUPFD | F_DUPFD_CLOEXEC => {
                let dup = entry.dup_clone();
                self.alloc_fd_from(dup, arg as usize)
            }
            F_GETFD | F_GETFL | F_SETFD | F_SETFL => 0,
            _ => EINVAL,
        }
    }

    /// `waitpid(pid, status_ptr, options) -> pid | 0 | -errno`: reap `pid` (or any pending child
    /// when `pid == -1`), writing its wait-encoded status to `status_ptr` when non-null. With
    /// `WNOHANG`, a matching own child that has not exited yet is `0`, as POSIX specifies: pollers
    /// (`osproc.running`, nifmake's job loop) read `-ECHILD` as "no such child" and give up on it.
    /// `-ECHILD` when there is no such child.
    fn waitpid(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let pid = *args.first().ok_or(Trap::Malformed)?;
        let status_ptr = *args.get(1).unwrap_or(&0) as u64;
        // #863 — reap from the process table: [`ProcEntry::Zombie`] entries are reapable here —
        // **exited fork twins and spawned processes**, whose exit hook flipped them Live → Zombie, and
        // a spawn of a host command, which is born one. A still-running twin is `0` under `WNOHANG` and otherwise
        // benches the caller (below) — or parks it in the core's servicer reap, the wait offer, which
        // serves the same twin independently; use one channel per child.
        let is_zombie = |e: Option<&ProcEntry>| matches!(e, Some(ProcEntry::Zombie { .. }));
        // #1080 pipeline rung — reap ownership: `waitpid` reaps only the caller's OWN children (POSIX).
        // The zombie carries the `ppid` it exited with; a wildcard/`-pgid` reap that ignored it would let
        // a bash pipeline stage steal the reap the shell is blocked waiting for (the `echo | cat` wedge).
        let self_pid = self.p.pid;
        let group = named_group(pid);
        let reaped = if pid == -1 {
            self.w
                .procs
                .iter()
                .filter_map(|(p, e)| {
                    matches!(e, ProcEntry::Zombie { ppid, .. } if *ppid == self_pid).then_some(*p)
                })
                .min()
        } else if pid < -1 {
            // #799 — `waitpid(-pgid)`: group-reap the lowest OWN zombie whose pgid (retained on the
            // zombie entry) matches. Non-blocking like `-1` — the park door benches only
            // specific-pid waits this rung.
            self.w
                .procs
                .iter()
                .filter_map(|(p, e)| {
                    matches!(e, ProcEntry::Zombie { pgid, ppid, .. } if group == Some(*pgid) && *ppid == self_pid)
                        .then_some(*p)
                })
                .min()
        } else if is_zombie(self.w.proc_at(pid)) {
            Some(pid as i32)
        } else {
            None
        };
        // #798 slice 2 — `WUNTRACED`/`WCONTINUED`: with no zombie to reap, a freshly-stopped
        // (or freshly-continued) live process matching the pid filter is reportable — once. The
        // entry stays in the table (the process is alive); only the fresh mark clears. Status
        // encodes the Linux wait word: stopped = `sig<<8 | 0x7f`, continued = `0xffff`.
        let opts = *args.get(2).unwrap_or(&0);
        if reaped.is_none() && (opts & (WUNTRACED | WCONTINUED)) != 0 {
            let self_pid = self.p.pid;
            let mut hit: Option<(i32, i32)> = None;
            for (&tpid, e) in self.w.procs.iter() {
                if tpid == self_pid {
                    continue; // never report ourselves
                }
                let ProcEntry::Live(t) = e else { continue };
                // Respect the pid filter: a named pid, `-pgid` (#799 — the live proc's own
                // pgid), or `-1` (any).
                if pid > 0 && pid != tpid as i64 {
                    continue;
                }
                if pid < -1 && group != Some(t.lock().unwrap_or_else(|e| e.into_inner()).pgid) {
                    continue;
                }
                let mut tp = t.lock().unwrap_or_else(|e| e.into_inner());
                if (opts & WUNTRACED) != 0 && tp.stop_fresh {
                    tp.stop_fresh = false;
                    let sig = tp.stopped_sig.unwrap_or(SIGSTOP);
                    hit = Some((tpid, (sig << 8) | 0x7f));
                    break;
                }
                if (opts & WCONTINUED) != 0 && tp.cont_fresh {
                    tp.cont_fresh = false;
                    hit = Some((tpid, 0xffff));
                    break;
                }
            }
            if let Some((tpid, status)) = hit {
                if status_ptr != 0 {
                    mem.write_bytes(status_ptr, &status.to_le_bytes())
                        .ok_or(Trap::Malformed)?;
                }
                return Ok(tpid as i64);
            }
        }
        let Some(p) = reaped else {
            // `WNOHANG` over a matching own child that is still running: `0`, not `-ECHILD` — the
            // child exists, it just has nothing to report yet.
            if (opts & WNOHANG) != 0 {
                let running = self.w.procs.iter().any(|(&tpid, e)| {
                    let ProcEntry::Live(t) = e else { return false };
                    if tpid == self_pid {
                        return false;
                    }
                    let tp = t.lock().unwrap_or_else(|e| e.into_inner());
                    tp.ppid == self_pid
                        && (pid == -1
                            || (pid > 0 && tpid as i64 == pid)
                            || (pid < -1 && group == Some(tp.pgid)))
                });
                if running {
                    return Ok(0);
                }
            }
            // #799 — blocking `waitpid`: nothing to reap and the caller did not opt out
            // (`WNOHANG`) or ask for stop/continue reports (those keep polling this rung).
            // If the target is a specific, Live, core-task twin — exactly the processes the
            // core's twin-completion wake covers — request the bench: the core rewinds this
            // very op and re-runs it against the retired entry when the child exits. The
            // `-ECHILD` below then doubles as the placeholder (parking routes discard it)
            // AND the degraded poll answer (non-parking routes/tiers keep the historical
            // spin — same results, decline-never-diverge).
            // #802 interactive — `WUNTRACED`/`WCONTINUED` no longer disqualify the bench:
            // interactive bash's foreground wait is `waitpid(-1, …, WUNTRACED)` (blocking, to
            // catch ^Z stops). A fresh stop/continue already reported above without reaching
            // here; the bench wakes on the child's EXIT (the twin-completion drain) or its
            // STOP (the `Blocked::Stopped` insert drain), and the re-executed op reports.
            if (opts & WNOHANG) == 0 {
                if let Some(req) = self.p.park_req.clone() {
                    // A process is never its own child, and its `Proc` is the one this op holds.
                    let target: Option<temen_interp::ParkEvent> = if pid > 0 {
                        match self.w.proc_at(pid).filter(|_| pid != self.p.pid as i64) {
                            Some(ProcEntry::Live(t)) => t
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .core_task
                                .then_some(temen_interp::ParkEvent::TaskExit(pid as u64)),
                            _ => None,
                        }
                    } else if pid == -1 {
                        // #802 slice 4 / rung 3 — the **any-child** blocking wait
                        // (`waitpid(-1, …)`, bash's `waitchld`: subshell, command-substitution,
                        // foreground-pipeline, and — with job control — the `WUNTRACED`
                        // foreground wait all ride this): with ≥1 live core-twin child, bench
                        // on the WILDCARD key (`ParkEvent::TaskExitAny`) — every child
                        // transition (exit, stop, continue) wakes it, so a never-exiting
                        // background child cannot absorb the bench while a foreground
                        // sibling's exit goes unnoticed (the failure the old lowest-live-child
                        // approximation had: `cat &` then a foreground command hung the shell
                        // on the stopped cat). Before slice 4, `-ECHILD` came back immediately
                        // and bash raced past its unfinished subshell.
                        let self_pid = self.p.pid;
                        self.w
                            .procs
                            .iter()
                            .any(|(&tpid, e)| {
                                let ProcEntry::Live(t) = e else { return false };
                                if tpid == self_pid {
                                    return false;
                                }
                                let tp = t.lock().unwrap_or_else(|e| e.into_inner());
                                tp.core_task && tp.ppid == self_pid
                            })
                            .then_some(temen_interp::ParkEvent::TaskExitAny)
                    } else {
                        None
                    };
                    if let Some(ev) = target {
                        req(ev);
                    }
                }
            }
            return Ok(ECHILD);
        };
        let status: i32 = match self.w.procs.remove(&p) {
            Some(ProcEntry::Zombie { status: st, .. }) => st,
            _ => unreachable!("reaped pid selected as a zombie above"),
        };
        if status_ptr != 0 {
            mem.write_bytes(status_ptr, &status.to_le_bytes())
                .ok_or(Trap::Malformed)?;
        }
        Ok(p as i64)
    }

    /// `signal(signum, handler) -> prev_handler | -errno`: record `signum`'s disposition (`SIG_DFL`/
    /// `SIG_IGN`/a guest handler pointer) and return the previous (`SIG_DFL` if never set). Out-of-range
    /// `signum` is `-EINVAL`.
    fn signal(&mut self, args: &[i64]) -> i64 {
        let signum = *args.first().unwrap_or(&0);
        let handler = *args.get(1).unwrap_or(&SIG_DFL);
        if !(1..=63).contains(&signum) {
            return EINVAL;
        }
        // #796 default actions — POSIX forbids changing SIGKILL/SIGSTOP's action.
        if signum as i32 == SIGKILL || signum as i32 == SIGSTOP {
            return EINVAL;
        }
        let prev = self
            .p
            .sig_handler
            .insert(signum as i32, handler)
            .unwrap_or(SIG_DFL);
        self.p.arm_signals(); // #796 L2 — a handler installed for an already-pending signal may deliver now
        if handler == SIG_DFL {
            // #796 default actions — a reset to `SIG_DFL` runs a pending signal's action now.
            if let Some(f) = self.p.dispatch_default_actions() {
                self.wake_after.push(f);
            }
        }
        prev
    }

    /// `kill(pid, sig) -> 0 | -errno` — #863 slice 2: **pid-targeted** through the process table.
    /// `pid == 0` or the caller's own pid is the self path (`raise(s)`); any other pid is a table
    /// lookup — a live process gets **its** pending bit set (and its run woken when the signal is
    /// deliverable by **its** dispositions, the depth-agnostic `kill(child_pid, SIGINT)`); a spawn
    /// zombie exists-until-reaped (`0`, signal dropped); an unknown pid is `-ESRCH`. `sig == 0` is
    /// the POSIX existence probe. Negative pids (process groups) are `-EINVAL` (follow-up);
    /// out-of-range `sig` is `-EINVAL`.
    fn kill(&mut self, args: &[i64]) -> i64 {
        let pid = *args.first().unwrap_or(&0);
        let sig = *args.get(1).unwrap_or(&0);
        if !(0..=63).contains(&sig) {
            return EINVAL;
        }
        if pid < 0 {
            // kill(-pgid): the group sweep (#798).
            return named_group(pid).map_or(ESRCH, |g| self.kill_pgroup(g, sig));
        }
        // Self — pid 0 (the pre-table calling convention) or the caller's own pid. Never a table
        // lock: the caller's own `Proc` is already held by this dispatch.
        if pid == 0 || pid == self.p.pid as i64 {
            if sig == 0 {
                return 0; // kill(pid, 0): liveness probe — we exist
            }
            // Through the delivery gate (#798 slice 2): a self-raised SIGTSTP stops US at the
            // next per-op poll — the fire is deferred past this dispatch's locks like any other.
            let was_stopped = self.p.stopped_sig.is_some();
            if let Some(f) = self.p.deliver_signal(sig as i32) {
                self.wake_after.push(f);
            }
            // #802 rung 3 — a stop/continue is a child transition: SIGCHLD our parent.
            if was_stopped != self.p.stopped_sig.is_some() {
                let ppid = self.p.ppid;
                self.notify_parent_chld(ppid);
            }
            return 0;
        }
        // #863 slice 2 — any other pid is a process-table lookup.
        let transitioned: Option<i32> = match self.w.proc_at(pid) {
            Some(ProcEntry::Live(t)) => {
                // Not self (guarded above), so this is a different mutex — World → Proc, the
                // canonical order, serialized against other multi-`Proc` paths by the world lock.
                let mut tp = t.lock().unwrap_or_else(|e| e.into_inner());
                if sig == 0 {
                    return 0; // liveness probe — the target exists
                }
                // The delivery gate (#798 slice 2) decides pending/stop/continue by the TARGET's
                // dispositions; whatever it returns fires only after this dispatch's locks drop
                // ([`Ctx::wake_after`]), never under ours.
                let was_stopped = tp.stopped_sig.is_some();
                if let Some(f) = tp.deliver_signal(sig as i32) {
                    self.wake_after.push(f);
                }
                // #802 rung 3 — target stopped or continued: SIGCHLD its parent (after the
                // target's lock drops — sibling `Proc` locks never nest).
                (was_stopped != tp.stopped_sig.is_some()).then_some(tp.ppid)
            }
            // A zombie exists until reaped (POSIX: kill succeeds) but takes no signal.
            Some(ProcEntry::Zombie { .. }) => return 0,
            None => return ESRCH,
        };
        if let Some(ppid) = transitioned {
            self.notify_parent_chld(ppid);
        }
        0
    }

    /// `kill(-pgid, sig)` (#798) — the **process-group sweep**: raise `sig` on every live table
    /// process in group `pgid`, the caller included (POSIX: the whole group, sender too when it is
    /// a member). One deferred wake per deliverable member ([`Ctx::wake_after`]). `-ESRCH` when the
    /// group has no live member; a zombie member is skipped (it takes no signal); `sig == 0` probes
    /// group existence.
    fn kill_pgroup(&mut self, pgid: i32, sig: i64) -> i64 {
        let mut any = false;
        // #802 rung 3 — members the sweep stopped or continued: their parents get SIGCHLD
        // after the iteration (never while a member's `Proc` is held — sibling locks don't nest).
        let mut transitioned: Vec<i32> = Vec::new();
        // Self first (no table lock — this dispatch already holds our `Proc`).
        if self.p.pgid == pgid {
            any = true;
            if sig != 0 {
                let was_stopped = self.p.stopped_sig.is_some();
                if let Some(f) = self.p.deliver_signal(sig as i32) {
                    self.wake_after.push(f);
                }
                if was_stopped != self.p.stopped_sig.is_some() {
                    transitioned.push(self.p.ppid);
                }
            }
        }
        let self_pid = self.p.pid;
        for (&pid, entry) in self.w.procs.iter() {
            if pid == self_pid {
                continue; // handled above (and never a second lock on our own Proc)
            }
            let ProcEntry::Live(t) = entry else {
                continue; // a zombie exists but takes no signal
            };
            let mut tp = t.lock().unwrap_or_else(|e| e.into_inner());
            if tp.pgid != pgid {
                continue;
            }
            any = true;
            if sig != 0 {
                let was_stopped = tp.stopped_sig.is_some();
                if let Some(f) = tp.deliver_signal(sig as i32) {
                    self.wake_after.push(f);
                }
                if was_stopped != tp.stopped_sig.is_some() {
                    transitioned.push(tp.ppid);
                }
            }
        }
        for ppid in transitioned {
            self.notify_parent_chld(ppid);
        }
        if any {
            0
        } else {
            ESRCH
        }
    }

    /// [`OP_SETPGID`] — `setpgid(pid, pgid)`: move `pid` (`0` = self) into group `pgid` (`0` =
    /// `pid`'s own id). The caller's own move happens on its held `Proc`; any other target must be
    /// a live table process. `-EINVAL` on a negative `pgid`, `-ESRCH` on an unknown/zombie pid.
    fn setpgid(&mut self, args: &[i64]) -> i64 {
        let pid = *args.first().unwrap_or(&0);
        // A group is named by a pid, an `i32`: one past that is as invalid as a negative one.
        let pgid = i32::try_from(*args.get(1).unwrap_or(&0)).unwrap_or(-1);
        if pgid < 0 || pid < 0 {
            return EINVAL;
        }
        if pid == 0 || pid == self.p.pid as i64 {
            self.p.pgid = if pgid == 0 { self.p.pid } else { pgid };
            return 0;
        }
        match self.w.proc_at(pid) {
            Some(ProcEntry::Live(t)) => {
                let mut tp = t.lock().unwrap_or_else(|e| e.into_inner());
                tp.pgid = if pgid == 0 { tp.pid } else { pgid };
                0
            }
            _ => ESRCH,
        }
    }

    /// [`OP_GETPGID`] — `getpgid(pid)`: `pid`'s (`0` = self) process group, from the table.
    fn getpgid(&mut self, args: &[i64]) -> i64 {
        let pid = *args.first().unwrap_or(&0);
        if pid == 0 || pid == self.p.pid as i64 {
            return self.p.pgid as i64;
        }
        match self.w.proc_at(pid) {
            Some(ProcEntry::Live(t)) => t.lock().unwrap_or_else(|e| e.into_inner()).pgid as i64,
            _ => ESRCH,
        }
    }

    /// Is fd a handle on the proto-terminal (the captured stdio — the pty stand-in until #797)?
    fn fd_is_terminal(&mut self, fd: i64) -> bool {
        matches!(
            self.fd(fd),
            Some(FdEntry::Stdin | FdEntry::Stdout | FdEntry::Stderr)
        )
    }

    /// [`OP_TCGETPGRP`] — `tcgetpgrp(fd)`: the terminal's foreground process group. `-ENOTTY` off
    /// the proto-terminal.
    fn tcgetpgrp(&mut self, args: &[i64]) -> i64 {
        let fd = *args.first().unwrap_or(&0);
        if !self.fd_is_terminal(fd) {
            return ENOTTY;
        }
        self.w.fg_pgid as i64
    }

    /// [`OP_ISATTY`] — `isatty(fd) -> 1 | 0`: the same proto-terminal test the `tc*` ops gate on
    /// (`fd_is_terminal`), answered as C's boolean instead of `-ENOTTY`. Bash's interactive-mode
    /// probe (#800).
    fn isatty(&mut self, args: &[i64]) -> i64 {
        let fd = *args.first().unwrap_or(&0);
        i64::from(self.fd_is_terminal(fd))
    }

    /// [`OP_TTYNAME`] — `ttyname_r(fd, buf, buflen) -> 0 | -errno`: write the proto-terminal's name
    /// (`/dev/tty\0`) to `buf` when `fd` is the terminal (the same duplicated-sentinel test `isatty`
    /// gates on), `-ENOTTY` off it, `-ERANGE` when `buf` is too small for the name + NUL. The
    /// `isatty` companion — unlike the old shim fake (`/dev/tty` for any fd), this is honest for a
    /// non-terminal fd.
    fn ttyname(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let fd = *args.first().ok_or(Trap::Malformed)?;
        let ptr = *args.get(1).ok_or(Trap::Malformed)? as u64;
        let buflen = (*args.get(2).ok_or(Trap::Malformed)?).max(0) as u64;
        if !self.fd_is_terminal(fd) {
            return Ok(ENOTTY);
        }
        let name = b"/dev/tty\0"; // 9 bytes incl. the NUL
        if buflen < name.len() as u64 {
            return Ok(ERANGE);
        }
        mem.write_bytes(ptr, name).ok_or(Trap::Malformed)?;
        Ok(0)
    }

    /// [`OP_FORK`] (#799) — request the return-twice clone through the caller-request door and
    /// return the no-door placeholder; see [`OP_FORK`] for the full contract. Policy lives in the
    /// fork factory (table registration, inherited signal state/pgid/`ppid`) — this op only asks.
    fn fork_request(&mut self) -> i64 {
        // #2345 — the twin's entry would pass the table's bound, which zombies hold until reaped.
        if self.w.procs.len() >= PID_MAX {
            return EAGAIN;
        }
        if let Some(req) = self.p.park_req.clone() {
            req(temen_interp::ParkEvent::ForkSelf);
        }
        ENOSYS
    }

    /// [`OP_TCSETPGRP`] — `tcsetpgrp(fd, pgid)`: make `pgid` the foreground group. `-ENOTTY` off
    /// the proto-terminal, `-EINVAL` non-positive, `-EPERM` when no live process (the caller
    /// included) is in the group — a foreground nobody occupies is a stuck terminal.
    fn tcsetpgrp(&mut self, args: &[i64]) -> i64 {
        let fd = *args.first().unwrap_or(&0);
        let pgid = *args.get(1).unwrap_or(&0);
        if !self.fd_is_terminal(fd) {
            return ENOTTY;
        }
        if pgid <= 0 {
            return EINVAL;
        }
        let self_pid = self.p.pid;
        let occupied = self.p.pgid as i64 == pgid
            || self.w.procs.iter().any(|(&pid, e)| {
                pid != self_pid
                    && matches!(e, ProcEntry::Live(t)
                        if t.lock().unwrap_or_else(|x| x.into_inner()).pgid as i64 == pgid)
            });
        if !occupied {
            return EPERM;
        }
        self.w.fg_pgid = pgid as i32;
        0
    }

    /// #798 — the **background-terminal doorbell**: a process outside the foreground group
    /// touching the proto-terminal raises `sig` (`SIGTTOU` on write, `SIGTTIN` on read) pending on
    /// ITSELF and arms — the L0 approximation of POSIX's stop-the-background-job (real
    /// stop/continue is #798 slice 2; until then the I/O proceeds and the doorbell tells a
    /// job-control-aware guest what happened).
    fn tty_background_check(&mut self, sig: i32) {
        if self.p.pgid != self.w.fg_pgid {
            // #1198 — a background WRITE to a real (termios) terminal only stops when its `TOSTOP`
            // lflag is set (POSIX). bash leaves TOSTOP off by default, so `cmd &` output must proceed.
            // Before the cooperative engine enforced stops this was invisible (a SIGTTOU-"stopped"
            // writer kept running under the missing per-op stop poll); now that a stopped domain is
            // really benched at its syscall boundary, an unconditional SIGTTOU stop would freeze every
            // writing `cmd &` (`seq 3 &` stalls after its first line). Gated on a termios terminal being
            // present: the proto-terminal (fg_pgid only, no termios — the native fork/fixture tests) has
            // no TOSTOP and keeps its L0 doorbell. A background READ (SIGTTIN) is never gated — it
            // always stops.
            if sig == SIGTTOU
                && self
                    .w
                    .terminal
                    .as_ref()
                    .is_some_and(|t| t.lflag & TOSTOP == 0)
            {
                return;
            }
            // #798 slice 2 — through the delivery gate: default disposition now really STOPS the
            // background job (the doorbell became the POSIX action); ignored proceeds silently
            // (POSIX: an ignored TTOU write goes through); caught pends. The stop fires after
            // this dispatch's locks drop, so the current I/O completes first — close enough to
            // the letter (POSIX stops before the I/O) and honest about it.
            let was_stopped = self.p.stopped_sig.is_some();
            if let Some(f) = self.p.deliver_signal(sig) {
                self.wake_after.push(f);
            }
            // #802 rung 3 — the stop is a child transition: SIGCHLD the parent (POSIX), so an
            // interactive shell's handler (bash's `waitchld`) learns a background job stopped
            // for tty access before the user types `fg` (which only SIGCONTs a job it knows
            // is stopped).
            if !was_stopped && self.p.stopped_sig.is_some() {
                let ppid = self.p.ppid;
                self.notify_parent_chld(ppid);
            }
        }
    }

    /// #802 rung 3 — a child of `ppid` just transitioned (stopped, continued, or exited): raise
    /// `SIGCHLD` in the parent through its delivery gate (POSIX), deferring the fire like any
    /// other delivery ([`Ctx::wake_after`]). A parent without a handler discards it at generation
    /// (`SIGCHLD` is default-ignore); the shell that installs one (interactive bash) gets its
    /// `waitchld` run and keeps its job table live. Self-delivery when the signaler IS the
    /// parent (`fg`'s own `killpg(SIGCONT)`); an absent or dead parent is a no-op.
    fn notify_parent_chld(&mut self, ppid: i32) {
        if ppid == self.p.pid {
            self.p.reap_wake = true; // #1171 — one-shot reap re-check edge for the coop sweep
            if let Some(f) = self.p.deliver_signal(SIGCHLD) {
                self.wake_after.push(f);
            }
            // #1171 — a child's stop/continue transition must wake a parent blocked in
            // `waitpid(WUNTRACED/WCONTINUED)`, independent of whether the parent has async SIGCHLD
            // delivery armed (bash installs no sigaltstack, so its SIGCHLD is poll-only — the async
            // `deliver_signal` wake above returns `None`, and a foreground job stopped on a parked
            // read never enters the core stop-park that would drain the reap waiters). #1213 — fire
            // the parent's clean re-scan (NOT the EINTR `wake`) so its blocked `waitpid` re-runs and
            // reports the fresh stop/continue without spuriously interrupting a plain `waitpid(pid,0)`
            // reap (an uncaught SIGCHLD must not raise -EINTR — POSIX).
            if let Some(w) = self.p.chld_wake.clone() {
                self.wake_after.push(w);
            }
            if let Some(ctl) = self.p.rt_ctl.clone() {
                let cw = self.p.chld_waitable;
                self.wake_after.push(Arc::new(move || {
                    ctl.notify_object_all(cw, temen_kernel::WakeReason::Ready);
                }));
            }
            return;
        }
        if let Some(ProcEntry::Live(t)) = self.w.procs.get(&ppid) {
            let mut tp = t.lock().unwrap_or_else(|e| e.into_inner());
            tp.reap_wake = true; // #1171 — one-shot reap re-check edge for the coop sweep
            if let Some(f) = tp.deliver_signal(SIGCHLD) {
                self.wake_after.push(f);
            }
            if let Some(w) = tp.chld_wake.clone() {
                self.wake_after.push(w);
            }
            if let Some(ctl) = tp.rt_ctl.clone() {
                let cw = tp.chld_waitable;
                self.wake_after.push(Arc::new(move || {
                    ctl.notify_object_all(cw, temen_kernel::WakeReason::Ready);
                }));
            }
        }
    }

    /// `sigaltstack(sp, size) -> 0` (#796 L2): register the guest's dedicated signal-handler stack (the
    /// data-SP an async handler runs on). `sp == 0` turns async delivery off (poll-only). `size` is
    /// advisory. Registering a stack may make already-pending caught signals deliverable, so re-arm.
    fn sigaltstack(&mut self, args: &[i64]) -> i64 {
        let sp = *args.first().unwrap_or(&0);
        self.p.sig_stack_base = sp.max(0) as u64;
        self.p.arm_signals();
        0
    }

    /// `sigcheck(_) -> handler | 0`: the L0 doorbell poll. Clear and return the handler pointer of the
    /// lowest-numbered pending **caught and unblocked** signal (`handler > SIG_IGN`); pending **ignored**
    /// (`SIG_IGN`) and **default** (`SIG_DFL`) signals are cleared and skipped (L0 does not deliver default
    /// actions). A pending **blocked** signal (`sig_mask`, #796) is **held** — neither delivered nor cleared
    /// — until `sigprocmask` unblocks it. `0` when nothing is deliverable — so the guest runs
    /// `((void(*)(void))handler)()` at its safe point.
    fn sigcheck(&mut self) -> i64 {
        // #798 slice 2 — a stopped process delivers nothing until continued (POSIX; also makes
        // the stop deterministic — see [`SignalDoor::take_deliverable`]).
        if self.p.stopped_sig.is_some() {
            return 0;
        }
        loop {
            let deliverable = self.p.sig_pending & !self.p.sig_mask;
            if deliverable == 0 {
                return 0; // nothing pending, or all pending signals are blocked (held)
            }
            let s = deliverable.trailing_zeros() as i32;
            self.p.sig_pending &= !(1u64 << s);
            let handler = self.p.sig_handler.get(&s).copied().unwrap_or(SIG_DFL);
            if handler > SIG_IGN {
                return handler;
            }
            // SIG_DFL / SIG_IGN: dropped in L0, keep scanning for a caught, unblocked one.
        }
    }

    /// `sigprocmask(how, set, oldset) -> 0 | -errno` (#796): examine/change the blocked-signal set. Writes
    /// the current mask to `oldset` first (when non-null), then applies `set` per `how`. `SIGKILL`/`SIGSTOP`
    /// are silently kept unblocked ([`UNMASKABLE`]). A bad `how` (with a non-null `set`) is `-EINVAL`. The
    /// mask is a `u64` `sigset_t` read/written as 8 little-endian bytes.
    fn sigprocmask(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let how = *args.first().unwrap_or(&0);
        let set_ptr = *args.get(1).unwrap_or(&0) as u64;
        let oldset_ptr = *args.get(2).unwrap_or(&0) as u64;
        let mem = mem.ok_or(Trap::Malformed)?;
        if oldset_ptr != 0 {
            mem.write_bytes(oldset_ptr, &self.p.sig_mask.to_le_bytes())
                .ok_or(Trap::Malformed)?;
        }
        if set_ptr != 0 {
            let bytes = mem.read_bytes(set_ptr, 8).ok_or(Trap::Malformed)?;
            let set = u64::from_le_bytes(bytes.try_into().map_err(|_| Trap::Malformed)?);
            let new = match how {
                SIG_BLOCK => self.p.sig_mask | set,
                SIG_UNBLOCK => self.p.sig_mask & !set,
                SIG_SETMASK => set,
                _ => return Ok(EINVAL),
            };
            self.p.sig_mask = new & !UNMASKABLE; // SIGKILL/SIGSTOP can never be blocked
            self.p.arm_signals(); // #796 L2 — unblocking may free a held signal for async delivery
                                  // #796 default actions — unblocking a held fatal signal runs its
                                  // action now (deferred-fire discipline, like every kill).
            if let Some(f) = self.p.dispatch_default_actions() {
                self.wake_after.push(f);
            }
        }
        Ok(0)
    }

    /// `sigaction(signum, act, oldact) -> 0 | -errno` (#796): the richer `signal`. Records `signum`'s
    /// disposition (`sa_handler`) plus its `sa_mask`/`sa_flags`, writing the previous action to `oldact`
    /// first (when non-null). The `struct sigaction` ABI is 24 bytes: `sa_handler` (i64@0), `sa_mask`
    /// (u64@8), `sa_flags` (i64@16). Out-of-range `signum` is `-EINVAL`. (The poll model does not yet
    /// auto-block `sa_mask` while the handler runs, nor honor `SA_RESTART` — those land with L2/L1.)
    fn sigaction(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let signum = *args.first().unwrap_or(&0);
        let act_ptr = *args.get(1).unwrap_or(&0) as u64;
        let oldact_ptr = *args.get(2).unwrap_or(&0) as u64;
        if !(1..=63).contains(&signum) {
            return Ok(EINVAL);
        }
        let s = signum as i32;
        // #796 default actions — POSIX forbids changing SIGKILL/SIGSTOP's action (probing with a
        // null `act` is allowed).
        if act_ptr != 0 && (s == SIGKILL || s == SIGSTOP) {
            return Ok(EINVAL);
        }
        let mem = mem.ok_or(Trap::Malformed)?;
        if oldact_ptr != 0 {
            let mut buf = [0u8; 24];
            let h = self.p.sig_handler.get(&s).copied().unwrap_or(SIG_DFL);
            let m = self.p.sig_action_mask.get(&s).copied().unwrap_or(0);
            let f = self.p.sig_action_flags.get(&s).copied().unwrap_or(0);
            buf[0..8].copy_from_slice(&h.to_le_bytes());
            buf[8..16].copy_from_slice(&m.to_le_bytes());
            buf[16..24].copy_from_slice(&f.to_le_bytes());
            mem.write_bytes(oldact_ptr, &buf).ok_or(Trap::Malformed)?;
        }
        if act_ptr != 0 {
            let b = mem.read_bytes(act_ptr, 24).ok_or(Trap::Malformed)?;
            let handler = i64::from_le_bytes(b[0..8].try_into().map_err(|_| Trap::Malformed)?);
            let mask = u64::from_le_bytes(b[8..16].try_into().map_err(|_| Trap::Malformed)?);
            let flags = i64::from_le_bytes(b[16..24].try_into().map_err(|_| Trap::Malformed)?);
            self.p.sig_handler.insert(s, handler);
            self.p.sig_action_mask.insert(s, mask);
            self.p.sig_action_flags.insert(s, flags);
            self.p.arm_signals(); // #796 L2 — a handler for an already-pending signal may deliver now
            if handler == SIG_DFL {
                // #796 default actions — resetting a pending signal's disposition to `SIG_DFL`
                // runs its default action now (deferred-fire discipline).
                if let Some(f) = self.p.dispatch_default_actions() {
                    self.wake_after.push(f);
                }
            }
        }
        Ok(0)
    }

    /// `unlink(path_ptr, path_len) -> 0 | -errno`: remove a memfs file. Already-open fds keep their
    /// (now-detached) contents via the file map only until closed — POSIX unlink-while-open nuance is a
    /// follow-up; here a removed path simply reads as absent to a fresh `open`. Missing file is `-ENOENT`.
    fn unlink(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let plen = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let bytes = mem.read_bytes(ptr, plen).ok_or(Trap::Malformed)?;
        let Ok(path) = String::from_utf8(bytes) else {
            return Ok(EINVAL);
        };
        let path = self.resolve(&path);
        Ok(if self.w.file_remove(&path).is_some() {
            0
        } else {
            ENOENT
        })
    }

    /// `mkdir(path, plen, mode) -> 0 | -errno`: record an explicit empty directory. `mode` is ignored.
    /// `-EEXIST` if the path is already a file or directory; `-ENOENT` if the parent isn't a directory
    /// (`create_dir`, not `create_dir_all` — the std layer creates parents itself); `-EINVAL` for a
    /// non-UTF-8 path.
    fn mkdir(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let plen = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let bytes = mem.read_bytes(ptr, plen).ok_or(Trap::Malformed)?;
        let Ok(path) = String::from_utf8(bytes) else {
            return Ok(EINVAL);
        };
        let path = self.resolve(&path);
        let norm = path.trim_end_matches('/').to_string();
        if norm.is_empty() {
            return Ok(EEXIST); // the root always exists
        }
        if self.w.files.contains_key(&norm) || self.is_dir(&norm) {
            return Ok(EEXIST);
        }
        let parent = match norm.rfind('/') {
            Some(0) | None => "/",
            Some(i) => &norm[..i],
        };
        if !self.is_dir(parent) {
            return Ok(ENOENT);
        }
        if !self.w.table(&norm) {
            return Ok(ENOSPC); // #2306 — no room for the name
        }
        self.w.explicit_dirs.insert(norm);
        Ok(0)
    }

    /// `rmdir(path, plen) -> 0 | -errno`: remove an empty directory. `-ENOTDIR` if it's a file, `-ENOENT`
    /// if it isn't a directory, `-ENOTEMPTY` if it still has children (an implicit dir always does),
    /// `-EINVAL` for the root or a non-UTF-8 path.
    fn rmdir(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let plen = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let bytes = mem.read_bytes(ptr, plen).ok_or(Trap::Malformed)?;
        let Ok(path) = String::from_utf8(bytes) else {
            return Ok(EINVAL);
        };
        let path = self.resolve(&path);
        let norm = path.trim_end_matches('/').to_string();
        if norm.is_empty() {
            return Ok(EINVAL); // cannot remove the root
        }
        if self.w.files.contains_key(&norm) {
            return Ok(ENOTDIR);
        }
        if !self.is_dir(&norm) {
            return Ok(ENOENT);
        }
        if !self.dir_children(&norm).is_empty() {
            return Ok(ENOTEMPTY);
        }
        if self.w.explicit_dirs.remove(&norm) {
            self.w.untable(&norm);
        }
        Ok(0)
    }

    /// `rename(old, olen, new, nlen) -> 0 | -errno`: move a file key (overwriting any existing target
    /// file) or a directory (re-keying every file and explicit subdir under it). `-ENOENT` if `old`
    /// doesn't exist; `-EINVAL` for a non-UTF-8 path.
    fn rename(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let old_ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let old_len = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let new_ptr = *args.get(2).ok_or(Trap::Malformed)? as u64;
        let new_len = (*args.get(3).ok_or(Trap::Malformed)?).max(0) as u64;
        let old_bytes = mem.read_bytes(old_ptr, old_len).ok_or(Trap::Malformed)?;
        let new_bytes = mem.read_bytes(new_ptr, new_len).ok_or(Trap::Malformed)?;
        let (Ok(old), Ok(new)) = (String::from_utf8(old_bytes), String::from_utf8(new_bytes))
        else {
            return Ok(EINVAL);
        };
        let old_n = self.resolve(old.trim_end_matches('/'));
        let new_n = self.resolve(new.trim_end_matches('/'));
        // File fast path: move the bytes, shadowing any explicit dir marker at the destination.
        // #2306 — the entry is charged for its new name, all of it or none: a longer name costs
        // more, and a file or marker the rename replaces hands back its own entry.
        if self.w.files.contains_key(&old_n) {
            let come = TABLE_ENTRY + new_n.len() as u64;
            let replaced = (new_n != old_n && self.w.files.contains_key(&new_n)) as u64
                + self.w.explicit_dirs.contains(&new_n) as u64;
            let gone = TABLE_ENTRY + old_n.len() as u64 + replaced * come;
            if come > gone && !self.w.grow_tables(come - gone) {
                return Ok(ENOSPC);
            }
            let v = self.w.files.remove(&old_n).expect("checked above");
            self.w.files.insert(new_n.clone(), v);
            self.w.explicit_dirs.remove(&new_n);
            let names = self
                .w
                .tables
                .bytes()
                .saturating_sub(gone.saturating_sub(come));
            self.w.tables.resize(names);
            return Ok(0);
        }
        // Directory: re-key every file and explicit subdir under `old_n`, plus the marker itself.
        if self.is_dir(&old_n) {
            let op = format!("{old_n}/");
            let np = format!("{new_n}/");
            let moved: Vec<String> = self
                .w
                .files
                .keys()
                .filter(|k| k.starts_with(&op))
                .cloned()
                .collect();
            let dirs: Vec<String> = self
                .w
                .explicit_dirs
                .iter()
                .filter(|d| d.as_str() == old_n || d.starts_with(&op))
                .cloned()
                .collect();
            // #2306 — charged first for every name growing by the difference, then settled to what
            // the names cost once moved.
            let longer = new_n.len().saturating_sub(old_n.len()) * (moved.len() + dirs.len());
            if !self.w.grow_tables(longer as u64) {
                return Ok(ENOSPC);
            }
            for k in moved {
                let v = self.w.files.remove(&k).unwrap();
                self.w.files.insert(format!("{np}{}", &k[op.len()..]), v);
            }
            for d in dirs {
                self.w.explicit_dirs.remove(&d);
                let nd = if d == old_n {
                    new_n.clone()
                } else {
                    format!("{np}{}", &d[op.len()..])
                };
                self.w.explicit_dirs.insert(nd);
            }
            let names = self.w.tables_cost();
            self.w.tables.resize(names);
            return Ok(0);
        }
        Ok(ENOENT)
    }

    // ---- net ops (POSIX.md §5a) — the `net` capability's dispatch targets ----------------------

    /// The next free ephemeral port (49152..), skipping bound listeners; wraps within the range.
    fn net_alloc_ephemeral(&mut self) -> Option<u16> {
        // #2306 — `None` once listeners hold every port of the range, rather than circling it.
        (49152..=u16::MAX).find_map(|_| {
            let p = self.w.net_next_port;
            self.w.net_next_port = if p == u16::MAX { 49152 } else { p + 1 };
            (!self.w.net_listeners.contains_key(&p)).then_some(p)
        })
    }

    /// Write an address blob to the caller's out-buffer when one was supplied (`out != 0`); a buffer
    /// too small for the blob is `-ERANGE` (returned as `Err(errno)` for the caller to surface).
    fn net_write_addr(
        mem: &mut dyn GuestMem,
        out: u64,
        cap: u64,
        addr: &NetAddr,
    ) -> Result<Result<(), i64>, Trap> {
        if out == 0 {
            return Ok(Ok(()));
        }
        let enc = addr.encode();
        if enc.len() as u64 > cap {
            return Ok(Err(ERANGE));
        }
        mem.write_bytes(out, &enc).ok_or(Trap::Malformed)?;
        Ok(Ok(()))
    }

    /// `connect(addr, alen, laddr_out, cap) -> fd | -errno`: loopback → a memnet pair pushed onto the
    /// target listener's pending queue (`-ECONNREFUSED` if no listener holds the port); beyond
    /// loopback → the embedder's [`NetDelegate`] or `-ECONNREFUSED` (fail closed). Writes the
    /// connection's local address into `laddr_out`.
    fn net_connect(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let alen = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let out = *args.get(2).unwrap_or(&0) as u64;
        let cap = (*args.get(3).unwrap_or(&0)).max(0) as u64;
        let blob = mem.read_bytes(ptr, alen).ok_or(Trap::Malformed)?;
        let Some(dst) = NetAddr::parse(&blob) else {
            return Ok(EINVAL);
        };
        if dst.is_loopback() {
            let Some(q) = self.w.net_listeners.get(&dst.port).map(Arc::clone) else {
                return Ok(ECONNREFUSED);
            };
            // #2306 — a listener's backlog is bounded, as Linux's is.
            if q.lock().unwrap_or_else(|e| e.into_inner()).len() >= SOMAXCONN {
                return Ok(ECONNREFUSED);
            }
            let Some(port) = self.net_alloc_ephemeral() else {
                return Ok(EAGAIN);
            };
            let (client, server) = mem_pair(NetAddr::loopback(port), dst, self.w.payer());
            if let Err(e) = Self::net_write_addr(mem, out, cap, &client.local)? {
                return Ok(e);
            }
            let fd = self.alloc_fd(FdEntry::NetSock(client));
            if fd >= 0 {
                q.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push_back(server);
            }
            return Ok(fd);
        }
        let Some(d) = self.w.net_delegate.as_mut() else {
            return Ok(ECONNREFUSED);
        };
        match d.connect(&dst) {
            Ok(stream) => {
                // The delegate owns the real endpoint; synthesize an unspecified local address.
                let local = NetAddr {
                    v6: dst.v6,
                    port: 0,
                    addr: [0; 16],
                };
                if let Err(e) = Self::net_write_addr(mem, out, cap, &local)? {
                    return Ok(e);
                }
                Ok(self.alloc_fd(FdEntry::NetStream(Arc::new(Mutex::new(stream)))))
            }
            Err(e) => Ok(if e < 0 { e } else { ECONNREFUSED }),
        }
    }

    /// `bind(addr, alen, bound_out, cap) -> listener_fd | -errno`: bind+listen folded. Loopback only
    /// in this slice (`-EACCES` beyond — the delegate-granted real-listener path is the noted
    /// follow-up); `:0` assigns an ephemeral port; a held port is `-EADDRINUSE`. Writes the actual
    /// bound address (so the guest learns its ephemeral port).
    fn net_bind(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let alen = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let out = *args.get(2).unwrap_or(&0) as u64;
        let cap = (*args.get(3).unwrap_or(&0)).max(0) as u64;
        let blob = mem.read_bytes(ptr, alen).ok_or(Trap::Malformed)?;
        let Some(req) = NetAddr::parse(&blob) else {
            return Ok(EINVAL);
        };
        if !req.is_loopback() {
            return Ok(EACCES);
        }
        let port = if req.port == 0 {
            match self.net_alloc_ephemeral() {
                Some(port) => port,
                None => return Ok(EADDRINUSE),
            }
        } else if self.w.net_listeners.contains_key(&req.port) {
            return Ok(EADDRINUSE);
        } else {
            req.port
        };
        let bound = NetAddr { port, ..req };
        if let Err(e) = Self::net_write_addr(mem, out, cap, &bound)? {
            return Ok(e);
        }
        let pending = Arc::new(Mutex::new(VecDeque::new()));
        let fd = self.alloc_fd(FdEntry::NetListener(MemListener {
            addr: bound,
            pending: Arc::clone(&pending),
        }));
        if fd >= 0 {
            self.w.net_listeners.insert(port, pending);
        }
        Ok(fd)
    }

    /// `accept(fd, peer_out, cap) -> fd | -EAGAIN | -errno`: pop the next pending memnet connection
    /// off the listener's queue (`-EAGAIN` when none — a cooperative guest cannot block on itself),
    /// writing the peer's address.
    fn net_accept(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let fd = *args.first().ok_or(Trap::Malformed)?;
        let out = *args.get(1).unwrap_or(&0) as u64;
        let cap = (*args.get(2).unwrap_or(&0)).max(0) as u64;
        let q = match self.fd(fd) {
            Some(FdEntry::NetListener(l)) => Arc::clone(&l.pending),
            Some(_) => return Ok(ENOTSOCK),
            None => return Ok(EBADF),
        };
        if !self.fd_room() {
            return Ok(EMFILE); // the connection stays queued, as Linux leaves it
        }
        let Some(sock) = q.lock().unwrap_or_else(|e| e.into_inner()).pop_front() else {
            return Ok(EAGAIN);
        };
        if let Err(e) = Self::net_write_addr(mem, out, cap, &sock.peer)? {
            return Ok(e);
        }
        Ok(self.alloc_fd(FdEntry::NetSock(sock)))
    }

    /// `shutdown(fd, how) -> 0 | -errno` (`0` read / `1` write / `2` both, the Linux values): a
    /// write-shutdown flips the peer's empty reads to EOF; a read-shutdown makes our own reads
    /// return `0`. A delegate stream forwards to the embedder.
    fn net_shutdown(&mut self, args: &[i64]) -> i64 {
        let fd = *args.first().unwrap_or(&-1);
        let how = *args.get(1).unwrap_or(&2);
        match self.fd(fd) {
            Some(FdEntry::NetSock(s)) => {
                let s = s.clone();
                if how == 0 || how == 2 {
                    s.read_shut.store(true, Ordering::Release);
                }
                if how == 1 || how == 2 {
                    s.write_token.closed.store(true, Ordering::Release);
                }
                0
            }
            Some(FdEntry::NetStream(d)) => {
                let d = Arc::clone(d);
                let r = d.lock().unwrap_or_else(|e| e.into_inner()).shutdown(how);
                r
            }
            Some(_) => ENOTSOCK,
            None => EBADF,
        }
    }

    /// `resolve(name, nlen, out, cap) -> nbytes | -errno`: `localhost` → the v4 loopback; anything
    /// else → the delegate or `-ENOENT` (fail closed). Writes the address blobs back-to-back when
    /// they fit; the total byte length is returned either way (size-then-fetch, like `getenv_r`).
    fn net_resolve(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let nlen = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let out = *args.get(2).unwrap_or(&0) as u64;
        let cap = (*args.get(3).unwrap_or(&0)).max(0) as u64;
        let bytes = mem.read_bytes(ptr, nlen).ok_or(Trap::Malformed)?;
        let Ok(name) = String::from_utf8(bytes) else {
            return Ok(EINVAL);
        };
        let addrs: Vec<NetAddr> = if name == "localhost" {
            vec![NetAddr::loopback(0)]
        } else {
            match self.w.net_delegate.as_mut() {
                Some(d) => match d.resolve(&name) {
                    Ok(v) => v,
                    Err(e) => return Ok(if e < 0 { e } else { ENOENT }),
                },
                None => return Ok(ENOENT),
            }
        };
        let blob: Vec<u8> = addrs.iter().flat_map(NetAddr::encode).collect();
        if out != 0 && blob.len() as u64 <= cap {
            mem.write_bytes(out, &blob).ok_or(Trap::Malformed)?;
        }
        Ok(blob.len() as i64)
    }

    /// The immediate child **names** of directory `path` in the flat memfs — the distinct first
    /// component of every file key under `path` (deduped, sorted for determinism). A file key exactly
    /// one level below yields its basename; a key deeper below yields the intervening subdir name
    /// (so a directory appears once even with many files under it). `"/"` lists top-level components.
    fn dir_children(&self, path: &str) -> Vec<String> {
        // Normalize to the prefix every child key starts with: `path` + "/" (just "/" for the root).
        let prefix = if path == "/" {
            "/".to_string()
        } else {
            format!("{}/", path.trim_end_matches('/'))
        };
        // Immediate child names come from two sources: file keys under `prefix`, and explicitly-created
        // empty directories under `prefix` (`mkdir`). Both contribute the first path component after
        // `prefix`.
        let mut names: Vec<String> = self
            .w
            .files
            .keys()
            .chain(self.w.explicit_dirs.iter())
            .filter_map(|k| k.strip_prefix(&prefix))
            .filter(|rest| !rest.is_empty())
            .map(|rest| rest.split('/').next().unwrap_or(rest).to_string())
            .collect();
        names.sort();
        names.dedup();
        names
    }

    /// True if `path` names a directory in the flat memfs: the root `"/"`, an explicitly-created empty
    /// directory, or any path that is a proper prefix of some file key (i.e. has at least one child).
    /// Not a file key itself.
    fn is_dir(&self, path: &str) -> bool {
        let norm = path.trim_end_matches('/');
        norm.is_empty()
            || self.w.explicit_dirs.contains(norm)
            || !self.dir_children(path).is_empty()
    }

    /// What a memfs path stats as: `(st_mode, st_size, st_mtim.tv_sec)`, or `None` for a path that
    /// is neither a file key nor a directory (`-ENOENT` to every caller). A file key is `S_IFREG`
    /// with its byte length and its write-clock tick; a directory (a prefix of some key, or `"/"`)
    /// is `S_IFDIR` size 0 at tick 0 — the memfs has no directory entries of its own to date.
    ///
    /// The **one** place a path becomes a stat result, whatever layout the caller wants it in —
    /// [`Self::stat`] writes it as the short Temen-private struct, [`Self::statp`] as the declared
    /// Linux one. `path` must already be [`Self::resolve`]d.
    fn stat_of_path(&self, path: &str) -> Option<(i64, i64, i64)> {
        if let Some(f) = self.w.files.get(path) {
            // #801 — a registered executable carries the exec bits; a plain file does not.
            let perms = if self.w.executables.contains(path) {
                0o755
            } else {
                0o644
            };
            Some((S_IFREG | perms, f.bytes.len() as i64, f.mtime))
        } else if self.is_dir(path) {
            Some((S_IFDIR | 0o755, 0, 0))
        } else {
            None
        }
    }

    /// `stat(path_ptr, path_len, statbuf_ptr) -> 0 | -errno`: fill the caller's `struct stat`
    /// (`{ i64 st_mode; i64 st_size; }`, 16 bytes) for a memfs path. A file key is `S_IFREG` with its
    /// byte length; a directory (a prefix of some key, or `"/"`) is `S_IFDIR` size 0; anything else is
    /// `-ENOENT`. A non-UTF-8 path is `-EINVAL`.
    fn stat(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let plen = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let buf = *args.get(2).ok_or(Trap::Malformed)? as u64;
        let bytes = mem.read_bytes(ptr, plen).ok_or(Trap::Malformed)?;
        let Ok(path) = String::from_utf8(bytes) else {
            return Ok(EINVAL);
        };
        let path = self.resolve(&path);
        let Some((mode, size, _mtime)) = self.stat_of_path(&path) else {
            return Ok(ENOENT);
        };
        let mut out = Vec::with_capacity(16);
        out.extend_from_slice(&mode.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        mem.write_bytes(buf, &out).ok_or(Trap::Malformed)?;
        Ok(0)
    }

    /// `fstat(fd, buf) -> 0 | -errno`: fill a Linux/amd64 `struct stat` for an open fd.
    ///
    /// Only `st_mode`, `st_size` and `st_mtim` are populated; the rest of the 144 bytes are zeroed.
    /// That is what the callers on this route read, and a zero is honest for fields a flat memfs
    /// has no answer for — an invented inode would be a plausible-looking lie of exactly the kind
    /// #1595 was. `st_mtim` is not invented: it is the memfs's own write order ([`World::fs_clock`]).
    ///
    /// A non-file fd (a pipe, a socket, stdio) stats as a FIFO with size 0 rather than failing:
    /// `fstat` on a pipe is legal POSIX. An unknown fd is `EBADF`.
    fn fstat(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let fd = *args.first().ok_or(Trap::Malformed)?;
        let buf = (*args.get(1).ok_or(Trap::Malformed)?) as u64;
        let (mode, size, mtime) = match self.fd(fd) {
            Some(FdEntry::File(of)) => {
                let path = {
                    let of = of.lock().unwrap_or_else(|e| e.into_inner());
                    of.path.clone()
                };
                // Same answer as the by-path entry, from the same place: an fd names a memfs key.
                match self.stat_of_path(&path) {
                    Some(t) => t,
                    None => (S_IFREG | 0o644, 0, 0),
                }
            }
            Some(_) => (S_IFIFO | 0o600, 0, 0),
            None => return Ok(EBADF),
        };
        write_linux_stat(mem, buf, mode, size, mtime)?;
        Ok(0)
    }

    /// `statp(path_ptr, path_len, buf) -> 0 | -errno`: [`Self::stat`]'s answer in [`Self::fstat`]'s
    /// layout — the by-path stat a C caller that declares its own `Stat` needs (see [`OP_STATP`]).
    ///
    /// Same resolution, same layout writer, different entry: no second notion of what a path stats
    /// as, and no second copy of the Linux offsets.
    fn statp(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let plen = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let buf = (*args.get(2).ok_or(Trap::Malformed)?) as u64;
        let bytes = mem.read_bytes(ptr, plen).ok_or(Trap::Malformed)?;
        let Ok(path) = String::from_utf8(bytes) else {
            return Ok(EINVAL);
        };
        let path = self.resolve(&path);
        let Some((mode, size, mtime)) = self.stat_of_path(&path) else {
            return Ok(ENOENT);
        };
        write_linux_stat(mem, buf, mode, size, mtime)?;
        Ok(0)
    }

    /// `opendir(path_ptr, path_len) -> dir | -errno`: snapshot a directory's immediate children and
    /// return a `DIR*`-analog handle for `readdir`/`closedir`. A regular file is `-ENOTDIR`; a path
    /// with no children that isn't the root is `-ENOENT`; a non-UTF-8 path is `-EINVAL`.
    fn opendir(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let plen = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let bytes = mem.read_bytes(ptr, plen).ok_or(Trap::Malformed)?;
        let Ok(path) = String::from_utf8(bytes) else {
            return Ok(EINVAL);
        };
        let path = self.resolve(&path);
        if self.w.files.contains_key(&path) {
            return Ok(ENOTDIR);
        }
        if !self.is_dir(&path) {
            return Ok(ENOENT);
        }
        let entries = self.dir_children(&path);
        // #2306 — the snapshot is charged until it is closed.
        let mut held = HostCharge::new(self.w.payer());
        if !held.resize(TABLE_ENTRY + names_cost(&entries)) {
            return Ok(ENOSPC);
        }
        let stream = DirStream {
            entries,
            pos: 0,
            held,
        };
        let idx = match self.p.dirs.iter().position(Option::is_none) {
            Some(i) => {
                self.p.dirs[i] = Some(stream);
                i
            }
            None => {
                self.p.dirs.push(Some(stream));
                self.p.dirs.len() - 1
            }
        };
        Ok(idx as i64)
    }

    /// `readdir(dir, name_ptr, name_cap) -> namelen | 0 | -errno`: write the next entry's name
    /// (NUL-terminated, C's `dirent.d_name` convention) into the caller's buffer and advance. Returns
    /// the name length (excluding the NUL) on success, `0` at end of stream, `-EBADF` for a stale
    /// handle, `-ERANGE` if the name + NUL won't fit `name_cap`.
    fn readdir(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let dir = *args.first().ok_or(Trap::Malformed)?;
        let name_ptr = *args.get(1).ok_or(Trap::Malformed)? as u64;
        let cap = (*args.get(2).ok_or(Trap::Malformed)?).max(0) as u64;
        let Some(stream) = usize::try_from(dir)
            .ok()
            .and_then(|i| self.p.dirs.get_mut(i)?.as_mut())
        else {
            return Ok(EBADF);
        };
        let Some(name) = stream.entries.get(stream.pos) else {
            return Ok(0); // end of stream
        };
        let mut bytes = name.clone().into_bytes();
        let namelen = bytes.len() as i64;
        bytes.push(0); // NUL
        if bytes.len() as u64 > cap {
            return Ok(ERANGE);
        }
        stream.pos += 1;
        mem.write_bytes(name_ptr, &bytes).ok_or(Trap::Malformed)?;
        Ok(namelen)
    }

    /// `closedir(dir) -> 0 | -errno`: release a directory stream. A stale handle is `-EBADF`.
    fn closedir(&mut self, args: &[i64]) -> i64 {
        let dir = *args.first().unwrap_or(&-1);
        if let Some(slot @ Some(_)) = usize::try_from(dir)
            .ok()
            .and_then(|i| self.p.dirs.get_mut(i))
        {
            *slot = None;
            0
        } else {
            EBADF
        }
    }

    /// `argv(i, buf, cap) -> len | -errno`: write argument `i` (NUL-terminated) into the caller's
    /// buffer and return its length (excluding the NUL). An out-of-range index is `-EINVAL`; a name
    /// that won't fit `cap` is `-ERANGE`. (`argc` is a fieldless op: `self.p.args.len()`.)
    fn argv(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let i = *args.first().ok_or(Trap::Malformed)?;
        let buf = *args.get(1).ok_or(Trap::Malformed)? as u64;
        let cap = (*args.get(2).ok_or(Trap::Malformed)?).max(0) as u64;
        let Some(arg) = usize::try_from(i).ok().and_then(|i| self.p.args.get(i)) else {
            return Ok(EINVAL);
        };
        let mut bytes = arg.clone().into_bytes();
        let len = bytes.len() as i64;
        bytes.push(0);
        if bytes.len() as u64 > cap {
            return Ok(ERANGE);
        }
        mem.write_bytes(buf, &bytes).ok_or(Trap::Malformed)?;
        Ok(len)
    }

    /// `exec_lookup(name_ptr, name_len) -> module_handle | -1`: resolve a command name against the PATH
    /// registry (STAGE1.md §5). Returns the granted `Module` handle (a small non-negative i32) or `-1`
    /// when the name is absent — the shell's "command not found". A non-UTF-8 name is likewise `-1` (an
    /// unfindable command, not a trap).
    fn exec_lookup(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let len = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let bytes = mem.read_bytes(ptr, len).ok_or(Trap::Malformed)?;
        let Ok(name) = std::str::from_utf8(&bytes) else {
            return Ok(-1);
        };
        // A host command has no module to spawn: to this route it is not there.
        let h = match self.w.commands.iter().find(|(n, _)| n == name) {
            Some((_, Command::Module { handle, .. })) => *handle as i64,
            _ => -1,
        };
        Ok(h)
    }

    /// #801 — `exec_resolve(path_ptr, path_len) -> module_handle | -errno`: resolve a filesystem
    /// path to its registered executable's pre-granted `Module` handle. A memfs file that is not
    /// a registered executable is `-EACCES` (no exec bit); an absent path is `-ENOENT`; a
    /// non-UTF-8 path is `-EINVAL`. The errno split is what the guest `execvp` PATH walk keys on
    /// (POSIX: remember an EACCES, keep searching on ENOENT).
    fn exec_resolve(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let len = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let bytes = mem.read_bytes(ptr, len).ok_or(Trap::Malformed)?;
        let Ok(path) = String::from_utf8(bytes) else {
            return Ok(EINVAL);
        };
        Ok(match self.resolve_exec_path(&path) {
            Ok((ExecTarget::Command(h) | ExecTarget::IrModule(_, Some(h)), _)) => h as i64,
            // A built program has no handle to report: a guest that drives `__vm_exec_module`
            // itself promotes it through its own `ModuleLoader` (`from_bytes`). No exec follows
            // this answer, so the re-base the resolve stashed goes too.
            // Nor has a host command or pre-compiled runtime executable, which only an `execve` runs.
            Ok((
                ExecTarget::Image(_)
                | ExecTarget::Host(_)
                | ExecTarget::Compiled(_)
                | ExecTarget::IrModule(_, None),
                _,
            )) => {
                self.p.pending_exec_heap = None;
                EACCES
            }
            Err(e) => e,
        })
    }

    /// #1609 — the **path → registered command** policy, shared by [`OP_EXEC_RESOLVE`] (which
    /// reports it to a guest that will then drive `__vm_exec_module` itself) and [`OP_EXECVE`]
    /// (which goes on to request the image-replace). One registry walk, one errno split, one heap
    /// re-base stash: a second copy would be a second place for "what may a guest become?" to
    /// drift, and that question is the whole confinement story of exec.
    ///
    /// `Ok((target, window_log2))`: a registered executable, or (#763) a memfs file holding a
    /// runnable module's encoding — a program the process built, which the engine promotes through
    /// the process's `ModuleLoader` at the exec (PROCESS.md: `cc x.c && ./a.out`), refusing it
    /// `-EACCES` for a process without one. `Err(-EACCES)` for any other memfs file (no exec bit),
    /// `Err(-ENOENT)` for anything else. Both are found as every file op finds a file: `path`
    /// resolved against the cwd.
    fn resolve_exec_path(&mut self, path: &str) -> Result<(ExecTarget, u8), i64> {
        let file = self.resolve(path);
        let registered = self
            .w
            .commands
            .iter()
            .find(|(n, _)| *n == file && self.w.executables.contains(&file));
        let found = if let Some((_, command)) = registered {
            match command {
                Command::Module { handle, win_log2 } => (ExecTarget::Command(*handle), *win_log2),
                Command::Compiled { engine, win_log2 } => {
                    (ExecTarget::Compiled(engine.clone()), *win_log2)
                }
                Command::IrModule {
                    module,
                    win_log2,
                    host_handle,
                } => (
                    ExecTarget::IrModule(Arc::clone(module), *host_handle),
                    *win_log2,
                ),
                // No image, so no heap to re-base.
                Command::Host(run) => return Ok((ExecTarget::Host(Arc::clone(run)), 0)),
            }
        } else if let Some(f) = self.w.files.get(&file) {
            let wl = temen_encode::module_window_log2(&f.bytes).ok_or(EACCES)?;
            (ExecTarget::Image(f.bytes[..].into()), wl)
        } else {
            return Err(ENOENT);
        };
        // Stash the command's heap re-base for the exec this resolve precedes (consumed by the
        // exec-remap hook on commit; overwritten by any later resolve, so a PATH walk's misses and
        // a refused exec never leave a stale re-base behind).
        if found.1 > 0 {
            let end = 1u64 << found.1.min(63);
            self.p.pending_exec_heap = Some((end / 4 * 3, end));
        } else {
            self.p.pending_exec_heap = None;
        }
        Ok(found)
    }

    /// [`OP_WAIT4`] — `wait4(pid, status, options, rusage)`: [`Self::waitpid`] with the syscall's
    /// fourth argument, which must be NULL (see [`OP_WAIT4`] for why a non-NULL one is refused
    /// rather than ignored).
    fn wait4(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        if *args.get(3).unwrap_or(&0) != 0 {
            return Ok(EINVAL);
        }
        self.waitpid(&args[..3.min(args.len())], mem)
    }

    /// [`OP_EXECVE`] — `execve(path, argv, envp)`: become the program at `path`.
    ///
    /// Policy here, mechanism in the core: resolve and stage ([`Self::stage_exec`]), then fire
    /// [`temen_interp::ParkEvent::ExecSelf`] — which lands on the same `build_exec_req` the
    /// `CAP_SELF_EXEC` route uses, so there is one image-replace, not two.
    ///
    /// On success this **never returns** (the image-replace destroys the continuation); the
    /// `-ENOSYS` below is the no-door placeholder, the `fork` precedent.
    fn execve(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        // #1768 — no engine to serve the image-replace (no caller-request door): refuse up front,
        // before anything is resolved, staged or written. POSIX: a failed `execve` returns to an
        // unchanged caller.
        let Some(req) = self.p.park_req.clone() else {
            return Ok(ENOSYS);
        };
        let path_ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let argv_ptr = *args.get(1).ok_or(Trap::Malformed)? as u64;
        let envp_ptr = *args.get(2).ok_or(Trap::Malformed)? as u64;
        let path = match read_guest_path(mem, path_ptr) {
            Ok(p) => p,
            Err(e) => return Ok(e),
        };
        match self.stage_exec(&path, argv_ptr, envp_ptr, mem) {
            Err(e) => Ok(e),
            // A host command runs here, to completion, and the process exits with its status: what
            // an image-replace with the command would come to, with no image to replace.
            Ok(Staged::Host(run, argv)) => Err(Trap::Exit(run(&argv, &mut ProcessFiles(self)))),
            Ok(Staged::Compiled(_) | Staged::IrModule(_, None)) => Ok(ENOSYS),
            Ok(Staged::IrModule(_, Some(h))) => {
                req(temen_interp::ParkEvent::ExecSelf {
                    cmd: temen_interp::ExecCmd::Granted(h),
                });
                Ok(ENOSYS)
            }
            Ok(Staged::Image(cmd)) => {
                req(temen_interp::ParkEvent::ExecSelf { cmd });
                Ok(ENOSYS)
            }
        }
    }

    /// The exec that becomes the program at `path`, **staged** on this process (its argv, its
    /// image, its heap re-base) for the engine to collect when it commits: [`OP_EXECVE`]'s own, and
    /// the one a [`OP_PSPAWN`] child starts with. Resolves the path ([`Self::resolve_exec_path`]),
    /// bound-walks the two C pointer arrays, checks the window fit, and packs argv/envp into the
    /// powerbox args blob. A host command is not staged: it is the caller's to run.
    ///
    /// Nothing is staged on a refusal, and the refusals are the per-call ones, all checked before
    /// anything is written: an unregistered path, a command too big for this window, an argument
    /// list that overflows the args region.
    fn stage_exec(
        &mut self,
        path: &str,
        argv_ptr: u64,
        envp_ptr: u64,
        mem: &dyn GuestMem,
    ) -> Result<Staged, i64> {
        self.p.pending_exec_image = None;
        let (target, cmd_wl) = self.resolve_exec_path(path)?;
        if let ExecTarget::Host(run) = target {
            let argv = read_guest_cstr_vec(mem, argv_ptr).ok_or(EFAULT)?;
            return Ok(Staged::Host(run, lossy_strings(&argv)));
        }
        // The window ceiling, checked and refused rather than truncated: the image runs in a window
        // of its declared memory inside THIS window's reservation (#2332), so a command declaring
        // more memory than that cannot run. `window_size` is the bound `exec_image` admits against.
        let win = mem.window_size();
        if cmd_wl > 0 && (win == 0 || cmd_wl >= 64 || (1u64 << cmd_wl) > win) {
            return Err(E2BIG);
        }
        let (Some(argv), Some(envp)) = (
            read_guest_cstr_vec(mem, argv_ptr),
            read_guest_cstr_vec(mem, envp_ptr),
        ) else {
            return Err(EFAULT);
        };
        // #801 exec ABI: the powerbox args blob, from its one definition — what a chibicc crt and a
        // nimony `_start` both parse (#1668: the latter is exec'd too now, so a second hand-packed
        // copy of the layout here would be a second answer to "what does `_start` read?").
        let blob = {
            let a: Vec<&[u8]> = argv.iter().map(|v| v.as_slice()).collect();
            let e: Vec<&[u8]> = envp.iter().map(|v| v.as_slice()).collect();
            temen_ir::write_args_blob(&a, &e)
        };
        let base = temen_ir::module_args_base();
        if base + blob.len() as u64 > temen_ir::module_args_end() {
            return Err(E2BIG);
        }
        // POSIX: `execve` **replaces the argument vector**. The packed blob above is what a C crt
        // reads, but the personality keeps its own vector too — what [`OP_ARGC`]/[`OP_ARGV`]
        // answer — and leaving it alone means the new image is told the *previous* program's
        // arguments. `demos/posix_libc/exec.c`'s route cannot fix this (the personality never sees
        // the argv there); this op is the one route that knows, so it updates it. The shell demo
        // found this immediately: `sh -c "<cmd>"` reads its flag through `argv`, saw nimsem's
        // `--define:…` instead of `-c`, and silently fell through to its stdin read-eval loop.
        //
        // Lossy, deliberately: `p.args` is `String` and POSIX argv is bytes. The byte-exact form
        // is the packed blob a crt reads; this vector is the personality's view, and a replacement
        // character in a non-UTF-8 argument is better than refusing an otherwise valid exec.
        //
        // The **environment is not** replaced, matching this personality's established exec
        // semantics (`c_execve_runs_a_px_linked_command` pins env crossing an `envp = NULL` exec):
        // the env is process state the image-replace carries, like the fd table and the cwd.
        //
        // #1768 — both are STAGED, not applied: the engine collects them when it commits the
        // image-replace ([`SignalDoor::exec_commit`]), so an exec the engine refuses leaves the
        // caller's args region and argv exactly as they were.
        // #2373 — what is staged is charged as it is staged: `-ENOMEM` when the payer has no room.
        let staged = Some((blob, lossy_strings(&argv)));
        let was = staged_cost(self.p.pending_exec.as_ref());
        if !self.p.retable(was, staged_cost(staged.as_ref())) {
            return Err(ENOMEM);
        }
        self.p.pending_exec = staged;
        Ok(match target {
            ExecTarget::Command(h) => Staged::Image(temen_interp::ExecCmd::Granted(h)),
            ExecTarget::Compiled(eng) => Staged::Compiled(eng),
            ExecTarget::IrModule(m, h) => Staged::IrModule(m, h),
            ExecTarget::Image(bytes) => {
                self.p.pending_exec_image = Some(bytes);
                Staged::Image(temen_interp::ExecCmd::Staged)
            }
            ExecTarget::Host(_) => unreachable!("returned above"),
        })
    }

    /// [`OP_PSPAWN`] — `pspawn(req)`: stage the new process and ask the engine to start it.
    ///
    /// The new process is staged whole, as the spawn defines it: this process's fork
    /// ([`Proc::fork`], what a child inherits), the file actions applied to it by the ops they
    /// name, and the exec it starts with staged on it ([`Self::stage_exec`], against the working
    /// directory the actions leave). The engine mints the process and hands it the staged state
    /// ([`SignalDoor::spawn_commit`]), so this process is untouched whatever happens next.
    fn pspawn(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let Some(req) = self.p.park_req.clone() else {
            return Ok(ENOSYS);
        };
        // #2345 — as `fork`: no room in the table for the new process's entry.
        if self.w.procs.len() >= PID_MAX {
            return Ok(EAGAIN);
        }
        let at = *args.first().ok_or(Trap::Malformed)? as u64;
        let Some(&[path_ptr, argv_ptr, envp_ptr, acts_ptr, nacts]) =
            read_guest_words(mem, at, 5).as_deref()
        else {
            return Ok(EFAULT);
        };
        if nacts > PSPAWN_MAX_ACTIONS {
            return Ok(EINVAL);
        }
        let Some(acts) = read_guest_words(mem, acts_ptr, nacts * 4) else {
            return Ok(EFAULT);
        };
        let path = match read_guest_path(mem, path_ptr) {
            Ok(p) => p,
            Err(e) => return Ok(e),
        };
        let Some(mut child) = self.p.fork() else {
            return Ok(EAGAIN);
        };
        let mut cx = Ctx {
            w: &mut *self.w,
            p: &mut child,
            wake_after: Vec::new(),
        };
        for a in acts.chunks_exact(4) {
            let (fd, arg) = (a[1] as i64, a[2] as i64);
            match a[0] {
                PSPAWN_CLOSE => {
                    cx.close(&[fd]);
                }
                PSPAWN_DUP2 => {
                    let r = cx.dup2(&[fd, arg]);
                    if r < 0 {
                        return Ok(r);
                    }
                }
                PSPAWN_CHDIR => match read_guest_path(mem, a[3]) {
                    Ok(dir) => {
                        let cwd = cx.join_cwd(&dir);
                        if !cx.p.chdir(cwd) {
                            return Ok(ENOMEM);
                        }
                    }
                    Err(e) => return Ok(e),
                },
                _ => return Ok(EINVAL),
            }
        }
        let staged = match cx.stage_exec(&path, argv_ptr, envp_ptr, mem) {
            Ok(s) => s,
            Err(e) => return Ok(e),
        };
        match staged {
            // A host command runs to completion now, over the files the new process sees, as it
            // would inside that process's `execve`; the process is then a zombie with its status.
            Staged::Host(run, argv) => {
                let status = run(&argv, &mut ProcessFiles(&mut cx));
                let pgid = child.pgid;
                let pid = self.w.mint_pid();
                self.w.procs.insert(
                    pid,
                    ProcEntry::Zombie {
                        status: (status & 0xff) << 8,
                        pgid,
                        ppid: self.p.pid,
                    },
                );
                let _ = self.p.deliver_signal(SIGCHLD);
                Ok(pid as i64)
            }
            Staged::Compiled(_) | Staged::IrModule(_, None) => Ok(ENOSYS),
            Staged::IrModule(_, Some(h)) => {
                self.p.pending_spawn = Some(Box::new(child));
                req(temen_interp::ParkEvent::SpawnSelf {
                    cmd: temen_interp::ExecCmd::Granted(h),
                });
                Ok(ENOSYS)
            }
            Staged::Image(cmd) => {
                self.p.pending_spawn = Some(Box::new(child));
                req(temen_interp::ParkEvent::SpawnSelf { cmd });
                Ok(ENOSYS)
            }
        }
    }

    /// `exec_win(module_handle) -> size_log2 | -1`: the declared window of the registered command with
    /// this handle, so the shell carves its spawn to match (§14: carve == declared memory). `-1` when
    /// the handle is not a registered command.
    fn exec_win(&mut self, args: &[i64]) -> Result<i64, Trap> {
        let handle = *args.first().ok_or(Trap::Malformed)? as i32;
        let wl = self
            .w
            .commands
            .iter()
            .find_map(|(_, c)| match c {
                Command::Module {
                    handle: h,
                    win_log2,
                } if *h == handle => Some(*win_log2 as i64),
                Command::IrModule {
                    host_handle: Some(h),
                    win_log2,
                    ..
                } if *h == handle => Some(*win_log2 as i64),
                _ => None,
            })
            .unwrap_or(-1);
        Ok(wl)
    }

    /// `exec_stdin(ptr, len) -> stream_handle`: push the guest bytes `[ptr, len)` — the input the shell
    /// drained for a filter command — into the read-only pipe FIFO and return its read-end handle
    /// ([`Posix::set_exec_stdin`]), which the shell re-grants to the child as `"stdin"`. Returns `-1`
    /// when no input pipe was wired (a shell built without filter support). The FIFO is drained by the
    /// child's `read`s (empty ⇒ EOF); it is empty on entry because the previous, synchronous spawn ran
    /// its child to completion.
    fn exec_stdin(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let Some(fifo) = self.w.exec_stdin_fifo.clone() else {
            return Ok(-1);
        };
        let mem = mem.ok_or(Trap::Malformed)?;
        let ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let len = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let bytes = mem.read_bytes(ptr, len).ok_or(Trap::Malformed)?;
        let mut q = fifo.lock().unwrap_or_else(|e| e.into_inner());
        q.clear(); // defensively drop any residue from an aborted prior filter
        q.extend(bytes);
        Ok(self.w.exec_stdin_handle as i64)
    }

    /// Allocate the lowest free fd for `entry`, extending the table if needed.
    fn alloc_fd(&mut self, entry: FdEntry) -> i64 {
        self.alloc_fd_from(entry, 0)
    }

    /// Allocate the lowest free fd `>= min` for `entry` (the `F_DUPFD`/`dup2` "at or above" contract),
    /// extending the table if needed: `-EMFILE` when every fd from `min` below [`FD_MAX`] is taken.
    fn alloc_fd_from(&mut self, entry: FdEntry, min: usize) -> i64 {
        let Some(i) = self.free_fd(min) else {
            return EMFILE;
        };
        if !self.fd_slots(i) {
            return EMFILE;
        }
        self.p.fds[i] = Some(entry);
        i as i64
    }

    /// #2373 — make the descriptor table reach slot `i`, charging each slot it adds: `false`, adding
    /// none, when the payer has no room.
    fn fd_slots(&mut self, i: usize) -> bool {
        let more = (i + 1).saturating_sub(self.p.fds.len()) as u64;
        if more > 0 && !self.p.grow_tables(more * TABLE_ENTRY) {
            return false;
        }
        if self.p.fds.len() <= i {
            self.p.fds.resize_with(i + 1, || None);
        }
        true
    }

    /// Whether a descriptor is free for an op that makes something before it takes one: #2373 — its
    /// slot charged first, so a refusal comes before the op has made anything.
    fn fd_room(&mut self) -> bool {
        self.free_fd(0).is_some_and(|i| self.fd_slots(i))
    }

    /// The lowest free fd `>= min` below [`FD_MAX`], if there is one (#2306).
    fn free_fd(&self, min: usize) -> Option<usize> {
        (min..FD_MAX).find(|&i| self.p.fds.get(i).is_none_or(Option::is_none))
    }

    /// Write `data` into fd `fd`'s memfs file at its offset (extending with zeros if the offset is
    /// past the end), advancing the offset. Returns the count, or `-EBADF` for a non-file / read-only fd.
    fn file_write(&mut self, fd: usize, data: &[u8]) -> i64 {
        let desc = match self.p.fds.get(fd).and_then(|s| s.as_ref()) {
            Some(FdEntry::File(of)) => Arc::clone(of),
            _ => return EBADF,
        };
        let mut of = desc.lock().unwrap_or_else(|e| e.into_inner());
        if !of.writable {
            return EBADF;
        }
        // #2306 — a file the personality's payer has no room to grow refuses the write, as a full
        // disk would; so does a name it would recreate.
        let Some(file) = self.w.file_mut(&of.path) else {
            return ENOSPC;
        };
        if !file.write_at(of.pos as u64, data) {
            return ENOSPC;
        }
        of.pos += data.len();
        data.len() as i64
    }

    /// Read up to `len` bytes from fd `fd`'s memfs file at its offset, advancing it. `Err(-EBADF)` for
    /// a non-file fd.
    fn file_read(&mut self, fd: usize, len: usize) -> Result<Vec<u8>, i64> {
        let desc = match self.p.fds.get(fd).and_then(|s| s.as_ref()) {
            Some(FdEntry::File(of)) => Arc::clone(of),
            _ => return Err(EBADF),
        };
        let mut of = desc.lock().unwrap_or_else(|e| e.into_inner());
        let pos = of.pos;
        let file = self
            .w
            .files
            .get(&of.path)
            .map(|f| &f.bytes[..])
            .unwrap_or(&[]);
        let n = len.min(file.len().saturating_sub(pos));
        let chunk = file.get(pos..pos + n).unwrap_or_default().to_vec();
        of.pos = pos + n;
        Ok(chunk)
    }

    /// `malloc(size) -> ptr | 0`: an `ALIGN`-aligned window offset from the heap arena. First-fit
    /// **reuse** of a freed block (split if larger), else **bump** from the high-water mark. `0` (the
    /// C `NULL`) when neither can satisfy the request within `heap_end` — the anti-bomb bound.
    fn malloc(&mut self, args: &[i64]) -> i64 {
        // Round the request up to `ALIGN`; a zero-size request still yields a unique non-null cell.
        let want = ((*args.first().unwrap_or(&0)).max(0) as u64)
            .max(1)
            .div_ceil(ALIGN)
            * ALIGN;
        // First-fit over the free list: reuse the first block that fits, splitting off any remainder.
        // #2373 — a split adds a record, charged first: `NULL` when the payer has no room for it.
        if let Some(i) = self.p.free_list.iter().position(|&(_, sz)| sz >= want) {
            let (off, sz) = self.p.free_list[i];
            if sz > want && !self.p.grow_tables(TABLE_ENTRY) {
                return 0;
            }
            self.p.free_list.swap_remove(i);
            if sz > want {
                self.p.free_list.push((off + want, sz - want));
            }
            self.p.allocated.insert(off, want);
            return off as i64;
        }
        // Bump a fresh block from the high-water mark and record it as a live allocation, its record
        // charged first (#2373).
        if !self.p.grow_tables(TABLE_ENTRY) {
            return 0;
        }
        match self.arena_bump(want) {
            Some(ptr) => {
                self.p.allocated.insert(ptr, want);
                ptr as i64
            }
            None => {
                self.p.shrink_tables(TABLE_ENTRY);
                0 // out of heap → NULL
            }
        }
    }

    /// Bump `n` (already `ALIGN`-aligned) bytes off the heap high-water mark, returning the aligned
    /// start offset, or `None` if it would pass `heap_end`. The low-level arena primitive `malloc` and
    /// the `getenv` string cache both grow from — it advances `heap_next` but does **not** record an
    /// `allocated` entry (the caller decides whether the block is `free`-able).
    fn arena_bump(&mut self, n: u64) -> Option<u64> {
        let ptr = (self.p.heap_next + (ALIGN - 1)) & !(ALIGN - 1);
        match ptr.checked_add(n) {
            Some(end) if end <= self.p.heap_end => {
                self.p.heap_next = end;
                Some(ptr)
            }
            _ => None,
        }
    }

    /// `getcwd(buf, size) -> buf | 0`: copy the current directory (NUL-terminated, C `getcwd`'s
    /// contract) into the caller's window buffer; return `buf` on success, `-ERANGE` if the path plus
    /// its NUL won't fit `size`. `size == 0` with any path is `-EINVAL` (POSIX).
    fn getcwd(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let buf = *args.first().ok_or(Trap::Malformed)? as u64;
        let size = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        if size == 0 {
            return Ok(EINVAL);
        }
        let mut bytes = self.p.cwd.clone().into_bytes();
        bytes.push(0); // NUL terminator
        if bytes.len() as u64 > size {
            return Ok(ERANGE);
        }
        mem.write_bytes(buf, &bytes).ok_or(Trap::Malformed)?;
        Ok(buf as i64)
    }

    /// `chdir(path, len) -> 0 | -errno`: set the working directory. The memfs is flat, so any UTF-8
    /// path is accepted as-is (no existence check — a follow-up, POSIX.md §6); a non-UTF-8 path is
    /// `-EINVAL`.
    fn chdir(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let plen = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let bytes = mem.read_bytes(ptr, plen).ok_or(Trap::Malformed)?;
        let Ok(path) = String::from_utf8(bytes) else {
            return Ok(EINVAL);
        };
        let cwd = self.join_cwd(&path);
        Ok(if self.p.chdir(cwd) { 0 } else { ENOMEM })
    }

    /// `getenv(name, len) -> ptr | 0`: look up an environment variable and return a **stable** window
    /// pointer to a NUL-terminated copy of its value (C `getenv`'s `char*` into libc storage), or `0`
    /// (C `NULL`) if unset. The copy is materialized in the arena once and cached (`env_ptrs`), so a
    /// repeated lookup returns the same pointer; `0` (out of heap) if the arena can't hold it. A
    /// non-UTF-8 name is treated as unset (`0`).
    fn getenv(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let ptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let nlen = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let bytes = mem.read_bytes(ptr, nlen).ok_or(Trap::Malformed)?;
        let Ok(name) = String::from_utf8(bytes) else {
            return Ok(0); // a name we can't represent can't be set
        };
        if let Some(&cached) = self.p.env_ptrs.get(&name) {
            return Ok(cached as i64);
        }
        let Some(value) = self.p.env.vars.get(&name).cloned() else {
            return Ok(0); // unset → NULL
        };
        let mut vb = value.into_bytes();
        vb.push(0); // NUL terminator
                    // #2373 — the cache's entry is charged first: with no room for it the copy is not made, as
                    // with no room in the arena.
        let entry = TABLE_ENTRY + name.len() as u64;
        if !self.p.grow_tables(entry) {
            return Ok(0);
        }
        let Some(dst) = self.arena_bump(vb.len() as u64) else {
            self.p.shrink_tables(entry);
            return Ok(0); // no room → behave as if unset (best effort)
        };
        if mem.write_bytes(dst, &vb).is_none() {
            self.p.shrink_tables(entry);
            return Err(Trap::Malformed);
        }
        self.p.env_ptrs.insert(name, dst);
        Ok(dst as i64)
    }

    /// `setenv(name, nlen, value, vlen, overwrite) -> 0 | -errno`: set (or, when `overwrite == 0` and
    /// the name already exists, leave) an environment variable. Invalidates any cached `getenv` pointer
    /// for the name so the next `getenv` materializes the new value. A non-UTF-8 name/value is `-EINVAL`.
    fn setenv(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let nptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let nlen = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let vptr = *args.get(2).ok_or(Trap::Malformed)? as u64;
        let vlen = (*args.get(3).ok_or(Trap::Malformed)?).max(0) as u64;
        // The 5-arg C ABI passes `overwrite` explicitly; a 4-arg `__vm_host_call` (the temen `std` PAL's
        // `set_var`, which always overwrites) omits it, so default to overwrite when absent.
        let overwrite = *args.get(4).unwrap_or(&1);
        let nb = mem.read_bytes(nptr, nlen).ok_or(Trap::Malformed)?;
        let vb = mem.read_bytes(vptr, vlen).ok_or(Trap::Malformed)?;
        let (Ok(name), Ok(value)) = (String::from_utf8(nb), String::from_utf8(vb)) else {
            return Ok(EINVAL);
        };
        if overwrite == 0 && self.p.env.vars.contains_key(&name) {
            return Ok(0); // keep the existing value
        }
        if !Env::set(&mut self.p.env, self.w.payer(), false, name.clone(), value) {
            return Ok(ENOMEM); // #2345: no room for it
        }
        self.p.uncache_env(&name); // stale cached pointer no longer reflects the value
        Ok(0)
    }

    /// `getenv_r(name, nlen, buf, cap) -> nbytes | -1`: the value's byte length, written into
    /// `[buf, cap)` when it fits (no NUL — the caller owns the copy); `-1` if unset. A `cap` too small
    /// (or `buf == 0`) still returns the length, so the caller can size a buffer and retry — no arena,
    /// so it never contends with the guest's own heap. A non-UTF-8 name reads as unset.
    fn getenv_r(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let nptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let nlen = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let buf = *args.get(2).ok_or(Trap::Malformed)? as u64;
        let cap = (*args.get(3).ok_or(Trap::Malformed)?).max(0) as u64;
        let nb = mem.read_bytes(nptr, nlen).ok_or(Trap::Malformed)?;
        let Ok(name) = String::from_utf8(nb) else {
            return Ok(-1);
        };
        let Some(value) = self.p.env.vars.get(&name) else {
            return Ok(-1); // unset
        };
        let vb = value.as_bytes();
        if buf != 0 && (vb.len() as u64) <= cap {
            mem.write_bytes(buf, vb).ok_or(Trap::Malformed)?;
        }
        Ok(vb.len() as i64)
    }

    /// `unsetenv(name, nlen) -> 0 | -EINVAL`: remove a variable (absent = success no-op).
    fn unsetenv(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let nptr = *args.first().ok_or(Trap::Malformed)? as u64;
        let nlen = (*args.get(1).ok_or(Trap::Malformed)?).max(0) as u64;
        let nb = mem.read_bytes(nptr, nlen).ok_or(Trap::Malformed)?;
        let Ok(name) = String::from_utf8(nb) else {
            return Ok(EINVAL);
        };
        if !Env::remove(&mut self.p.env, self.w.payer(), &name) {
            return Ok(ENOMEM); // #2345: a shared environment's copy has no room
        }
        self.p.uncache_env(&name);
        Ok(0)
    }

    /// `environ(index, buf, cap) -> len | -1`: the `index`-th `KEY=VALUE` (keys **sorted** for a
    /// deterministic order), written into `[buf, cap)` when it fits (size-then-fetch like `getenv_r`);
    /// `-1` once `index` is past the last variable.
    fn environ(&mut self, args: &[i64], mem: Option<&mut dyn GuestMem>) -> Result<i64, Trap> {
        let mem = mem.ok_or(Trap::Malformed)?;
        let index = *args.first().ok_or(Trap::Malformed)?;
        let buf = *args.get(1).ok_or(Trap::Malformed)? as u64;
        let cap = (*args.get(2).ok_or(Trap::Malformed)?).max(0) as u64;
        if index < 0 {
            return Ok(-1);
        }
        let mut keys: Vec<&String> = self.p.env.vars.keys().collect();
        keys.sort();
        let Some(key) = keys.get(index as usize) else {
            return Ok(-1); // past the end
        };
        let entry = format!("{key}={}", self.p.env.vars[*key]).into_bytes();
        if buf != 0 && (entry.len() as u64) <= cap {
            mem.write_bytes(buf, &entry).ok_or(Trap::Malformed)?;
        }
        Ok(entry.len() as i64)
    }

    /// `clock(clock_id) -> nanos`: `clock_id == 1` → monotonic (nanos since this personality started),
    /// else realtime (nanos since the Unix epoch). Returns a pinned value when [`Posix::set_clock`] set
    /// one, so a differential run is reproducible; otherwise reads the real host clock.
    fn clock(&self, args: &[i64]) -> i64 {
        if let Some(fixed) = self.w.clock_fixed {
            return fixed;
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            if *args.first().unwrap_or(&0) == 1 {
                self.w.clock_base.elapsed().as_nanos() as i64
            } else {
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map(|d| d.as_nanos() as i64)
                    .unwrap_or(0)
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            // No std time source on wasm32 (`Instant::now`/`SystemTime::now` panic): serve the
            // deterministic tick, 1 µs per read, for monotonic and realtime alike.
            let _ = args;
            self.w
                .clock_tick
                .fetch_add(1_000, std::sync::atomic::Ordering::Relaxed)
        }
    }

    /// `free(ptr)`: return `ptr`'s block to the free list for reuse, **coalescing** it with any
    /// adjacent free blocks (the #800 regex differential is the workload that finally demanded it:
    /// 30+ compile/free cycles of varied-size arenas fragmented a quarter-window heap to
    /// exhaustion). `free(NULL)` and a double / bogus free are no-ops (a bogus free never corrupts
    /// the arena — the size table is host-side).
    fn free(&mut self, args: &[i64]) {
        let ptr = *args.first().unwrap_or(&0) as u64;
        if ptr == 0 {
            return;
        }
        if let Some(size) = self.p.allocated.remove(&ptr) {
            let (mut off, mut sz) = (ptr, size);
            // Merge any free neighbor — one ending at `off`, one starting at `off + sz` — repeating
            // until neither side touches (at most two merges; the list never holds two adjacent
            // blocks after this, so adjacency can't chain further).
            while let Some(i) = self
                .p
                .free_list
                .iter()
                .position(|&(o, s)| o + s == off || o == off + sz)
            {
                let (o, s) = self.p.free_list.swap_remove(i);
                off = off.min(o);
                sz += s;
                self.p.shrink_tables(TABLE_ENTRY); // #2373 — the merged record goes back
            }
            self.p.free_list.push((off, sz));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use temen_interp::{run_capture_reserved_with_host, Host, Value};
    use temen_jit::{compile_and_run_capture_reserved_with_host, JitOutcome};
    use temen_text::parse_module;

    /// A forked process's handler, which this personality always mints synchronous.
    /// Call a handler with one result slot, as these tests read it (#2319).
    fn px(
        h: &mut HostProc,
        op: u32,
        args: &[i64],
        mem: Option<&mut dyn GuestMem>,
        minter: Option<&mut dyn temen_interp::RegionMinter>,
    ) -> Result<Vec<i64>, Trap> {
        let mut out = vec![0];
        h(op, args, &mut out, mem, minter)?;
        Ok(out)
    }

    fn sync(h: &mut ProcHandler) -> &mut HostProc {
        match h {
            ProcHandler::Sync(f) => f,
            _ => panic!("posix mints a synchronous handler"),
        }
    }

    /// Lock the personality's world + root proc (canonical order — see [`World`]) and build the
    /// [`Ctx`] dispatch view a test drives op methods through, as [`handler`] does.
    macro_rules! ctx {
        ($posix:expr, $w:ident, $p:ident, $st:ident) => {
            let mut $w = $posix.world.lock().unwrap();
            let mut $p = $posix.root.lock().unwrap();
            #[allow(unused_mut)]
            let mut $st = Ctx {
                w: &mut $w,
                p: &mut $p,
                wake_after: Vec::new(),
            };
        };
    }
    use temen_verify::verify_module;

    // Heap arena, shifted up by the #1094 NULL guard (16384) so every malloc/getenv-materialized
    // pointer lands above the unconditionally-unmapped `[0, 16384)` region: base 4096 -> 20480,
    // end 65536 -> 81920 (arena size preserved). Still well within the WIN window below.
    const HEAP_BASE: u64 = 20480;
    const HEAP_END: u64 = 80 << 10;
    const WIN: usize = 128 << 10;

    /// #863 slice 1 — the World/Proc fork contract, unit-level. [`Proc::fork`] copies the
    /// per-process side (cwd/env/dispositions copied, **pending cleared**) while fd-table entries
    /// share their open-file **descriptions** — a fork-inherited fd shares its offset with the
    /// parent (POSIX fork-shares-open-file-descriptions), and a child's cwd/env mutations are
    /// invisible to the parent (the pre-split shared blob got both wrong).
    /// #1609/#1644 — **one process per twin**, however many powerbox entries this personality
    /// occupies. `Host::fork_powerbox` runs the fork factory once per `host_procs` entry, so a lane
    /// that spreads one personality over several entries asks for the same twin once per entry.
    /// Every call must land on the SAME `Proc`: minting a fresh one each time gave one twin a dozen
    /// processes behind a single pid — a dozen fd tables and cwds, and a park door
    /// (`Scheduler::wire_signal_doors` installs it on one returned signal source) that the handlers
    /// of every other entry could not see. That is how nimsem's `execShellCmd` died: the twin's
    /// `execve` fired nothing, answered its `-ENOSYS` placeholder and fell through to `exit(127)`,
    /// while the *parent* later found the stale `ExecSelf` in its own cell and image-replaced
    /// itself with the command.
    ///
    /// Since #1645 a personality occupies one entry, so this is a **net**, not the mechanism —
    /// which is why it matches on this personality's own last mint rather than looking the pid up
    /// in the shared process table, whose pid space another crate mints (see
    /// [`World::last_fork_mint`]).
    #[test]
    fn every_powerbox_entry_of_one_twin_lands_on_one_process() {
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        // Two **separate** factories over one personality, each asked for twin 7 — the shape
        // `Host::fork_powerbox` produces when a lane mints a factory per grant site (temen-run's
        // nim lane did exactly that: one for the imports, one for the run driver's own entry). The
        // memo is personality-wide (`World::last_fork_mint`) precisely so this case dedupes; a
        // per-closure memo would not, and the cross-call-form parity table catches that.
        let mut first = cap_fork_factory(&posix)(7).expect("the twin fits");
        let mut second = cap_fork_factory(&posix)(7).expect("the twin fits");
        // The per-process extras are installed exactly once — a second door would be the one the
        // core wires the park cell onto, and a second exit hook would retire the pid twice.
        assert!(
            first.signal.is_some(),
            "the first entry mints the twin's door"
        );
        assert!(
            second.signal.is_none(),
            "a second entry for the same pid must not mint a second door"
        );
        assert!(
            first.exit.is_some() && second.exit.is_none(),
            "one exit hook per process, not per powerbox entry"
        );
        assert!(
            first.exec_remap.is_some() && second.exec_remap.is_none(),
            "one exec-remap hook per process, not per powerbox entry"
        );
        assert!(
            second.refork.is_some(),
            "a fork-of-fork through any entry still forks the TWIN's state"
        );
        // ...and both handlers drive the same process state: `chdir` through one is visible to
        // `getcwd` through the other.
        let mut win = vec![0u8; 256];
        win[0..4].copy_from_slice(b"/sub");
        let mut mem = temen_interp::WindowMem::new(&mut win, 256);
        assert_eq!(
            px(
                sync(&mut first.handler),
                OP_CHDIR,
                &[0, 4],
                Some(&mut mem),
                None
            )
            .unwrap()[0],
            0,
            "chdir through the first entry"
        );
        assert!(
            px(
                sync(&mut second.handler),
                OP_GETCWD,
                &[64, 64],
                Some(&mut mem),
                None
            )
            .unwrap()[0]
                > 0,
            "getcwd through the second entry"
        );
        let got = &win[64..][..win[64..].iter().position(|&b| b == 0).unwrap_or(0)];
        assert_eq!(
            got, b"/sub",
            "the second entry sees the first entry's cwd — one process"
        );
    }

    #[test]
    fn fork_clones_the_process_side_and_shares_descriptions() {
        let world = Arc::new(Mutex::new(new_world(Vec::new())));
        let root = Arc::new(Mutex::new(new_proc(HEAP_BASE, HEAP_END)));
        let posix = Posix { world, root };
        posix.write_file("/f", b"hello world");
        let mut win = vec![0u8; 256];
        win[0..2].copy_from_slice(b"/f");
        let mut mem = temen_interp::WindowMem::new(&mut win, 256);

        let mut w = posix.world.lock().unwrap();
        let mut p = posix.root.lock().unwrap();
        let fd = {
            let mut st = Ctx {
                w: &mut w,
                p: &mut p,
                wake_after: Vec::new(),
            };
            let fd = st.open(&[0, 2, 0], Some(&mut mem)).unwrap();
            assert!(fd >= 3, "a fresh fd past the stdio sentinels");
            // Advance the description to offset 5 through the parent.
            assert_eq!(st.read(&[fd, 100, 5], Some(&mut mem)).unwrap(), 5);
            fd
        };
        p.cwd = "/parent".to_string();
        Env::set(&mut p.env, None, true, "K".into(), "v".into());
        p.sig_handler.insert(2, 0x1234);
        p.sig_pending = 1 << 2;
        p.sig_mask = 1 << 10;

        let mut twin = p.fork().expect("an unbound process forks");
        assert_eq!(
            twin.sig_pending, 0,
            "POSIX: a fork twin starts with no pending signals"
        );
        assert_eq!(
            twin.sig_handler.get(&2),
            Some(&0x1234),
            "dispositions are inherited (copied)"
        );
        assert_eq!(
            twin.sig_mask,
            1 << 10,
            "the signal mask is inherited (copied)"
        );

        // cwd/env are copies: the twin's mutations never reach the parent.
        twin.cwd = "/child".to_string();
        Env::set(&mut twin.env, None, true, "K".into(), "child".into());
        assert_eq!(
            p.cwd, "/parent",
            "a subshell's chdir must not move its parent"
        );
        assert_eq!(
            p.env.vars["K"], "v",
            "a child's setenv is invisible to the parent"
        );

        // The twin's inherited fd continues at the PARENT's offset (shared description)…
        {
            let mut tc = Ctx {
                w: &mut w,
                p: &mut twin,
                wake_after: Vec::new(),
            };
            assert_eq!(tc.read(&[fd, 120, 6], Some(&mut mem)).unwrap(), 6);
        }
        assert_eq!(
            mem.read_bytes(120, 6).unwrap(),
            b" world",
            "twin resumes at offset 5"
        );
        // …and its read advanced the shared offset for the parent too (now EOF).
        {
            let mut pc = Ctx {
                w: &mut w,
                p: &mut p,
                wake_after: Vec::new(),
            };
            assert_eq!(
                pc.read(&[fd, 130, 8], Some(&mut mem)).unwrap(),
                0,
                "the twin's read moved the shared offset to EOF for the parent"
            );
            // The twin's fd TABLE is a copy: closing the parent's fd leaves the twin's open.
            assert_eq!(pc.close(&[fd]), 0);
        }
        {
            let mut tc = Ctx {
                w: &mut w,
                p: &mut twin,
                wake_after: Vec::new(),
            };
            assert_eq!(
                tc.lseek(&[fd, 0, SEEK_SET]),
                0,
                "the twin's fd survives the parent's close (per-process table)"
            );
        }
    }

    /// #863 slice 1 — `dup` shares the open-file description: the dup'd fd continues at the
    /// original's offset (POSIX; the pre-split inline description gave dups independent offsets).
    #[test]
    fn dup_shares_the_open_file_description_offset() {
        let world = Arc::new(Mutex::new(new_world(Vec::new())));
        let root = Arc::new(Mutex::new(new_proc(HEAP_BASE, HEAP_END)));
        let posix = Posix { world, root };
        posix.write_file("/f", b"hello world");
        let mut win = vec![0u8; 256];
        win[0..2].copy_from_slice(b"/f");
        let mut mem = temen_interp::WindowMem::new(&mut win, 256);
        ctx!(posix, w_g, p_g, st);
        let fd = st.open(&[0, 2, 0], Some(&mut mem)).unwrap();
        let dup = st.dup(&[fd]);
        assert!(dup >= 0 && dup != fd);
        assert_eq!(st.read(&[fd, 100, 5], Some(&mut mem)).unwrap(), 5);
        assert_eq!(st.read(&[dup, 120, 6], Some(&mut mem)).unwrap(), 6);
        assert_eq!(
            mem.read_bytes(120, 6).unwrap(),
            b" world",
            "the dup continues at the original's offset — one shared description"
        );
    }

    /// #863 slice 2 — `kill(pid, sig)` reaches a fork twin's OWN pending set through the process
    /// table, end to end across two processes' handlers: the twin (minted by the fork factory
    /// under pid 7, as the core does at `fork()`) installs a SIGUSR1 handler; the ROOT's `kill(7,
    /// 10)` sets the TWIN's bit (the twin's `sigcheck` delivers it, the root's own stays empty).
    /// Plus the table edges: `kill(unknown)` = `-ESRCH`, `kill(7, 0)` probes, negative = `-EINVAL`.
    #[test]
    fn kill_targets_a_fork_twin_through_the_process_table() {
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        let mut forked = cap_fork_factory(&posix)(7).expect("the twin fits");
        // The twin installs a handler for signal 10 through its own dispatch.
        assert_eq!(
            px(
                sync(&mut forked.handler),
                OP_SIGNAL,
                &[10, 0x77],
                None,
                None
            )
            .unwrap(),
            vec![0]
        );
        {
            ctx!(posix, w_g, p_g, st);
            assert_eq!(st.kill(&[7, 0]), 0, "kill(pid, 0): the twin exists");
            assert_eq!(st.kill(&[99, 10]), ESRCH, "unknown pid");
            assert_eq!(
                st.kill(&[-5, 10]),
                ESRCH,
                "kill(-pgid) of an empty group (#798)"
            );
            assert_eq!(st.kill(&[7, 10]), 0, "signal the twin by pid");
            assert_eq!(
                st.p.sig_pending, 0,
                "the ROOT's pending set stays empty — the signal went to the twin"
            );
        }
        assert_eq!(
            px(sync(&mut forked.handler), OP_SIGCHECK, &[], None, None).unwrap(),
            vec![0x77],
            "the twin's own sigcheck delivers the pid-targeted signal"
        );
    }

    /// #863 slice 2 — `getpid`: the root is pid 1, a fork twin reports the pid it was minted under
    /// (its scheduler `TaskId` — the same value the parent's `fork()` returned), and a twin can
    /// signal ITSELF by that pid (the self short-circuit, no table double-lock).
    #[test]
    fn getpid_reports_the_table_pid_on_both_sides_of_a_fork() {
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        let mut root_handler = handler(Arc::clone(&posix.world), Arc::clone(&posix.root));
        assert_eq!(
            px(&mut root_handler, OP_GETPID, &[], None, None).unwrap(),
            vec![1],
            "the root is pid 1"
        );
        let mut forked = cap_fork_factory(&posix)(9).expect("the twin fits");
        assert_eq!(
            px(sync(&mut forked.handler), OP_GETPID, &[], None, None).unwrap(),
            vec![9],
            "a twin's getpid is the pid fork() returned to its parent"
        );
        // Self-kill by own pid: handler + raise + sigcheck, all through the twin's dispatch.
        assert_eq!(
            px(
                sync(&mut forked.handler),
                OP_SIGNAL,
                &[12, 0x99],
                None,
                None
            )
            .unwrap(),
            vec![0]
        );
        assert_eq!(
            px(sync(&mut forked.handler), OP_KILL, &[9, 12], None, None).unwrap(),
            vec![0],
            "kill(own pid) short-circuits to self — no deadlock on the table entry"
        );
        assert_eq!(
            px(sync(&mut forked.handler), OP_SIGCHECK, &[], None, None).unwrap(),
            vec![0x99]
        );
    }

    /// #863 slice 2 — ONE pid space: a spawned host command's zombie lives in the same process table
    /// as fork twins. Its pid allocation skips a pid a twin already occupies; `kill` on the zombie
    /// succeeds (exists-until-reaped, signal dropped); `waitpid` reaps it out of the table, after
    /// which the pid is `-ESRCH`.
    #[test]
    fn spawn_zombies_share_the_process_table_with_fork_twins() {
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        posix.register_host_command("/bin/prog", Arc::new(|_, _| 7));
        let (door, _armed) = cap_signal_source(&posix);
        door.set_park_request(Arc::new(|_| {}));
        // A twin squatting on pid 1000 — exactly where the allocator starts.
        let _forked = cap_fork_factory(&posix)(1000).expect("the twin fits");
        let mut win = vec![0u8; 256];
        win[64..74].copy_from_slice(b"/bin/prog\0");
        win[128..136].copy_from_slice(&64u64.to_le_bytes()); // {path, argv, envp, actions, 0}
        let mut mem = temen_interp::WindowMem::new(&mut win, 256);
        ctx!(posix, w_g, p_g, st);
        let pid = st.pspawn(&[128], Some(&mut mem)).unwrap();
        assert_eq!(pid, 1001, "the allocator skips the twin's occupied pid");
        assert_eq!(st.kill(&[pid, 15]), 0, "a zombie exists until reaped");
        assert_eq!(
            st.waitpid(&[pid, 0, 0], Some(&mut mem)).unwrap(),
            pid,
            "waitpid reaps the zombie from the table"
        );
        assert_eq!(st.kill(&[pid, 15]), ESRCH, "reaped ⇒ the pid is gone");
        // The live twin at 1000 is NOT reapable through this op (core reap owns fork twins).
        assert_eq!(st.waitpid(&[1000, 0, 0], Some(&mut mem)).unwrap(), ECHILD);
    }

    /// #863 slice 2 — a deliverable pid-targeted `kill` pokes the TARGET's run wake, and only
    /// **after** the dispatch's locks are released (the deferred [`Ctx::wake_after`] — firing under
    /// the world lock would invert the fork factory's scheduler → world order). The twin has a
    /// caught handler + a signal stack (async delivery on) and a wake installed through its door;
    /// the root's `kill(7, 10)` through the ROOT handler must fire it. A masked signal must not.
    #[test]
    fn kill_wakes_the_targets_run_after_unlock() {
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        let mut root_handler = handler(Arc::clone(&posix.world), Arc::clone(&posix.root));
        let mut forked = cap_fork_factory(&posix)(7).expect("the twin fits");
        // Deliverability on the twin: caught handler + registered signal stack.
        assert_eq!(
            px(
                sync(&mut forked.handler),
                OP_SIGNAL,
                &[10, 0x77],
                None,
                None
            )
            .unwrap(),
            vec![0]
        );
        assert_eq!(
            px(
                sync(&mut forked.handler),
                OP_SIGALTSTACK,
                &[0x500, 0x100],
                None,
                None
            )
            .unwrap(),
            vec![0]
        );
        let (door, _armed) = forked.signal.as_ref().expect("the twin has its own door");
        let fired = Arc::new(AtomicBool::new(false));
        let f2 = Arc::clone(&fired);
        door.set_wake(Arc::new(move || {
            f2.store(true, std::sync::atomic::Ordering::SeqCst);
        }));
        // Signal 11 has no handler on the twin: pending is set but nothing is deliverable — no wake
        // (the fire is async — a detached thread — so give a false positive a moment to appear).
        assert_eq!(
            px(&mut root_handler, OP_KILL, &[7, 11], None, None).unwrap(),
            vec![0]
        );
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(
            !fired.load(std::sync::atomic::Ordering::SeqCst),
            "an undeliverable signal never wakes the target's run"
        );
        // Signal 10 is caught + unmasked + stack registered: the wake fires — from a detached
        // thread, after the dispatch's locks dropped (slice 3), so poll for it.
        assert_eq!(
            px(&mut root_handler, OP_KILL, &[7, 10], None, None).unwrap(),
            vec![0]
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while !fired.load(std::sync::atomic::Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "a deliverable pid-targeted kill pokes the target's scheduler wake"
            );
            std::thread::yield_now();
        }
    }

    /// #863 hygiene — a fork twin's **exit hook** retires it in the process table: firing it (as
    /// the core does at twin completion) flips `Live` → `Zombie` with the wait-encoded status, so
    /// `waitpid` reaps a fork twin exactly like a spawn child — and the pid is gone afterwards
    /// (`kill` = `-ESRCH`). Before the exit, the live twin is `-ECHILD` here (non-blocking poll).
    #[test]
    fn a_twins_exit_hook_makes_it_reapable_by_waitpid() {
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        let forked = cap_fork_factory(&posix)(7).expect("the twin fits");
        let mut win = vec![0u8; 256];
        let mut mem = temen_interp::WindowMem::new(&mut win, 256);
        {
            ctx!(posix, w_g, p_g, st);
            assert_eq!(
                st.waitpid(&[7, 0, 0], Some(&mut mem)).unwrap(),
                ECHILD,
                "a still-running twin is not reapable through this op"
            );
        }
        // The core fires the hook with the twin's raw exit status at completion.
        (forked
            .exit
            .as_ref()
            .expect("the personality installs an exit hook"))(7);
        ctx!(posix, w_g, p_g, st);
        assert_eq!(
            st.kill(&[7, 15]),
            0,
            "an exited-unreaped twin is a zombie — kill succeeds"
        );
        assert_eq!(
            st.waitpid(&[7, 100, 0], Some(&mut mem)).unwrap(),
            7,
            "waitpid reaps the exited fork twin"
        );
        let status = i32::from_le_bytes(mem.read_bytes(100, 4).unwrap().try_into().unwrap());
        assert_eq!(
            (status >> 8) & 0xff,
            7,
            "WEXITSTATUS is the twin's exit code"
        );
        assert_eq!(st.kill(&[7, 15]), ESRCH, "reaped ⇒ the pid is gone");
    }

    /// #798 slice 1 — the process-group surface over the table: `setpgid`/`getpgid` roundtrip
    /// (self and a table-routed twin), a fork twin **inherits** its parent's group, and
    /// `kill(-pgid)` sweeps exactly the group — every member's own pending set rings (the caller
    /// included), the non-member's stays silent, and an empty group is `-ESRCH`.
    #[test]
    fn process_groups_route_through_the_table_and_group_kill_sweeps_them() {
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        // Twins 7 and 8; 8 forks 9 AFTER being moved into group 5 — 9 must inherit 5.
        let mut t7 = cap_fork_factory(&posix)(7).expect("the twin fits");
        let f8 = cap_fork_factory(&posix)(8).expect("the twin fits");
        {
            ctx!(posix, w_g, p_g, st);
            assert_eq!(st.getpgid(&[0]), 1, "the root leads group 1");
            assert_eq!(st.getpgid(&[7]), 1, "a twin inherits the root's group");
            assert_eq!(st.setpgid(&[7, 5]), 0, "move twin 7 into group 5 by pid");
            assert_eq!(st.setpgid(&[8, 5]), 0, "move twin 8 into group 5 by pid");
            assert_eq!(st.getpgid(&[7]), 5);
            assert_eq!(st.setpgid(&[99, 5]), ESRCH, "unknown pid");
        }
        // Twin 8 forks twin 9: the child inherits group 5 (POSIX), not the root's 1.
        let _t9 = (f8.refork.expect("self-replicating factory"))(9).expect("the twin fits");
        {
            ctx!(posix, w_g, p_g, st);
            assert_eq!(
                st.getpgid(&[9]),
                5,
                "a fork twin inherits its parent's group"
            );
            // Group kill: twins 7 and 9 catch signal 10; the root (group 1) must stay silent.
            // (Install handlers through the table procs directly — unit-level.)
        }
        assert_eq!(
            px(sync(&mut t7.handler), OP_SIGNAL, &[10, 0x71], None, None).unwrap(),
            vec![0]
        );
        {
            ctx!(posix, w_g, p_g, st);
            assert_eq!(st.kill(&[-5, 10]), 0, "sweep group 5");
            assert_eq!(
                st.p.sig_pending, 0,
                "the root is outside group 5 — its pending set stays empty"
            );
            assert_eq!(st.kill(&[-77, 10]), ESRCH, "an empty group");
        }
        assert_eq!(
            px(sync(&mut t7.handler), OP_SIGCHECK, &[], None, None).unwrap(),
            vec![0x71],
            "group member 7's own doorbell rang"
        );
    }

    /// #798 slice 1 — the proto-terminal: `tcgetpgrp`/`tcsetpgrp` on stdio fds (`-ENOTTY` on a
    /// file), foreground validation (`-EINVAL` non-positive, `-EPERM` for an unoccupied group),
    /// and the background doorbells — a background write rings `SIGTTOU`, a background read rings
    /// `SIGTTIN` (both proceed — the L0 approximation; this is the proto-terminal with no termios, so
    /// the #1198 TOSTOP gate does not apply), and a foreground process rings nothing.
    #[test]
    fn the_proto_terminal_foreground_group_gates_with_ttou_ttin_doorbells() {
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, b"input".to_vec());
        let _twin = cap_fork_factory(&posix)(7).expect("the twin fits"); // occupies group 1 alongside the root
        let mut win = vec![0u8; 256];
        win[0..2].copy_from_slice(b"/f");
        let mut mem = temen_interp::WindowMem::new(&mut win, 256);
        ctx!(posix, w_g, p_g, st);
        assert_eq!(
            st.tcgetpgrp(&[1]),
            1,
            "foreground starts as the root's group"
        );
        assert_eq!(
            st.tcgetpgrp(&[0]),
            1,
            "any stdio fd names the one proto-terminal"
        );
        let file_fd = st.open(&[0, 2, 65], Some(&mut mem)).unwrap(); // O_CREATE|O_WRITE
        assert_eq!(
            st.tcgetpgrp(&[file_fd]),
            ENOTTY,
            "a file is not the terminal"
        );
        assert_eq!(st.tcsetpgrp(&[1, 0]), EINVAL, "a non-positive pgid");
        assert_eq!(st.tcsetpgrp(&[1, 42]), EPERM, "an unoccupied group");
        // Foreground I/O rings nothing.
        assert_eq!(st.write(&[1, 0, 2], Some(&mut mem)).unwrap(), 2);
        assert_eq!(st.read(&[0, 100, 2], Some(&mut mem)).unwrap(), 2);
        assert_eq!(st.p.sig_pending, 0, "foreground terminal I/O is silent");
        // Move the root into its own group 9 and foreground the twin's group 1: root backgrounded.
        // CATCH the job-control signals first — a caught TTOU/TTIN takes the pending path (the
        // doorbell); the DEFAULT disposition now stops (#798 slice 2, asserted further down).
        assert_eq!(st.signal(&[SIGTTOU as i64, 0x70]), 0);
        assert_eq!(st.signal(&[SIGTTIN as i64, 0x71]), 0);
        assert_eq!(st.setpgid(&[0, 9]), 0);
        assert_eq!(
            st.tcgetpgrp(&[1]),
            1,
            "foreground group unchanged by setpgid"
        );
        // Proto-terminal (no termios): a background write rings caught SIGTTOU (the L0 doorbell — the
        // #1198 TOSTOP gate applies only to a real termios terminal), a background read rings SIGTTIN.
        assert_eq!(
            st.write(&[1, 0, 2], Some(&mut mem)).unwrap(),
            2,
            "the write proceeds"
        );
        assert_ne!(
            st.p.sig_pending & (1 << SIGTTOU),
            0,
            "a background terminal write rings caught SIGTTOU"
        );
        assert_eq!(
            st.read(&[0, 100, 2], Some(&mut mem)).unwrap(),
            2,
            "the read proceeds"
        );
        assert_ne!(
            st.p.sig_pending & (1 << SIGTTIN),
            0,
            "a background terminal read rings caught SIGTTIN"
        );
        // #798 slice 2 — back to the DEFAULT disposition: a background write now records a real
        // stop (bookkeeping-only here — a unit Ctx has no core stop closure installed).
        assert_eq!(st.signal(&[SIGTTOU as i64, SIG_DFL]), 0x70);
        st.p.sig_pending = 0;
        assert_eq!(st.write(&[1, 0, 2], Some(&mut mem)).unwrap(), 2);
        assert_eq!(
            st.p.stopped_sig,
            Some(SIGTTOU),
            "default-disposition TTOU stops the background writer"
        );
        assert!(st.p.stop_fresh, "the stop is fresh for WUNTRACED");
        assert_eq!(
            st.p.sig_pending, 0,
            "a default-action stop is not a pending bit"
        );
        // SIGCONT through the gate clears the stop and marks the continue.
        assert!(
            st.p.deliver_signal(SIGCONT).is_none(),
            "no closure to fire in a unit Ctx"
        );
        assert_eq!(st.p.stopped_sig, None, "continued");
        assert!(st.p.cont_fresh, "the continue is fresh for WCONTINUED");
        // The root takes the terminal back for its own group — foreground again, silence again.
        assert_eq!(
            st.tcsetpgrp(&[1, 9]),
            0,
            "the caller's own group is occupied"
        );
        st.p.sig_pending = 0;
        assert_eq!(st.write(&[1, 0, 2], Some(&mut mem)).unwrap(), 2);
        assert_eq!(st.p.sig_pending, 0, "foreground once more — no doorbell");
        // A write to the FILE from the background never rings (not the terminal).
        assert_eq!(st.setpgid(&[0, 1]), 0); // background again (fg is 9... self now group 1)
        assert_eq!(
            st.tcsetpgrp(&[1, 9]),
            EPERM,
            "group 9 is now unoccupied — EPERM"
        );
        assert_eq!(st.write(&[file_fd, 0, 2], Some(&mut mem)).unwrap(), 2);
        assert_eq!(
            st.p.sig_pending & (1 << SIGTTOU),
            0,
            "file I/O is not terminal I/O — no TTOU"
        );
    }

    /// #798 slice 2 — stop/continue through the delivery gate, end to end at the unit level: a
    /// #796 default actions — the delivery gate's terminate side, driven through a mock kill door:
    /// an unhandled `SIGTERM` fires the twin's **kill closure** (deferred like every wake) and the
    /// exit hook retires the zombie in the `WIFSIGNALED` shape (`waitpid` status = the signal);
    /// `SIGCHLD` (default-ignore) and a `SIG_IGN`'d signal are discarded at generation — a later
    /// reset to `SIG_DFL` finds nothing pending; a **masked** `SIGTERM` is held and runs its action
    /// at `sigprocmask`-unblock; a **stopped** process holds a fatal signal until `SIGCONT` (whose
    /// fire is then the death, not the continue) while `SIGKILL` cuts straight through a stop; and
    /// `signal`/`sigaction` refuse to change `SIGKILL`/`SIGSTOP`'s action (`-EINVAL`).
    #[test]
    fn default_terminate_fires_the_kill_door_and_waitpid_reports_the_signal() {
        use std::sync::atomic::{AtomicI32, Ordering};
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        let mut root_handler = handler(Arc::clone(&posix.world), Arc::clone(&posix.root));
        let mut forked = cap_fork_factory(&posix)(7).expect("the twin fits");
        let kills = Arc::new(AtomicI32::new(0));
        let k2 = Arc::clone(&kills);
        let (door, _armed) = forked.signal.as_ref().expect("the twin has a door");
        door.set_kill(Arc::new(move || {
            k2.fetch_add(1, Ordering::SeqCst);
        }));
        let mut win = vec![0u8; 256];
        let mut mem = temen_interp::WindowMem::new(&mut win, 256);

        // SIGCHLD (17): default-ignore — discarded, no fire, nothing pends.
        assert_eq!(
            px(&mut root_handler, OP_KILL, &[7, 17], None, None).unwrap(),
            vec![0]
        );
        // SIG_IGN'd SIGUSR2 (12): discarded at generation — a reset to SIG_DFL finds nothing.
        assert_eq!(
            px(
                sync(&mut forked.handler),
                OP_SIGNAL,
                &[12, SIG_IGN],
                None,
                None
            )
            .unwrap(),
            vec![SIG_DFL]
        );
        assert_eq!(
            px(&mut root_handler, OP_KILL, &[7, 12], None, None).unwrap(),
            vec![0]
        );
        assert_eq!(
            px(
                sync(&mut forked.handler),
                OP_SIGNAL,
                &[12, SIG_DFL],
                None,
                None
            )
            .unwrap(),
            vec![SIG_IGN]
        );
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert_eq!(
            kills.load(Ordering::SeqCst),
            0,
            "ignored signals never kill"
        );

        // Masked SIGTERM (15): held pending; the unblock runs the default action.
        mem.write_bytes(64, &(1u64 << 15).to_le_bytes()).unwrap();
        assert_eq!(
            px(
                sync(&mut forked.handler),
                OP_SIGPROCMASK,
                &[SIG_BLOCK, 64, 0],
                Some(&mut mem),
                None
            )
            .unwrap(),
            vec![0]
        );
        assert_eq!(
            px(&mut root_handler, OP_KILL, &[7, 15], None, None).unwrap(),
            vec![0]
        );
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert_eq!(
            kills.load(Ordering::SeqCst),
            0,
            "a masked fatal signal is held"
        );
        assert_eq!(
            px(
                sync(&mut forked.handler),
                OP_SIGPROCMASK,
                &[SIG_UNBLOCK, 64, 0],
                Some(&mut mem),
                None
            )
            .unwrap(),
            vec![0]
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while kills.load(Ordering::SeqCst) != 1 {
            assert!(
                std::time::Instant::now() < deadline,
                "the unblock runs the default action (kill fire)"
            );
            std::thread::yield_now();
        }
        // The core's task completion now fires the exit hook (crash status 128 — what a
        // `ThreadFault` self-termination produces); the personality's bookkeeping wins.
        (forked.exit.take().expect("the twin has an exit hook"))(128);
        let r = px(
            &mut root_handler,
            OP_WAITPID,
            &[7, 100, 0],
            Some(&mut mem),
            None,
        )
        .unwrap();
        assert_eq!(r, vec![7], "the killed twin is reapable");
        let status = i32::from_le_bytes(mem.read_bytes(100, 4).unwrap().try_into().unwrap());
        assert_eq!(status & 0x7f, 15, "WIFSIGNALED: the terminating signal");
        assert_eq!((status >> 8) & 0xff, 0, "not an exit-code encode");

        // A second twin: a stop holds SIGTERM; SIGCONT's fire is the death, not the continue.
        let forked2 = cap_fork_factory(&posix)(8).expect("the twin fits");
        let kills2 = Arc::new(AtomicI32::new(0));
        let stops2 = Arc::new(AtomicI32::new(0));
        let (door2, _armed2) = forked2.signal.as_ref().expect("door");
        let k = Arc::clone(&kills2);
        door2.set_kill(Arc::new(move || {
            k.fetch_add(1, Ordering::SeqCst);
        }));
        let s = Arc::clone(&stops2);
        door2.set_stop(Arc::new(move |stopped| {
            s.store(if stopped { 1 } else { -1 }, Ordering::SeqCst);
        }));
        assert_eq!(
            px(&mut root_handler, OP_KILL, &[8, SIGSTOP as i64], None, None).unwrap(),
            vec![0]
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while stops2.load(Ordering::SeqCst) != 1 {
            assert!(std::time::Instant::now() < deadline, "the stop fires");
            std::thread::yield_now();
        }
        assert_eq!(
            px(&mut root_handler, OP_KILL, &[8, 15], None, None).unwrap(),
            vec![0]
        );
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert_eq!(
            kills2.load(Ordering::SeqCst),
            0,
            "a stopped process holds a fatal signal"
        );
        assert_eq!(
            px(&mut root_handler, OP_KILL, &[8, SIGCONT as i64], None, None).unwrap(),
            vec![0]
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while kills2.load(Ordering::SeqCst) != 1 {
            assert!(
                std::time::Instant::now() < deadline,
                "the continue runs the held default action"
            );
            std::thread::yield_now();
        }
        assert_eq!(
            stops2.load(Ordering::SeqCst),
            1,
            "the kill fire subsumed the continue fire"
        );

        // A third twin: SIGKILL cuts straight through a stop.
        let mut forked3 = cap_fork_factory(&posix)(9).expect("the twin fits");
        let kills3 = Arc::new(AtomicI32::new(0));
        let (door3, _armed3) = forked3.signal.as_ref().expect("door");
        let k = Arc::clone(&kills3);
        door3.set_kill(Arc::new(move || {
            k.fetch_add(1, Ordering::SeqCst);
        }));
        assert_eq!(
            px(&mut root_handler, OP_KILL, &[9, SIGSTOP as i64], None, None).unwrap(),
            vec![0]
        );
        assert_eq!(
            px(&mut root_handler, OP_KILL, &[9, SIGKILL as i64], None, None).unwrap(),
            vec![0]
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while kills3.load(Ordering::SeqCst) != 1 {
            assert!(
                std::time::Instant::now() < deadline,
                "SIGKILL kills a stopped process"
            );
            std::thread::yield_now();
        }

        // SIGKILL/SIGSTOP dispositions are immutable.
        assert_eq!(
            px(
                sync(&mut forked3.handler),
                OP_SIGNAL,
                &[SIGKILL as i64, 0x77],
                None,
                None
            )
            .unwrap(),
            vec![EINVAL]
        );
        mem.write_bytes(128, &[0u8; 24]).unwrap();
        assert_eq!(
            px(
                sync(&mut forked3.handler),
                OP_SIGACTION,
                &[SIGSTOP as i64, 128, 0],
                Some(&mut mem),
                None
            )
            .unwrap(),
            vec![EINVAL]
        );
        assert_eq!(
            px(
                sync(&mut forked3.handler),
                OP_SIGACTION,
                &[SIGKILL as i64, 0, 128],
                Some(&mut mem),
                None
            )
            .unwrap(),
            vec![0],
            "probing with a null act stays allowed"
        );
    }

    /// default-disposition `SIGTSTP` at a twin fires its **stop closure** (`f(true)`, deferred
    /// past the dispatch's locks like a wake) and `waitpid(-1, WUNTRACED)` reports the stop once
    /// (`sig<<8 | 0x7f`); while stopped, further signals are held (`sigcheck` empty, no wake);
    /// `SIGCONT` fires `f(false)`, `waitpid(-1, WCONTINUED)` reports once (`0xffff`), and the held
    /// signal delivers after the continue. A CAUGHT `SIGTSTP` never stops (ordinary pending).
    #[test]
    fn sigtstp_stops_fire_the_domain_closure_and_waitpid_reports_them() {
        use std::sync::atomic::{AtomicI32, Ordering};
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        let mut root_handler = handler(Arc::clone(&posix.world), Arc::clone(&posix.root));
        let mut forked = cap_fork_factory(&posix)(7).expect("the twin fits");
        // A mock core stop closure on the twin's door: records the last direction.
        let dir = Arc::new(AtomicI32::new(0));
        let d2 = Arc::clone(&dir);
        let (door, _armed) = forked.signal.as_ref().expect("the twin has a door");
        door.set_stop(Arc::new(move |stopped| {
            d2.store(if stopped { 1 } else { -1 }, Ordering::SeqCst);
        }));
        let mut win = vec![0u8; 256];
        let mut mem = temen_interp::WindowMem::new(&mut win, 256);

        // Default-disposition SIGTSTP: the twin stops; the closure fires (detached thread — poll).
        assert_eq!(
            px(&mut root_handler, OP_KILL, &[7, SIGTSTP as i64], None, None).unwrap(),
            vec![0]
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while dir.load(Ordering::SeqCst) != 1 {
            assert!(
                std::time::Instant::now() < deadline,
                "the stop closure fires f(true)"
            );
            std::thread::yield_now();
        }
        // WUNTRACED reports the stop, once.
        let r = px(
            &mut root_handler,
            OP_WAITPID,
            &[-1, 100, WUNTRACED],
            Some(&mut mem),
            None,
        )
        .unwrap();
        assert_eq!(
            r,
            vec![7],
            "waitpid(-1, WUNTRACED) reports the stopped twin"
        );
        let status = i32::from_le_bytes(mem.read_bytes(100, 4).unwrap().try_into().unwrap());
        assert_eq!(status & 0xff, 0x7f, "the stopped marker");
        assert_eq!((status >> 8) & 0xff, SIGTSTP, "the stopping signal");
        assert_eq!(
            px(
                &mut root_handler,
                OP_WAITPID,
                &[-1, 100, WUNTRACED],
                Some(&mut mem),
                None
            )
            .unwrap(),
            vec![ECHILD],
            "report-once"
        );
        // While stopped: an ordinary signal is HELD — the twin's sigcheck stays empty.
        assert_eq!(
            px(
                sync(&mut forked.handler),
                OP_SIGNAL,
                &[10, 0x77],
                None,
                None
            )
            .unwrap(),
            vec![0]
        );
        assert_eq!(
            px(&mut root_handler, OP_KILL, &[7, 10], None, None).unwrap(),
            vec![0]
        );
        assert_eq!(
            px(sync(&mut forked.handler), OP_SIGCHECK, &[], None, None).unwrap(),
            vec![0],
            "a stopped process delivers nothing"
        );
        // SIGCONT: the closure fires f(false); WCONTINUED reports once; the held 10 now delivers.
        assert_eq!(
            px(&mut root_handler, OP_KILL, &[7, SIGCONT as i64], None, None).unwrap(),
            vec![0]
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while dir.load(Ordering::SeqCst) != -1 {
            assert!(
                std::time::Instant::now() < deadline,
                "the continue fires f(false)"
            );
            std::thread::yield_now();
        }
        let r = px(
            &mut root_handler,
            OP_WAITPID,
            &[-1, 100, WCONTINUED],
            Some(&mut mem),
            None,
        )
        .unwrap();
        assert_eq!(r, vec![7], "waitpid(-1, WCONTINUED) reports the continue");
        let status = i32::from_le_bytes(mem.read_bytes(100, 4).unwrap().try_into().unwrap());
        assert_eq!(status, 0xffff, "the continued status word");
        assert_eq!(
            px(
                &mut root_handler,
                OP_WAITPID,
                &[-1, 100, WCONTINUED],
                Some(&mut mem),
                None
            )
            .unwrap(),
            vec![ECHILD],
            "report-once"
        );
        assert_eq!(
            px(sync(&mut forked.handler), OP_SIGCHECK, &[], None, None).unwrap(),
            vec![0x77],
            "the held signal delivers after the continue"
        );
        // A CAUGHT SIGTSTP never stops: ordinary pending.
        assert_eq!(
            px(
                sync(&mut forked.handler),
                OP_SIGNAL,
                &[SIGTSTP as i64, 0x99],
                None,
                None
            )
            .unwrap(),
            vec![0]
        );
        dir.store(0, Ordering::SeqCst);
        assert_eq!(
            px(&mut root_handler, OP_KILL, &[7, SIGTSTP as i64], None, None).unwrap(),
            vec![0]
        );
        assert_eq!(
            px(sync(&mut forked.handler), OP_SIGCHECK, &[], None, None).unwrap(),
            vec![0x99],
            "caught TSTP takes the pending path"
        );
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert_eq!(
            dir.load(Ordering::SeqCst),
            0,
            "no stop fired for a caught TSTP"
        );
    }

    /// func 0 `(host_proc_handle) -> i64`: `malloc(2)`, store `"hi"` into the returned buffer,
    /// `write(1, ptr, 2)`, then encode `write_result * 1_000_000 + ptr`. `malloc` hands out the aligned
    /// heap base (`20480`, above the #1094 NULL guard), `write` returns `2`, so the result is
    /// `2_020480` — and stdout is `"hi"`.
    const MALLOC_WRITE: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vph: i32) {\n\
  vsz = i64.const 2\n\
  vptr = call.cap 13 2 (i64) -> (i64) vph (vsz)\n\
  vh = i32.const 104\n\
  i32.store8 vptr vh\n\
  vone = i64.const 1\n\
  vp1 = i64.add vptr vone\n\
  vi = i32.const 105\n\
  i32.store8 vp1 vi\n\
  vfd = i64.const 1\n\
  vn = call.cap 13 0 (i64, i64, i64) -> (i64) vph (vfd, vptr, vsz)\n\
  vk = i64.const 1000000\n\
  vt = i64.mul vn vk\n\
  vr = i64.add vt vptr\n\
  return vr\n\
  }\n\
}\n";

    fn run_interp(src: &str, stdin: &[u8]) -> (Result<Vec<Value>, temen_interp::Trap>, Vec<u8>) {
        let m = parse_module(src).expect("parse");
        verify_module(&m).expect("verify");
        let mut host = Host::new();
        let (h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, stdin.to_vec());
        let mut fuel = 5_000_000u64;
        let r = run_capture_reserved_with_host(
            &m,
            0,
            &[Value::I32(h)],
            &mut fuel,
            &[0u8; WIN],
            0,
            &mut host,
        )
        .0;
        (r, posix.stdout())
    }

    fn run_jit(src: &str, stdin: &[u8]) -> (JitOutcome, Vec<u8>) {
        let m = parse_module(src).expect("parse");
        verify_module(&m).expect("verify");
        let mut host = Host::new();
        let (h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, stdin.to_vec());
        let jo = compile_and_run_capture_reserved_with_host(
            &m,
            0,
            &[h as i64],
            &[0u8; WIN],
            0,
            temen_run::cap_thunk,
            &mut host as *mut Host as *mut core::ffi::c_void,
        )
        .expect("jit")
        .0;
        (jo, posix.stdout())
    }

    /// func 0 `(handle) -> i64`: `read(0, buf, 8)` into a `malloc`'d buffer, then `write(1, buf, n)` —
    /// a cat-style echo. Returns `n` (bytes read); stdout is whatever stdin held.
    const READ_ECHO: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vph: i32) {\n\
  veight = i64.const 8\n\
  vbuf = call.cap 13 2 (i64) -> (i64) vph (veight)\n\
  vfd0 = i64.const 0\n\
  vn = call.cap 13 1 (i64, i64, i64) -> (i64) vph (vfd0, vbuf, veight)\n\
  vfd1 = i64.const 1\n\
  vw = call.cap 13 0 (i64, i64, i64) -> (i64) vph (vfd1, vbuf, vn)\n\
  return vn\n\
  }\n\
}\n";

    /// func 0 `(handle) -> i64`: `exit(42)` — never returns.
    const EXIT_42: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vph: i32) {\n\
  vc = i64.const 42\n\
  vx = call.cap 13 4 (i64) -> (i64) vph (vc)\n\
  vz = i64.const 0\n\
  return vz\n\
  }\n\
}\n";

    #[test]
    fn read_echo_matches_across_backends() {
        let (ir, iout) = run_interp(READ_ECHO, b"cat\n");
        let (jo, jout) = run_jit(READ_ECHO, b"cat\n");
        assert_eq!(ir, Ok(vec![Value::I64(4)]), "interp: read 4 bytes of stdin");
        assert_eq!(iout, b"cat\n", "interp: echoed stdin to stdout");
        assert!(
            matches!(jo, JitOutcome::Returned(ref s) if s == &[4]),
            "jit: read count must match interp, got {jo:?}"
        );
        assert_eq!(jout, iout, "jit: echoed output must match interp");
    }

    /// func 0 `(handle) -> i64`: `a = malloc(32)`, `b = malloc(32)`, `free(a)`, `c = malloc(32)`, then
    /// return `(c - a) * 1_000_000 + (b - a)`. A working free list reuses `a`'s exact block for `c`
    /// (`c - a == 0`), and `b` sits one 32-byte block above `a` (`b - a == 32`) → `32`. (Without reuse
    /// `c` would bump fresh to `a + 64`, giving `64_000032` — so the value is non-vacuous.)
    const MALLOC_FREE_REUSE: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vph: i32) {\n\
  vsz = i64.const 32\n\
  va = call.cap 13 2 (i64) -> (i64) vph (vsz)\n\
  vb = call.cap 13 2 (i64) -> (i64) vph (vsz)\n\
  vf = call.cap 13 3 (i64) -> (i64) vph (va)\n\
  vc = call.cap 13 2 (i64) -> (i64) vph (vsz)\n\
  vcva = i64.sub vc va\n\
  vbva = i64.sub vb va\n\
  vk = i64.const 1000000\n\
  vt = i64.mul vcva vk\n\
  vr = i64.add vt vbva\n\
  return vr\n\
  }\n\
}\n";

    #[test]
    fn free_list_reuses_a_freed_block_on_both() {
        let (ir, _iout) = run_interp(MALLOC_FREE_REUSE, b"");
        let (jo, _jout) = run_jit(MALLOC_FREE_REUSE, b"");
        // c reused a (diff 0); b is 32 bytes above a → 0*1_000_000 + 32 = 32.
        assert_eq!(
            ir,
            Ok(vec![Value::I64(32)]),
            "interp: free then malloc reuses the block"
        );
        assert!(
            matches!(jo, JitOutcome::Returned(ref s) if s == &[32]),
            "jit: allocator must match interp, got {jo:?}"
        );
    }

    #[test]
    fn exit_terminates_on_both_backends() {
        let (ir, _iout) = run_interp(EXIT_42, b"");
        let (jo, _jout) = run_jit(EXIT_42, b"");
        assert_eq!(ir, Err(temen_interp::Trap::Exit(42)), "interp: exit(42)");
        assert!(
            matches!(jo, JitOutcome::Exited(42)),
            "jit: exit(42) must terminate the domain, got {jo:?}"
        );
    }

    /// #800 — `free` coalesces adjacent blocks: three 1 KiB neighbors freed out of order merge back
    /// into one span that serves a 3 KiB request no single freed block could. (The regex
    /// differential's 30+ varied-size compile/free cycles exhausted a quarter-window heap without
    /// this.)
    #[test]
    fn free_coalesces_adjacent_blocks() {
        let mut w = new_world(Vec::new());
        let mut p = new_proc(4096, 8192);
        let mut cx = Ctx {
            w: &mut w,
            p: &mut p,
            wake_after: Vec::new(),
        };
        let a = cx.malloc(&[1024]);
        let b = cx.malloc(&[1024]);
        let c = cx.malloc(&[1024]);
        assert!(a > 0 && b > 0 && c > 0, "three live blocks");
        assert_eq!(cx.malloc(&[3072]), 0, "no room while all three are live");
        cx.free(&[a]);
        cx.free(&[c]);
        cx.free(&[b]);
        let big = cx.malloc(&[3072]);
        assert_eq!(
            big, a,
            "freed neighbors merged into one span serving a request bigger than any single block"
        );
    }

    #[test]
    fn malloc_store_write_matches_across_backends() {
        let (ir, iout) = run_interp(MALLOC_WRITE, b"");
        let (jo, jout) = run_jit(MALLOC_WRITE, b"");
        // Interpreter reference: malloc → 20480, write → 2, so 2*1_000_000 + 20480 = 2_020480; "hi" out.
        assert_eq!(
            ir,
            Ok(vec![Value::I64(2_020_480)]),
            "interp: malloc+write result"
        );
        assert_eq!(
            iout, b"hi",
            "interp: bytes written to stdout via the personality"
        );
        // JIT parity: the HostProc dispatches through the same Host path, so identical result + output.
        assert!(
            matches!(jo, JitOutcome::Returned(ref s) if s == &[2_020_480]),
            "jit: must match interp, got {jo:?}"
        );
        assert_eq!(jout, iout, "jit: stdout must match interp");
    }

    /// func 0 `(handle) -> i64`: `open("f", O_CREAT|O_RDWR)`, `write` "Hi!", `lseek` to 0, `read` it
    /// back, echo the bytes to stdout. Returns `fd * 1_000_000 + read_count`. The first file fd is `3`
    /// and 3 bytes round-trip → `3_000003`; stdout and the memfs file `"f"` are both `"Hi!"`.
    const FILE_ROUNDTRIP: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vph: i32) {\n\
  vpath = i64.const 16384\n\
  vfch = i32.const 102\n\
  i32.store8 vpath vfch\n\
  vplen = i64.const 1\n\
  vflags = i64.const 66\n\
  vfd = call.cap 13 5 (i64, i64, i64) -> (i64) vph (vpath, vplen, vflags)\n\
  a16 = i64.const 16400\n\
  cH = i32.const 72\n\
  i32.store8 a16 cH\n\
  a17 = i64.const 16401\n\
  ci = i32.const 105\n\
  i32.store8 a17 ci\n\
  a18 = i64.const 16402\n\
  cbang = i32.const 33\n\
  i32.store8 a18 cbang\n\
  vwlen = i64.const 3\n\
  vw = call.cap 13 0 (i64, i64, i64) -> (i64) vph (vfd, a16, vwlen)\n\
  vzero = i64.const 0\n\
  vsk = call.cap 13 7 (i64, i64, i64) -> (i64) vph (vfd, vzero, vzero)\n\
  a32 = i64.const 16416\n\
  veight = i64.const 8\n\
  vr = call.cap 13 1 (i64, i64, i64) -> (i64) vph (vfd, a32, veight)\n\
  vfd1 = i64.const 1\n\
  vso = call.cap 13 0 (i64, i64, i64) -> (i64) vph (vfd1, a32, vr)\n\
  vk = i64.const 1000000\n\
  vt = i64.mul vfd vk\n\
  vres = i64.add vt vr\n\
  return vres\n\
  }\n\
}\n";

    #[test]
    fn file_open_write_seek_read_matches_across_backends() {
        // Interpreter.
        let mut ih = Host::new();
        let (h, iposix) = grant(&mut ih, HEAP_BASE, HEAP_END, Vec::new());
        let m = parse_module(FILE_ROUNDTRIP).expect("parse");
        verify_module(&m).expect("verify");
        let mut fuel = 5_000_000u64;
        let ir = run_capture_reserved_with_host(
            &m,
            0,
            &[Value::I32(h)],
            &mut fuel,
            &[0u8; WIN],
            0,
            &mut ih,
        )
        .0;
        // JIT.
        let mut jh = Host::new();
        let (jhh, jposix) = grant(&mut jh, HEAP_BASE, HEAP_END, Vec::new());
        let jo = compile_and_run_capture_reserved_with_host(
            &m,
            0,
            &[jhh as i64],
            &[0u8; WIN],
            0,
            temen_run::cap_thunk,
            &mut jh as *mut Host as *mut core::ffi::c_void,
        )
        .expect("jit")
        .0;

        // fd 3, 3 bytes read → 3_000003; the file and the echoed stdout both hold "Hi!".
        assert_eq!(
            ir,
            Ok(vec![Value::I64(3_000_003)]),
            "interp: file roundtrip"
        );
        assert_eq!(iposix.stdout(), b"Hi!", "interp: echoed the file's bytes");
        assert_eq!(
            iposix.read_file("f").as_deref(),
            Some(&b"Hi!"[..]),
            "interp: memfs file written"
        );
        assert!(
            matches!(jo, JitOutcome::Returned(ref s) if s == &[3_000_003]),
            "jit: file roundtrip must match interp, got {jo:?}"
        );
        assert_eq!(
            jposix.stdout(),
            b"Hi!",
            "jit: echoed bytes must match interp"
        );
        assert_eq!(
            jposix.read_file("f").as_deref(),
            Some(&b"Hi!"[..]),
            "jit: memfs file written"
        );
    }

    /// func 0 `(handle) -> i64`: `unlink("g")` (a preloaded file → `0`), then `open("g", O_RDONLY)` (now
    /// gone → `-ENOENT`). Returns `unlink_result * 1000 + (-open_result)` = `0*1000 + 2` = `2`.
    const UNLINK_THEN_OPEN: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vph: i32) {\n\
  vpath = i64.const 16384\n\
  vg = i32.const 103\n\
  i32.store8 vpath vg\n\
  vplen = i64.const 1\n\
  vu = call.cap 13 8 (i64, i64) -> (i64) vph (vpath, vplen)\n\
  vflags = i64.const 0\n\
  vo = call.cap 13 5 (i64, i64, i64) -> (i64) vph (vpath, vplen, vflags)\n\
  vzero = i64.const 0\n\
  vneg = i64.sub vzero vo\n\
  vk = i64.const 1000\n\
  vt = i64.mul vu vk\n\
  vr = i64.add vt vneg\n\
  return vr\n\
  }\n\
}\n";

    #[test]
    fn unlink_removes_then_open_is_enoent_on_both() {
        let m = parse_module(UNLINK_THEN_OPEN).expect("parse");
        verify_module(&m).expect("verify");
        let mut ih = Host::new();
        let (h, iposix) = grant(&mut ih, HEAP_BASE, HEAP_END, Vec::new());
        iposix.write_file("g", b"x");
        let mut fuel = 5_000_000u64;
        let ir = run_capture_reserved_with_host(
            &m,
            0,
            &[Value::I32(h)],
            &mut fuel,
            &[0u8; WIN],
            0,
            &mut ih,
        )
        .0;
        let mut jh = Host::new();
        let (jhh, jposix) = grant(&mut jh, HEAP_BASE, HEAP_END, Vec::new());
        jposix.write_file("g", b"x");
        let jo = compile_and_run_capture_reserved_with_host(
            &m,
            0,
            &[jhh as i64],
            &[0u8; WIN],
            0,
            temen_run::cap_thunk,
            &mut jh as *mut Host as *mut core::ffi::c_void,
        )
        .expect("jit")
        .0;
        assert_eq!(
            ir,
            Ok(vec![Value::I64(2)]),
            "interp: unlink 0, then open -ENOENT"
        );
        assert_eq!(iposix.read_file("g"), None, "interp: file is gone");
        assert!(
            matches!(jo, JitOutcome::Returned(ref s) if s == &[2]),
            "jit: must match interp, got {jo:?}"
        );
        assert_eq!(jposix.read_file("g"), None, "jit: file is gone");
    }

    /// func 0 `(handle) -> i64`: `open("f", O_WRONLY|O_CREAT|O_TRUNC=577)` → fd, `dup2(fd, 1)` (redirect
    /// stdout onto the file), then `write(1, "Yo", 2)`. Because fd 1 now names the file, the bytes land in
    /// the memfs, **not** in captured stdout — the shell-redirect shape (`cmd > f`). Returns the write
    /// count (2). The `577` = `O_WRONLY(1) | O_CREAT(0o100) | O_TRUNC(0o1000)`.
    const DUP2_REDIRECT: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vph: i32) {\n\
  vp = i64.const 16484\n\
  vf = i32.const 102\n\
  i32.store8 vp vf\n\
  vlen = i64.const 1\n\
  vflags = i64.const 577\n\
  vfd = call.cap 13 5 (i64, i64, i64) -> (i64) vph (vp, vlen, vflags)\n\
  vone = i64.const 1\n\
  vd = call.cap 13 24 (i64, i64) -> (i64) vph (vfd, vone)\n\
  vsz = i64.const 2\n\
  vbuf = call.cap 13 2 (i64) -> (i64) vph (vsz)\n\
  vY = i32.const 89\n\
  i32.store8 vbuf vY\n\
  vbuf1 = i64.add vbuf vone\n\
  voo = i32.const 111\n\
  i32.store8 vbuf1 voo\n\
  vn = call.cap 13 0 (i64, i64, i64) -> (i64) vph (vone, vbuf, vsz)\n\
  return vn\n\
  }\n\
}\n";

    #[test]
    fn dup2_redirects_stdout_to_a_file_on_both_backends() {
        let (ir, iout) = run_interp(DUP2_REDIRECT, b"");
        let (jo, jout) = run_jit(DUP2_REDIRECT, b"");
        assert_eq!(ir, Ok(vec![Value::I64(2)]), "interp: write count 2");
        assert_eq!(
            iout, b"",
            "interp: nothing reached stdout — fd 1 was redirected to the file"
        );
        assert!(
            matches!(jo, JitOutcome::Returned(ref s) if s == &[2]),
            "jit: must match interp, got {jo:?}"
        );
        assert_eq!(jout, b"", "jit: nothing reached stdout either");
        // Both backends wrote "Yo" into the memfs file the redirected fd 1 named.
        let (mut ih, mut jh) = (Host::new(), Host::new());
        let (h, iposix) = grant(&mut ih, HEAP_BASE, HEAP_END, Vec::new());
        let (jhh, jposix) = grant(&mut jh, HEAP_BASE, HEAP_END, Vec::new());
        let m = parse_module(DUP2_REDIRECT).expect("parse");
        let mut fuel = 5_000_000u64;
        let _ = run_capture_reserved_with_host(
            &m,
            0,
            &[Value::I32(h)],
            &mut fuel,
            &[0u8; WIN],
            0,
            &mut ih,
        );
        compile_and_run_capture_reserved_with_host(
            &m,
            0,
            &[jhh as i64],
            &[0u8; WIN],
            0,
            temen_run::cap_thunk,
            &mut jh as *mut Host as *mut core::ffi::c_void,
        )
        .expect("jit");
        assert_eq!(
            iposix.read_file("f").as_deref(),
            Some(&b"Yo"[..]),
            "interp: file holds redirected bytes"
        );
        assert_eq!(
            jposix.read_file("f").as_deref(),
            Some(&b"Yo"[..]),
            "jit: file holds redirected bytes"
        );
    }

    #[test]
    fn pipe_dup_fcntl_over_the_fd_table() {
        // A host-level unit for the POSIX process/fd surface (slice 1). Exercises the whole fd model:
        // pipe round-trip, dup2 redirect + shared buffer, dup lowest-free, F_DUPFD ≥ arg, ESPIPE on a
        // pipe lseek, EBADF fail-closed, and stdio fds as ordinary (closable, reusable) table entries.
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        ctx!(posix, w_g, p_g, st);
        let mut win = vec![0u8; WIN];
        win[16..21].copy_from_slice(b"hello");
        let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);

        // pipe(fds@0) → 0, and stores [rfd=3, wfd=4] (the first free fds after stdio 0/1/2).
        assert_eq!(st.pipe(&[0], Some(&mut mem)).unwrap(), 0, "pipe returns 0");
        let got = mem.read_bytes(0, 8).unwrap();
        let rfd = i32::from_le_bytes(got[0..4].try_into().unwrap()) as i64;
        let wfd = i32::from_le_bytes(got[4..8].try_into().unwrap()) as i64;
        assert_eq!((rfd, wfd), (3, 4), "read end below write end (Linux order)");

        // write "hello" to the write end, then drain it from the read end.
        assert_eq!(
            st.write(&[wfd, 16, 5], Some(&mut mem)).unwrap(),
            5,
            "pipe write"
        );
        assert_eq!(
            st.read(&[rfd, 64, 5], Some(&mut mem)).unwrap(),
            5,
            "pipe read count"
        );
        assert_eq!(
            mem.read_bytes(64, 5).unwrap(),
            b"hello",
            "pipe delivered the bytes in order"
        );
        assert_eq!(
            st.read(&[rfd, 64, 5], Some(&mut mem)).unwrap(),
            0,
            "empty pipe reads 0 (EOF)"
        );
        // Reading a write end / writing a read end is -EBADF (wrong direction).
        assert_eq!(
            st.read(&[wfd, 64, 5], Some(&mut mem)).unwrap(),
            EBADF,
            "read a write end is EBADF"
        );
        assert_eq!(
            st.write(&[rfd, 16, 5], Some(&mut mem)).unwrap(),
            EBADF,
            "write a read end is EBADF"
        );
        // A pipe is not seekable.
        assert_eq!(
            st.lseek(&[rfd, 0, SEEK_SET]),
            ESPIPE,
            "lseek on a pipe is ESPIPE"
        );

        // dup2(wfd, 8): fd 8 becomes a second write end sharing the same buffer.
        assert_eq!(st.dup2(&[wfd, 8]), 8, "dup2 returns newfd");
        assert_eq!(
            st.write(&[8, 16, 5], Some(&mut mem)).unwrap(),
            5,
            "write via the dup'd end"
        );
        assert_eq!(
            st.read(&[rfd, 64, 5], Some(&mut mem)).unwrap(),
            5,
            "the original read end sees it"
        );
        assert_eq!(
            mem.read_bytes(64, 5).unwrap(),
            b"hello",
            "shared buffer, same bytes"
        );
        // dup2(fd, fd) is a no-op; dup2 of an unopened old fd is EBADF.
        assert_eq!(st.dup2(&[wfd, wfd]), wfd, "dup2(fd, fd) is a no-op");
        assert_eq!(st.dup2(&[99, 9]), EBADF, "dup2 of an unopened fd is EBADF");

        // dup(rfd) → lowest free fd (5, since 3/4 and 8 are taken).
        assert_eq!(st.dup(&[rfd]), 5, "dup takes the lowest free fd");
        // F_DUPFD ≥ 10 → 10; a bad fd is EBADF; an unknown cmd is EINVAL.
        assert_eq!(
            st.fcntl(&[rfd, F_DUPFD, 10]),
            10,
            "F_DUPFD honours the floor"
        );
        assert_eq!(
            st.fcntl(&[rfd, F_SETFD, 1]),
            0,
            "F_SETFD is an accepted no-op"
        );
        assert_eq!(
            st.fcntl(&[99, F_DUPFD, 0]),
            EBADF,
            "fcntl on a bad fd is EBADF"
        );
        assert_eq!(
            st.fcntl(&[rfd, 999, 0]),
            EINVAL,
            "unknown fcntl cmd is EINVAL"
        );

        // stdio fds are ordinary table entries: close(1) then write(1,…) is EBADF, and the next open
        // reuses fd 1 (lowest free). Restoring via dup2 makes fd 1 a stdout sink again.
        assert_eq!(st.close(&[1]), 0, "close(1) succeeds");
        assert_eq!(
            st.write(&[1, 16, 5], Some(&mut mem)).unwrap(),
            EBADF,
            "write to a closed fd 1 is EBADF"
        );
        assert_eq!(st.close(&[1]), EBADF, "double close is EBADF");
    }

    /// #1883 — a command is granted once, however many paths name it: every path runs that grant.
    #[test]
    fn an_executable_is_granted_once_at_every_path() {
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        let m = temen_text::parse_module(
            "memory 16\nfunc () -> () {\nblock 0 () {\n  return\n  }\n}\n",
        )
        .expect("parse");
        let paths = ["/work/bin/c", "/bin/c"];
        posix.grant_executable(&mut host, &temen_interp::PreparedModule::new(m), &paths);
        let w = posix.world.lock().unwrap();
        let handles: Vec<i32> = paths
            .iter()
            .map(|p| match w.commands.iter().find(|(n, _)| n == p) {
                Some((_, Command::Module { handle, win_log2 })) => {
                    assert_eq!(*win_log2, 16, "{p} runs in the module's declared window");
                    *handle
                }
                _ => panic!("{p} is not a registered module"),
            })
            .collect();
        assert_eq!(handles[0], handles[1], "one grant behind both paths");
        assert!(w.executables.contains("/bin/c") && w.executables.contains("/work/bin/c"));
    }

    /// #1768 — `execve` changes nothing the exec replaces until an engine COMMITS the image-replace.
    /// With no caller-request door (no engine to serve it) it is `-ENOSYS` before anything is resolved
    /// or written. With a door it only stages: the request goes out, and the caller's args region and
    /// argv stay as they were — an engine that then refuses returns to an untouched caller — until
    /// [`SignalDoor::exec_commit`] hands the blob over and replaces the argv, once.
    #[test]
    fn execve_stages_its_argv_and_only_a_commit_applies_it() {
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        posix.register_executable("/bin/c", 5, 16);
        let args_base = temen_ir::module_args_base() as usize;
        let mut win = vec![0u8; WIN];
        win[100_000..100_007].copy_from_slice(b"/bin/c\0");
        win[100_100..100_102].copy_from_slice(b"x\0");
        win[100_200..100_208].copy_from_slice(&100_100u64.to_le_bytes()); // argv = ["x", NULL]
        let call = [100_000, 100_200, 0];
        let argv_before = posix.root.lock().unwrap().args.clone();

        // No door: refused up front, nothing touched.
        {
            ctx!(posix, w_g, p_g, st);
            let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
            assert_eq!(st.execve(&call, Some(&mut mem)).unwrap(), ENOSYS);
        }
        assert!(
            win[args_base..args_base + 64].iter().all(|&b| b == 0),
            "args region written"
        );
        assert_eq!(
            posix.root.lock().unwrap().args,
            argv_before,
            "argv replaced"
        );

        // A door: the request goes out, and still nothing the exec replaces has changed.
        let (door, _armed) = cap_signal_source(&posix);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let rec = Arc::clone(&seen);
        door.set_park_request(Arc::new(move |ev| rec.lock().unwrap().push(ev)));
        {
            ctx!(posix, w_g, p_g, st);
            let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
            assert_eq!(st.execve(&call, Some(&mut mem)).unwrap(), ENOSYS);
        }
        assert_eq!(
            *seen.lock().unwrap(),
            vec![temen_interp::ParkEvent::ExecSelf {
                cmd: temen_interp::ExecCmd::Granted(5)
            }]
        );
        assert!(
            win[args_base..args_base + 64].iter().all(|&b| b == 0),
            "args region written"
        );
        assert_eq!(
            posix.root.lock().unwrap().args,
            argv_before,
            "argv replaced"
        );

        // The commit: the blob for the new image's args region, and the argv, exactly once.
        assert_eq!(
            door.exec_commit(),
            Some(temen_ir::write_args_blob(&[b"x"], &[]))
        );
        assert_eq!(posix.root.lock().unwrap().args, vec!["x".to_string()]);
        assert_eq!(
            door.exec_commit(),
            None,
            "a commit consumes the staged exec"
        );
    }

    /// `pspawn` stages the new process whole and leaves the caller as it was: the caller's fork with
    /// the file actions applied (the pipe's read end onto stdin, both ends closed, a `chdir`), and the
    /// exec it starts with, its relative path resolved in the directory the actions leave. The engine
    /// takes the plan with the request and commits it to the process it mints, whose exec then
    /// carries only the pipe end a descriptor still names.
    #[test]
    fn pspawn_stages_the_child_and_leaves_the_caller_as_it_was() {
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        posix.register_executable("/bin/c", 5, 16);
        let mut win = vec![0u8; WIN];
        let put = |win: &mut [u8], at: usize, words: &[u64]| {
            for (i, w) in words.iter().enumerate() {
                win[at + i * 8..at + i * 8 + 8].copy_from_slice(&w.to_le_bytes());
            }
        };
        win[100_100..100_102].copy_from_slice(b"c\0");
        win[100_200..100_205].copy_from_slice(b"/bin\0");
        win[100_300..100_302].copy_from_slice(b"x\0");
        put(&mut win, 100_400, &[100_300, 0]); // argv = ["x", NULL]
        let (rfd, wfd) = (3, 4); // the pipe's ends, adopted below over handles 11 and 12
        put(
            &mut win,
            100_600,
            &[
                PSPAWN_DUP2,
                rfd,
                0,
                0, //
                PSPAWN_CLOSE,
                rfd,
                0,
                0, //
                PSPAWN_CLOSE,
                wfd,
                0,
                0, //
                PSPAWN_CHDIR,
                0,
                0,
                100_200,
            ],
        );
        let request = |win: &mut [u8], nactions: u64| {
            put(win, 100_000, &[100_100, 100_400, 0, 100_600, nactions]);
        };
        request(&mut win, 4);
        {
            ctx!(posix, w_g, p_g, st);
            let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
            assert_eq!(
                st.pipe_adopt(&[11, 12, 100_500], Some(&mut mem)).unwrap(),
                0
            );
            // No door: refused up front.
            assert_eq!(st.pspawn(&[100_000], Some(&mut mem)).unwrap(), ENOSYS);
        }
        assert!(posix.root.lock().unwrap().pending_spawn.is_none());

        let (door, _armed) = cap_signal_source(&posix);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let rec = Arc::clone(&seen);
        door.set_park_request(Arc::new(move |ev| rec.lock().unwrap().push(ev)));
        let spawn = |win: &mut Vec<u8>| -> i64 {
            ctx!(posix, w_g, p_g, st);
            let mut mem = temen_interp::WindowMem::new(win, WIN as u64);
            st.pspawn(&[100_000], Some(&mut mem)).unwrap()
        };
        // Refusals stage nothing and ask for nothing.
        put(&mut win, 101_000, &[PSPAWN_DUP2, 9, 0, 0]);
        put(&mut win, 100_000, &[100_100, 100_400, 0, 101_000, 1]);
        assert_eq!(spawn(&mut win), EBADF, "dup2 from a closed fd");
        put(&mut win, 101_000, &[99, 0, 0, 0]);
        assert_eq!(spawn(&mut win), EINVAL, "an unknown action");
        put(&mut win, 100_000, &[100_100, 100_400, 0, 100_600, 3]);
        assert_eq!(spawn(&mut win), ENOENT, "`c` without the chdir is `/c`");
        assert!(
            seen.lock().unwrap().is_empty(),
            "a refusal asks for nothing"
        );
        assert!(posix.root.lock().unwrap().pending_spawn.is_none());

        request(&mut win, 4);
        assert_eq!(
            spawn(&mut win),
            ENOSYS,
            "the placeholder: the engine answers"
        );
        assert_eq!(
            *seen.lock().unwrap(),
            vec![temen_interp::ParkEvent::SpawnSelf {
                cmd: temen_interp::ExecCmd::Granted(5)
            }]
        );
        {
            let root = posix.root.lock().unwrap();
            assert_eq!(root.cwd, "/", "the caller's directory");
            assert!(
                matches!(root.fds[3], Some(FdEntry::CorePipe(_))),
                "the caller's fds"
            );
            assert!(matches!(root.fds[4], Some(FdEntry::CorePipe(_))));
            assert!(root.pending_exec.is_none(), "the caller's exec");
        }
        let plan = door.spawn_take().expect("staged");
        assert!(door.spawn_take().is_none(), "taken once");

        // The engine mints the process (the fork factory, as `Host::fork_powerbox` runs it) and
        // commits the plan to it.
        let forked = fork_factory(Arc::clone(&posix.world), Arc::clone(&posix.root))(7)
            .expect("the twin fits");
        let (child, _) = forked.signal.expect("the child's door");
        child.spawn_commit(plan);
        assert_eq!(
            child.exec_keeps(),
            Some(vec![11]),
            "stdin's end, and only it"
        );
        assert_eq!(
            child.exec_commit(),
            Some(temen_ir::write_args_blob(&[b"x"], &[]))
        );
        let root = posix.root.lock().unwrap();
        let w = posix.world.lock().unwrap();
        let Some(ProcEntry::Live(c)) = w.procs.get(&7) else {
            panic!("the child is registered live");
        };
        let c = c.lock().unwrap();
        assert_eq!((c.ppid, c.cwd.as_str()), (root.pid, "/bin"));
        assert_eq!(c.args, vec!["x".to_string()]);
        assert!(c.fds[3].is_none() && c.fds[4].is_none());
        assert!(matches!(c.fds[0], Some(FdEntry::CorePipe(_))));
    }

    /// #763 — a memfs file holding a runnable module's encoding is a program the process built:
    /// `execve` stages its bytes and asks for [`temen_interp::ExecCmd::Staged`], which the engine
    /// promotes through the process's `ModuleLoader`. Any other memfs file stays `-EACCES`.
    /// `exec_resolve`, which can only report a registered handle, refuses a built program. An image
    /// declaring a window larger than the caller's is `-E2BIG` before anything is staged, and the
    /// commit clears the staged image.
    #[test]
    fn execve_of_a_built_program_stages_its_image() {
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        let module = |size_log2| {
            temen_encode::encode_module(&temen_ir::Module {
                memory: Some(temen_ir::Memory {
                    size_log2,
                    shadow: None,
                }),
                ..temen_ir::Module::default()
            })
        };
        let prog = module(16);
        posix.write_file("/out/prog", &prog);
        posix.write_file("/out/big", &module(40));
        posix.write_file("/out/notes", b"not a program");
        let (door, _armed) = cap_signal_source(&posix);
        let seen = Arc::new(Mutex::new(Vec::new()));
        let rec = Arc::clone(&seen);
        door.set_park_request(Arc::new(move |ev| rec.lock().unwrap().push(ev)));
        let mut win = vec![0u8; WIN];
        win[100_100..100_102].copy_from_slice(b"x\0");
        win[100_200..100_208].copy_from_slice(&100_100u64.to_le_bytes()); // argv = ["x", NULL]
        let mut run = |path: &str, op: &str| -> i64 {
            win[100_000..100_000 + path.len()].copy_from_slice(path.as_bytes());
            win[100_000 + path.len()] = 0;
            ctx!(posix, w_g, p_g, st);
            let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
            let r = match op {
                "execve" => st.execve(&[100_000, 100_200, 0], Some(&mut mem)),
                _ => st.exec_resolve(&[100_000, path.len() as i64], Some(&mut mem)),
            };
            r.unwrap()
        };

        assert_eq!(run("/out/notes", "execve"), EACCES, "not an executable");
        assert_eq!(
            run("/out/big", "execve"),
            E2BIG,
            "window larger than the caller's"
        );
        assert_eq!(
            run("/out/prog", "exec_resolve"),
            EACCES,
            "no handle to report"
        );
        assert!(
            seen.lock().unwrap().is_empty(),
            "a refusal asks for nothing"
        );
        assert_eq!(door.exec_image(), None);

        assert_eq!(
            run("out/prog", "execve"),
            ENOSYS,
            "found relative to the cwd"
        );
        seen.lock().unwrap().clear();
        assert_eq!(
            run("/out/prog", "execve"),
            ENOSYS,
            "the request's placeholder"
        );
        assert_eq!(
            *seen.lock().unwrap(),
            vec![temen_interp::ParkEvent::ExecSelf {
                cmd: temen_interp::ExecCmd::Staged
            }]
        );
        assert_eq!(door.exec_image().as_deref(), Some(prog.as_slice()));
        assert_eq!(
            door.exec_commit(),
            Some(temen_ir::write_args_blob(&[b"x"], &[]))
        );
        assert_eq!(
            door.exec_image(),
            None,
            "the commit clears the staged image"
        );
    }

    /// An exec renames the process's pipe ends, and each end moves once, from the handle it had
    /// before: the new numbers can be other ends' old ones, and dup'd fds share one token. Here the
    /// end dup'd onto two fds moves 5 → 6 and must stay there, not follow the other end's 6 → 7.
    #[test]
    fn an_exec_moves_each_pipe_end_once() {
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        let dup = Arc::new(CorePipeToken::new(5));
        let other = Arc::new(CorePipeToken::new(6));
        posix.root.lock().unwrap().fds = vec![
            Some(FdEntry::CorePipe(Arc::clone(&dup))),
            Some(FdEntry::CorePipe(Arc::clone(&dup))),
            Some(FdEntry::CorePipe(Arc::clone(&other))),
        ];
        (cap_exec_remap_hook(&posix))(&[(5, 6), (6, 7)]);
        assert_eq!((dup.get(), other.get()), (6, 7));
    }

    /// A registered executable is a file: an `execve` finds it where its path resolves against the
    /// cwd, as every file op finds a file — not by the spelling it was registered under.
    #[test]
    fn an_executable_is_found_where_its_path_resolves() {
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        posix.register_executable("/work/bin/c", 5, 16);
        posix.register_executable("tools/t", 6, 16);
        let mut win = vec![0u8; WIN];
        let mut resolve = |path: &str| -> i64 {
            win[100_000..100_000 + path.len()].copy_from_slice(path.as_bytes());
            ctx!(posix, w_g, p_g, st);
            let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
            st.exec_resolve(&[100_000, path.len() as i64], Some(&mut mem))
                .unwrap()
        };
        assert_eq!(resolve("/work/bin/c"), 5);
        assert_eq!(resolve("bin/c"), ENOENT, "from `/`, `bin/c` is `/bin/c`");
        assert_eq!(
            resolve("tools/t"),
            6,
            "registered relative: rooted, as a seed is"
        );
        posix.set_cwd("/work");
        assert_eq!(posix.cwd(), "/work");
        assert_eq!(resolve("bin/c"), 5, "found relative to the cwd");
        assert_eq!(resolve("tools/t"), ENOENT, "`/work/tools/t`: no such file");
        assert_eq!(resolve("/tools/t"), 6);
    }

    #[test]
    fn signal_kill_sigcheck_l0_doorbell() {
        // Host-level unit for the L0 signal doorbell (slice 3): install dispositions, raise (guest `kill`
        // and embedder `raise_signal`), and poll — caught signals deliver their handler once, ignored and
        // default ones are dropped, lowest number first.
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        ctx!(posix, w_g, p_g, st);

        assert_eq!(st.sigcheck(), 0, "nothing pending");
        // Install then re-install a caught handler for SIGINT(2); `signal` returns the previous.
        assert_eq!(
            st.signal(&[2, 0xABCD]),
            SIG_DFL,
            "first signal returns SIG_DFL"
        );
        assert_eq!(
            st.signal(&[2, 0x1234]),
            0xABCD,
            "signal returns the prior handler"
        );
        // Raise (guest kill), poll delivers the handler once, then it's cleared.
        assert_eq!(st.kill(&[0, 2]), 0, "kill raises");
        assert_eq!(
            st.sigcheck(),
            0x1234,
            "sigcheck delivers the caught handler"
        );
        assert_eq!(st.sigcheck(), 0, "delivered once, then cleared");

        // An ignored signal is raised but dropped, never delivered.
        assert_eq!(st.signal(&[15, SIG_IGN]), SIG_DFL, "SIGTERM set to SIG_IGN");
        st.kill(&[0, 15]);
        assert_eq!(st.sigcheck(), 0, "ignored signal is dropped");
        // A default-disposition signal (never `signal`'d) is likewise dropped in L0.
        st.kill(&[0, 3]);
        assert_eq!(st.sigcheck(), 0, "default-disposition signal dropped in L0");

        // Lowest-numbered caught signal delivers first.
        st.signal(&[10, 0xAA]);
        st.signal(&[7, 0xBB]);
        st.kill(&[0, 10]);
        st.kill(&[0, 7]);
        assert_eq!(st.sigcheck(), 0xBB, "signal 7 before signal 10");
        assert_eq!(st.sigcheck(), 0xAA, "then signal 10");
        assert_eq!(st.sigcheck(), 0, "drained");

        // Range / probe edges.
        assert_eq!(st.signal(&[0, 5]), EINVAL, "signum 0 is EINVAL");
        assert_eq!(st.signal(&[64, 5]), EINVAL, "signum 64 out of range");
        assert_eq!(st.kill(&[0, 0]), 0, "kill(pid, 0) is a liveness no-op");
        assert_eq!(
            st.kill(&[0, 99]),
            EINVAL,
            "kill with a bad signal is EINVAL"
        );
        assert_eq!(st.sigcheck(), 0, "the probe/edge calls raised nothing");

        // The embedder's door (a terminal ^C) reaches the still-installed SIGINT handler. Release
        // the guards (the `Ctx` view only borrows them) before `raise_signal` re-locks the root proc.
        let _ = st;
        drop(p_g);
        drop(w_g);
        posix.raise_signal(2);
        ctx!(posix, w_g, p_g, st);
        assert_eq!(
            st.sigcheck(),
            0x1234,
            "raise_signal delivers to the caught handler"
        );

        // #796: the signal mask **holds** a pending blocked signal — `sigcheck` skips it and leaves it
        // pending, until it is unblocked. (`sigprocmask` itself needs guest memory to read the sigset;
        // the compiled-C `c_posix` tests cover that path on both backends. Here we drive the mask field
        // directly to unit-test the `sigcheck` hold-vs-deliver decision.)
        st.signal(&[4, 0xCAFE]); // catch signal 4
        st.p.sig_mask = 1 << 4; // block it
        st.kill(&[0, 4]); // raise -> pending but blocked
        assert_eq!(
            st.sigcheck(),
            0,
            "a blocked pending signal is held, not delivered"
        );
        assert_eq!(
            st.p.sig_pending & (1 << 4),
            1 << 4,
            "the held signal stays pending across the poll"
        );
        st.p.sig_mask = 0; // unblock
        assert_eq!(st.sigcheck(), 0xCAFE, "delivered once unblocked");
        assert_eq!(st.sigcheck(), 0, "delivered exactly once");
    }

    // func 0 `(handle) -> i64`: `signal(SIGINT=2, 999)` (a caught handler), `kill(0, 2)` (raise), then
    // `sigcheck(_)` — which must return the installed handler `999`. Ops: signal=30, kill=31, sigcheck=32.
    const SIG_DOORBELL: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vph: i32) {\n\
  vsig = i64.const 2\n\
  vh = i64.const 999\n\
  vprev = call.cap 13 30 (i64, i64) -> (i64) vph (vsig, vh)\n\
  vz = i64.const 0\n\
  vk = call.cap 13 31 (i64, i64) -> (i64) vph (vz, vsig)\n\
  vc = call.cap 13 32 (i64) -> (i64) vph (vz)\n\
  return vc\n\
  }\n\
}\n";

    #[test]
    fn signal_doorbell_round_trips_on_both_backends() {
        let (ir, _) = run_interp(SIG_DOORBELL, b"");
        let (jo, _) = run_jit(SIG_DOORBELL, b"");
        assert_eq!(
            ir,
            Ok(vec![Value::I64(999)]),
            "interp: signal→kill→sigcheck delivers the installed handler"
        );
        assert!(
            matches!(jo, JitOutcome::Returned(ref s) if s == &[999]),
            "jit: doorbell must match interp, got {jo:?}"
        );
    }

    /// func 0 `(handle) -> i64`: `getenv("PATH")` (name bytes staged at offset 0 by the harness), then
    /// `write(1, ptr, 4)` echoing the first 4 bytes of the value to stdout, and return the returned
    /// pointer. With `PATH=/bin` staged host-side, `getenv` materializes `"/bin\0"` in the arena at the
    /// heap base (`20480`, above the #1094 NULL guard) and returns it; stdout is `"/bin"`.
    const GETENV_ECHO: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vph: i32) {\n\
  vp = i64.const 16384\n\
  vP = i32.const 80\n\
  i32.store8 vp vP\n\
  vp1 = i64.const 16385\n\
  vA = i32.const 65\n\
  i32.store8 vp1 vA\n\
  vp2 = i64.const 16386\n\
  vT = i32.const 84\n\
  i32.store8 vp2 vT\n\
  vp3 = i64.const 16387\n\
  vH = i32.const 72\n\
  i32.store8 vp3 vH\n\
  vnlen = i64.const 4\n\
  vptr = call.cap 13 11 (i64, i64) -> (i64) vph (vp, vnlen)\n\
  vfd1 = i64.const 1\n\
  vfour = i64.const 4\n\
  vw = call.cap 13 0 (i64, i64, i64) -> (i64) vph (vfd1, vptr, vfour)\n\
  return vptr\n\
  }\n\
}\n";

    #[test]
    fn getenv_returns_stable_ptr_and_value_on_both() {
        let m = parse_module(GETENV_ECHO).expect("parse");
        verify_module(&m).expect("verify");
        // Interpreter.
        let mut ih = Host::new();
        let (h, iposix) = grant(&mut ih, HEAP_BASE, HEAP_END, Vec::new());
        iposix.set_env("PATH", "/bin");
        let mut fuel = 5_000_000u64;
        let ir = run_capture_reserved_with_host(
            &m,
            0,
            &[Value::I32(h)],
            &mut fuel,
            &[0u8; WIN],
            0,
            &mut ih,
        )
        .0;
        // JIT.
        let mut jh = Host::new();
        let (jhh, jposix) = grant(&mut jh, HEAP_BASE, HEAP_END, Vec::new());
        jposix.set_env("PATH", "/bin");
        let jo = compile_and_run_capture_reserved_with_host(
            &m,
            0,
            &[jhh as i64],
            &[0u8; WIN],
            0,
            temen_run::cap_thunk,
            &mut jh as *mut Host as *mut core::ffi::c_void,
        )
        .expect("jit")
        .0;
        // getenv materializes "/bin\0" at the aligned heap base (20480) and returns it.
        assert_eq!(
            ir,
            Ok(vec![Value::I64(HEAP_BASE as i64)]),
            "interp: getenv returns the arena pointer"
        );
        assert_eq!(iposix.stdout(), b"/bin", "interp: echoed the env value");
        assert!(
            matches!(jo, JitOutcome::Returned(ref s) if s == &[HEAP_BASE as i64]),
            "jit: getenv pointer must match interp, got {jo:?}"
        );
        assert_eq!(
            jposix.stdout(),
            b"/bin",
            "jit: echoed value must match interp"
        );
    }

    /// FORK.md PR 5 — `temen_posix::grant` is **forkable**: the fork factory (`cap`'s `make`) mints libc
    /// handlers over the *same* shared `Inner` (memfs + fd table + cwd/env), so a `fork()` twin's libc
    /// inherits the parent's open-file state — POSIX fork-shares-open-file-descriptions. This pins the
    /// factory half at the personality level: a handler minted by the factory sees a file the shared
    /// `Posix` handle wrote host-side. (The interp half — `fork_powerbox` carrying the factory across a
    /// twin — is pinned by `temen-interp`'s `fork_carries_a_forkable_host_proc_via_its_factory`.)
    ///
    /// func 0 `(handle) -> i64`: stage `"greet"` at offset 16384 (above the #1094 NULL guard),
    /// `open(., 5, O_RDONLY)` → fd, `read(fd, buf=16416, 3)`, `write(1, buf, 3)` echoing to stdout,
    /// return the byte count.
    const READ_GREET: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vph: i32) {\n\
  vp0 = i64.const 16384\n\
  vg = i32.const 103\n\
  i32.store8 vp0 vg\n\
  vp1 = i64.const 16385\n\
  vr = i32.const 114\n\
  i32.store8 vp1 vr\n\
  vp2 = i64.const 16386\n\
  ve = i32.const 101\n\
  i32.store8 vp2 ve\n\
  vp3 = i64.const 16387\n\
  ve2 = i32.const 101\n\
  i32.store8 vp3 ve2\n\
  vp4 = i64.const 16388\n\
  vt = i32.const 116\n\
  i32.store8 vp4 vt\n\
  vpath = i64.const 16384\n\
  vplen = i64.const 5\n\
  vflags = i64.const 0\n\
  vfd = call.cap 13 5 (i64, i64, i64) -> (i64) vph (vpath, vplen, vflags)\n\
  vbuf = i64.const 16416\n\
  vcap = i64.const 3\n\
  vn = call.cap 13 1 (i64, i64, i64) -> (i64) vph (vfd, vbuf, vcap)\n\
  vfd1 = i64.const 1\n\
  vw = call.cap 13 0 (i64, i64, i64) -> (i64) vph (vfd1, vbuf, vn)\n\
  return vn\n\
  }\n\
}\n";

    #[test]
    fn grant_is_forkable_and_the_factory_shares_the_memfs() {
        let m = parse_module(READ_GREET).expect("parse");
        verify_module(&m).expect("verify");
        // `cap()` exposes the fork factory `make` — the exact factory `grant` now registers as forkable.
        // A handler minted from it (a `fork()` twin's libc) must observe the shared memfs.
        let (posix, make) = cap(HEAP_BASE, HEAP_END, Vec::new());
        posix.write_file("greet", b"hi!"); // host writes into the shared memfs
        let mut host = Host::new();
        let (f, state) = make(); // a factory-minted libc handler (the twin's libc)
        let h = host.grant_host_proc(HostProcGrant::new(ProcHandler::Sync(f), state));
        let mut fuel = 5_000_000u64;
        let ir = run_capture_reserved_with_host(
            &m,
            0,
            &[Value::I32(h)],
            &mut fuel,
            &[0u8; WIN],
            0,
            &mut host,
        )
        .0;
        assert_eq!(
            ir,
            Ok(vec![Value::I64(3)]),
            "read 3 bytes through the factory-minted libc handler"
        );
        assert_eq!(
            posix.stdout(),
            b"hi!",
            "the factory-minted handler shared the parent's memfs — fork-shares-fds"
        );
    }

    /// func 0 `(handle) -> i64`: `chdir("/tmp")` (path bytes staged at offset 16384, above the #1094
    /// NULL guard), then `getcwd(buf, 8)` into a scratch window buffer, echo the result (minus its NUL)
    /// to stdout, and return `chdir_result * 1_000_000 + getcwd_ptr`. A working roundtrip: `chdir` → `0`,
    /// `getcwd` writes `"/tmp\0"` and returns the buffer offset (16416) → `0*1_000_000 + 16416 = 16416`;
    /// stdout is `"/tmp"`.
    const CHDIR_GETCWD: &str = "memory 17\n\
func (i32) -> (i64) {\n\
block 0 (vph: i32) {\n\
  vp = i64.const 16384\n\
  vsl = i32.const 47\n\
  i32.store8 vp vsl\n\
  vp1 = i64.const 16385\n\
  vt = i32.const 116\n\
  i32.store8 vp1 vt\n\
  vp2 = i64.const 16386\n\
  vm = i32.const 109\n\
  i32.store8 vp2 vm\n\
  vp3 = i64.const 16387\n\
  vpc = i32.const 112\n\
  i32.store8 vp3 vpc\n\
  vplen = i64.const 4\n\
  vcd = call.cap 13 10 (i64, i64) -> (i64) vph (vp, vplen)\n\
  vbuf = i64.const 16416\n\
  veight = i64.const 8\n\
  vgc = call.cap 13 9 (i64, i64) -> (i64) vph (vbuf, veight)\n\
  vfd1 = i64.const 1\n\
  vfour = i64.const 4\n\
  vw = call.cap 13 0 (i64, i64, i64) -> (i64) vph (vfd1, vbuf, vfour)\n\
  vk = i64.const 1000000\n\
  vtt = i64.mul vcd vk\n\
  vr = i64.add vtt vgc\n\
  return vr\n\
  }\n\
}\n";

    #[test]
    fn chdir_then_getcwd_roundtrips_on_both() {
        let (ir, iout) = run_interp(CHDIR_GETCWD, b"");
        let (jo, jout) = run_jit(CHDIR_GETCWD, b"");
        // chdir 0, getcwd returns buf (16416) → 0*1_000_000 + 16416 = 16416; stdout "/tmp".
        assert_eq!(
            ir,
            Ok(vec![Value::I64(16416)]),
            "interp: chdir then getcwd roundtrip"
        );
        assert_eq!(iout, b"/tmp", "interp: getcwd wrote the new cwd");
        assert!(
            matches!(jo, JitOutcome::Returned(ref s) if s == &[16416]),
            "jit: roundtrip must match interp, got {jo:?}"
        );
        assert_eq!(jout, iout, "jit: getcwd output must match interp");
    }

    #[test]
    fn setenv_updates_and_getenv_repoints_at_the_new_value() {
        // A host-level unit for the setenv/getenv cache-invalidation contract (no guest module needed):
        // getenv caches a pointer; setenv must invalidate it so the next getenv reflects the new value.
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        ctx!(posix, w_g, p_g, st);
        // Stage the name "K" at offset 0 and value "v2" at offset 8 in a scratch window.
        let mut win = vec![0u8; WIN];
        win[0] = b'K';
        win[8] = b'v';
        win[9] = b'2';
        let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
        // setenv("K", "v1", overwrite=1): name@0 len 1, value staged separately — reuse offset 8 with "v1".
        Env::set(&mut st.p.env, None, true, "K".into(), "v1".into());
        // getenv("K") materializes "v1\0" and caches the pointer.
        let p1 = st.getenv(&[0, 1], Some(&mut mem)).unwrap();
        assert!(p1 > 0, "getenv returns a non-null arena pointer");
        // setenv("K", "v2", overwrite=1): name@0 len1, value@8 len2.
        let r = st.setenv(&[0, 1, 8, 2, 1], Some(&mut mem)).unwrap();
        assert_eq!(r, 0, "setenv succeeds");
        // getenv("K") now re-materializes at a *fresh* pointer holding "v2\0".
        let p2 = st.getenv(&[0, 1], Some(&mut mem)).unwrap();
        assert_ne!(p2, p1, "setenv invalidated the cached getenv pointer");
        let got = mem.read_bytes(p2 as u64, 3).unwrap();
        assert_eq!(got, b"v2\0", "getenv reflects the setenv'd value");
        // overwrite=0 on an existing name is a no-op (keeps "v2").
        let r0 = st.setenv(&[0, 1, 8, 2, 0], Some(&mut mem)).unwrap();
        assert_eq!(r0, 0, "setenv(overwrite=0) on existing name returns 0");
        assert_eq!(
            st.p.env.vars.get("K").map(String::as_str),
            Some("v2"),
            "overwrite=0 kept the existing value"
        );
    }

    #[test]
    fn relative_paths_resolve_against_the_cwd() {
        // #1596. The personality has always stored a cwd, returned it from `getcwd` and let `chdir`
        // set it — while no path op consulted it. So `chdir` succeeded and changed nothing, and a
        // relative path could never match an absolute memfs key. hexer hit it as soon as it could
        // map files: it derives its sibling index relatively, asked for `m.s.idx.nif`, and the
        // memfs held `/m.s.idx.nif`.
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        posix.write_file("/m.s.idx.nif", b"index");
        posix.write_file("/sub/deep.txt", b"deep");
        posix.write_file("g", b"x"); // a *relative* key, as `write_file` allows

        let mut win = vec![0u8; WIN];
        let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
        ctx!(posix, w_g, p_g, st);

        // Relative, from the default cwd `/` — the exact shape hexer asked for.
        win_write(&mut mem, 0, b"m.s.idx.nif");
        let fd = st.open(&[0, 11, 0], Some(&mut mem)).unwrap();
        assert!(fd >= 0, "a relative open resolves against `/`: {fd}");

        // Absolute paths are passed through byte-identical, so everything that worked still does.
        win_write(&mut mem, 100, b"/m.s.idx.nif");
        assert!(st.open(&[100, 12, 0], Some(&mut mem)).unwrap() >= 0);

        // `chdir` now actually moves: the same relative name resolves somewhere else afterwards.
        win_write(&mut mem, 200, b"/sub");
        assert_eq!(st.chdir(&[200, 4], Some(&mut mem)).unwrap(), 0);
        win_write(&mut mem, 300, b"deep.txt");
        let fd2 = st.open(&[300, 8, 0], Some(&mut mem)).unwrap();
        assert!(fd2 >= 0, "relative open follows the new cwd: {fd2}");
        // ...and the old relative name no longer resolves, which is the half that proves `chdir`
        // is doing something rather than that both names happen to exist.
        win_write(&mut mem, 400, b"m.s.idx.nif");
        assert_eq!(
            st.open(&[400, 11, 0], Some(&mut mem)).unwrap(),
            ENOENT,
            "`/sub/m.s.idx.nif` does not exist"
        );

        // `..` folds, and cannot climb above the root.
        win_write(&mut mem, 500, b"../m.s.idx.nif");
        assert!(
            st.open(&[500, 14, 0], Some(&mut mem)).unwrap() >= 0,
            "`..` folds"
        );
        assert_eq!(
            st.join_cwd("../../../etc/passwd"),
            "/etc/passwd",
            "`..` clamps at the root rather than escaping it"
        );
        // Resolution is now a **rewrite**, not a fallback: a name that matches nothing still becomes
        // an absolute key, so a *create* lands where a later absolute open will find it. As a
        // fallback it did the opposite — `lengc` wrote 436 KB to `nimcache/x.c` and the next reader
        // asked for `/nimcache/x.c`.
        assert_eq!(st.resolve("nothing-here.txt"), "/sub/nothing-here.txt");
        // And the seed spelled without a leading slash is the same file as the one with it: the
        // embedder's paths are rooted, so `"g"` and `"/g"` cannot become two entries. (`g` is seeded
        // up top with the others: `ctx!` holds the personality lock, so seeding after it deadlocks.)
        assert_eq!(st.resolve("/g"), "/g");
        win_write(&mut mem, 600, b"/g");
        assert!(
            st.open(&[600, 2, 0], Some(&mut mem)).unwrap() >= 0,
            "the `\"g\"` seed is reachable as `/g` — one entry, not two"
        );
    }

    #[test]
    fn fstat_reports_the_size_at_the_abi_offset() {
        // #1595. `memfiles.open` is `open` + `fstat` + `mmap`, and it reads `stat.st_size` at the
        // offset **its own headers** declare — 48, per nimony's Linux/amd64 `struct stat`. Bound to
        // the compute shim's stub this came back 0, so every mapped file looked empty and the
        // program parsed a zero-length buffer instead of its input.
        //
        // Pins the geometry, not just the value: a short `{mode, size}` struct like `OP_STAT`'s
        // would put the size at offset 8 and be read as garbage rather than rejected.
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        posix.write_file("/tmp/a", b"hello");

        let mut win = vec![0u8; WIN];
        win[..6].copy_from_slice(b"/tmp/a");
        let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
        ctx!(posix, w_g, p_g, st);

        let fd = st.open(&[0, 6, 0], Some(&mut mem)).unwrap();
        assert!(fd >= 0, "open succeeded: {fd}");
        assert_eq!(st.fstat(&[fd, 500], Some(&mut mem)).unwrap(), 0);
        let size = i64::from_le_bytes(
            mem.read_bytes(500 + STAT_SIZE_OFF as u64, 8)
                .unwrap()
                .try_into()
                .unwrap(),
        );
        assert_eq!(size, 5, "st_size at offset {STAT_SIZE_OFF}");
        let mode = u32::from_le_bytes(
            mem.read_bytes(500 + STAT_MODE_OFF as u64, 4)
                .unwrap()
                .try_into()
                .unwrap(),
        );
        assert_eq!(
            mode,
            (S_IFREG | 0o644) as u32,
            "st_mode at offset {STAT_MODE_OFF}"
        );
        // Everything the memfs has no answer for stays zero — an invented inode would be the same
        // class of plausible-looking lie that made this bug take a day to find. `st_mtim` is not in
        // that class: see `a_freshness_check_can_tell_which_file_was_written_last`.
        assert_eq!(
            mem.read_bytes(500, 8).unwrap(),
            vec![0u8; 8],
            "st_dev zeroed"
        );

        // A non-file fd is legal to fstat (POSIX): a FIFO, size 0. An unknown fd is EBADF.
        assert_eq!(st.fstat(&[1, 500], Some(&mut mem)).unwrap(), 0);
        assert_eq!(st.fstat(&[999, 500], Some(&mut mem)).unwrap(), EBADF);
    }

    /// #1609 — **`st_mtim` orders the memfs's writes**, which is the whole of what a build tool's
    /// freshness check asks. nimony's `execNifler` skips re-parsing a dependency when
    /// `getLastModTime(<out>.p.nif) > getLastModTime(<src>.nim)`, and `getLastModificationTime` is
    /// `stat(path)` → `st_mtim.tv_sec * 1e9 + tv_nsec`. With every file reporting tick 0 that
    /// comparison was `0 > 0` for every pair, so a seeded `.p.nif` sitting right next to its source
    /// was *always* judged stale and nimsem shelled out to re-make it — the thing that stops a no-C
    /// nimsem from finishing a semantic check.
    ///
    /// The clock is logical, not ambient: the personality is granted no wall clock (`clock_gettime`
    /// writes a zero timespec for that reason), but it does know the order it was written in.
    #[test]
    fn a_freshness_check_can_tell_which_file_was_written_last() {
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        let mut win = vec![0u8; WIN];
        ctx!(posix, w_g, p_g, st);

        // `st_mtim.tv_sec` of `$path`, read back through the declared Linux layout — the same
        // bytes `getLastModificationTime` reads.
        macro_rules! mtime {
            ($path:expr) => {{
                let p: &str = $path;
                win[..p.len()].copy_from_slice(p.as_bytes());
                let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
                let plen = p.len() as i64;
                assert_eq!(st.statp(&[0, plen, 500], Some(&mut mem)).unwrap(), 0);
                i64::from_le_bytes(
                    mem.read_bytes(500 + STAT_MTIME_OFF as u64, 8)
                        .unwrap()
                        .try_into()
                        .unwrap(),
                )
            }};
        }

        // Seed the source first and the derived artifact second — the order a build makes them in.
        // `ctx!` holds the world lock, so seed through the same `World::file_put` that
        // `Posix::write_file` delegates to rather than re-locking it.
        st.w.file_put("/src.nim".into(), b"echo 1".to_vec());
        st.w.file_put("/out.p.nif".into(), b"(stmts)".to_vec());
        let src = mtime!("/src.nim");
        let out = mtime!("/out.p.nif");
        assert!(
            out > src,
            "the artifact written second is newer than its source ({out} > {src})"
        );

        // Reading does not make a file newer — otherwise `stat` would report the last *reader* and
        // the comparison would flip the moment anything looked at the source.
        {
            win[..8].copy_from_slice(b"/src.nim");
            let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
            let fd = st.open(&[0, 8, 0], Some(&mut mem)).unwrap();
            assert!(fd >= 0, "open /src.nim for reading: {fd}");
        }
        assert_eq!(mtime!("/src.nim"), src, "a read-only open is not a write");

        // Rewriting the source, as an edit does, makes it outrun the artifact again — the freshness
        // check must then say "rebuild", which is exactly the case that must keep working.
        st.w.file_put("/src.nim".into(), b"echo 2".to_vec());
        assert!(
            mtime!("/src.nim") > out,
            "an edited source outruns the artifact built from the old one"
        );
    }

    /// The memfs lists its files in the order their contents were last written, which is the order
    /// their `st_mtim` stamps compare in, not the order of their names.
    #[test]
    fn files_list_in_the_order_they_were_last_written() {
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        posix.write_file("/b.nim", b"1");
        posix.write_file("/a.p.nif", b"2");
        posix.write_file("/c.s.nif", b"3");
        posix.write_file("/b.nim", b"4");
        assert_eq!(
            posix.file_names_by_write(),
            ["/a.p.nif", "/c.s.nif", "/b.nim"],
            "a rewrite moves a file to the end"
        );
    }

    /// #2099 — a personality that adopts another's files continues in its directory: they keep
    /// their write order, its empty directories come along, what it writes next is newer than all
    /// of them, a file rewritten with the bytes it holds keeps its place, and the personality they
    /// came from is left with none.
    #[test]
    fn a_personality_continues_in_the_files_it_adopts() {
        let mut host = Host::new();
        let (_h, last) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        last.write_file("/src.nim", b"echo 1");
        last.write_file("/cache/src.nif", b"built");
        last.world
            .lock()
            .unwrap()
            .explicit_dirs
            .insert("/empty".into());
        let mut host = Host::new();
        let (_h, next) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        next.adopt_files(&last);
        assert_eq!(next.file_names_by_write(), ["/src.nim", "/cache/src.nif"]);
        assert!(next.world.lock().unwrap().explicit_dirs.contains("/empty"));
        assert!(last.file_names().is_empty(), "moved, not copied");
        assert!(
            !next.write_file_if_changed("/src.nim", b"echo 1"),
            "the same bytes are not written"
        );
        assert_eq!(next.file_names_by_write(), ["/src.nim", "/cache/src.nif"]);
        assert!(next.write_file_if_changed("/src.nim", b"echo 2"));
        assert_eq!(
            next.file_names_by_write(),
            ["/cache/src.nif", "/src.nim"],
            "an edit outruns what was built from the old source"
        );
        assert!(next.remove_file("cache/src.nif"));
        assert!(!next.remove_file("/cache/src.nif"), "already gone");
        assert_eq!(next.file_names_by_write(), ["/src.nim"]);
    }

    #[test]
    fn statp_answers_by_path_in_the_declared_layout() {
        // #1595. nimony's `fileExists` is `stat(path, res) >= 0 and S_ISREG(res.st_mode)`, reading
        // `st_mode` at the offset **its own headers** declare (24). `OP_STAT` answers the same
        // question in a 16-byte `{mode, size}`, which puts the mode at offset 0 — so a C caller
        // reads `st_dev` as the mode, `S_ISREG` is false, and every file it looks for is missing.
        // That is why nimsem could not start: `cannot find <input>` before any work.
        //
        // Asserts both layouts off the same path, so the split cannot silently collapse.
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        posix.write_file("/tmp/a", b"hello");

        let mut win = vec![0u8; WIN];
        win[..6].copy_from_slice(b"/tmp/a");
        let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
        ctx!(posix, w_g, p_g, st);

        assert_eq!(st.statp(&[0, 6, 500], Some(&mut mem)).unwrap(), 0);
        let mode = u32::from_le_bytes(
            mem.read_bytes(500 + STAT_MODE_OFF as u64, 4)
                .unwrap()
                .try_into()
                .unwrap(),
        );
        assert_eq!(mode, (S_IFREG | 0o644) as u32, "S_ISREG must hold");
        let size = i64::from_le_bytes(
            mem.read_bytes(500 + STAT_SIZE_OFF as u64, 8)
                .unwrap()
                .try_into()
                .unwrap(),
        );
        assert_eq!(size, 5);

        // A directory is `S_IFDIR`, so `dirExists` works too — the half that a compose of
        // `open` + `fstat` + `close` could not have served.
        win[..4].copy_from_slice(b"/tmp");
        let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
        assert_eq!(st.statp(&[0, 4, 500], Some(&mut mem)).unwrap(), 0);
        let mode = u32::from_le_bytes(
            mem.read_bytes(500 + STAT_MODE_OFF as u64, 4)
                .unwrap()
                .try_into()
                .unwrap(),
        );
        assert_eq!(mode, (S_IFDIR | 0o755) as u32, "S_ISDIR must hold");

        // And the short form still answers where it always did, at *its* offsets — the two are
        // different layouts of one lookup, not two notions of what a path is.
        win[..6].copy_from_slice(b"/tmp/a");
        let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
        assert_eq!(st.stat(&[0, 6, 600], Some(&mut mem)).unwrap(), 0);
        let short_size = i64::from_le_bytes(mem.read_bytes(608, 8).unwrap().try_into().unwrap());
        assert_eq!(short_size, 5, "OP_STAT keeps its 16-byte convention");

        // A path that is neither file nor directory is ENOENT, not a zeroed struct.
        win[..3].copy_from_slice(b"/no");
        let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
        assert_eq!(st.statp(&[0, 3, 500], Some(&mut mem)).unwrap(), ENOENT);
    }

    #[test]
    fn stat_and_readdir_over_the_memfs() {
        // A host-level unit for the fs-metadata surface (stat + the opendir/readdir/closedir stream):
        // a file stats as a regular file with its size; a path with children stats as a directory and
        // enumerates its immediate children (files *and* the subdir once), sorted, ending at `0`.
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        posix.write_file("/tmp/a", b"hello");
        posix.write_file("/tmp/b", b"hi");
        posix.write_file("/tmp/sub/c", b"x");

        let mut win = vec![0u8; WIN];
        win[..6].copy_from_slice(b"/tmp/a"); // path at offset 0
        win[100..104].copy_from_slice(b"/tmp"); // dir path at offset 100
        let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
        ctx!(posix, w_g, p_g, st);
        let rd = |mem: &temen_interp::WindowMem, off: u64| {
            i64::from_le_bytes(mem.read_bytes(off, 8).unwrap().try_into().unwrap())
        };

        // stat("/tmp/a", statbuf@200) → regular file, size 5.
        assert_eq!(st.stat(&[0, 6, 200], Some(&mut mem)).unwrap(), 0);
        assert_eq!(rd(&mem, 200), S_IFREG | 0o644, "st_mode: regular file");
        assert_eq!(rd(&mem, 208), 5, "st_size: the file's byte length");

        // stat("/tmp") → directory.
        assert_eq!(st.stat(&[100, 4, 200], Some(&mut mem)).unwrap(), 0);
        assert_eq!(rd(&mem, 200), S_IFDIR | 0o755, "st_mode: directory");

        // stat of an absent path → -ENOENT.
        win_write(&mut mem, 400, b"/nope");
        assert_eq!(st.stat(&[400, 5, 200], Some(&mut mem)).unwrap(), ENOENT);

        // opendir("/tmp") → children {a, b, sub} (the subdir listed once), sorted, then `0` at end.
        let dir = st.opendir(&[100, 4], Some(&mut mem)).unwrap();
        assert!(dir >= 0, "opendir returns a stream handle");
        let mut got = Vec::new();
        loop {
            let n = st.readdir(&[dir, 300, 64], Some(&mut mem)).unwrap();
            if n == 0 {
                break;
            }
            got.push(String::from_utf8(mem.read_bytes(300, n as u64).unwrap()).unwrap());
        }
        assert_eq!(got, vec!["a", "b", "sub"], "immediate children, sorted");
        assert_eq!(st.closedir(&[dir]), 0);
        assert_eq!(st.closedir(&[dir]), EBADF, "double closedir is -EBADF");

        // opendir of a regular file → -ENOTDIR.
        assert_eq!(st.opendir(&[0, 6], Some(&mut mem)).unwrap(), ENOTDIR);
    }

    #[test]
    fn mkdir_rename_rmdir_over_the_memfs() {
        // The directory-mutation surface: `mkdir` records an explicit empty dir (visible to stat and
        // readdir), `rename` moves a file or a whole subtree, `rmdir` removes only an empty dir — each
        // with the POSIX errnos `std::fs` maps to `ErrorKind`s.
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        posix.write_file("/data/seed", b"x");
        posix.write_file("/data/d/inner", b"yy");

        let mut win = vec![0u8; WIN];
        let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
        win_write(&mut mem, 0, b"/data/sub");
        win_write(&mut mem, 16, b"/data/seed");
        win_write(&mut mem, 32, b"/gone/x");
        win_write(&mut mem, 48, b"/data");
        win_write(&mut mem, 64, b"/data/renamed");
        win_write(&mut mem, 80, b"/data/d");
        win_write(&mut mem, 96, b"/data/e");
        win_write(&mut mem, 112, b"/data/e/inner");
        win_write(&mut mem, 128, b"/data/d/inner");
        ctx!(posix, w_g, p_g, st);
        let rd = |mem: &temen_interp::WindowMem, off: u64| {
            i64::from_le_bytes(mem.read_bytes(off, 8).unwrap().try_into().unwrap())
        };

        // mkdir("/data/sub") → 0; again → -EEXIST; over a file → -EEXIST; missing parent → -ENOENT.
        assert_eq!(st.mkdir(&[0, 9, 0o777], Some(&mut mem)).unwrap(), 0);
        assert_eq!(st.mkdir(&[0, 9, 0o777], Some(&mut mem)).unwrap(), EEXIST);
        assert_eq!(st.mkdir(&[16, 10, 0o777], Some(&mut mem)).unwrap(), EEXIST);
        assert_eq!(st.mkdir(&[32, 7, 0o777], Some(&mut mem)).unwrap(), ENOENT);

        // The new empty dir stats as a directory and joins its parent's listing.
        assert_eq!(st.stat(&[0, 9, 512], Some(&mut mem)).unwrap(), 0);
        assert_eq!(
            rd(&mem, 512),
            S_IFDIR | 0o755,
            "mkdir'd path stats as a directory"
        );
        let dir = st.opendir(&[48, 5], Some(&mut mem)).unwrap();
        let mut got = Vec::new();
        loop {
            let n = st.readdir(&[dir, 600, 64], Some(&mut mem)).unwrap();
            if n == 0 {
                break;
            }
            got.push(String::from_utf8(mem.read_bytes(600, n as u64).unwrap()).unwrap());
        }
        st.closedir(&[dir]);
        assert_eq!(
            got,
            vec!["d", "seed", "sub"],
            "explicit dir joins file-derived children"
        );

        // rmdir: -ENOTEMPTY on a populated dir, -ENOTDIR on a file, success on the empty explicit dir.
        assert_eq!(st.rmdir(&[48, 5], Some(&mut mem)).unwrap(), ENOTEMPTY);
        assert_eq!(st.rmdir(&[16, 10], Some(&mut mem)).unwrap(), ENOTDIR);
        assert_eq!(st.rmdir(&[0, 9], Some(&mut mem)).unwrap(), 0);
        assert_eq!(st.stat(&[0, 9, 512], Some(&mut mem)).unwrap(), ENOENT);

        // rename a file: /data/seed → /data/renamed (contents follow, old name gone).
        assert_eq!(st.rename(&[16, 10, 64, 13], Some(&mut mem)).unwrap(), 0);
        assert_eq!(st.stat(&[16, 10, 512], Some(&mut mem)).unwrap(), ENOENT);
        assert_eq!(st.stat(&[64, 13, 512], Some(&mut mem)).unwrap(), 0);
        assert_eq!(rd(&mem, 520), 1, "renamed file keeps its 1-byte contents");

        // rename a directory subtree: /data/d → /data/e (its file moves with it).
        assert_eq!(st.rename(&[80, 7, 96, 7], Some(&mut mem)).unwrap(), 0);
        assert_eq!(
            st.stat(&[112, 13, 512], Some(&mut mem)).unwrap(),
            0,
            "/data/e/inner exists"
        );
        assert_eq!(
            st.stat(&[128, 13, 512], Some(&mut mem)).unwrap(),
            ENOENT,
            "old subtree gone"
        );

        // rename of a missing source → -ENOENT.
        assert_eq!(st.rename(&[32, 7, 96, 7], Some(&mut mem)).unwrap(), ENOENT);
    }

    #[test]
    fn memnet_bind_connect_accept_round_trip() {
        // The loopback memnet (POSIX.md §5a): bind :0 (ephemeral) → connect → accept → bytes flow
        // both ways through the libc read/write ops (the data plane needs no net surface) → EAGAIN
        // on empty → close flips the peer's reads to EOF. Plus the refusal edges: connect with no
        // listener, bind beyond loopback, bind on a held port.
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        let mut win = vec![0u8; WIN];
        let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
        // bind blob: v4 loopback :0 at offset 0 → [4, 0,0, 127,0,0,1]
        win_write(&mut mem, 0, &[4u8, 0, 0, 127, 0, 0, 1]);
        ctx!(posix, w_g, p_g, st);

        // bind :0 → listener fd + the actual bound addr (ephemeral port) written at 100.
        let lfd = st.net_bind(&[0, 7, 100, 32], Some(&mut mem)).unwrap();
        assert!(lfd >= 0, "bind returns a listener fd");
        let bound = mem.read_bytes(100, 7).unwrap();
        assert_eq!(bound[0], 4, "bound family");
        let port = u16::from_le_bytes([bound[1], bound[2]]);
        assert!(port >= 49152, "ephemeral port assigned: {port}");

        // accept before any connect → -EAGAIN.
        assert_eq!(st.net_accept(&[lfd, 0, 0], Some(&mut mem)).unwrap(), EAGAIN);

        // connect to the bound port (blob at 200) → client fd, local addr written at 300.
        win_write(&mut mem, 200, &[4u8, bound[1], bound[2], 127, 0, 0, 1]);
        let cfd = st.net_connect(&[200, 7, 300, 32], Some(&mut mem)).unwrap();
        assert!(cfd >= 0, "connect returns a socket fd");

        // accept → server fd; the written peer addr matches the client's local addr.
        let sfd = st.net_accept(&[lfd, 400, 32], Some(&mut mem)).unwrap();
        assert!(sfd >= 0, "accept returns a socket fd");
        assert_eq!(
            mem.read_bytes(400, 7).unwrap(),
            mem.read_bytes(300, 7).unwrap(),
            "accept's peer addr == connect's local addr"
        );

        // client → server bytes through the ordinary write/read ops.
        win_write(&mut mem, 500, b"ping");
        assert_eq!(st.write(&[cfd, 500, 4], Some(&mut mem)).unwrap(), 4);
        assert_eq!(st.read(&[sfd, 600, 16], Some(&mut mem)).unwrap(), 4);
        assert_eq!(mem.read_bytes(600, 4).unwrap(), b"ping");
        // server → client.
        win_write(&mut mem, 500, b"pong!");
        assert_eq!(st.write(&[sfd, 500, 5], Some(&mut mem)).unwrap(), 5);
        assert_eq!(st.read(&[cfd, 600, 16], Some(&mut mem)).unwrap(), 5);
        assert_eq!(mem.read_bytes(600, 5).unwrap(), b"pong!");

        // Empty with a live peer → -EAGAIN; after the client closes → 0 (EOF).
        assert_eq!(st.read(&[sfd, 600, 16], Some(&mut mem)).unwrap(), EAGAIN);
        assert_eq!(st.close(&[cfd]), 0);
        assert_eq!(
            st.read(&[sfd, 600, 16], Some(&mut mem)).unwrap(),
            0,
            "EOF after close"
        );

        // Refusals: no listener on a random port; bind beyond loopback; bind on the held port.
        win_write(&mut mem, 700, &[4u8, 0x39, 0x30, 127, 0, 0, 1]); // port 12345
        assert_eq!(
            st.net_connect(&[700, 7, 0, 0], Some(&mut mem)).unwrap(),
            ECONNREFUSED
        );
        win_write(&mut mem, 700, &[4u8, 0x50, 0x00, 8, 8, 8, 8]); // 8.8.8.8:80
        assert_eq!(
            st.net_bind(&[700, 7, 0, 0], Some(&mut mem)).unwrap(),
            EACCES
        );
        assert_eq!(
            st.net_connect(&[700, 7, 0, 0], Some(&mut mem)).unwrap(),
            ECONNREFUSED,
            "non-loopback connect with no delegate fails closed"
        );
        win_write(&mut mem, 700, &[4u8, bound[1], bound[2], 127, 0, 0, 1]);
        assert_eq!(
            st.net_bind(&[700, 7, 0, 0], Some(&mut mem)).unwrap(),
            EADDRINUSE
        );

        // Shutdown-write on the server end → its peer... (client closed) writing now is -EPIPE.
        assert_eq!(st.net_shutdown(&[sfd, 1]), 0);
        win_write(&mut mem, 500, b"x");
        assert_eq!(st.write(&[sfd, 500, 1], Some(&mut mem)).unwrap(), EPIPE);

        // Closing the listener releases the port: a rebind of the same port now succeeds.
        assert_eq!(st.close(&[lfd]), 0);
        assert!(st.net_bind(&[700, 7, 0, 0], Some(&mut mem)).unwrap() >= 0);
    }

    #[test]
    fn net_delegate_serves_egress_and_resolve() {
        // Beyond loopback: the embedder's NetDelegate is the authority — a scripted delegate serves
        // a canned request/response stream and a name lookup; without it (previous test) everything
        // fails closed. `localhost` resolves in-personality without any delegate.
        struct Canned;
        impl NetStream for Canned {
            fn send(&mut self, buf: &[u8]) -> i64 {
                assert_eq!(buf, b"GET /");
                buf.len() as i64
            }
            fn recv(&mut self, buf: &mut [u8]) -> i64 {
                let msg = b"HTTP/1.1 200 OK";
                buf[..msg.len()].copy_from_slice(msg);
                msg.len() as i64
            }
        }
        struct Scripted;
        impl NetDelegate for Scripted {
            fn connect(&mut self, addr: &NetAddr) -> Result<Box<dyn NetStream>, i64> {
                assert_eq!(addr.port, 80);
                assert_eq!(&addr.addr[..4], &[93, 184, 216, 34]);
                Ok(Box::new(Canned))
            }
            fn resolve(&mut self, host: &str) -> Result<Vec<NetAddr>, i64> {
                assert_eq!(host, "example.com");
                let mut addr = [0u8; 16];
                addr[..4].copy_from_slice(&[93, 184, 216, 34]);
                Ok(vec![NetAddr {
                    v6: false,
                    port: 0,
                    addr,
                }])
            }
        }
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        posix.set_net(Scripted);
        let mut win = vec![0u8; WIN];
        let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
        ctx!(posix, w_g, p_g, st);

        // resolve("localhost") → the loopback blob, no delegate involved.
        win_write(&mut mem, 0, b"localhost");
        let n = st.net_resolve(&[0, 9, 100, 32], Some(&mut mem)).unwrap();
        assert_eq!(n, 7);
        assert_eq!(mem.read_bytes(100, 7).unwrap(), &[4u8, 0, 0, 127, 0, 0, 1]);

        // resolve("example.com") → the delegate's answer.
        win_write(&mut mem, 0, b"example.com");
        let n = st.net_resolve(&[0, 11, 100, 32], Some(&mut mem)).unwrap();
        assert_eq!(n, 7);
        assert_eq!(
            mem.read_bytes(100, 7).unwrap(),
            &[4u8, 0, 0, 93, 184, 216, 34]
        );

        // connect(93.184.216.34:80) → a delegate-backed stream; send/recv round-trip the script.
        win_write(&mut mem, 200, &[4u8, 80, 0, 93, 184, 216, 34]);
        let fd = st.net_connect(&[200, 7, 0, 0], Some(&mut mem)).unwrap();
        assert!(fd >= 0, "delegate connect returns a socket fd");
        win_write(&mut mem, 300, b"GET /");
        assert_eq!(st.write(&[fd, 300, 5], Some(&mut mem)).unwrap(), 5);
        let n = st.read(&[fd, 400, 64], Some(&mut mem)).unwrap();
        assert_eq!(mem.read_bytes(400, n as u64).unwrap(), b"HTTP/1.1 200 OK");
    }

    /// Write `bytes` into `mem` at `off` (test helper — `WindowMem` has no direct slice setter).
    fn win_write(mem: &mut temen_interp::WindowMem, off: u64, bytes: &[u8]) {
        mem.write_bytes(off, bytes).unwrap();
    }

    #[test]
    fn argc_argv_deliver_the_argument_vector() {
        // The host-side argument vector (the `sh -c "…"` path): `argc` reports the count, `argv(i, …)`
        // writes arg `i` NUL-terminated; an out-of-range index is -EINVAL.
        let mut host = Host::new();
        let (_h, posix) = grant(&mut host, HEAP_BASE, HEAP_END, Vec::new());
        posix.set_args(&["sh", "-c", "echo hi"]);
        let mut win = vec![0u8; WIN];
        let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
        ctx!(posix, w_g, p_g, st);

        assert_eq!(st.p.args.len() as i64, 3, "argc");
        assert_eq!(st.argv(&[1, 0, 64], Some(&mut mem)).unwrap(), 2); // "-c" len 2
        assert_eq!(mem.read_bytes(0, 3).unwrap(), b"-c\0");
        assert_eq!(st.argv(&[2, 100, 64], Some(&mut mem)).unwrap(), 7); // "echo hi"
        assert_eq!(mem.read_bytes(100, 8).unwrap(), b"echo hi\0");
        assert_eq!(st.argv(&[9, 0, 64], Some(&mut mem)).unwrap(), EINVAL);
    }

    #[test]
    fn resolve_binds_libc_names() {
        // The §7 name → (HOST_PROC, op) map a linker uses to bind a shell's libc imports.
        assert_eq!(resolve("malloc").map(|c| c.op), Some(OP_MALLOC));
        assert_eq!(resolve("posix.write").map(|c| c.op), Some(OP_WRITE));
        assert_eq!(resolve("_exit").map(|c| c.op), Some(OP_EXIT));
        assert_eq!(resolve("open").map(|c| c.op), Some(OP_OPEN));
        assert_eq!(resolve("lseek").map(|c| c.op), Some(OP_LSEEK));
        assert!(
            resolve("dlopen").is_none(),
            "unknown libc name fails closed"
        );
    }

    /// The manifest form a chibicc/`temen-llvm` frontend emits for unresolved libc symbols: the
    /// module *imports* the libc names `malloc`/`write` (never hand-writes a `call.cap`), each
    /// call site carries a dummy `i32.const 0` handle operand (vestigial in static dispatch —
    /// IMPORTS.md §2.5), and the entry takes **no capability parameters at all** — the granted
    /// handle arrives through the slot binding ([`bind`]), never through an entry argument
    /// (→ `2_020480`, `"hi"` — malloc base above the #1094 NULL guard).
    const IMPORT_BOUND_MALLOC_WRITE: &str = "memory 17\n\
func () -> (i64) {\n\
block 0 () {\n\
  vph = i32.const 0\n\
  vsz = i64.const 2\n\
  vptr = call.sym \"malloc\" (i64) -> (i64) vph (vsz)\n\
  vh = i32.const 104\n\
  i32.store8 vptr vh\n\
  vone = i64.const 1\n\
  vp1 = i64.add vptr vone\n\
  vi = i32.const 105\n\
  i32.store8 vp1 vi\n\
  vph2 = i32.const 0\n\
  vfd = i64.const 1\n\
  vn = call.sym \"write\" (i64, i64, i64) -> (i64) vph2 (vfd, vptr, vsz)\n\
  vk = i64.const 1000000\n\
  vt = i64.mul vn vk\n\
  vr = i64.add vt vptr\n\
  return vr\n\
  }\n\
}\n";

    #[test]
    fn bound_imports_supply_the_handle_at_resolve() {
        let m = parse_module(IMPORT_BOUND_MALLOC_WRITE).expect("parse");
        assert_eq!(
            m.imports
                .iter()
                .map(|i| i.name.as_str())
                .collect::<Vec<_>>(),
            ["malloc", "write"],
            "the module declares the libc names it imports"
        );

        // Grant FIRST (resolution needs the handle), on two identical hosts; deterministic grant
        // order gives both backends the same handle value, so one resolved module serves both.
        let mut ih = Host::new();
        let (h, iposix) = grant(&mut ih, HEAP_BASE, HEAP_END, Vec::new());
        let mut jh = Host::new();
        let (jhh, jposix) = grant(&mut jh, HEAP_BASE, HEAP_END, Vec::new());
        assert_eq!(h, jhh, "identical grant order → identical handle");

        // Phase 3: no rewrite — the manifest stays and each slot binds to the personality.
        assert!(bind(&m, &mut ih, h), "posix names bind");
        assert!(bind(&m, &mut jh, jhh), "posix names bind");
        let resolved = m;
        verify_module(&resolved).expect("verify the manifest module");

        // No entry args: the program holds no capability parameters — authority came in at resolve.
        let mut fuel = 5_000_000u64;
        let ir =
            run_capture_reserved_with_host(&resolved, 0, &[], &mut fuel, &[0u8; WIN], 0, &mut ih).0;
        let jo = compile_and_run_capture_reserved_with_host(
            &resolved,
            0,
            &[],
            &[0u8; WIN],
            0,
            temen_run::cap_thunk,
            &mut jh as *mut Host as *mut core::ffi::c_void,
        )
        .expect("jit")
        .0;

        assert_eq!(
            ir,
            Ok(vec![Value::I64(2_020_480)]),
            "interp: bound-handle malloc+write"
        );
        assert_eq!(
            iposix.stdout(),
            b"hi",
            "interp: the write reached the personality"
        );
        assert!(
            matches!(jo, JitOutcome::Returned(ref s) if s == &[2_020_480]),
            "jit: must match interp, got {jo:?}"
        );
        assert_eq!(jposix.stdout(), b"hi", "jit: stdout must match interp");
    }

    /// #2306 — a personality bound to a host whose `channel` ceiling is `ceiling`, and the host.
    fn bound(ceiling: i64) -> (Posix, Host) {
        let mut host = Host::new();
        host.set_grant(-1, ceiling, -1, -1);
        let posix = new_posix(HEAP_BASE, HEAP_END, Vec::new());
        posix.bind(&host.own_node());
        (posix, host)
    }

    /// #2306 — growth the personality's payer has no room for is an errno, whichever store asks:
    /// `-ENOSPC` from the memfs (a far seek and a one-byte write used to allocate the whole gap),
    /// `-ENOMEM` from a pipe and from the captured stdout. What the stores hold is handed back as
    /// they go.
    #[test]
    fn growth_past_the_payers_ceiling_is_an_errno() {
        let (posix, host) = bound(1 << 20);
        let mut win = vec![0u8; 256];
        win[0..2].copy_from_slice(b"/f");
        let mut mem = temen_interp::WindowMem::new(&mut win, 256);
        {
            ctx!(posix, w_g, p_g, st);
            let fd = st.open(&[0, 2, O_CREAT | O_RDWR], Some(&mut mem)).unwrap();
            assert!(fd >= 0);
            assert_eq!(st.lseek(&[fd, 1 << 40, SEEK_SET]), 1 << 40);
            let write = |st: &mut Ctx, fd, mem: &mut temen_interp::WindowMem| {
                st.write(&[fd, 0, 200], Some(mem)).unwrap()
            };
            assert_eq!(write(&mut st, fd, &mut mem), ENOSPC, "a far write");
            assert_eq!(
                st.lseek(&[fd, i64::MAX, SEEK_CUR]),
                EINVAL,
                "past what an offset holds"
            );
            assert_eq!(
                st.read(&[fd, 0, 8], Some(&mut mem)).unwrap(),
                0,
                "a read past the end"
            );
            assert_eq!(st.pipe(&[100], Some(&mut mem)).unwrap(), 0);
            let w = i32::from_le_bytes(mem.read_bytes(104, 4).unwrap().try_into().unwrap());
            let queued = std::iter::repeat_with(|| write(&mut st, w as i64, &mut mem))
                .take_while(|&n| n == 200)
                .count();
            assert!(queued > 100, "{queued} writes fit");
            assert_eq!(
                write(&mut st, w as i64, &mut mem),
                ENOMEM,
                "a pipe with no room left"
            );
            assert_eq!(write(&mut st, 1, &mut mem), ENOMEM, "and stdout with none");
        }
        assert!(host.channel_used() > 0);
        drop(posix);
        assert_eq!(
            host.channel_used(),
            0,
            "gone, the personality holds nothing"
        );
    }

    /// #2306 — a process's descriptors stay below [`FD_MAX`]: a `dup2` or `F_DUPFD` past it is
    /// refused, so a guest's fd number never sizes the host's table, and an op that needs a
    /// descriptor when none is left is `-EMFILE`, having made nothing (a pipe both ends or none).
    /// #2345 — what a process keeps for its guest is bounded. Its environment is charged to the
    /// personality's payer (`-ENOMEM` past the ceiling), shared with a fork twin until either writes
    /// (a fork copies nothing; the writer's copy is charged then). The process table holds `PID_MAX`,
    /// live and unreaped together (`-EAGAIN` for a `fork` past it), and an exec drops the mask entries
    /// of handlers that will never return.
    #[test]
    fn a_processes_tables_are_bounded() {
        let (posix, host) = bound(64 << 10);
        let mut win = vec![b'v'; 64 << 10];
        win[..4].copy_from_slice(b"NAME");
        win[8..12].copy_from_slice(b"NAM2");
        let mut mem = temen_interp::WindowMem::new(&mut win, 64 << 10);
        {
            ctx!(posix, w_g, p_g, st);
            let mut set = |st: &mut Ctx, name: i64, len: i64| {
                st.setenv(&[name, 4, 64, len, 1], Some(&mut mem)).unwrap()
            };
            assert_eq!(set(&mut st, 0, 20 << 10), 0, "a variable that fits");
            let held = host.channel_used();
            assert!(
                held >= (20 << 10) + TABLE_ENTRY as i64,
                "is charged: {held}"
            );
            assert_eq!(set(&mut st, 8, 50 << 10), ENOMEM, "one past the ceiling");
            assert_eq!(host.channel_used(), held, "charges nothing");
            // A fork shares the environment; the twin's write copies it, and the copy is charged.
            let mut twin = st.p.fork().expect("the twin fits");
            assert_eq!(
                host.channel_used(),
                held + twin.tables.bytes() as i64,
                "a fork copies its tables, not the environment"
            );
            let held = host.channel_used();
            let mut cx = Ctx {
                w: &mut *st.w,
                p: &mut twin,
                wake_after: Vec::new(),
            };
            assert_eq!(set(&mut cx, 0, 4), 0, "the twin's write");
            assert!(host.channel_used() > held, "charges its copy");
            assert_eq!(
                st.p.env.vars["NAME"].len(),
                20 << 10,
                "the parent's is its own"
            );
            for pid in 0..PID_MAX as i32 {
                let zombie = ProcEntry::Zombie {
                    status: 0,
                    pgid: 1,
                    ppid: 1,
                };
                st.w.procs.insert(pid + 10_000, zombie);
            }
            assert_eq!(st.fork_request(), EAGAIN, "the table holds PID_MAX");
            st.p.handler_mask_stack = vec![1, 2, 3];
        }
        exec_remap_hook(Arc::clone(&posix.root))(&[]);
        assert!(
            posix.root.lock().unwrap().handler_mask_stack.is_empty(),
            "an exec drops what no handler will return to restore"
        );
    }

    /// #2373 — what a process keeps for its guest outside its window is charged to the personality's
    /// payer as it changes: a record for each heap block, a slot for each descriptor, its working
    /// directory, the `getenv` copies it caches and an exec staged on it. Past the ceiling each is
    /// refused, having changed nothing: `malloc` and `getenv` answer `NULL`, a new descriptor
    /// `-EMFILE` (before an `open` makes its file), `chdir` `-ENOMEM`. A merge of freed blocks hands
    /// a record back.
    #[test]
    fn a_processes_host_tables_are_charged() {
        let (posix, host) = bound(8 << 10);
        posix.set_env("V", "x");
        let mut win = vec![b'd'; WIN];
        (win[0], win[255]) = (b'/', b'V');
        let mut mem = temen_interp::WindowMem::new(&mut win, WIN as u64);
        {
            ctx!(posix, w_g, p_g, st);
            let blocks: Vec<i64> = std::iter::repeat_with(|| st.malloc(&[16]))
                .take_while(|&b| b != 0)
                .collect();
            assert!(
                (32..64).contains(&blocks.len()),
                "a record each: {} blocks fit",
                blocks.len()
            );
            let (full, held) = (host.channel_used(), st.p.held);
            assert_eq!(st.dup(&[1]), EMFILE, "no room for a descriptor's slot");
            let open = st.open(&[0, 2, O_CREAT | O_RDWR], Some(&mut mem)).unwrap();
            assert_eq!(open, EMFILE, "an open refused for one");
            assert!(!st.w.files.contains_key("/d"), "makes no file");
            let chdir = st.chdir(&[0, 200], Some(&mut mem)).unwrap();
            assert_eq!(chdir, ENOMEM, "nor for a longer directory");
            assert_eq!(st.p.cwd, "/");
            let getenv = |st: &mut Ctx, mem: &mut temen_interp::WindowMem| {
                st.getenv(&[255, 1], Some(mem)).unwrap()
            };
            assert_eq!(getenv(&mut st, &mut mem), 0, "nor for a getenv's copy");
            assert_eq!(host.channel_used(), full, "a refusal charges nothing");
            st.free(&[blocks[0]]);
            assert_eq!(st.p.held, held, "a freed block keeps its record");
            st.free(&[blocks[1]]);
            let merged = held - TABLE_ENTRY;
            assert_eq!(st.p.held, merged, "two neighbours merge into one record");
            st.free(&[blocks[2]]);
            st.free(&[blocks[3]]);
            assert!(st.dup(&[1]) >= 0, "the records handed back hold a slot");
            assert_ne!(getenv(&mut st, &mut mem), 0, "and a getenv's copy");
            assert_eq!(st.p.held, st.p.tables_cost(), "kept as the tables change");
            assert!(st.p.tables.bytes() >= st.p.held, "and charged");
        }
        drop(posix);
        assert_eq!(
            host.channel_used(),
            0,
            "gone, the personality holds nothing"
        );
    }

    /// #2373 — an exec is charged as it is staged, its packed arguments and its vector: with no room
    /// for them `execve` is `-ENOMEM`, staging nothing. A commit hands back the packed copy and the
    /// vector the new one replaces.
    #[test]
    fn an_exec_is_charged_as_it_is_staged() {
        let (posix, mut host) = bound(-1);
        posix.register_executable("/bin/c", 5, 16);
        let mut win = vec![0u8; WIN];
        win[100_000..100_007].copy_from_slice(b"/bin/c\0");
        win[100_100..104_196].fill(b'a'); // argv = [a 4 KiB argument, NULL]
        win[105_000..105_008].copy_from_slice(&100_100u64.to_le_bytes());
        let call = [100_000, 105_000, 0];
        let (door, _armed) = cap_signal_source(&posix);
        door.set_park_request(Arc::new(|_| {}));
        let held = host.channel_used();
        let execve = |posix: &Posix, win: &mut Vec<u8>| {
            ctx!(posix, w_g, p_g, st);
            let mut mem = temen_interp::WindowMem::new(win, WIN as u64);
            st.execve(&call, Some(&mut mem)).unwrap()
        };
        host.set_grant(-1, held + (6 << 10), -1, -1);
        assert_eq!(execve(&posix, &mut win), ENOMEM, "no room for both copies");
        assert!(posix.root.lock().unwrap().pending_exec.is_none());
        assert_eq!(host.channel_used(), held, "staging nothing");
        host.set_grant(-1, -1, -1, -1);
        assert_eq!(execve(&posix, &mut win), ENOSYS, "the request goes out");
        assert!(
            host.channel_used() >= held + (8 << 10),
            "both copies are charged"
        );
        door.exec_commit().expect("staged");
        let p = posix.root.lock().unwrap();
        assert_eq!(p.held, p.tables_cost(), "kept as the tables change");
        assert_eq!(
            host.channel_used(),
            held + args_cost(&p.args) as i64,
            "the vector the process now runs with, alone"
        );
    }

    /// #2373, #2428 — a fork charges the twin's copies of its parent's tables and directory streams
    /// within the payer's limits, and with no room for them it is refused, charging nothing and
    /// registering no process. A twin minted for a fork another provider then refused is abandoned:
    /// it leaves the process table, rather than linger there as a zombie, and hands its copies back.
    #[test]
    fn a_fork_charges_its_copies_or_is_refused() {
        let (posix, mut host) = bound(64 << 10);
        let mut win = vec![0u8; 64];
        win[..2].copy_from_slice(b"/d");
        let mut mem = temen_interp::WindowMem::new(&mut win, 64);
        let fork = cap_fork_factory(&posix);
        {
            ctx!(posix, w_g, p_g, st);
            assert_eq!(st.mkdir(&[0, 2, 0], Some(&mut mem)).unwrap(), 0);
            for n in 0..20 {
                let name = format!("/d/{n:0>40}");
                assert!(st.w.table(&name));
                st.w.files.insert(name, MemFile::default());
            }
            assert!(st.opendir(&[0, 2], Some(&mut mem)).unwrap() >= 0);
        }
        let held = host.channel_used();
        let mut twin = fork(7).expect("room for its copies");
        let copy = host.channel_used() - held;
        assert!(
            copy > 20 * TABLE_ENTRY as i64,
            "the stream's copy is charged: {copy}"
        );
        assert!(posix.world.lock().unwrap().procs.contains_key(&7));
        (twin.abandon.take().expect("a twin to abandon"))();
        drop(twin);
        {
            let w = posix.world.lock().unwrap();
            assert!(
                !w.procs.contains_key(&7),
                "an abandoned twin leaves the table"
            );
            assert!(w.last_fork_mint.is_none());
        }
        assert_eq!(host.channel_used(), held, "and hands its copies back");
        host.set_grant(-1, held + copy - 1, -1, -1);
        assert!(fork(8).is_none(), "no room for the copies refuses the fork");
        assert_eq!(host.channel_used(), held, "charging nothing");
        assert!(
            !posix.world.lock().unwrap().procs.contains_key(&8),
            "and registering no process"
        );
    }

    /// #2353 — a group past `i32` names none. Negating `i64::MIN` panicked the host, and a group
    /// cut down to `i32` named another one, the caller's own among them.
    #[test]
    fn a_group_past_i32_names_none() {
        let posix = new_posix(HEAP_BASE, HEAP_END, Vec::new());
        let mut win = vec![0u8; 64];
        let mut mem = temen_interp::WindowMem::new(&mut win, 64);
        ctx!(posix, w_g, p_g, st);
        assert_eq!(st.kill(&[i64::MIN, 0]), ESRCH);
        assert_eq!(
            st.waitpid(&[i64::MIN, 0, 0], Some(&mut mem)).unwrap(),
            ECHILD
        );
        let own = i64::from(st.p.pgid);
        assert_eq!(
            st.kill(&[-own - (1 << 32), 0]),
            ESRCH,
            "not the caller's own"
        );
        assert_eq!(st.setpgid(&[0, own + (1 << 32)]), EINVAL);
    }

    #[test]
    fn descriptor_numbers_are_bounded() {
        let posix = new_posix(HEAP_BASE, HEAP_END, Vec::new());
        let mut win = vec![0u8; 256];
        win[0..2].copy_from_slice(b"/f");
        let mut mem = temen_interp::WindowMem::new(&mut win, 256);
        ctx!(posix, w_g, p_g, st);
        assert_eq!(st.dup2(&[1, i64::MAX]), EBADF);
        assert_eq!(st.dup2(&[1, FD_MAX as i64]), EBADF);
        assert_eq!(st.dup2(&[1, FD_MAX as i64 - 1]), FD_MAX as i64 - 1);
        assert_eq!(st.fcntl(&[1, F_DUPFD, 1 << 40]), EINVAL);
        while st.dup(&[1]) >= 0 {}
        assert_eq!(st.p.fds.len(), FD_MAX, "the table stops at the bound");
        assert_eq!(st.dup(&[1]), EMFILE);
        assert_eq!(
            st.open(&[0, 2, O_CREAT | O_RDWR], Some(&mut mem)).unwrap(),
            EMFILE
        );
        assert!(
            !st.w.files.contains_key("/f"),
            "the refused open made no file"
        );
        st.p.fds[FD_MAX - 2] = None;
        assert_eq!(st.pipe(&[100], Some(&mut mem)).unwrap(), EMFILE);
        assert!(
            st.p.fds[FD_MAX - 2].is_none(),
            "a pipe is both ends or none"
        );
    }

    /// #2306 — every memfs name and directory stream is an entry the payer pays for: the
    /// personality keeps what it charges equal to what it holds as names come and go, and refuses
    /// a name it has no room for.
    #[test]
    fn names_are_charged_as_they_change() {
        let (posix, mut host) = bound(-1);
        {
            // #2373 — the descriptor slots its opens take are the process's, charged before the
            // ceiling, which leaves room for five entries of names.
            ctx!(posix, w_g, p_g, st);
            let (a, b) = (st.dup(&[1]), st.dup(&[1]));
            assert_eq!((st.close(&[a]), st.close(&[b])), (0, 0));
        }
        host.set_grant(-1, host.channel_used() + 5 * TABLE_ENTRY as i64, -1, -1);
        let mut win = vec![0u8; 256];
        win[..24].copy_from_slice(b"/d/d/a/d/bb/e/d/zzzzzzzz");
        let mut mem = temen_interp::WindowMem::new(&mut win, 256);
        let check = |posix: &Posix| {
            let w = posix.world.lock().unwrap();
            assert_eq!(w.tables.bytes(), w.tables_cost(), "charged as held");
        };
        {
            ctx!(posix, w_g, p_g, st);
            assert_eq!(st.mkdir(&[0, 2, 0], Some(&mut mem)).unwrap(), 0);
            let a = st
                .open(&[2, 4, O_CREAT | O_WRONLY], Some(&mut mem))
                .unwrap();
            assert!(a >= 0);
            assert_eq!(
                st.rename(&[2, 4, 6, 5], Some(&mut mem)).unwrap(),
                0,
                "/d/a → /d/bb"
            );
            let dir = st.opendir(&[0, 2], Some(&mut mem)).unwrap();
            assert!(dir >= 0);
            assert_eq!(
                st.rename(&[0, 2, 11, 2], Some(&mut mem)).unwrap(),
                0,
                "/d → /e"
            );
            let long = st
                .open(&[13, 11, O_CREAT | O_WRONLY], Some(&mut mem))
                .unwrap();
            assert_eq!(long, ENOSPC, "a name with no room left: {long}");
            assert_eq!(st.closedir(&[dir]), 0);
        }
        check(&posix);
        let used = host.channel_used();
        assert!(used > 0);
        drop(posix);
        assert_eq!(host.channel_used(), 0);
    }
}
