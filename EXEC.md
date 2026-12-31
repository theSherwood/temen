# The `exec` capability — one interface, host processes or domains

Design record for the subprocess capability (first consumer: **jacl**,
`theSherwood/jacl_impl/docs/TEMEN_EXEC_ASK.md` — shell-out for `!cmd` /
`[exec …]`). Settled 2026-07-22 with the §3.6 consumer pinning
(IMPORTS.md §3.6); implementation follows the `temen-fs` mold.

## The one-interface decision

A guest imports **one** grouped interface, `"exec"`, bound by op name
(`run`, `read_out`, `read_err`, `status`, `close`), paired with a companion
`SharedRegion` granted under **`<slot>.msg`** (e.g. `"exec.msg"`, default size
64 KiB). *What runs* is the wirer's choice, invisible to the guest — the
interposition-invisibility property the import model already guarantees:

| backend | what a spawn is | status |
|---|---|---|
| `host_exec(allowlist)` | a real host OS process, attenuated by an explicit program allowlist (the capability *is* the list, as `host_fs`'s *is* the root) | **BUILT 2026-07-22; Universal B 2026-12-31 (`#2962`)** (`temen-run/src/exec.rs`) |
| `scripted_exec(table)` | no process at all: a `(argv-prefix → {stdout, stderr, exit})` table — the `mem_fs` analog; what differential tests and wasm/browser embedders grant | **BUILT 2026-07-22; Universal B 2026-12-31 (`#2962`)** (wasm-safe `temen-exec` crate) |
| `domain_exec` | a **child temen domain** (host-served: the embedder implements the same ops over the Instantiator machinery it already has) | **BUILT 2026-07-23; Universal B 2026-12-31 (`#2962`)** (`temen-run/src/exec.rs`) |
| guest-served | a parent domain serves its child's `"exec"` with **its own code** — the none-the-wiser nested shell | **BUILT** (`#744` / `#2961` / `#2962`): a detached spawn's live self-serve grant (`GRANT_SERVE_LIVE_TAG`) plus a companion `<slot>.msg` `SharedRegion`, served natively across `Engine::Bytecode` (Cooperative & Parallel) and `Engine::Cranelift`. Pinned end to end by `crates/temen-llvm/tests/exec_region.rs`: one clang-built client runs `echo` and `cat` unchanged against both `host_exec` and a guest servicer. |

This is how "a shell that manages real host processes" and "the same
shell nested, its parent handling process-like domains, none the wiser"
are the *same program*: the shell's manifest names `"exec"`; the wirer
decides. A shell that *knowingly* wants both at once is not
none-the-wiser — that is a visible, honest choice: two imports (e.g.
`exec.host`, `exec.domain` — dotted names are convention), each with its own
`<slot>.msg` (`exec.host.msg`, `exec.domain.msg`), each wired, shared, or
denied (fail-closed; the guest's fallback runs) by the parent.
Interposition invisibility is per-slot; the manifest is the requirement
statement.

Un-granted, `self.resolve("exec")` stays negative and the guest's
fallback runs (jacl: a catchable error value) — a subprocess is pure
authority; without a grant the honest behavior is an error, not
emulation.

## Op protocol (v1 — Universal B, blocking one-shot, `#2962`)

Grouped interface bound by op name (`temen_exec::EXEC_IFACE_DESC`); errors are
negative errno-style returns, never traps (§3e D42, Invariant 5). Bulk payloads
ride the companion `<slot>.msg` `SharedRegion` — never guest window pointers —
so host and guest servicers share the exact same ABI.

```
exec {
    run:      (off: i64, argv_len: i64, stdin_len: i64) -> (i64);  // job | -errno
    read_out: (job: i64, off: i64, cap: i64)            -> (i64);  // n | 0 = EOF | -errno
    read_err: (job: i64, off: i64, cap: i64)            -> (i64);  // n | 0 = EOF | -errno
    status:   (job: i64)                                -> (i64);  // exit code | -errno
    close:    (job: i64)                                -> (i64);  // 0 | -errno
}
```

- **Message region (`<slot>.msg`)**: granted alongside `<slot>` by the wirer
  (host grants mint a 64 KiB `SharedRegion` automatically via
  `HostCap::iface_with_msg_region`; a guest wirer mints and grants its own).
  In `run(off, argv_len, stdin_len)`, `argv` (NUL-separated UTF-8 tokens,
  `argv[0]` the program) sits at `[off, off + argv_len)` and `stdin` sits
  immediately after at `[off + argv_len, off + argv_len + stdin_len)`.
  - `argv_len + stdin_len > region.len()` → `-E2BIG`.
  - `off + argv_len + stdin_len > region.len()` → `-EFAULT`.
  - Negative offset/length or empty/invalid-UTF-8 `argv` → `-EINVAL`.
- **Copy-once rule**: every servicer (host and guest alike) copies
  `[off, off + argv_len + stdin_len)` out of `<slot>.msg` **once** before
  parsing, so concurrent caller writes to shared memory cannot race validation.
- **v1 `run` is synchronous-to-completion**: the process runs with the
  given stdin, its output captured; `read_out`/`read_err` then drain the
  captured bytes into `<slot>.msg` in chunks; `status` reports the exit code.
  Blocking one-shot is what shell-out needs (the ask, verbatim); pipelines,
  incremental stdin, and signals extend this surface later without
  breaking it.
- **Streaming is reserved, not promised**: the contract permits a future
  backend to return `read_out` bytes *before* the process exits (at
  which point `status` may block). v1 callers that only read after
  `status` are forward-compatible with that; do not write guests that
  *depend* on reads being complete-at-run-return.
- **A program outside the allowlist is a refused op** (`-EPERM`),
  not a trap — probeable, like every authority miss. An **empty
  allowlist means "any"** and is a choice the embedder must spell out.

## Contract corners (unified across backends, stated honestly)

- **Exit code domain**: `status` returns an `i64`. `host_exec` reports
  the host's wait status collapsed the POSIX-shell way (exit code
  0–255; signal death reported as `128 + signo`). `domain_exec` reports
  the child domain's entry result verbatim. `scripted_exec` reports the
  table entry. A portable guest treats 0 as success and nonzero as
  failure and nothing more.
- **argv resolution**: `host_exec` matches `argv[0]` against the
  allowlist (the capability's attenuation); `scripted_exec` matches the
  longest argv-*prefix* in its table; `domain_exec` resolves `argv[0]`
  through a Module registry (the `exec_lookup` pattern, personality
  policy).
- **Environment**: not part of v1. A backend that wants env passes it at
  grant time (embedder-side), the way `host_fs` fixes its root — never
  ambient.
- **Blocking profile** (same interface, different resource): `host_exec`'s
  `run` blocks a host thread — it is `Blocking`-shaped and offloadable
  through the §12 offload pool (a parked completion); `domain_exec`'s `run` parks a
  fiber. Guests see one synchronous op either way.
- **Determinism**: `scripted_exec` is fully deterministic (the test and
  browser grant); `domain_exec` is deterministic under fuel;
  `host_exec` is not deterministic and never claimed to be.

## Trust placement

The exec capability is also the trust ladder's bottom rung made
concrete (IMPORTS.md §3.6 consumer pinning): genuinely hostile code
belongs in a **separate OS process** — which is exactly what
`host_exec` grants the ability to create. In-process domains (with
`attest` + attenuated grants) cover trusted and limited-trust code;
tiers 0/1 are never a Spectre boundary (§1a).

## Acceptance (from the ask + `#2962`)

A guest that imports `"exec"` and maps `"exec.msg"` runs `echo hi` and sees
`hi\n` + exit 0 under `host_exec(["echo"])`, byte-identical under
`scripted_exec`, `domain_exec`, and a guest servicer, **bytecode == jit ==
parallel**; un-granted, resolve stays negative and the fallback runs; an
allowlist miss is a negative return (`-EPERM`), never a trap.

## Implementation shape (the temen-fs mold, exactly)

Protocol constants + the deterministic `scripted_exec` handler live in a
**wasm-safe crate** (`temen-exec`, mirroring `temen-fs`) so the browser
cdylib can grant it; the real `host_exec` backend and the `HostCap`
constructors live in `temen-run` (`exec.rs`, mirroring `fs.rs`).
`domain_exec` lands beside them when built; the guest-served backend is
§3.6/Endpoint work and is recorded there.

**As built (2026-07-22).** `temen-exec` holds the protocol (op codes, errno,
NUL-argv parsing) plus the shared `JobTable` — every backend routes its
non-`run` ops through the one table, so read/status/close semantics are
backend-identical by construction — and `scripted_exec_handler` (longest
argv-prefix wins; a miss is `-EPERM`, the *same* refusal an allowlist miss
produces, so the failure mode doesn't reveal the backend either).
`temen-run/src/exec.rs` adds `host_exec(allowlist)` (blocking one-shot spawn,
stdin fed then closed, both streams captured, POSIX-shell status collapse)
and the `HostCap` constructors, re-exporting `temen-exec` as one surface.
Acceptance pinned by `crates/temen-run/tests/exec_cap.rs`: `echo hi` →
`hi\n` + exit 0, byte-identical host vs scripted, on all three backends;
un-granted resolve negative with the fallback running; allowlist miss
probeable, never a trap (the host test is unix-only — Windows has no
`echo` executable; the protocol is covered everywhere by the scripted
differential).

**As built (2026-07-23): `domain_exec`.** The third row lands beside
`host_exec` in `temen-run/src/exec.rs`: `domain_exec(Vec<DomainProgram>)`
— each entry a `{name, Arc<Instance>, Limits}` — where a `run` is a
**fresh temen domain** (its own window, powerbox, fuel; no OS process
anywhere): `argv[0]` resolves by exact name through the registry (the
registry *is* the attenuation; a miss is the same `-EPERM` as an
allowlist/table miss), the wire `stdin` seeds the child's `Stream{In}`,
the full argv rides the §3e args buffer (a `main(int, char**)` program
reads it exactly as standalone), both output streams are captured into
the shared `JobTable`, and the exit code is the child's entry result
**verbatim** (`Exit(code)` or the first returned value). A child that
**traps** (or exhausts its fuel) is a *failed `run`* — probeable
`-EINVAL`, never a trap in the caller and never an invented exit code
(v1; a trap→exit-code mapping is a reserved refinement). Runs on the
reference interpreter — deterministic under the per-program fuel bound,
as the contract claims — and blocking one-shot, exactly `host_exec`'s
profile (the §3.6 fiber-parking refinement is the Endpoint/guest-served
row's business). Acceptance extends `exec_cap.rs`: the **same consumer**
that ran real and scripted `echo` runs a domain `echo` **byte-identical**
on all three backends (three kinds of spawn, one guest, no way to tell);
stdin round-trips a cat-like domain program; a trapping program probes
negative. The guest-served backend (a parent domain serving its child's
`"exec"` with its own code) remains the §3.6 Endpoint consumer.
