// <temen.h> — the Temen capability surface for C: the low-level `__vm_*` builtins the frontend
// lowers directly to `call.cap`, exposed as a documented, discoverable header.
//
// DESIGN §13/§14: a guest holding an **AddressSpace** capability (the 5th powerbox handle the
// runtime grants `_start`) can **mint its own shareable regions** and `map` them anywhere in its
// window — including at two adjacent offsets, so a wrap-around access becomes one contiguous access
// (the *magic ring buffer*). A minted region is real shared memory under the JIT (the embedder
// installs the OS-shared-memory factory), so it can also be **granted into a child domain** for
// zero-copy parent↔child data exchange. There is no ambient authority: minting consumes the
// memory-management capability the host chose to grant.
//
// This shadows nothing in the system include path; it is sandbox-only. A native `cc` build of the
// same source has no `__vm_*` symbols, so guard TEMEN-specific code accordingly if it must also build
// natively.
#ifndef __TEMEN_H
#define __TEMEN_H

// --- §7 capability handles & arbitrary host capabilities (late binding) --------------------
//
// `__vm_cap(i)` returns the i-th powerbox capability **handle** the runtime granted `_start`.
// Pass it as the first argument of a capability call. The indices:
#define VM_CAP_STDOUT 0
#define VM_CAP_STDIN 1
#define VM_CAP_EXIT 2
#define VM_CAP_MEMORY 3
#define VM_CAP_ADDRSPACE 4
#define VM_CAP_JIT 5
int __vm_cap(int i);
// `__vm_resolve(name, len)` returns the handle registered under `name` in this domain's §7 name
// directory (`self.resolve`) — the by-name twin of `__vm_cap`, for capabilities outside the fixed
// indexed set: `"instantiator"`, `"budget"`, `"stderr"`, a module the host granted, a parent's
// re-grant …
long __vm_resolve(const char *name, long len);
//
// **Spawning a §5 detached child** (`Instantiator` op 0): lay a `struct vm_spawn_rec` in your own
// memory and pass its address to `__vm_instantiate_rec`, which returns the child handle (join it with
// `__vm_instantiate_join`) or -errno, a code for each refusal (#2864, `temen_ir::SpawnRefusal`):
// -EINVAL a window the module does not declare, a payload past the args region, or a `region` the
// window does not hold; -ENOEXEC a module that cannot run as the child; -EPERM a durable spawner
// without freeze authority; -EBADF a `budget` that is not a Budget; -EAGAIN lanes the spawner cannot
// grant; -ENOMEM no room for the window; -ENOENT an import of the child's that no grant binds.
// A refused spawn charges nothing. Start from `VM_SPAWN_REC_INIT`, every field at its "none" value,
// and set what you use. `module`, a `Code` handle the host granted you — another program, built to
// run as a child — runs from its function 0 in a fresh window of `1 << size_log2` bytes (0: its
// declared memory) minted from `budget`, which also bounds the child's fuel. `region`, a
// SharedRegion of yours, is aliased whole into the child's window at `child_off` before it starts:
// the bulk data plane with a child whose memory you cannot address. `grants_ptr`/`grants_n` is the
// grant-record list below, `args_ptr`/`args_len` a spawn-time payload. The powerbox names
// `"instantiator"` and `"budget"` for a program that spawns detached:
// `int inst = (int)__vm_resolve("instantiator", 12);` etc. The playground grants a card's
// `//// child: NAME.c` program, compiled and linked to run as a child, as `"NAME"`. A program that
// exports a `_child` entry is also granted `"child"`, its child image: this program with a
// bootstrap at function 0 that runs `_child` (#2219).
struct vm_spawn_rec {     // `temen_ir::SpawnRec`: little-endian, pointers into your window
  unsigned int size_log2; // @0: the child's window, `1 << size_log2` bytes; 0: its declared memory
  unsigned int pager;     // @4: an impl export that pages the child's window, or -1 (none)
  int module;             // @8: the `Code` handle the child runs
  int budget;             // @12: the `Budget` its window and fuel are paid from
  long grants_ptr;        // @16: the grant records, and how many (0: none)
  long grants_n;          // @24
  long args_ptr;          // @32: the spawn-time payload, and its length (0: none)
  long args_len;          // @40
  int region;             // @48: a SharedRegion pre-mapped into the child, or -1 (none)
  unsigned int padding;   // @52: 0
  long child_off;         // @56: where `region` maps in the child's window
};
_Static_assert(sizeof(struct vm_spawn_rec) == 64, "temen_ir::SPAWN_REC_LEN");
#define VM_SPAWN_REC_INIT {.pager = -1, .region = -1}
long __vm_instantiate_rec(int inst, long rec);
// `__vm_instantiate_join` waits for the child to end and returns its result, with `*status` 0; a
// child that ended in a trap (out of fuel, a fault, `kill`, `exit(n)`) returns 0 with `*status` its
// trap's wire code (`temen_ir::trap_code`: the kind in the low 32 bits, an exit's status in the
// high). The child's end is never yours, and either way it is reaped.
long __vm_instantiate_join(int inst, long child, long *status);
// A grant record is `{u32 name_off, u32 name_len, i32 handle, u32 flags}`, the name a string in your
// window. A child binds its imports strictly: one that no record satisfies refuses the spawn
// (-ENOENT), and the run's notes name it. `VM_EMPTY` as a record's handle grants nothing under the
// name, so the child's import of that name binds empty and faults if called: you leave it out on
// purpose. The name may also be `*`, every import nothing else satisfies, or a prefix ending in `*`
// (`vm_jit_*`), and only an empty grant may use one (#2219).
#define VM_EMPTY (-0x40000000) /* 0xC000_0000, temen_interp::GRANT_EMPTY */
// `__vm_budget_read(budget, field)` — what remains of a `Budget` field: 0 fuel, 1 memory (bytes of
// detached window / region you may still mint), 2 tasks (live vCPUs), 3 lanes (D66 parallelism).
// The powerbox's `"budget"` holds one window's worth.
long __vm_budget_read(int budget, long field);
// `__vm_budget_close(budget)` — give a `Budget` handle up (0; the handle answers -EBADF after). The
// node stays, so a child you spawned from it is still capped by it: close a node you split for a
// child once the child is spawned, or a parent that spawns many fills its handle table (#2384).
long __vm_budget_close(int budget);
// `__vm_module_window(module)` — the window a spawn of `module` gets, as its size_log2: the memory it
// declares, which the spawn's budget pays `1L << size_log2` bytes of memory for. -EINVAL for a module
// that declares none, which no spawn admits (#1908).
long __vm_module_window(int module);
// `__vm_module_unbound(module, grants, n, buf, cap)` — the import of `module` that the `n` grant
// records at `grants` leave unbound, which a spawn with them refuses with -ENOENT: its name's length,
// the name copied into the first `cap` bytes of `buf` (not NUL-terminated), or 0 when every import
// binds. The child is built and bound as a spawn builds and binds it, then discarded, so the answer is
// the spawn's own. A record the spawn would trap on traps here too; a `buf` outside your window is
// -EFAULT. Ask again with a `VM_EMPTY` record for each name it answers to list them all (#2874).
long __vm_module_unbound(int module, const void *grants, long n, char *buf, long cap);
//
// **Reflection** (§7): discover what the host actually granted *this* domain — read-only and
// authority-neutral (it only re-surfaces handles you already hold). `__vm_cap_count()` is how many
// capabilities you hold; `__vm_cap_at(i, &type_id)` returns the i-th one's handle (usable directly
// as a capability call's first argument) and writes its interface type_id. So runtime code can
// enumerate, introspect, and use its capabilities without the host telling it in advance:
//
//     for (int i = 0, n = __vm_cap_count(); i < n; i++) {
//       int type_id; int h = __vm_cap_at(i, &type_id);
//       /* ... dispatch on type_id, call ops on h ... */
//     }
int __vm_cap_count(void);
int __vm_cap_at(int i, int *type_id_out);
//
// `TEMEN_CAP` marks a declaration as a **capability** rather than a cross-TU function (#1524).
// It is required in `--emit-object` (separate-compilation) mode and harmless in whole-program mode,
// where every undefined extern is already treated as a capability. Without it, an object-mode call
// to an undefined extern lowers to a cross-TU function-symbol import — whose argument list is the C
// one led by the data stack pointer — and if the name happens to be one the host's powerbox knows,
// it binds anyway and dispatches with every argument shifted by one. Always write it:
//
//     TEMEN_CAP extern long now(int h, int clk);
//
#define TEMEN_CAP __attribute__((temen_cap))

// **Using an arbitrary host capability** (§7 late binding): declare it as a plain `extern` whose
// FIRST parameter is the capability handle (an `int`), then call it. The frontend lowers any call
// to an undefined `extern` (that isn't one of the builtins in this header) to a named import; the
// host binds the name to a concrete interface operation at load (see `default_cap_resolver`). So a
// new capability needs no frontend change — just an `extern` and a host that knows the name. E.g.:
//
//     TEMEN_CAP extern long now(int clock_handle, int clock_id); // host maps "now" -> (Clock, op 0)
//     long t = now(__vm_cap(/* a granted Clock handle */), 0);
//
// An unknown name is a clean load error (fail-closed), never a silent no-op.

// --- §13/§14 SharedRegion & AddressSpace VA placement (#3443) ------------------------------
//
// Kernel-chosen anonymous VA placement: picks a free, non-overlapping, `align`-aligned span of
// `len` bytes (`align == 0` uses `__vm_page_size()`), commits & zero-fills with `prot` (READ=1,
// RW=3), or reserves uncommitted VA at zero `Budget.mem` cost when `prot == 0` (PROT_NONE; commit
// lazily with `__vm_protect` and release with `__vm_unmap`). Returns the chosen window offset
// (>= 0) or a negative errno (-EINVAL, -ENOMEM).
#define VM_PROT_EXCL 0x10
long __vm_map_any(long len, long align, int prot);

// Mint a fresh zero-filled region of `len` bytes from the AddressSpace capability; returns a region
// handle (>= 0) or a negative errno (e.g. -EINVAL for a non-positive or over-cap length).
long __vm_region_create(long len);

// Map region bytes `[region_off, region_off+len)` into the window at `[win_off, win_off+len)` with
// `prot` (READ|WRITE = 3). Map the same region at two adjacent `win_off`s to alias it twice — the
// ring-buffer layout. `win_off`/`region_off`/`len` must be region-granule-aligned (see below).
// Returns 0 or a negative errno.
long __vm_region_map(int region, long win_off, long region_off, long len, int prot);

// Kernel-chosen SharedRegion VA placement: atomically picks a free, non-overlapping span of
// `len * repeat` bytes aligned to `__vm_region_page_size(region)` and aliases `repeat` adjacent
// copies of `[region_off, region_off+len)` (`repeat == 1` normal shared mapping, `repeat == 2`
// hardware double-mapped circular queue). Returns the chosen window offset (>= 0) or -errno.
long __vm_region_map_any(int region, long region_off, long len, int prot, int repeat);

// Unmap `[win_off, win_off+len)` (the window pages revert to ordinary, un-aliased backing).
long __vm_region_unmap(int region, long win_off, long len);

// The region's map granularity — the alignment unit for `__vm_region_map` (host MMU page /
// allocation granularity: 4 KiB or 16 KiB on unix, 64 KiB on Windows). Query it; never assume.
long __vm_region_page_size(int region);

// Give the region handle up, and with it this domain's hold on the region, which is freed (and its
// charge returned) once no domain holds it. Returns 0, -EBUSY while any of the window still maps it
// (unmap first), or -EBADF for a handle already closed.
long __vm_region_close(int region);

// --- Notifications (#1936) ---------------------------------------------------------------------
//
// A notification is a `u64` of bits at an 8-aligned offset `off` of a region and a `u32` sequence
// word at `off + 8`. Its waiter maps the region; it reads the sequence, takes the bits with an
// atomic swap, and if they were 0 waits on the sequence word (`__vm_wait32`) until it moves.
//
// Mint a post to the notification at `off` of `region`: a handle that can signal it and nothing
// else (it can't map, read or write the region), to grant to a poster. Returns the post handle, or
// -EINVAL for a zero `badge` or an `off` not 8-aligned or whose 12 bytes leave the region. A spawn
// that grants a post under the name "end" makes it the child's end post: the child never holds it,
// and temen signals it when the child ends, however it ends.
long __vm_post(int region, long off, long badge);

// OR the post's badge into the notification's bits, bump its sequence and wake its waiters.
// Returns 0.
long __vm_signal(int post);

// --- Guest-driven JIT (iface 11, JIT.md Model A) --------------------------------------------
//
// Submit serialized Temen IR (the binary `temen-encode` format) built at runtime in this window;
// the host validates it (decode + verify + the memory-match precondition: the blob must declare
// the same `memory` as this module, no data segments, no fibers/threads) and compiles it into
// THIS domain — same window, same powerbox. Returns a code handle (> 0) or a negative errno
// (-22 invalid, -12 compile quota exhausted). Fail-closed: on any error nothing is installed.
long __vm_jit_compile(void *blob, long len);

// Like `__vm_jit_compile`, but the unit may carry **unresolved imports** (`call.import "name"`):
// the host binds each by name against the guest-provided **symbol table** before verify
// (host-assisted dynamic linking, DESIGN.md §22). `symtab`/`symtab_len` is a buffer the guest builds
// — `count` (uleb), then per entry `name` (uleb len + bytes), a `kind` byte and its uleb payload:
// `0` a table slot from `__vm_jit_install`, `1` a capability (`type_id`, `op`), `2` the address of a
// global the unit references by name, `3` (unnamed) where a link unit's own data goes. A mis-link
// (unknown name, wrong signature) is caught by re-verification: `-22`, nothing installed. This is
// the `vm_dlopen` primitive — resolve a separately-compiled `.so`-shaped unit against a registry.
//
// A **link unit** (chibicc `--emit-object`) may carry globals of its own (#2167): the host places
// its data at the kind-3 address, relocates the unit there, and writes the data's initial image —
// `__vm_jit_unit_info` says how much room it needs. A room the guest could not write itself is `-14`,
// and a unit with data and no room is `-22`; either way nothing is written or installed.
long __vm_jit_compile_linked(void *ir, long ir_len, void *symtab, long symtab_len);

// Describe a unit's data, so a loader can place it before `__vm_jit_compile_linked`: the reply is
// the room its data needs (uleb), then its exported globals — a `count` (uleb) and per global a
// `name` (uleb len + bytes) and its offset in that room (uleb). A runnable module has no data to
// place (`0`, `0`). The reply is written to `buf` only when it fits in `cap` bytes, and its length is
// returned either way (`snprintf`'s convention), or `-22` for a malformed unit.
long __vm_jit_unit_info(void *ir, long ir_len, void *buf, long cap);

// Call a compiled unit's entry, which must be exactly the **raw** shape `(i64, i64) -> (i64)`
// (no C frame — the args go straight to the entry's block params; the strict-arity MVP shape,
// anything else faults). The unit reads/writes this window directly (zero copy). A trap inside
// the unit is terminal for the whole domain (§5 detect-and-kill). Use this to accelerate a hot
// loop your own code drives; to expose a unit as a *callable C function*, install it instead.
long __vm_jit_invoke2(long code, long a, long b);

// Revoke a code handle (the code itself is not reclaimed yet). Returns 0, or -22 if the handle
// is forged/already released (non-fatal).
long __vm_jit_release(long code);

// Install a compiled unit into the `call.dyn` table (Model B2), returning its slot index
// — a funcref old code (or another unit) can call indirectly at native speed (old→new). Cast
// the slot to a function pointer and call it like any C function. Returns -28 (ENOSPC) if the
// table is full (the embedder sizes the reservation; the CLI reserves 1024 slots).
//
// **Calling convention for an installed unit.** A unit reached through a C function pointer
// `T (*fp)(A, B)` must follow the **guest ABI**: this frontend threads the data-stack pointer
// as every function's hidden *first* parameter, so the unit's entry signature must be
// `(i64 sp, <A>, <B>) -> <T>` — the leaf body simply ignores `sp`. (A unit shaped for
// `__vm_jit_invoke2` instead omits `sp`; calling that one via a pointer is a clean
// `IndirectCallType` trap, never an escape.)
long __vm_jit_install(long code);

// Reclaim an installed slot (Model B2): clear it so the index is reusable by a later install
// and a stale call of it traps. Returns 0, or -22 for an out-of-range / not-installed slot.
// (Reclaims the table *slot*; the unit's code memory is not freed.)
long __vm_jit_uninstall(long slot);

// --- #2973 / #3570: Universal B grouped interface imports & region length discovery ----------
//
// `TEMEN_INTERFACE(tag, "name { op: (params) -> (results); ... }")` declares a grouped interface
// descriptor; `TEMEN_OP(tag, op)` names its callable op functions. Identical to `temen-llvm`'s
// convention so the same C source compiles under both clang and chibicc.
#define TEMEN_INTERFACE(name, ops) static const char __temen_iface__##name[] = ops
#define TEMEN_OP(iface, op) __temen_op__##iface##__##op

int __vm_cap_resolve(const char *name, long len);
long __vm_region_len(int r);

#endif // __TEMEN_H
