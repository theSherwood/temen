// codegen_ir.c — Temen text IR backend for chibicc (DESIGN.md §3d).
//
// Walks chibicc's typed AST and emits the Temen text IR our verifier/interpreter/JIT
// consume, instead of x86-64 assembly. This is the C frontend's lowering: source UB is
// resolved here into the IR's total semantics (§3b), and the *verifier* — not this code
// — is what enforces escape-freedom (§2a), so the frontend is outside the escape-TCB.
//
// Status (grown incrementally): `int`/`long`/`void` functions with integer expressions
// (constants, +/-/*'/'%, bitwise, shifts, comparisons, unary -/!/~, integer casts),
// **scalar locals** in the §3d data-stack window (load/store, assignment, `&`/`*`,
// pointers to locals), **structured control flow** (`if`/`else`, `while`, `for` → a
// block CFG), and **functions** — parameters and **direct calls incl. recursion**, made
// correct by threading the **data-stack pointer**: it is parameter `v0` of every
// function and block, a local lives at `sp + offset`, and a call gives the callee a
// fresh frame at `sp + frame_size` so recursion never clobbers a parent frame.
// Short-circuit `&&`/`||` and ternary `?:` lower to a diamond whose merge block carries
// the result as a second block parameter (alongside the data-SP). **Arrays and
// structs/unions** work too: indexing is chibicc's `*(base + i*size)` (an array decays
// to its i64 address in value context), and `s.field` / `p->field` add the member offset
// (`ND_MEMBER`); initializers lower to per-element/-member scalar stores. **By-value
// aggregates** (sret, §3d D39) work: a struct/union passes by hidden pointer (the callee
// copies it into its own frame), a struct/union return uses a hidden `sret` pointer the
// callee writes through (the function is `-> ()`), and whole-aggregate assignment is a
// byte copy. **Globals + string literals** live at fixed
// window offsets in a data region below the data stack, emitted as module-level `data`
// segments (§3a) the runtime copies in (string literals as `data ro`, D40). **Pointer
// initializers become relocations** (§3a): `char *p = "..."`, `&global`, `&arr[k]`,
// function pointers, and arrays/structs of them are resolved at compile time to the
// target's window offset (or funcref index, §3c) + addend, written little-endian into the
// data image. A synthetic **`_start`** (function 0) takes the powerbox capability handles,
// stashes them in a reserved region, then calls `main` with the initial
// data-SP. **Stdio over the powerbox** (§3e): `write`/`read`/`exit` are recognized builtins
// lowered to a §7 **named import** (`call.sym "write"/"read"/"exit"`) on the stashed
// Stream/Exit handle — the host binds each name to its (type_id, op) at load (see
// `temen_run::default_cap_resolver`), so real C reaches stdout/stdin and terminates with an exit
// code without the frontend hardcoding the capability's interface id. (Likewise every `__vm_*`
// capability builtin below: the frontend emits `call.sym "<name>"` + the handle; the host
// resolves the operation. The non-capability `__vm_*` ops — atomics/fibers/threads — stay IR
// primitives, not imports.)
// **Floats** (`float`=f32, `double`/`long double`=f64) work too: arithmetic, compares,
// `-`/`!`, literals, and all int<->float / float<->float conversions (float->int is
// saturating, §3b). **`break`/`continue`** (a loop-context stack) and **`switch`** (a
// dispatch chain threading the value through `(sp, val)` compare blocks, with
// fall-through and `case` ranges) work. **Varargs** use a flat-buffer ABI (§3d): the
// caller marshals promoted args into a buffer between the frames and passes a hidden
// pointer; the callee sees it as `__va_area__` (see include/stdarg.h) — enough for a
// guest-C `printf`. Expression-level control flow (`&&`/`||`/`?:`) opens blocks, which
// would strand values computed earlier in the same C expression; such values are spilled
// to a per-frame scratch region (`eval2`/`spill`/`reload`) and reloaded in the merge
// block. `malloc`/`free` need no frontend support — they are ordinary guest C (a bump
// allocator over a window heap, §3d). **SSA promotion** (§3d "the pass that matters for
// speed") now runs the reverse of chibicc's allocate-all-locals-to-memory: a scalar local
// that is never address-taken becomes a real SSA value threaded as a block parameter (like
// the data-SP), so the JIT keeps it in a register instead of issuing a masked load/store
// per access — eliminating most of the loop-body memory traffic. chibicc's `A op= B`
// desugaring (`tmp = &A, *tmp = *tmp op B`) is un-desugared for plain-variable targets so
// loop counters/accumulators promote; address-taken locals, narrow types (char/short/
// _Bool, whose store truncation we keep in memory), aggregates, and `_Atomic` stay in
// memory. **Indirect calls** (C function pointers) lower to `call.dyn` through the
// function table (§3c): a function designator decays to its `ref.func` index (widened to
// the 8-byte pointer rep), and `fp(args)` wraps it back to the i32 table index and
// dispatches with the callee's static signature (incl. the leading data-SP). **General
// `goto`/labels** work: each C label maps to an IR block (allocated on first reference, so
// forward gotos resolve), and a `goto` branches to it threading the data-SP + promoted
// locals — the same SSA-block mechanism as `break`/`continue` and loops.
// anything unsupported is a hard error (so we never emit IR we cannot stand behind). This
// is enough C surface for a capable VM: globals, structs, pointers, loops, recursion,
// floats, varargs/`printf`, and heap allocation all run on interp and JIT.

#include "chibicc.h"

extern bool opt_g; // -g: emit the debug-info section (DEBUGGING.md §6 waist)
extern bool opt_child_entry; // --child-entry: emit function 0 with the §14 child ABI (spawnable)
// --emit-object: emit a *linkable unit* (native `cc -c`), not a whole program. Each non-`static`
// function is `export`ed by name, and a call to a declared-but-undefined function is lowered to a
// **function-symbol import** (`call.sym "name"` with the callee's real signature) instead of the
// generic capability import — so `temen_ir::link` resolves it to a direct cross-unit call. `static`
// functions stay internal (never exported), so same-named file-local statics across TUs never
// collide. `_start` is still emitted only for the unit that defines `main` (the entry unit).
extern bool opt_emit_object;

static FILE *o;

// --- debug.loc: instruction counting + source-location table (DEBUGGING.md §6/W4) ----------
// `cg(...)` is the single sink for every IR line, so it can count `block.insts` entries and let
// `dbg_loc` key source locations by (func, block, inst) *exactly*: a line that starts with two
// spaces and is not a block terminator is one instruction. Block headers, module directives, and
// the `br*`/`return`/`unreachable` terminators are not `insts`, so they don't count. (All
// `cg(…)` sites are mechanically routed through `cg`; continuation `fprintf`s that build
// up one line don't start with two spaces, so a multi-`fprintf` instruction counts once.)
static int cur_func_idx;    // module index of the function being emitted
static int cur_block = -1;  // id of the block currently being emitted into (-1 = none)
static int nv;
static int cur_inst;        // next instruction index within cur_block (matches the interpreter)

static void cg(const char *fmt, ...);

// --- Per-block output buffers (v8 text surface) -------------------------------------------
// The braced form's labels are *checked positional*: block N must be the N-th block. The
// generator allocates block ids as control structures are entered but emits bodies in AST
// order, so buffer each block's text by id and flush sorted at func end. Emission outside
// any block (module header, func header/close) goes straight to the file.
typedef struct {
  char *buf;
  size_t len, cap;
  int nvals;
} BlkBuf;
static BlkBuf *blk_bufs;
static int n_blk_bufs, cap_blk_bufs;

static BlkBuf *blk_of(int id) {
  if (id >= cap_blk_bufs) {
    int ncap = cap_blk_bufs ? cap_blk_bufs * 2 : 64;
    while (ncap <= id)
      ncap *= 2;
    blk_bufs = realloc(blk_bufs, ncap * sizeof(BlkBuf));
    memset(blk_bufs + cap_blk_bufs, 0, (ncap - cap_blk_bufs) * sizeof(BlkBuf));
    cap_blk_bufs = ncap;
  }
  if (id >= n_blk_bufs)
    n_blk_bufs = id + 1;
  return &blk_bufs[id];
}

static void blk_append(BlkBuf *b, const char *s, size_t n) {
  if (b->len + n + 1 > b->cap) {
    b->cap = b->cap ? b->cap * 2 : 256;
    while (b->len + n + 1 > b->cap)
      b->cap *= 2;
    b->buf = realloc(b->buf, b->cap);
  }
  memcpy(b->buf + b->len, s, n);
  b->len += n;
  b->buf[b->len] = '\0';
}

static void shift_promo_to_flat(void);

// Flush every buffered block in id order (each already ends with its own `  }` close),
// then reset for the next function.
static void flush_blocks(void) {
  shift_promo_to_flat();
  for (int i = 0; i < n_blk_bufs; i++) {
    if (blk_bufs[i].buf && blk_bufs[i].len) {
      fwrite(blk_bufs[i].buf, 1, blk_bufs[i].len, o);
      free(blk_bufs[i].buf);
    }
    blk_bufs[i] = (BlkBuf){0};
  }
  n_blk_bufs = 0;
}

// Close the currently-open braced block body, if any (v8 text surface: `block N (...) { ... }`).
static void close_block(void) {
  if (cur_block != -1) {
    blk_of(cur_block)->nvals = nv;
    cg("  }\n");
    cur_block = -1;
  }
}

// Advance `cur_inst` past the instructions in `text`: one per `  `-indented line, terminators
// aside. Counted per emitted line, not per `cg` call — a call that emits two instructions must
// count two, or every later `debug.loc` / SSA location in the block lands that many instructions
// early (a breakpoint stopping before the previous line's last store).
static void count_insts(const char *text) {
  for (const char *p = text; p && *p; p = strchr(p, '\n'), p = p ? p + 1 : NULL) {
    if (p[0] != ' ' || p[1] != ' ')
      continue;
    const char *q = p + 2;
    bool is_term = !strncmp(q, "br ", 3) || !strncmp(q, "br_if ", 6) ||
                   !strncmp(q, "br_table", 8) || !strncmp(q, "return", 6) ||
                   !strncmp(q, "unreachable", 11);
    if (!is_term)
      cur_inst++;
  }
}

static void cg(const char *fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  if (cur_block != -1) {
    char line[8192];
    int n = vsnprintf(line, sizeof line, fmt, ap);
    if (n > (int)sizeof line - 1)
      n = (int)sizeof line - 1;
    line[n] = '\0';
    count_insts(line);
    blk_append(blk_of(cur_block), line, (size_t)n);
  } else {
    vfprintf(o, fmt, ap);
  }
  va_end(ap);
}

// Deduped source-file table, referenced by index from each `debug.loc`.
static char *dbg_files[256];
static int n_dbg_files;
static int file_index(char *name) {
  for (int i = 0; i < n_dbg_files; i++)
    if (!strcmp(dbg_files[i], name))
      return i;
  if (n_dbg_files < 256)
    dbg_files[n_dbg_files++] = name;
  return n_dbg_files - 1;
}

// Whether `path` is a system header: a file found under a directory of the include search path
// (#2401). The program's own files are the main file and what it includes by a relative path.
static bool is_system_header(char *path) {
  for (int i = 0; i < include_paths.len; i++) {
    int n = strlen(include_paths.data[i]);
    if (!strncmp(path, include_paths.data[i], n) && path[n] == '/')
      return true;
  }
  return false;
}

// Accumulated `debug.loc` rows, flushed after the functions (module-level, strippable).
typedef struct {
  int func, block, inst, file, line, col;
} DbgLoc;
static DbgLoc *dbg_loc_buf;
static int n_dbg_loc, cap_dbg_loc;

// Record the source location of the *next* instruction in the current block, from `tok`. Skips a
// duplicate at the same (func,block,inst) so a statement emitting no new instruction adds no row.
// Code a macro expanded to is placed at the macro's invocation, as a C debugger shows it (and as
// `__LINE__` reads it): `atomic_fetch_add(&n, 1)` in `main` is a line of `main`, not of
// <stdatomic.h>, where its tokens were written.
static void dbg_loc(Token *tok) {
  while (tok && tok->origin)
    tok = tok->origin;
  if (!opt_g || !tok || !tok->file || cur_block < 0)
    return;
  if (n_dbg_loc && dbg_loc_buf[n_dbg_loc - 1].func == cur_func_idx &&
      dbg_loc_buf[n_dbg_loc - 1].block == cur_block &&
      dbg_loc_buf[n_dbg_loc - 1].inst == cur_inst)
    return;
  if (n_dbg_loc == cap_dbg_loc) {
    cap_dbg_loc = cap_dbg_loc ? cap_dbg_loc * 2 : 256;
    dbg_loc_buf = realloc(dbg_loc_buf, cap_dbg_loc * sizeof(DbgLoc));
  }
  dbg_loc_buf[n_dbg_loc++] = (DbgLoc){cur_func_idx, cur_block, cur_inst,
                                      file_index(tok->file->name), tok->line_no, 0};
}

static int nv;    // next SSA value index in the *current block* (resets per block; the only
                  // values crossing a block are its parameters — the data-SP + promoted locals)
static int nb;        // next block label number in the current function
static int sret_param; // v-index of the hidden struct-return pointer (§3d sret), or -1
static int sret_slot;  // frame offset where the sret pointer is stashed (reloadable in any
                       // block, since it can't reliably ride a block parameter), or -1
static bool term;     // is the current block already terminated?
static int cur_frame; // the current function's data-stack frame size (bytes)

// Stack of enclosing loops/switches, so `break`/`continue` (which chibicc lowers to a
// goto against the loop's brk/cont label) can branch to the right block.
struct LoopCtx {
  char *brk_label;
  int brk_blk;
  char *cont_label;
  int cont_blk;
};
static struct LoopCtx loopstk[64];
static int loopsp;

// Each `case`/`default` label gets its own IR block; this append-only map (keyed by the
// chibicc node) lets the body's ND_CASE find the block the switch dispatch branches to.
static Node *case_node[4096];
static int case_blk[4096];
static int ncase;
static int case_block_of(Node *n) {
  for (int i = 0; i < ncase; i++)
    if (case_node[i] == n)
      return case_blk[i];
  return -1; // unreachable: every case is registered before the body is emitted
}

// Each C label (and the `goto`s that target it) maps to one IR block, keyed by chibicc's
// resolved `unique_label`. A block number is allocated on first reference — whether that
// is the label or a (forward) `goto` — so forward gotos work (temen-text resolves block
// targets by name, not position). Reset per function.
static char *label_name[1024];
static int label_blk[1024];
static int nlabel;
static int label_block_of(char *uniq) {
  for (int i = 0; i < nlabel; i++)
    if (!strcmp(label_name[i], uniq))
      return label_blk[i];
  label_name[nlabel] = uniq;
  int b = nb++;
  label_blk[nlabel++] = b;
  return b;
}

// The data-stack pointer (frame base) is threaded as the first parameter of every IR
// function and every IR block — `v0` in each block (§3d). A local at frame offset N
// lives at `sp + N`; a call gives the callee a fresh frame at `sp + cur_frame`, so
// recursion/reentrancy never clobber a parent frame. (A real backend register-pins the
// data-SP; we make it an explicit value, relying on the masking lowering for §4 safety.)
#define SP "v0"

// The module's function definitions (main first). `call` targets a function by index.
// A synthetic `_start` is emitted as function 0 when `main` exists, so real functions
// start at `start_off` (1); `_start` sets up the data-SP and calls `main`.
static Obj *funcs[1024];
static int nfuncs;
static int start_off; // 1 if a `_start` occupies function index 0, else 0

// Capability handles the runtime hands `_start` (§3c/§3e) are stashed in the reserved
// region; the builtins load them from here. Layout: stdout@0, stdin@4, exit@8, memory@12,
// addrspace@16 (§14 — the memory-management authority `__vm_region_create` mints from);
// the rest of the low-32 region is spare. No global/local address is 0 = C NULL.
#define STDOUT_SLOT 0
#define STDIN_SLOT 4
#define EXIT_SLOT 8
#define MEMORY_SLOT 12
#define ADDRSPACE_SLOT 16
// §9/§12 async I/O ring: the IoRing + Blocking handles — part of the fixed 8-handle powerbox every
// entry imports (see `emit_start`).
#define IORING_SLOT 20
#define BLOCKING_SLOT 24
// The guest-driven `Jit` capability (iface 11, DESIGN.md §22): submit serialized IR at runtime,
// invoke the compiled unit over this same window (the `__vm_jit_*` builtins).
#define JIT_SLOT 28
// The reserved region's size: 8 handle slots (0..32), 16-aligned. Globals start here so no data
// segment ever overlaps a stashed handle (a collision corrupts a global, e.g. a pthread mutex).
#define RESERVED_BYTES 32

// The §3e powerbox **args buffer** (argv/env) the runtime seeds at `[POWERBOX_ARGS_BASE,
// POWERBOX_ARGS_END)` (matching `temen_ir::POWERBOX_ARGS_BASE`/`POWERBOX_ARGS_END`): `{ argc:u32-LE,
// envc:u32-LE }` then the packed NUL-terminated argv+env strings. A `main(int, char**)` program's
// `_start` parses this into `argc`/`argv` (see `emit_start`); to keep the buffer clear of writable
// globals, such a program's data region is shifted to start at `POWERBOX_ARGS_END` (`layout_globals`).
#define POWERBOX_ARGS_BASE 128
#define POWERBOX_ARGS_END 16384

// **Trap-on-NULL** (#964/#1094): every fixed powerbox low-memory region — the handle-stash slots, the
// §3e args buffer, and the globals/data-stack base — lives one 16 KiB guard **above** 0, so
// `[0, POWERBOX_NULL_GUARD)` holds nothing and a host seeds that region `Unmapped`, placing the args
// blob at the shifted base (`temen_ir::module_args_base`) — a NULL dereference then traps like native
// on every tier, instead of silently touching low scratch. This mirrors `temen-llvm`'s layout; the
// guard is added to every absolute low address below. The guard is **unconditional** now (#1094 — the
// one canonical layout), so no `__null_guard` marker export is emitted (see `emit_start`). Must equal
// `temen_ir::POWERBOX_NULL_GUARD` (16 KiB = the max host page, keeping the three enforcement mechanisms
// aligned — see that constant's docs).
#define POWERBOX_NULL_GUARD 16384

// True when `main` takes `argc`/`argv` (>= 2 params), so the entry parses the args buffer and the
// globals shift past it. Computed once in `codegen_ir` before `layout_globals`.
static bool needs_argv;

// True when `main` also takes `envp` (>= 3 params: `main(argc, argv, envp)`), so `_start` additionally
// parses the env portion of the §3e args buffer into an `envp[]` array and passes it as main's 3rd
// argument. Implies `needs_argv`. Computed alongside it in `codegen_ir`.
static bool needs_envp;

// Globals + string literals live at fixed window offsets in the data region
// [POWERBOX_NULL_GUARD + RESERVED_BYTES, data_end); the data stack starts at data_end (main's initial
// data-SP, baked into `_start`). The RESERVED_BYTES just above the guard hold the powerbox capability
// handles; the guard below them means no global/local/handle address is in `[0, guard)` — a NULL
// dereference traps (#964/#1059). Overwritten by `layout_globals`; this default covers the no-globals
// path.
static int data_end = POWERBOX_NULL_GUARD + RESERVED_BYTES;

// Thread-locals (#1715) live in their own offset space: this unit's **per-thread block**, `tls_size`
// bytes, each `_Thread_local`'s `offset` is within it. A thread's block is its `vcpu.tls` word, or
// the root block while that word is 0 (the root vCPU's seed), so a program without thread-locals never
// touches `vcpu.tls`. Separate compilation (`--emit-object`) emits the block as the unit's `data tls`
// template and lets `temen_ir::link` place it. Whole-program (`--emit-ir`) places it here, exactly as
// the linker would: a read-only pristine image at `tls_image` (a new thread's block is copied from
// it), then the root thread's writable block at `tls_root`, each on its own page(s).
static int tls_size;
static int tls_image;
static int tls_root;

static int func_index(Obj *fn) {
  for (int i = 0; i < nfuncs; i++)
    if (funcs[i] == fn)
      return start_off + i;
  // Called/referenced a declared-but-undefined function (e.g. a libc function with no body in
  // this whole-program TU). A library declaration has no source token, so report by name —
  // `error_tok(NULL, …)` would dereference a null token and crash.
  if (fn->tok)
    error_tok(fn->tok, "codegen_ir: call to '%s' with no definition (no linker yet)", fn->name);
  error("codegen_ir: call to '%s' with no definition (no linker yet)", fn->name);
}

// --- SSA promotion (DESIGN §3d "the pass that matters for speed") ----------------------
//
// chibicc allocates every local to memory; we run the reverse pass and promote scalar
// locals that are never address-taken to real SSA values, so the JIT register-allocates
// them instead of issuing a masked load/store per access. State no longer lives only in
// memory, so a promoted local must cross block boundaries: like the data-SP (v0), each
// promoted local is threaded as a block parameter of *every* block, and its current SSA
// value is tracked per block. A promoted local with slot `s` is block parameter v(s+1)
// (right after the data-SP); merge/dispatch blocks carry their extra value after those.
//
// This "thread every promoted local through every block" shape is the same one already
// proven correct for the data-SP: it is SSA-valid by construction (each block parameter is
// the φ), so it needs no dominance/liveness analysis — Cranelift drops the dead ones.
#define MAXPROMO 256
static int npromo;                 // promoted locals in the current function
static char *promo_ty[MAXPROMO];   // IR type of each promoted slot
static int curval[MAXPROMO];       // current SSA value of each slot in the current block

// Debug location list for promoted locals (DEBUGGING.md §6/W4 S2): a promoted scalar's holding SSA
// value changes through the function (a different block parameter per block, a fresh value on each
// write), so `-g` records each `(func, slot, block, inst, value)` as it happens and emits an
// `ssalist` for the local. This is what lets the optimized (promoted) build be debugged — no `-Og`.
typedef struct {
  int func, slot, block, inst, value;
} PromoLoc;
static PromoLoc *promo_buf;
static int n_promo, cap_promo;

static void record_promo(int slot, int value) {
  if (!opt_g || cur_block < 0)
    return;
  // Collapse a repeated set at the same pc (e.g. `x = y = e`) to the latest value.
  if (n_promo) {
    PromoLoc *l = &promo_buf[n_promo - 1];
    if (l->func == cur_func_idx && l->slot == slot && l->block == cur_block && l->inst == cur_inst) {
      l->value = value;
      return;
    }
  }
  if (n_promo == cap_promo) {
    cap_promo = cap_promo ? cap_promo * 2 : 256;
    promo_buf = realloc(promo_buf, cap_promo * sizeof(PromoLoc));
  }
  promo_buf[n_promo++] = (PromoLoc){cur_func_idx, slot, cur_block, cur_inst, value};
}

// Convert block-local SSA indices recorded in `promo_buf` for `cur_func_idx` to function-flat
// SSA indices (wire v22 / #3496) using each emitted block's value count in `blk_bufs`.
static void shift_promo_to_flat(void) {
  if (!opt_g || n_blk_bufs <= 0)
    return;
  int *base = malloc((size_t)n_blk_bufs * sizeof(int));
  int acc = 0;
  for (int i = 0; i < n_blk_bufs; i++) {
    base[i] = acc;
    acc += blk_bufs[i].nvals;
  }
  for (int i = 0; i < n_promo; i++) {
    if (promo_buf[i].func == cur_func_idx && promo_buf[i].block >= 0 &&
        promo_buf[i].block < n_blk_bufs) {
      promo_buf[i].value += base[promo_buf[i].block];
    }
  }
  free(base);
}

// Set a promoted slot's current SSA value, recording the change for `-g`'s location list.
static void set_curval(int slot, int value) {
  curval[slot] = value;
  record_promo(slot, value);
}

// A local is promoted iff its frame offset was set to the sentinel -(slot+1) (see
// prepare_func); a real memory local keeps a non-negative offset.
static bool is_promoted(Obj *v) { return v->is_local && v->offset < 0; }
static int slot_of(Obj *v) { return -v->offset - 1; }

// Only full-width scalars are promoted: a narrow type (char/short/_Bool) would need its
// store-truncation re-emitted on every assignment, so it stays in memory where the narrow
// store/load already does it. Aggregates live by address; `_Atomic` needs real memory.
static bool promotable_ty(Type *ty) {
  if (ty->is_atomic)
    return false;
  switch (ty->kind) {
  case TY_INT:
  case TY_LONG:
  case TY_ENUM:
  case TY_PTR:
  case TY_FLOAT:
  case TY_DOUBLE:
  case TY_LDOUBLE:
    return true;
  default:
    return false;
  }
}

// The current block's promoted-local block-argument list (", vA, vB, ...") for a branch,
// and the matching parameter declaration (", vS: ty, ...") for a block header. Both return
// a pointer into a static buffer, so use the result before the next call.
static char *cvals(void) {
  static char buf[8192];
  int p = 0;
  buf[0] = '\0';
  for (int s = 0; s < npromo; s++)
    p += snprintf(buf + p, sizeof buf - p, ", v%d", curval[s]);
  return buf;
}
static char *cparams(void) {
  static char buf[8192];
  int p = 0;
  buf[0] = '\0';
  for (int s = 0; s < npromo; s++)
    p += snprintf(buf + p, sizeof buf - p, ", v%d: %s", s + 1, promo_ty[s]);
  return buf;
}

// Open a new IR block with label `id`: emit its header (the data-SP `v0` plus every
// promoted local as a parameter) and reset per-block state. Block labels resolve by name,
// so forward references are fine. On entry each promoted slot's value is its parameter.
static void open_block(int id) {
  close_block();
  cur_block = id;
  cg("block %d (" SP ": i64%s) {\n", id, cparams());
  nv = npromo + 1; // v0 is the data-SP; v1..vN are the promoted locals
  term = false;
  cur_block = id; // debug.loc keys (DEBUGGING.md §6): track which block we emit into
  cur_inst = 0;   // ... and the instruction index within it
  for (int s = 0; s < npromo; s++)
    set_curval(s, s + 1); // each promoted slot enters as its block parameter
}

// The data stack (address-taken locals, §3d) lives in the window. We reserve the low
// bytes so a local's address is never 0 (C `NULL`), and lay locals out from there.
#define STACK_BASE 16

// Map an integer C type to its IR scalar type. (LP64: int=i32, long/pointer=i64, §3d.)
static char *irty(Type *ty) {
  switch (ty->kind) {
  case TY_BOOL:
  case TY_CHAR:
  case TY_SHORT:
  case TY_INT:
  case TY_ENUM:
    return "i32";
  case TY_LONG:
  case TY_PTR:
  case TY_ARRAY: // an array decays to its address (a pointer) in value context
  case TY_FUNC:  // a function decays to its funcref index, widened to the 8-byte ptr rep
    return "i64";
  case TY_FLOAT:
    return "f32";
  case TY_DOUBLE:
  case TY_LDOUBLE: // long double = f64 (no 80-bit; pinned, §3d)
    return "f64";
  case TY_V128: // __m128 — the 16-byte SIMD vector
    return "v128";
  default:
    error_tok(ty->name, "codegen_ir: unsupported type");
  }
}

// True if `ty` is a 64-bit value in our model (i64 or f64). Used within a known int- or
// float-only context, so the i64/f64 ambiguity never matters.
static bool is64(Type *ty) { return irty(ty)[1] == '6'; }

// True if `ty` is a floating-point type.
static bool is_flt(Type *ty) {
  return ty->kind == TY_FLOAT || ty->kind == TY_DOUBLE || ty->kind == TY_LDOUBLE;
}

static int gen_expr(Node *node); // emits the IR, returns the result's SSA index
static int gen_addr(Node *node); // emits the IR, returns the SSA index of an lvalue's address
static int gen_convert(int a, Type *from, Type *to); // int/float width + signedness conversion

// Per-function scratch region (last SCRATCH_BYTES of the frame) for spilling SSA values
// across expression-level control flow (&&/||/?:), which opens new blocks. Such a branch
// strands any value computed earlier in the same C expression (it lives in the old
// block), so we store it to scratch and reload it in the merge block.
#define SCRATCH_BYTES 512
static int cur_scratch; // frame offset of this function's scratch region
static int spill_top;   // next free scratch slot (8-byte slots, LIFO)

// True if evaluating `n` opens any block (so values live across it must be spilled).
static bool has_branch(Node *n) {
  if (!n || n->kind == ND_PREVAL)
    return false;
  if (n->kind == ND_LOGAND || n->kind == ND_LOGOR || n->kind == ND_COND)
    return true;
  if (has_branch(n->lhs) || has_branch(n->rhs) || has_branch(n->cond) ||
      has_branch(n->then) || has_branch(n->els))
    return true;
  for (Node *a = n->args; a; a = a->next)
    if (has_branch(a))
      return true;
  return false;
}

// Spill SSA value `v` (IR type `irt`) to the next scratch slot; return the slot index.
static int spill(int v, char *irt) {
  int idx = spill_top++;
  int off = nv++;
  cg("  v%d = i64.const %d\n", off, cur_scratch + idx * 8);
  int a = nv++;
  cg("  v%d = i64.add " SP " v%d\n", a, off);
  cg("  %s.store v%d v%d\n", irt, a, v);
  return idx;
}

// Reload a spilled value from scratch slot `idx`.
static int reload(int idx, char *irt) {
  int off = nv++;
  cg("  v%d = i64.const %d\n", off, cur_scratch + idx * 8);
  int a = nv++;
  cg("  v%d = i64.add " SP " v%d\n", a, off);
  int r = nv++;
  cg("  v%d = %s.load v%d\n", r, irt, a);
  return r;
}

// Evaluate `a` then `b`, returning both result indices valid in the final block: if `b`
// opens a block, spill `a` across it (via scratch memory, which all blocks share).
static void eval2(Node *a, Node *b, int *va, int *vb) {
  *va = gen_expr(a);
  if (has_branch(b)) {
    int save = spill_top;
    int idx = spill(*va, irty(a->ty));
    *vb = gen_expr(b);
    *va = reload(idx, irty(a->ty));
    spill_top = save;
  } else {
    *vb = gen_expr(b);
  }
}

// True if a value of type `ty` is held *by address* (arrays/aggregates, and functions):
// reading the lvalue yields its address, not a loaded scalar. A function designator
// decays to its funcref index (§3c) — its "value" is its address — exactly like an array.
static bool by_address(Type *ty) {
  return ty->kind == TY_ARRAY || ty->kind == TY_STRUCT || ty->kind == TY_UNION ||
         ty->kind == TY_FUNC;
}

// A by-value aggregate (struct/union): passed/returned via a hidden pointer (§3d D39).
static bool is_agg(Type *ty) { return ty->kind == TY_STRUCT || ty->kind == TY_UNION; }

// The IR type of a C parameter/argument *as passed*: a by-value aggregate goes by hidden
// pointer (i64); everything else is its ordinary value type (an array already decays).
static char *pass_irty(Type *ty) { return is_agg(ty) ? "i64" : irty(ty); }

// chibicc prepends a hidden return-buffer pointer to `fn->params` for struct/union returns
// **larger than 16 bytes** (its SysV ABI, parse.c). Our §3d ABI returns *every* by-value
// aggregate through our own sret pointer regardless of size, so skip chibicc's hidden param —
// otherwise we emit it *and* our sret, double-counting (the function then has one param too
// many vs. the call site). Returns the first *guest-visible* parameter.
static Obj *guest_params(Obj *fn) {
  Type *r = fn->ty->return_ty;
  if (is_agg(r) && r->size > 16 && fn->params)
    return fn->params->next;
  return fn->params;
}

// Load the C value of type `ty` from address `addr` (an SSA i64); return its SSA index.
static int gen_load(Type *ty, int addr) {
  if (by_address(ty))
    return addr; // arrays/aggregates decay to their address
  int r = nv++;
  switch (ty->kind) {
  case TY_BOOL:
    cg("  v%d = i32.load8_u v%d\n", r, addr);
    break;
  case TY_CHAR:
    cg("  v%d = i32.load8_%s v%d\n", r, ty->is_unsigned ? "u" : "s", addr);
    break;
  case TY_SHORT:
    cg("  v%d = i32.load16_%s v%d\n", r, ty->is_unsigned ? "u" : "s", addr);
    break;
  case TY_INT:
    cg("  v%d = i32.load v%d\n", r, addr);
    break;
  case TY_ENUM:
    // A packed enum (`enum __attribute__((packed))`, parse.c) is 1/2/4 bytes; load at its
    // actual width, then it is an ordinary i32 value. A plain enum is `int`.
    if (ty->size == 1)
      cg("  v%d = i32.load8_%s v%d\n", r, ty->is_unsigned ? "u" : "s", addr);
    else if (ty->size == 2)
      cg("  v%d = i32.load16_%s v%d\n", r, ty->is_unsigned ? "u" : "s", addr);
    else
      cg("  v%d = i32.load v%d\n", r, addr);
    break;
  case TY_LONG:
  case TY_PTR:
    cg("  v%d = i64.load v%d\n", r, addr);
    break;
  case TY_FLOAT:
    cg("  v%d = f32.load v%d\n", r, addr);
    break;
  case TY_DOUBLE:
  case TY_LDOUBLE:
    cg("  v%d = f64.load v%d\n", r, addr);
    break;
  case TY_V128:
    cg("  v%d = v128.load v%d\n", r, addr);
    break;
  default:
    error_tok(ty->name, "codegen_ir: unsupported load type");
  }
  return r;
}

// Store SSA value `val` of type `ty` to address `addr` (an SSA i64). Narrow stores keep
// the low bytes (matching C truncation on assignment).
static void gen_store(Type *ty, int addr, int val) {
  switch (ty->kind) {
  case TY_BOOL:
  case TY_CHAR:
    cg("  i32.store8 v%d v%d\n", addr, val);
    break;
  case TY_SHORT:
    cg("  i32.store16 v%d v%d\n", addr, val);
    break;
  case TY_INT:
    cg("  i32.store v%d v%d\n", addr, val);
    break;
  case TY_ENUM:
    // Store a packed enum at its actual width (1/2/4 bytes); a plain enum is `int`.
    if (ty->size == 1)
      cg("  i32.store8 v%d v%d\n", addr, val);
    else if (ty->size == 2)
      cg("  i32.store16 v%d v%d\n", addr, val);
    else
      cg("  i32.store v%d v%d\n", addr, val);
    break;
  case TY_LONG:
  case TY_PTR:
    cg("  i64.store v%d v%d\n", addr, val);
    break;
  case TY_FLOAT:
    cg("  f32.store v%d v%d\n", addr, val);
    break;
  case TY_DOUBLE:
  case TY_LDOUBLE:
    cg("  f64.store v%d v%d\n", addr, val);
    break;
  case TY_V128:
    cg("  v128.store v%d v%d\n", addr, val);
    break;
  default:
    error_tok(ty->name, "codegen_ir: unsupported store type");
  }
}

// Copy `size` bytes from address `src` to address `dst` (both SSA i64), greedily in
// 8/4/2/1-byte chunks. Used for by-value aggregate copies (§3d D39): struct args/returns
// and whole-struct assignment. `dst`/`src` must not overlap (distinct objects), except a
// self-copy `dst == src`, which is a harmless identity.
static void gen_memcpy(int dst, int src, int size) {
  for (int i = 0; i < size;) {
    int chunk = (size - i >= 8) ? 8 : (size - i >= 4) ? 4 : (size - i >= 2) ? 2 : 1;
    char *ld = chunk == 8   ? "i64.load"
               : chunk == 4 ? "i32.load"
               : chunk == 2 ? "i32.load16_u"
                            : "i32.load8_u";
    char *st = chunk == 8   ? "i64.store"
               : chunk == 4 ? "i32.store"
               : chunk == 2 ? "i32.store16"
                            : "i32.store8";
    int off = nv++;
    cg("  v%d = i64.const %d\n", off, i);
    int sa = nv++;
    cg("  v%d = i64.add v%d v%d\n", sa, src, off);
    int val = nv++;
    cg("  v%d = %s v%d\n", val, ld, sa);
    int da = nv++;
    cg("  v%d = i64.add v%d v%d\n", da, dst, off);
    cg("  %s v%d v%d\n", st, da, val);
    i += chunk;
  }
}

// A thread-local's address (#1715): this thread's block plus the variable's offset in it. The block
// is the vCPU's `vcpu.tls` word, or the root block while that word is 0 — the root vCPU's seed, so the
// root thread needs no setup. A spawned thread installs its own block first (`<pthread.h>`). The offset is a link form under `--emit-object` (`data.self tls` for a thread-local
// defined here, `data.sym tls` for one another unit exports), and a constant whole-program.
static int gen_tls_addr(Obj *var) {
  int w = nv++;
  cg("  v%d = vcpu.tls.get\n", w);
  int root = nv++;
  if (opt_emit_object)
    cg("  v%d = data.sym \"__tls_root\" 0\n", root);
  else
    cg("  v%d = i64.const %d\n", root, tls_root);
  int z = nv++;
  cg("  v%d = i64.eqz v%d\n", z, w);
  int blk = nv++;
  cg("  v%d = select v%d v%d v%d\n", blk, z, root, w);
  int off = nv++;
  if (!opt_emit_object)
    cg("  v%d = i64.const %d\n", off, var->offset);
  else if (var->is_definition)
    cg("  v%d = data.self tls %d\n", off, var->offset);
  else
    cg("  v%d = data.sym tls \"%s\" 0\n", off, var->name);
  int r = nv++;
  cg("  v%d = i64.add v%d v%d\n", r, blk, off);
  return r;
}

// The address of an lvalue, as an SSA i64.
static int gen_addr(Node *node) {
  switch (node->kind) {
  case ND_VAR: {
    if (node->var->is_function) {
      // A function designator decays to its funcref index (§3c): `ref.func` yields the
      // i32 function-table index; widen it to the 8-byte C pointer representation
      // (function pointers are stored as integers in memory, §3d). A unit (`--emit-object`)
      // names a function another unit defines by symbol, `ref.sym`, which the linker resolves
      // to that function's index (#2203).
      int rf = nv++;
      if (opt_emit_object && !node->var->is_definition)
        cg("  v%d = ref.sym \"%s\"\n", rf, node->var->name);
      else
        cg("  v%d = ref.func %d\n", rf, func_index(node->var));
      int r = nv++;
      cg("  v%d = i64.extend_i32_u v%d\n", r, rf);
      return r;
    }
    if (node->var->is_local) {
      if (is_promoted(node->var))
        error_tok(node->tok, "codegen_ir: internal — address of a promoted local");
      // The local lives at sp + frame-offset (§3d data stack). Emit the const (lower
      // index) before the add that uses it, so value numbering stays monotonic.
      int off = nv++;
      cg("  v%d = i64.const %d\n", off, node->var->offset);
      int r = nv++;
      cg("  v%d = i64.add " SP " v%d\n", r, off);
      return r;
    }
    // A global's address. Whole-program (`--emit-ir`): a fixed window offset, known now. Separate
    // compilation (`--emit-object`): a **link form** the linker relocates once it fixes each unit's
    // window base — `data.self <off>` for a global defined in *this* unit (its data moves as a
    // block), `data.sym "name"` for one defined in another TU (resolved to the exporter's window
    // address, fail-closed if unexported). Never a raw `i64.const` here: the linker would not
    // relocate it, so it would point into whatever unit happened to land at that base offset.
    if (node->var->is_tls)
      return gen_tls_addr(node->var);
    int r = nv++;
    if (opt_emit_object) {
      if (node->var->is_definition)
        cg("  v%d = data.self %d\n", r, node->var->offset);
      else
        cg("  v%d = data.sym \"%s\" 0\n", r, node->var->name);
    } else {
      cg("  v%d = i64.const %d\n", r, node->var->offset);
    }
    return r;
  }
  case ND_DEREF:
    return gen_expr(node->lhs); // the pointer value *is* the address
  case ND_FUNCALL:
    // A struct/union-returning call: its lvalue is the sret buffer gen_expr writes to.
    return gen_expr(node);
  case ND_COMMA:
    gen_expr(node->lhs);
    return gen_addr(node->rhs);
  case ND_MEMBER: {
    // &(s.field) = &s + field offset.
    int base = gen_addr(node->lhs);
    int off = nv++;
    cg("  v%d = i64.const %d\n", off, node->member->offset);
    int r = nv++;
    cg("  v%d = i64.add v%d v%d\n", r, base, off);
    return r;
  }
  default:
    error_tok(node->tok, "codegen_ir: expression is not an lvalue");
  }
}

// Emit `vR = <prefix>.<op> vA vB` over the operands' (common) width; return R.
static int binop(Node *node, char *op) {
  int a, b;
  eval2(node->lhs, node->rhs, &a, &b);
  // Shifts don't undergo the usual arithmetic conversions: the shift amount keeps its own
  // (promoted) width, which may differ from the value's (e.g. `uint64_t << int`). Our
  // `iN.shl/shr` require both operands at width N, so widen/narrow the amount to match.
  bool shift = !strcmp(op, "shl") || !strcmp(op, "shr_s") || !strcmp(op, "shr_u");
  if (shift && is64(node->lhs->ty) != is64(node->rhs->ty))
    b = gen_convert(b, node->rhs->ty, node->lhs->ty);
  int r = nv++;
  cg("  v%d = %s.%s v%d v%d\n", r, irty(node->lhs->ty), op, a, b);
  return r;
}

// A comparison: the op width is the operands' type; the result is always i32 0/1. Integer
// `lt`/`le` take a signedness suffix; float compares (and `eq`/`ne`) do not.
static int cmpop(Node *node, char *base, bool sign) {
  int a, b;
  eval2(node->lhs, node->rhs, &a, &b);
  int r = nv++;
  Type *ot = node->lhs->ty;
  char *p = irty(ot);
  if (sign && !is_flt(ot))
    cg("  v%d = %s.%s_%s v%d v%d\n", r, p, base, ot->is_unsigned ? "u" : "s", a, b);
  else
    cg("  v%d = %s.%s v%d v%d\n", r, p, base, a, b);
  return r;
}

// Convert SSA value `a` of type `from` to type `to` (the C "usual conversions"): int<->
// int (extend/wrap), float<->float (promote/demote), and int<->float. float->int is
// **saturating** (`trunc_sat`) so an out-of-range conversion is total, not a trap (§3b).
// Reduce an i32 value to a **narrow integer** target's width (char/short/_Bool/packed enum). The IR
// has no i8/i16 value type — char/short/_Bool are all carried as i32 — so a same-IR-width conversion
// leaves the full value; a value-level cast must still truncate it (previously only the *store* width
// did, so an *rvalue* cast like `(char)300`, `(unsigned char)256`, or `(_Bool)200` kept the wrong
// value). Uses only ops every backend lowers (shift / and / ne), so no verifier/JIT change.
static int narrow_to(int v, Type *to) {
  if (to->size != 1 && to->size != 2)
    return v; // i32/i64-width target (int/long/enum) — already at width
  if (to->is_unsigned) { // zero-extend the low byte/halfword: v & 0xFF / 0xFFFF
    int m = nv++;
    cg("  v%d = i32.const %d\n", m, to->size == 1 ? 0xFF : 0xFFFF);
    int r = nv++;
    cg("  v%d = i32.and v%d v%d\n", r, v, m);
    return r;
  }
  int sh = nv++; // sign-extend the low byte/halfword: (v << k) >> k arithmetic
  cg("  v%d = i32.const %d\n", sh, to->size == 1 ? 24 : 16);
  int t = nv++;
  cg("  v%d = i32.shl v%d v%d\n", t, v, sh);
  int r = nv++;
  cg("  v%d = i32.shr_s v%d v%d\n", r, t, sh);
  return r;
}

static int gen_convert(int a, Type *from, Type *to) {
  // An aggregate (struct/union) value is an *address*; casting one to a scalar reinterprets
  // its bytes — chibicc emits this when it initializes a union via its first member
  // (`v.i = (int)expr`) — so load the scalar through the address.
  if (is_agg(from) && !by_address(to))
    return gen_load(to, a);
  // Otherwise anything held by address (array/function decay, or an aggregate→aggregate
  // copy handled elsewhere by memcpy) converts with no value change.
  if (by_address(from) || by_address(to))
    return a;
  // `(_Bool)x == (x != 0)` (exactly 0/1), tested in `x`'s **own** type — so high bits of a `long`
  // and a fractional `float` count (testing the width-narrowed value would lose them).
  if (to->kind == TY_BOOL) {
    char *fp = irty(from); // i32/i64/f32/f64
    int z = nv++;
    cg("  v%d = %s.const 0\n", z, fp);
    int r = nv++;
    cg("  v%d = %s.ne v%d v%d\n", r, fp, a, z);
    return r;
  }
  bool ff = is_flt(from), tf = is_flt(to);
  // First bring the value to `to`'s IR width / float-ness…
  int v;
  if (is64(from) == is64(to) && ff == tf) {
    v = a; // same IR type
  } else {
    v = nv++;
    if (!ff && !tf) {
      if (is64(to))
        cg("  v%d = i64.extend_i32_%s v%d\n", v, from->is_unsigned ? "u" : "s", a);
      else
        cg("  v%d = i32.wrap_i64 v%d\n", v, a);
    } else if (ff && tf) {
      cg("  v%d = %s v%d\n", v, is64(to) ? "f64.promote_f32" : "f32.demote_f64", a);
    } else if (!ff && tf) {
      cg("  v%d = %s.convert_%s_%s v%d\n", v, irty(to), irty(from),
              from->is_unsigned ? "u" : "s", a);
    } else {
      cg("  v%d = %s.trunc_sat_%s_%s v%d\n", v, irty(to), irty(from),
              to->is_unsigned ? "u" : "s", a);
    }
  }
  // …then, for an integer target narrower than its i32 carrier, reduce to its width.
  return tf ? v : narrow_to(v, to);
}

static int gen_cast(Node *node) {
  // A cast to void just discards the value (after evaluating it for side effects).
  if (node->ty->kind == TY_VOID)
    return gen_expr(node->lhs);
  return gen_convert(gen_expr(node->lhs), node->lhs->ty, node->ty);
}

// Evaluate `node` and convert the result to `target` (used for the `?:` arms).
static int gen_expr_as(Node *node, Type *target) {
  return gen_convert(gen_expr(node), node->ty, target);
}

// Evaluate `node` to an i32 truth value (0/1): `(v != 0)` over the operand's width.
static int gen_truth(Node *node) {
  int v = gen_expr(node);
  char *p = irty(node->ty);
  int z = nv++;
  cg("  v%d = %s.const 0\n", z, p);
  int r = nv++;
  cg("  v%d = %s.ne v%d v%d\n", r, p, v, z);
  return r;
}

// Open a merge/dispatch block taking `(sp, <promoted locals>, vR: ty)`: the carried value
// vR follows the promoted locals at index npromo+1, and nv resumes after it.
#define MERGE_VAL (npromo + 1)
static void open_merge(int id, char *ty) {
  close_block();
  cur_block = id;
  cg("block %d (" SP ": i64%s, v%d: %s) {\n", id, cparams(), MERGE_VAL, ty);
  nv = npromo + 2;
  term = false;
  cur_block = id; // keep the debug keys (W4) tracking this block too
  cur_inst = 0;
  for (int s = 0; s < npromo; s++)
    set_curval(s, s + 1);
}

// `a && b` and `a || b` → i32 0/1, short-circuit; the result is carried into the merge.
static int gen_logand(Node *node) {
  int ta = gen_truth(node->lhs);
  int rhs = nb++, fls = nb++, merge = nb++;
  cg("  br_if v%d %d(" SP "%s) %d(" SP "%s)\n", ta, rhs, cvals(), fls,
          cvals());
  open_block(rhs);
  int tb = gen_truth(node->rhs);
  cg("  br %d(" SP "%s, v%d)\n", merge, cvals(), tb);
  open_block(fls);
  int z = nv++;
  cg("  v%d = i32.const 0\n", z);
  cg("  br %d(" SP "%s, v%d)\n", merge, cvals(), z);
  open_merge(merge, "i32");
  return MERGE_VAL;
}

static int gen_logor(Node *node) {
  int ta = gen_truth(node->lhs);
  int tru = nb++, rhs = nb++, merge = nb++;
  cg("  br_if v%d %d(" SP "%s) %d(" SP "%s)\n", ta, tru, cvals(), rhs,
          cvals());
  open_block(tru);
  int one = nv++;
  cg("  v%d = i32.const 1\n", one);
  cg("  br %d(" SP "%s, v%d)\n", merge, cvals(), one);
  open_block(rhs);
  int tb = gen_truth(node->rhs);
  cg("  br %d(" SP "%s, v%d)\n", merge, cvals(), tb);
  open_merge(merge, "i32");
  return MERGE_VAL;
}

// `cond ? then : els` → branches converted to the result type, carried into the merge.
static int gen_cond(Node *node) {
  int c = gen_truth(node->cond);
  int th = nb++, el = nb++, merge = nb++;
  cg("  br_if v%d %d(" SP "%s) %d(" SP "%s)\n", c, th, cvals(), el,
          cvals());

  if (node->ty->kind == TY_VOID) {
    // A void `?:` — both arms are evaluated for effect only, no carried value.
    open_block(th);
    gen_expr(node->then);
    if (!term)
      cg("  br %d(" SP "%s)\n", merge, cvals());
    open_block(el);
    gen_expr(node->els);
    if (!term)
      cg("  br %d(" SP "%s)\n", merge, cvals());
    open_block(merge);
    return 0;
  }

  open_block(th);
  int vt = gen_expr_as(node->then, node->ty);
  cg("  br %d(" SP "%s, v%d)\n", merge, cvals(), vt);
  open_block(el);
  int ve = gen_expr_as(node->els, node->ty);
  cg("  br %d(" SP "%s, v%d)\n", merge, cvals(), ve);
  // An aggregate-typed `?:` carries the selected arm's *address* (by-address, §3d), so the
  // merge value is an i64 pointer; `pass_irty` maps a struct/union to i64, scalars to their type.
  open_merge(merge, pass_irty(node->ty));
  return MERGE_VAL;
}

// Widen an i32 value to i64 (for capability args that cross as i64 slots).
static int widen_i64(int v, Type *ty) {
  if (is64(ty))
    return v;
  int r = nv++;
  cg("  v%d = i64.extend_i32_%s v%d\n", r, ty->is_unsigned ? "u" : "s", v);
  return r;
}

// The vestigial `call.import` handle operand (IMPORTS.md phase 3): the manifest slot is the
// dispatch — the host binds it at instantiation — so call sites pass a dummy. (The operand is
// retired at the next wire-format bump.)
static int dummy_handle(void) {
  int h = nv++;
  cg("  v%d = i32.const 0\n", h);
  return h;
}

// Stdio builtins map directly onto the powerbox (§3e): the lowest libc layer. `write`/
// `read` → Stream.write/read on the stdout/stdin handle (fd is ignored for now — always
// the std stream); `exit` → Exit then `unreachable`. A function with these names need
// only be *declared* in the C source; we intercept the call instead of emitting `call`.
static int gen_builtin_stream(Node *node, int slot, int op) {
  Node *a = node->args;
  if (!a || !a->next || !a->next->next)
    error_tok(node->tok, "codegen_ir: write/read(fd, buf, len) expects 3 arguments");
  gen_expr(a); // fd — evaluated for effect, then ignored (always the std stream)
  int buf, lenv;
  eval2(a->next, a->next->next, &buf, &lenv);
  int len = widen_i64(lenv, a->next->next->ty);
  int h = dummy_handle();
  int r = nv++;
  // §7: reach the Stream op by *name* (host-resolved to (type_id, op) at load), not an inlined
  // call.cap. The handle still selects the endpoint (stdout vs stdin).
  const char *name = (op == 1) ? "write" : "read";
  cg("  v%d = call.sym \"%s\" (i64, i64) -> (i64) v%d (v%d, v%d)\n", r, name, h, buf,
          len);
  if (node->ty->kind == TY_VOID)
    return 0;
  if (is64(node->ty))
    return r;
  int w = nv++;
  cg("  v%d = i32.wrap_i64 v%d\n", w, r);
  return w;
}

static int gen_builtin_exit(Node *node) {
  if (!node->args)
    error_tok(node->tok, "codegen_ir: exit(code) expects 1 argument");
  int code = gen_expr(node->args);
  int h = dummy_handle();
  cg("  call.sym \"exit\" (i32) -> () v%d (v%d)\n", h, code);
  cg("  unreachable\n"); // Exit is noreturn (§3e)
  term = true;
  return 0;
}

// `<setjmp.h>` non-local jump (FORK.md / #795 — the bash keystone). `setjmp`/`_setjmp`/`__setjmp`/
// `sigsetjmp` lower to the runtime `setjmp` op (temen-ir): it checkpoints the current frame's resume point
// (block/pc/SSA vals/data-SP) keyed by the `jmp_buf` window address and returns `0` on the direct call; a
// later `longjmp` on the same buffer unwinds the stack back here and re-enters, returning the long-jump
// value ("returns twice"). The whole runtime (op, checkpoint table, both dispatch arms) already exists —
// this only lowers the recognized C call to it. `sigsetjmp(env, savemask)`'s `savemask` is ignored until
// async signals exist (#796): there is no signal mask to save yet. Returns the i64 op result, which the
// caller narrows to `int` where the prototype is `int`.
static int gen_builtin_setjmp(Node *node) {
  Node *a = node->args;
  if (!a)
    error_tok(node->tok, "codegen_ir: setjmp(env) expects an argument");
  int buf = widen_i64(gen_expr(a), a->ty); // the jmp_buf window address (i64; array decays to a pointer)
  int r = nv++;
  cg("  v%d = setjmp v%d\n", r, buf);
  return r;
}

// `longjmp`/`_longjmp`/`siglongjmp` — the non-local jump. Lowers to the `longjmp` block terminator,
// which unwinds the call stack to the matching `setjmp` checkpoint (intervening frames discarded —
// C has no cleanups) and re-enters it with `val` (a `0` becomes `1`, per C).
static int gen_builtin_longjmp(Node *node) {
  Node *a = node->args;
  if (!a || !a->next)
    error_tok(node->tok, "codegen_ir: longjmp(env, val) expects 2 arguments");
  int buf = widen_i64(gen_expr(a), a->ty); // jmp_buf window address (i64)
  int val = gen_expr(a->next);             // the int value the matching setjmp will return
  cg("  longjmp v%d v%d\n", buf, val);
  term = true;
  return 0;
}

// Memory capability builtins (§3e/§4): `__vm_map(off,len,prot)` / `__vm_unmap(off,len)` /
// `__vm_protect(off,len,prot)` lower to `call.cap` on the stashed Memory handle (type 3,
// ops 0/1/2). This is how guest libc (`malloc`) commits/decommits window pages and **grows
// the heap into the reserved tail** (the §1a sparse-address-space path). Each returns the
// cap's `i64` (0 / negative-errno). The args are simple expressions in our own libc, so they
// are evaluated sequentially (no cross-block spill); a caller must not pass branching args.
static int gen_builtin_memory(Node *node, int op, int want) {
  int argc = 0;
  for (Node *a = node->args; a; a = a->next)
    argc++;
  if (argc != want)
    error_tok(node->tok, "codegen_ir: __vm_* builtin argument count mismatch");
  Node *a = node->args;
  int off = widen_i64(gen_expr(a), a->ty);
  int len = widen_i64(gen_expr(a->next), a->next->ty);
  int prot = (want == 3) ? gen_expr(a->next->next) : 0;
  int h = dummy_handle();
  int r = nv++;
  const char *name = op == 0   ? "vm_map"
                     : op == 1 ? "vm_unmap"
                     : op == 2 ? "vm_protect"
                               : "vm_map_any";
  if (want == 3)
    cg("  v%d = call.sym \"%s\" (i64, i64, i32) -> (i64) v%d (v%d, v%d, v%d)\n", r, name,
            h, off, len, prot);
  else
    cg("  v%d = call.sym \"%s\" (i64, i64) -> (i64) v%d (v%d, v%d)\n", r, name, h, off,
            len);
  return r;
}

// `__vm_page_size()` (§3e/§4): query the host MMU page granularity the window is managed in —
// `call.cap 3 3 () -> (i64)` on the stashed Memory handle (Memory op 3, no args). The guest libc
// caches it so `malloc` aligns its growth to the *real* host page (4 KiB / 16 KiB / …) instead of
// assuming a fixed size — the host-page-default surfaced to the guest so it can adapt.
static int gen_builtin_page_size(Node *node) {
  if (node->args)
    error_tok(node->tok, "codegen_ir: __vm_page_size takes no arguments");
  int h = dummy_handle();
  int r = nv++;
  cg("  v%d = call.sym \"vm_page_size\" () -> (i64) v%d ()\n", r, h);
  return r;
}

// Raw powerbox **Stream** primitives for the emit-object os layer (SELFHOST_C.md §7, 2c). An os shim
// that fd-dispatches file I/O (fd 0/1/2 → stream, fd≥3 → the fs cap) must *define* `write`/`read`, which
// shadows the fd-less `write`/`read` builtins (§3e) — so it needs a *distinct* name to still reach
// stdout/stdin without recursing into its own definition. `__vm_stream_write(buf,len)` /
// `__vm_stream_read(buf,len)` lower to `call.sym "stream_write"/"stream_read"` on the Stream cap (the
// host binds each name to its `(type_id, op)` — Stream op1/op0 — at load). The on-ramp reaches the same
// endpoints through the `__vm_stream_*` temen-llvm intrinsics; this is the emit-object equivalent.
// `__vm_stream_write_err(buf,len)` is the same write on the **stderr** stream (`call.sym "stderr"`),
// which a host grants iff the module imports it (`Host::grant_stderr_if_imported`).
static int gen_builtin_stream_raw(Node *node, const char *name) {
  Node *a = node->args;
  if (!a || !a->next || a->next->next)
    error_tok(node->tok, "codegen_ir: __vm_stream_write/read expects (buf, len)");
  int buf, lenv;
  eval2(a, a->next, &buf, &lenv);
  buf = widen_i64(buf, a->ty);
  int len = widen_i64(lenv, a->next->ty);
  int h = dummy_handle();
  int r = nv++;
  cg("  v%d = call.sym \"%s\" (i64, i64) -> (i64) v%d (v%d, v%d)\n", r, name, h, buf, len);
  return r; // i64 byte count
}

// The emit-object **filesystem** seam (SELFHOST_C.md §7, 2c). `--emit-object` doesn't lower the on-ramp's
// `__vm_cap_resolve`/`__vm_host_call` (so an os shim can't reach an fs cap the on-ramp way), and its
// generic host-cap lowering (`gen_builtin_import`) is off — so file I/O needs a recognized builtin. This
// is it: `__vm_fs(op, a, b, c, d)` lowers to `call.sym "vm_fs"` with the **op selected by arg0** (mirroring
// `__vm_host_call(handle, op, …)` but as a single named import), so the whole fs op protocol
// (open/read/write/seek/close/stat — `crates/temen-run/src/fs.rs`) rides one manifest slot the host binds to
// a seeded memfs. Args are simple expressions (like the other `__vm_*` builtins); no branching args.
static int gen_builtin_fs(Node *node) {
  int argc = 0;
  for (Node *p = node->args; p; p = p->next)
    argc++;
  if (argc != 5)
    error_tok(node->tok, "codegen_ir: __vm_fs expects (op, a, b, c, d)");
  Node *a = node->args;
  int op = widen_i64(gen_expr(a), a->ty);
  int a1 = widen_i64(gen_expr(a->next), a->next->ty);
  int a2 = widen_i64(gen_expr(a->next->next), a->next->next->ty);
  int a3 = widen_i64(gen_expr(a->next->next->next), a->next->next->next->ty);
  int a4 = widen_i64(gen_expr(a->next->next->next->next), a->next->next->next->next->ty);
  int h = dummy_handle();
  int r = nv++;
  cg("  v%d = call.sym \"vm_fs\" (i64, i64, i64, i64, i64) -> (i64) v%d (v%d, v%d, v%d, v%d, v%d)\n",
          r, h, op, a1, a2, a3, a4);
  return r; // i64 result (fd / bytes / 0 / negative errno)
}

// `__vm_blocking_handle()` returns the Blocking capability handle (an `i32`) so the guest can
// name it in a direct `Blocking.work` call.cap (the §12 parking exerciser). This is a real
// *handle value* (not a dispatch), so resolve it by its canonical name (`self.resolve` — the
// discovery tier IMPORTS.md keeps); the name bytes are staged in the low reserved region that the
// retired handle stash freed.
static int gen_builtin_blocking_handle(Node *node) {
  if (node->args)
    error_tok(node->tok, "codegen_ir: __vm_blocking_handle() takes no arguments");
  static const char *nm = "blocking";
  int len = (int)strlen(nm);
  for (int k = 0; k < len; k++) {
    int vp = nv++;
    cg("  v%d = i64.const %d\n", vp, k);
    int vc = nv++;
    cg("  v%d = i32.const %d\n", vc, (unsigned char)nm[k]);
    cg("  i32.store8 v%d v%d\n", vp, vc);
  }
  int vptr = nv++;
  cg("  v%d = i64.const 0\n", vptr);
  int vlen = nv++;
  cg("  v%d = i64.const %d\n", vlen, len);
  int vh = nv++;
  cg("  v%d = self.resolve v%d v%d\n", vh, vptr, vlen);
  return vh;
}

// `__vm_cap(i)` returns the i-th stashed powerbox handle (an `i32`) — the reserved-region slot at
// byte offset `i*4` (i in 0..7: stdout, stdin, exit, memory, addrspace, ioring, blocking, jit; see
// the VM_CAP_* macros in include/temen.h). This is how C code obtains a capability handle to pass as
// the first argument of a §7 named-import capability call (`gen_builtin_import`) — so a *new* host
// capability is reachable as a plain `extern` with no frontend change.
static int gen_builtin_cap(Node *node) {
  Node *a = node->args;
  if (!a || a->next)
    error_tok(node->tok, "codegen_ir: __vm_cap(i) expects 1 argument");
  int i = gen_expr(a); // the index (i32)
  int h = nv++;        // result 0: the capability handle
  int t = nv++;        // result 1: its type_id (unused)
  cg("  v%d, v%d = self.get v%d\n", h, t, i);
  (void)t;
  return h;
}

// §7 generic capability import: a call to a function that is *declared but not defined* (an
// `extern` with no body) and is not a recognized builtin is a **named host capability**. Lower it
// to `call.sym "<name>"`: the first C argument is the capability **handle** (an `i32`, e.g. from
// `__vm_cap`), the rest are the operation arguments, and the op signature is the C signature minus
// the handle. The host binds the name to a concrete `(type_id, op)` at load (the §7 late binding,
// `temen_run::default_cap_resolver`), so a brand-new capability needs no frontend change — just an
// `extern` declaration and a host that knows the name. An argument that branches is fine: the
// call reaches every builtin with its arguments already evaluated (`gen_call_preval`, #1667).
static int gen_builtin_import(Node *node) {
  char *name = node->lhs->var->name;
  Node *a = node->args;
  if (!a)
    error_tok(node->tok,
              "codegen_ir: capability extern '%s' needs a handle as its first argument", name);
  int handle = gen_expr(a); // arg0 = the i32 capability handle
  // Operation args (after the handle): keep each one's IR type for the call's signature.
  int argv[64];
  const char *argty[64];
  int n = 0;
  for (Node *p = a->next; p; p = p->next) {
    if (n == 64)
      error_tok(node->tok, "codegen_ir: too many capability arguments");
    if (is_flt(p->ty)) {
      argv[n] = gen_expr(p);
      argty[n] = is64(p->ty) ? "f64" : "f32";
    } else {
      argv[n] = widen_i64(gen_expr(p), p->ty); // ints/pointers widen to i64 (the host-ABI word)
      argty[n] = "i64";
    }
    n++;
  }
  bool is_void = node->ty->kind == TY_VOID;
  const char *resty = is_void ? "" : is_flt(node->ty) ? (is64(node->ty) ? "f64" : "f32") : "i64";
  int r = is_void ? 0 : nv++;
  if (is_void)
    cg("  call.sym \"%s\" (", name);
  else
    cg("  v%d = call.sym \"%s\" (", r, name);
  for (int i = 0; i < n; i++)
    cg("%s%s", i ? ", " : "", argty[i]);
  cg(") -> (%s) v%d (", resty, handle);
  for (int i = 0; i < n; i++)
    cg("%sv%d", i ? ", " : "", argv[i]);
  cg(")\n");
  if (is_void)
    return 0;
  // Narrow integer return → wrap i64 down to i32 to match the C type (like gen_builtin_stream).
  if (!is_flt(node->ty) && !is64(node->ty)) {
    int w = nv++;
    cg("  v%d = i32.wrap_i64 v%d\n", w, r);
    return w;
  }
  return r;
}

// §7 capability **reflection** — a guest discovers what its host granted *this* domain. Read-only
// and authority-neutral (it only re-surfaces handles the domain already holds). `__vm_cap_count()`
// is `self.count`; `__vm_cap_at(i, &type_id)` is `self.get` — it returns the i-th held
// capability's handle (usable directly as the first arg of a capability call) and writes its
// interface type_id through the pointer. Together they let runtime code enumerate and use the
// capabilities it was given.
static int gen_builtin_cap_count(Node *node) {
  if (node->args)
    error_tok(node->tok, "codegen_ir: __vm_cap_count() takes no arguments");
  int r = nv++;
  cg("  v%d = self.count\n", r);
  return r;
}

static int gen_builtin_cap_at(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || a->next->next)
    error_tok(node->tok, "codegen_ir: __vm_cap_at(i, type_id_out) expects 2 arguments");
  int i = gen_expr(a);        // the index (i32)
  int p = gen_expr(a->next);  // int *type_id_out (an i64 window pointer)
  int h = nv++;               // result 0: the capability handle
  int t = nv++;               // result 1: its interface type_id
  cg("  v%d, v%d = self.get v%d\n", h, t, i);
  cg("  i32.store v%d v%d\n", p, t); // *type_id_out = type_id
  return h;
}

// Guest-driven JIT builtins (iface 11, DESIGN.md §22) on the stashed Jit handle:
//
//   long __vm_jit_compile(void *blob, long len);          // submit serialized IR -> code | -errno
//   long __vm_jit_invoke2(long code, long a, long b);     // call a compiled (i64,i64)->(i64) unit
//   long __vm_jit_release(long code);                     // revoke the code handle -> 0 | -errno
//
// `compile` validates the blob (decode + verify + the memory-match precondition) and compiles it
// into THIS domain — same window, same powerbox; a trap in invoked code is terminal (§5).
// `invoke2` is the fixed-arity MVP shape: the unit's entry must be exactly `(i64, i64) -> (i64)`
// (the strict-arity check rejects anything else as a CapFault).
static int gen_builtin_jit_compile(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || a->next->next)
    error_tok(node->tok, "codegen_ir: __vm_jit_compile(blob, len) expects 2 arguments");
  int blob = widen_i64(gen_expr(a), a->ty);
  int len = widen_i64(gen_expr(a->next), a->next->ty);
  int h = dummy_handle();
  int r = nv++;
  cg("  v%d = call.sym \"vm_jit_compile\" (i64, i64) -> (i64) v%d (v%d, v%d)\n", r, h, blob,
          len);
  return r;
}

// The two four-argument `Jit` ops (iface 11, DESIGN.md §22), `import` naming which:
// `__vm_jit_compile_linked(ir, ir_len, symtab, symtab_len) -> code | -errno` (op 5) is like
// `compile`, but the unit may carry unresolved §7 imports, bound by name against the guest-provided
// symbol-table buffer before verify (host-assisted dynamic linking) — the rewrite precedes
// verification, so a mis-link is caught by re-verification, never trusted; and
// `__vm_jit_unit_info(ir, ir_len, buf, cap) -> len | -errno` (op 6) describes a link unit's data, so
// a loader can place it.
static int gen_builtin_jit4(Node *node, char *import) {
  Node *a = node->args;
  if (!a || !a->next || !a->next->next || !a->next->next->next || a->next->next->next->next)
    error_tok(node->tok, "codegen_ir: __%s expects 4 arguments", import);
  int p0 = widen_i64(gen_expr(a), a->ty);
  int p1 = widen_i64(gen_expr(a->next), a->next->ty);
  int p2 = widen_i64(gen_expr(a->next->next), a->next->next->ty);
  int p3 = widen_i64(gen_expr(a->next->next->next), a->next->next->next->ty);
  int h = dummy_handle();
  int r = nv++;
  cg("  v%d = call.sym \"%s\" (i64, i64, i64, i64) -> (i64) v%d (v%d, v%d, v%d, v%d)\n", r,
     import, h, p0, p1, p2, p3);
  return r;
}

static int gen_builtin_jit_invoke2(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || !a->next->next || a->next->next->next)
    error_tok(node->tok, "codegen_ir: __vm_jit_invoke2(code, a, b) expects 3 arguments");
  int code = widen_i64(gen_expr(a), a->ty);
  int x = widen_i64(gen_expr(a->next), a->next->ty);
  int y = widen_i64(gen_expr(a->next->next), a->next->next->ty);
  int h = dummy_handle();
  int r = nv++;
  cg("  v%d = call.sym \"vm_jit_invoke2\" (i64, i64, i64) -> (i64) v%d (v%d, v%d, v%d)\n", r,
          h, code, x, y);
  return r;
}

static int gen_builtin_jit_release(Node *node) {
  Node *a = node->args;
  if (!a || a->next)
    error_tok(node->tok, "codegen_ir: __vm_jit_release(code) expects 1 argument");
  int code = widen_i64(gen_expr(a), a->ty);
  int h = dummy_handle();
  int r = nv++;
  cg("  v%d = call.sym \"vm_jit_release\" (i64) -> (i64) v%d (v%d)\n", r, h, code);
  return r;
}

// `__vm_jit_install(code) -> slot` (iface 11 op 3, DESIGN.md §22): install a compiled unit
// into the `call.dyn` table; the returned slot index is a funcref old code (or another
// unit) can call indirectly at native speed. Returns -28 (ENOSPC) if the table is full.
static int gen_builtin_jit_install(Node *node) {
  Node *a = node->args;
  if (!a || a->next)
    error_tok(node->tok, "codegen_ir: __vm_jit_install(code) expects 1 argument");
  int code = widen_i64(gen_expr(a), a->ty);
  int h = dummy_handle();
  int r = nv++;
  cg("  v%d = call.sym \"vm_jit_install\" (i64) -> (i64) v%d (v%d)\n", r, h, code);
  return r;
}

// `__vm_jit_uninstall(slot) -> 0 | -errno` (iface 11 op 4, DESIGN.md §22 reclaim): clear an
// installed call.dyn slot so the index is reusable and a stale call of it traps.
static int gen_builtin_jit_uninstall(Node *node) {
  Node *a = node->args;
  if (!a || a->next)
    error_tok(node->tok, "codegen_ir: __vm_jit_uninstall(slot) expects 1 argument");
  int slot = widen_i64(gen_expr(a), a->ty);
  int h = dummy_handle();
  int r = nv++;
  cg("  v%d = call.sym \"vm_jit_uninstall\" (i64) -> (i64) v%d (v%d)\n", r, h, slot);
  return r;
}

// §13/§14 SharedRegion builtins — guest-minted shareable memory + multi-offset window
// aliasing (the magic ring buffer), over the granted AddressSpace/region capabilities:
//
//   long __vm_region_create(long len);             // mint a region (AddressSpace op 5) -> handle
//   long __vm_region_map(int r, long win_off, long region_off, long len, int prot); // op 0
//   long __vm_region_unmap(int r, long win_off, long len);                          // op 1
//   long __vm_region_page_size(int r);             // the map granularity (op 3)
//   long __vm_region_close(int r);                 // give the handle up (op 5, #2358)
//
// `create` dispatches on the fixed AddressSpace interface — a manifest import. The others
// dispatch on the runtime-minted *region handle*, which is the dynamic addressing mode
// (IMPORTS.md §2.2): an inline `call.cap 4 <op>` on the live handle, no manifest entry.
//
// `create` lowers to `call.cap 5 5` on the stashed AddressSpace handle (the memory-management
// authority mints shareable memory); the others to `call.cap 4 <op>` on the *region* handle the
// guest holds. Mapping the same region at two adjacent window offsets makes a wrap-around access
// contiguous — the ring-buffer trick — with the bytes shareable into a child domain (§14 grant).
static int gen_builtin_region_create(Node *node) {
  Node *a = node->args;
  if (!a || a->next)
    error_tok(node->tok, "codegen_ir: __vm_region_create(len) expects 1 argument");
  int len = widen_i64(gen_expr(a), a->ty);
  int h = dummy_handle();
  int r = nv++;
  cg("  v%d = call.sym \"vm_region_create\" (i64) -> (i64) v%d (v%d)\n", r, h, len);
  return r;
}

static int gen_builtin_region_map(Node *node) {
  int argc = 0;
  for (Node *a = node->args; a; a = a->next)
    argc++;
  if (argc != 5)
    error_tok(node->tok, "codegen_ir: __vm_region_map(r, win_off, region_off, len, prot) expects 5 arguments");
  Node *a = node->args;
  int rh = gen_expr(a); // the region handle (an int — already i32)
  int win = widen_i64(gen_expr(a->next), a->next->ty);
  int roff = widen_i64(gen_expr(a->next->next), a->next->next->ty);
  int len = widen_i64(gen_expr(a->next->next->next), a->next->next->next->ty);
  int prot = gen_expr(a->next->next->next->next);
  int r = nv++;
  cg("  v%d = call.cap 4 0 (i64, i64, i64, i32) -> (i64) v%d (v%d, v%d, v%d, v%d)\n",
          r, rh, win, roff, len, prot);
  return r;
}

static int gen_builtin_region_map_any(Node *node) {
  int argc = 0;
  for (Node *a = node->args; a; a = a->next)
    argc++;
  if (argc != 5)
    error_tok(node->tok, "codegen_ir: __vm_region_map_any(r, region_off, len, prot, repeat) expects 5 arguments");
  Node *a = node->args;
  int rh = gen_expr(a);
  int roff = widen_i64(gen_expr(a->next), a->next->ty);
  int len = widen_i64(gen_expr(a->next->next), a->next->next->ty);
  int prot = gen_expr(a->next->next->next);
  int repeat = gen_expr(a->next->next->next->next);
  int r = nv++;
  cg("  v%d = call.cap 4 9 (i64, i64, i32, i32) -> (i64) v%d (v%d, v%d, v%d, v%d)\n",
          r, rh, roff, len, prot, repeat);
  return r;
}

static int gen_builtin_region_unmap(Node *node) {
  int argc = 0;
  for (Node *a = node->args; a; a = a->next)
    argc++;
  if (argc != 3)
    error_tok(node->tok, "codegen_ir: __vm_region_unmap(r, win_off, len) expects 3 arguments");
  Node *a = node->args;
  int rh = gen_expr(a);
  int win = widen_i64(gen_expr(a->next), a->next->ty);
  int len = widen_i64(gen_expr(a->next->next), a->next->next->ty);
  int r = nv++;
  cg("  v%d = call.cap 4 1 (i64, i64) -> (i64) v%d (v%d, v%d)\n", r, rh, win, len);
  return r;
}

static int gen_builtin_region_len(Node *node) {
  Node *a = node->args;
  if (!a || a->next)
    error_tok(node->tok, "codegen_ir: __vm_region_len(r) expects 1 argument");
  int rh = gen_expr(a);
  int r = nv++;
  cg("  v%d = call.cap 4 2 () -> (i64) v%d ()\n", r, rh);
  return r;
}

static int gen_builtin_region_page_size(Node *node) {
  Node *a = node->args;
  if (!a || a->next)
    error_tok(node->tok, "codegen_ir: __vm_region_page_size(r) expects 1 argument");
  int rh = gen_expr(a);
  int r = nv++;
  cg("  v%d = call.cap 4 3 () -> (i64) v%d ()\n", r, rh);
  return r;
}

static int gen_builtin_region_close(Node *node) {
  Node *a = node->args;
  if (!a || a->next)
    error_tok(node->tok, "codegen_ir: __vm_region_close(r) expects 1 argument");
  int rh = gen_expr(a);
  int r = nv++;
  cg("  v%d = call.cap 4 4 () -> (i64) v%d ()\n", r, rh);
  return r;
}

// #1936 / #3263 — a notification's post (`SharedRegion` op 5 mints `POST` iface 5; `POST` op 0 = signal):
//
//   long __vm_post(int r, long off, long badge);   // a post to the notification at `off` (iface 4 op 5)
//   long __vm_signal(int post);                    // OR its badge in, bump, wake (iface 5 op 0)
static int gen_builtin_post(Node *node) {
  int argc = 0;
  for (Node *a = node->args; a; a = a->next)
    argc++;
  if (argc != 3)
    error_tok(node->tok, "codegen_ir: __vm_post(r, off, badge) expects 3 arguments");
  Node *a = node->args;
  int rh = gen_expr(a);
  int off = widen_i64(gen_expr(a->next), a->next->ty);
  int badge = widen_i64(gen_expr(a->next->next), a->next->next->ty);
  int r = nv++;
  cg("  v%d = call.cap 4 5 (i64, i64) -> (i64) v%d (v%d, v%d)\n", r, rh, off, badge);
  return r;
}

static int gen_builtin_signal(Node *node) {
  Node *a = node->args;
  if (!a || a->next)
    error_tok(node->tok, "codegen_ir: __vm_signal(post) expects 1 argument");
  int ph = gen_expr(a);
  int r = nv++;
  cg("  v%d = call.cap 5 0 () -> (i64) v%d ()\n", r, ph);
  return r;
}

// FORK.md §8.6 — `__vm_resolve(name_ptr, len) -> handle` (and `__vm_cap_resolve` alias matching
// `temen-llvm`): resolve a re-granted powerbox cap by name (`self.resolve`), returning an `i32`
// handle (widened to `i64` when declared returning `long`, or kept `i32` when returning `int`).
static int gen_builtin_resolve(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || a->next->next)
    error_tok(node->tok, "codegen_ir: __vm_resolve(name, len) expects 2 arguments");
  int p, l;
  eval2(a, a->next, &p, &l);
  p = widen_i64(p, a->ty);
  l = widen_i64(l, a->next->ty);
  int r = nv++;
  cg("  v%d = self.resolve v%d v%d\n", r, p, l);
  if (is64(node->ty)) {
    int w = nv++;
    cg("  v%d = i64.extend_i32_s v%d\n", w, r);
    return w;
  }
  return r;
}

// --- #2973: Grouped interface imports (`__temen_iface__<tag>` + `__temen_op__<tag>__<op>`) -----
//
// Mirrors `crates/temen-llvm/src/serve.rs` (import half) so Universal B C clients (`exec`, `fs`,
// custom grouped interfaces) compile identically with both clang (`temen-llvm`) and `chibicc`
// (whole-program and `--emit-object` alike):
//   TEMEN_INTERFACE(exec, "exec { run: (i64, i64, i64) -> (i64); ... }");
//   long TEMEN_OP(exec, run)(long off, long argv_len, long stdin_len);
// Only interfaces with at least one op called by a live function emit `type ... interface` +
// `import N interface "<name>" T`, so shared libc headers can declare interfaces without pulling
// unused imports into programs that never call them.

#define MAX_IFACE_PARAMS 16
#define MAX_IFACE_RESULTS 4

typedef struct {
  char name[64];
  char params[MAX_IFACE_PARAMS][8];
  int nparams;
  char results[MAX_IFACE_RESULTS][8];
  int nresults;
  int sig_id;
} IrIfaceOp;

typedef struct {
  char tag[64];
  char name[64];
  IrIfaceOp *ops;
  int nops;
  int cap_ops;
  bool used;
  int import_idx;
  int type_id;
} IrIface;

static IrIface *ir_ifaces = NULL;
static int n_ir_ifaces = 0;
static int cap_ir_ifaces = 0;

static void iface_skip_ws(const char *s, int len, int *pos) {
  while (*pos < len && (s[*pos] == ' ' || s[*pos] == '\t' || s[*pos] == '\n' || s[*pos] == '\r'))
    (*pos)++;
}

static bool is_iface_name_char(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
         c == '_' || c == '.' || c == '-';
}

static bool is_iface_ident_char(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_';
}

static bool is_iface_valtype(const char *t) {
  return !strcmp(t, "i32") || !strcmp(t, "i64") || !strcmp(t, "f32") || !strcmp(t, "f64") ||
         !strcmp(t, "cap");
}

static void parse_iface_tylist(const char *s, int len, int *pos, const char *sym,
                               char out[][8], int max_n, int *out_n) {
  iface_skip_ws(s, len, pos);
  if (*pos >= len || s[*pos] != '(')
    error("codegen_ir: interface descriptor `%s`: expected `(`", sym);
  (*pos)++;
  *out_n = 0;
  for (;;) {
    iface_skip_ws(s, len, pos);
    if (*pos < len && s[*pos] == ')') {
      (*pos)++;
      return;
    }
    int start = *pos;
    while (*pos < len && is_iface_ident_char(s[*pos]))
      (*pos)++;
    int n = *pos - start;
    if (n <= 0 || n >= 8)
      error("codegen_ir: interface descriptor `%s`: invalid type name", sym);
    if (*out_n >= max_n)
      error("codegen_ir: interface descriptor `%s`: too many types in op signature", sym);
    memcpy(out[*out_n], s + start, n);
    out[*out_n][n] = '\0';
    if (!is_iface_valtype(out[*out_n]))
      error("codegen_ir: interface descriptor `%s`: unknown type `%s`", sym, out[*out_n]);
    (*out_n)++;
    iface_skip_ws(s, len, pos);
    if (*pos < len && s[*pos] == ',') {
      (*pos)++;
      continue;
    }
    if (*pos < len && s[*pos] == ')') {
      (*pos)++;
      return;
    }
    error("codegen_ir: interface descriptor `%s`: expected `,` or `)`", sym);
  }
}

static void parse_iface_descriptor(const char *sym, const char *tag, const char *src, int raw_len) {
  int len = 0;
  while (len < raw_len && src[len] != '\0')
    len++;
  int pos = 0;
  iface_skip_ws(src, len, &pos);
  int nstart = pos;
  while (pos < len && is_iface_name_char(src[pos]))
    pos++;
  int nlen = pos - nstart;
  if (nlen <= 0 || nlen >= 64)
    error("codegen_ir: interface descriptor `%s`: invalid interface name", sym);
  int taglen = (int)strlen(tag);
  if (taglen <= 0 || taglen >= 64)
    error("codegen_ir: interface descriptor `%s`: invalid tag", sym);

  char name[64];
  memcpy(name, src + nstart, nlen);
  name[nlen] = '\0';

  for (int i = 0; i < n_ir_ifaces; i++) {
    if (!strcmp(ir_ifaces[i].tag, tag))
      return; // identical header descriptor included once per tag
    if (!strcmp(ir_ifaces[i].name, name))
      error("codegen_ir: interface `%s` has two descriptors", name);
  }

  iface_skip_ws(src, len, &pos);
  if (pos >= len || src[pos] != '{')
    error("codegen_ir: interface descriptor `%s`: expected `{`", sym);
  pos++;

  if (n_ir_ifaces == cap_ir_ifaces) {
    cap_ir_ifaces = cap_ir_ifaces ? cap_ir_ifaces * 2 : 8;
    ir_ifaces = realloc(ir_ifaces, cap_ir_ifaces * sizeof(IrIface));
  }
  IrIface *iface = &ir_ifaces[n_ir_ifaces++];
  memset(iface, 0, sizeof(*iface));
  memcpy(iface->tag, tag, taglen + 1);
  memcpy(iface->name, name, nlen + 1);
  iface->import_idx = -1;
  iface->type_id = -1;

  for (;;) {
    iface_skip_ws(src, len, &pos);
    while (pos < len && (src[pos] == ';' || src[pos] == ',')) {
      pos++;
      iface_skip_ws(src, len, &pos);
    }
    if (pos < len && src[pos] == '}') {
      pos++;
      break;
    }
    int ostart = pos;
    while (pos < len && is_iface_ident_char(src[pos]))
      pos++;
    int olen = pos - ostart;
    if (olen <= 0 || olen >= 64)
      error("codegen_ir: interface descriptor `%s`: expected op name", sym);
    if (iface->nops == iface->cap_ops) {
      iface->cap_ops = iface->cap_ops ? iface->cap_ops * 2 : 8;
      iface->ops = realloc(iface->ops, iface->cap_ops * sizeof(IrIfaceOp));
    }
    IrIfaceOp *op = &iface->ops[iface->nops++];
    memset(op, 0, sizeof(*op));
    memcpy(op->name, src + ostart, olen);
    op->name[olen] = '\0';
    op->sig_id = -1;

    iface_skip_ws(src, len, &pos);
    if (pos >= len || src[pos] != ':')
      error("codegen_ir: interface descriptor `%s`: expected `:` after `%s`", sym, op->name);
    pos++;
    parse_iface_tylist(src, len, &pos, sym, op->params, MAX_IFACE_PARAMS, &op->nparams);
    iface_skip_ws(src, len, &pos);
    if (pos + 1 >= len || src[pos] != '-' || src[pos + 1] != '>')
      error("codegen_ir: interface descriptor `%s`: expected `->` in `%s`", sym, op->name);
    pos += 2;
    parse_iface_tylist(src, len, &pos, sym, op->results, MAX_IFACE_RESULTS, &op->nresults);
  }
  iface_skip_ws(src, len, &pos);
  if (pos != len)
    error("codegen_ir: interface descriptor `%s`: trailing tokens", sym);
}

static void collect_iface_descriptors(Obj *prog) {
  n_ir_ifaces = 0;
  for (Obj *g = prog; g; g = g->next) {
    if (g->is_function || !g->is_definition || !g->init_data || !g->name)
      continue;
    if (strncmp(g->name, "__temen_iface__", 15) != 0)
      continue;
    parse_iface_descriptor(g->name, g->name + 15, g->init_data, g->ty->size);
  }
}

static bool lookup_iface_op(const char *fname, IrIface **out_iface, IrIfaceOp **out_op) {
  if (!fname || strncmp(fname, "__temen_op__", 12) != 0)
    return false;
  const char *rest = fname + 12;
  for (int i = 0; i < n_ir_ifaces; i++) {
    int tlen = (int)strlen(ir_ifaces[i].tag);
    if (strncmp(rest, ir_ifaces[i].tag, tlen) == 0 && rest[tlen] == '_' && rest[tlen + 1] == '_') {
      const char *opname = rest + tlen + 2;
      for (int k = 0; k < ir_ifaces[i].nops; k++) {
        if (!strcmp(ir_ifaces[i].ops[k].name, opname)) {
          *out_iface = &ir_ifaces[i];
          *out_op = &ir_ifaces[i].ops[k];
          return true;
        }
      }
    }
  }
  return false;
}

static void scan_iface_uses_node(Node *n) {
  if (!n)
    return;
  if (n->kind == ND_FUNCALL && n->lhs && n->lhs->kind == ND_VAR && n->lhs->var &&
      n->lhs->var->is_function && !n->lhs->var->is_definition && n->lhs->var->name &&
      !strncmp(n->lhs->var->name, "__temen_op__", 12)) {
    IrIface *iface = NULL;
    IrIfaceOp *op = NULL;
    if (!lookup_iface_op(n->lhs->var->name, &iface, &op))
      error_tok(n->tok, "codegen_ir: `%s` names no op of any interface descriptor",
                n->lhs->var->name);
    iface->used = true;
  }
  scan_iface_uses_node(n->lhs);
  scan_iface_uses_node(n->rhs);
  scan_iface_uses_node(n->cond);
  scan_iface_uses_node(n->then);
  scan_iface_uses_node(n->els);
  scan_iface_uses_node(n->init);
  scan_iface_uses_node(n->inc);
  for (Node *b = n->body; b; b = b->next)
    scan_iface_uses_node(b);
  for (Node *a = n->args; a; a = a->next)
    scan_iface_uses_node(a);
}

static bool iface_op_sig_eq(IrIfaceOp *a, IrIfaceOp *b) {
  if (a->nparams != b->nparams || a->nresults != b->nresults)
    return false;
  for (int i = 0; i < a->nparams; i++)
    if (strcmp(a->params[i], b->params[i]) != 0)
      return false;
  for (int i = 0; i < a->nresults; i++)
    if (strcmp(a->results[i], b->results[i]) != 0)
      return false;
  return true;
}

static void emit_iface_imports(void) {
  int next_tid = 0;
  int next_imp = 0;
  IrIfaceOp **emitted_sigs = NULL;
  int n_sigs = 0;
  int cap_sigs = 0;

  for (int i = 0; i < n_ir_ifaces; i++) {
    IrIface *iface = &ir_ifaces[i];
    if (!iface->used)
      continue;
    for (int k = 0; k < iface->nops; k++) {
      IrIfaceOp *op = &iface->ops[k];
      int found = -1;
      for (int s = 0; s < n_sigs; s++) {
        if (iface_op_sig_eq(emitted_sigs[s], op)) {
          found = emitted_sigs[s]->sig_id;
          break;
        }
      }
      if (found >= 0) {
        op->sig_id = found;
        continue;
      }
      op->sig_id = next_tid++;
      if (n_sigs == cap_sigs) {
        cap_sigs = cap_sigs ? cap_sigs * 2 : 16;
        emitted_sigs = realloc(emitted_sigs, cap_sigs * sizeof(IrIfaceOp *));
      }
      emitted_sigs[n_sigs++] = op;
      cg("type %d func (", op->sig_id);
      for (int p = 0; p < op->nparams; p++) {
        if (p > 0)
          cg(", ");
        cg("%s", op->params[p]);
      }
      cg(") -> (");
      for (int r = 0; r < op->nresults; r++) {
        if (r > 0)
          cg(", ");
        cg("%s", op->results[r]);
      }
      cg(")\n");
    }
    iface->type_id = next_tid++;
    cg("type %d interface { ", iface->type_id);
    for (int k = 0; k < iface->nops; k++) {
      if (k > 0)
        cg(", ");
      cg("%s: %d", iface->ops[k].name, iface->ops[k].sig_id);
    }
    cg(" }\n");
    iface->import_idx = next_imp++;
    cg("import %d interface \"%s\" %d\n", iface->import_idx, iface->name, iface->type_id);
  }
  if (next_imp > 0)
    cg("\n");
  free(emitted_sigs);
}

static int gen_builtin_iface_op(Node *node, IrIface *iface, IrIfaceOp *op) {
  int argc = 0;
  for (Node *p = node->args; p; p = p->next)
    argc++;
  if (argc != op->nparams)
    error_tok(node->tok, "codegen_ir: interface op `%s.%s` expects %d arguments, got %d",
              iface->name, op->name, op->nparams, argc);
  if (op->nresults > 1)
    error_tok(node->tok, "codegen_ir: multi-result interface op `%s.%s` is not supported yet",
              iface->name, op->name);
  int argv[MAX_IFACE_PARAMS];
  int idx = 0;
  for (Node *p = node->args; p; p = p->next, idx++) {
    int v = gen_expr(p);
    const char *want = op->params[idx];
    if (!strcmp(want, "i64")) {
      v = widen_i64(v, p->ty);
    } else if (!strcmp(want, "i32") || !strcmp(want, "cap")) {
      if (is64(p->ty)) {
        int w = nv++;
        cg("  v%d = i32.wrap_i64 v%d\n", w, v);
        v = w;
      }
    }
    argv[idx] = v;
  }
  if (op->nresults == 0) {
    cg("  call.import %d.%s (", iface->import_idx, op->name);
    for (int i = 0; i < op->nparams; i++)
      cg("%sv%d", i ? ", " : "", argv[i]);
    cg(")\n");
    return 0;
  }
  int r = nv++;
  cg("  v%d = call.import %d.%s (", r, iface->import_idx, op->name);
  for (int i = 0; i < op->nparams; i++)
    cg("%sv%d", i ? ", " : "", argv[i]);
  cg(")\n");
  const char *rty = op->results[0];
  if ((!strcmp(rty, "i32") || !strcmp(rty, "cap")) && is64(node->ty)) {
    int w = nv++;
    cg("  v%d = i64.extend_i32_s v%d\n", w, r);
    return w;
  }
  if (!strcmp(rty, "i64") && node->ty->kind != TY_VOID && !is64(node->ty) && !is_flt(node->ty)) {
    int w = nv++;
    cg("  v%d = i32.wrap_i64 v%d\n", w, r);
    return w;
  }
  return r;
}

// FORK.md §8.6 — `__vm_exec_module(mod, grants_ptr, grants_n, entry, size_log2)`: **true cross-module
// `execve`** (image-replace). Lowers to the self-namespace op `call.cap 4294967295 13` — the calling
// vCPU *becomes* the granted command module in place, keeping its task, so a parent's `wait` reaps the
// command's exit. Never returns on success (the caller's image is gone); returns `-errno` on failure
// (POSIX `execve` returns only on failure). All five args are i64. Like the region builtins, the args
// are simple expressions evaluated sequentially — a caller must not pass branching args.
static int gen_builtin_exec_module(Node *node) {
  int argc = 0;
  for (Node *a = node->args; a; a = a->next)
    argc++;
  if (argc != 5)
    error_tok(node->tok,
              "codegen_ir: __vm_exec_module(mod, grants, n, entry, size_log2) expects 5 arguments");
  Node *a = node->args;
  int mod = widen_i64(gen_expr(a), a->ty);
  int gp = widen_i64(gen_expr(a->next), a->next->ty);
  int gn = widen_i64(gen_expr(a->next->next), a->next->next->ty);
  int en = widen_i64(gen_expr(a->next->next->next), a->next->next->next->ty);
  int sl = widen_i64(gen_expr(a->next->next->next->next), a->next->next->next->next->ty);
  int h = dummy_handle();
  int r = nv++;
  cg("  v%d = call.cap 4294967295 13 (i64, i64, i64, i64, i64) -> (i64) v%d (v%d, v%d, v%d, v%d, "
     "v%d)\n",
     r, h, mod, gp, gn, en, sl);
  return r;
}

// #1509 / #3263 — `__vm_instantiate_rec(inst, rec_ptr)`: the §14 config-record spawn (`Instantiator` op 0),
// lowered as a *static* `call.cap` on the caller's `Instantiator` handle — the same shape as
// `__vm_exec_module` above, and for the same reason: an executor op reaches its seam only through a
// static `call.cap` (a manifest-bound `call.sym` dispatches generically and cannot spawn).
// `posix_libc/spawn.c` wraps it and `__vm_instantiate_join` below: `vm_spawn` fills the record and its
// grant list, `vm_join` collects the child. The handle is the i32 the guest discovered by reflection
// (`__vm_cap_at`); the record pointer widens to i64; the i32 child handle comes back as the `long` the
// C prototype declares (both backends coerce the declared width).
static int gen_builtin_instantiator(Node *node, int op, const char *who) {
  Node *a = node->args;
  if (!a || !a->next || a->next->next)
    error_tok(node->tok, "codegen_ir: %s(inst, arg) expects 2 arguments", who);
  int h = gen_expr(a); // i32 Instantiator handle
  int x = widen_i64(gen_expr(a->next), a->next->ty);
  int r = nv++;
  cg("  v%d = call.cap 6 %d (i64) -> (i64) v%d (v%d)\n", r, op, h, x);
  return r;
}

// A static `call.cap <iface> <op>` on the caller's handle with `n` i64 operation args — the general
// form `gen_builtin_instantiator` is the 1-arg case of. `__vm_budget_read(budget, field)` is
// `Budget` op 1 (iface 10): how much of a quota field remains (0 fuel, 1 mem, 2 tasks, 3 lanes);
// `__vm_budget_close(budget)` is its op 3, which gives the handle up (#2384).
// `__vm_module_window(code)` is `Code` op 0 (iface 8): the window a spawn of it gets (#1908);
// `__vm_module_unbound(code, grants, n, buf, cap)` is its op 1: the import a spawn with those
// grants would refuse as unbound (#2874).
// Every operation arg widens to the host-ABI i64; the result is the `long` the prototype declares.
static int gen_builtin_cap_call(Node *node, int iface, int op, int n, const char *who) {
  Node *a = node->args;
  if (!a)
    error_tok(node->tok, "codegen_ir: %s expects a handle and %d arguments", who, n);
  int h = gen_expr(a); // i32 capability handle
  int argv[16];
  int k = 0;
  for (Node *p = a->next; p; p = p->next) {
    if (k == n)
      error_tok(node->tok, "codegen_ir: %s expects %d arguments after the handle", who, n);
    argv[k++] = widen_i64(gen_expr(p), p->ty);
  }
  if (k != n)
    error_tok(node->tok, "codegen_ir: %s expects %d arguments after the handle", who, n);
  int r = nv++;
  cg("  v%d = call.cap %d %d (", r, iface, op);
  for (int i = 0; i < n; i++)
    cg("%si64", i ? ", " : "");
  cg(") -> (i64) v%d (", h);
  for (int i = 0; i < n; i++)
    cg("%sv%d", i ? ", " : "", argv[i]);
  cg(")\n");
  return r;
}

// FORK.md §8.6 — `__vm_pipe(int *fds)`: POSIX `pipe`. Lowers to the self-namespace op
// `call.cap 4294967295 14`, which mints a pipe into this domain's powerbox and writes `fds[0]` = read
// end, `fds[1]` = write end. `fds` is an `int[2]` pointer; returns 0 / -errno (int).
static int gen_builtin_pipe(Node *node) {
  int argc = 0;
  for (Node *a = node->args; a; a = a->next)
    argc++;
  if (argc != 1)
    error_tok(node->tok, "codegen_ir: __vm_pipe(fds) expects 1 argument");
  int fds = widen_i64(gen_expr(node->args), node->args->ty);
  int h = dummy_handle();
  int r = nv++;
  cg("  v%d = call.cap 4294967295 14 (i64) -> (i64) v%d (v%d)\n", r, h, fds);
  return r; // i64 result (0 / -errno); the C `long __vm_pipe` return narrows at the use site
}

// FORK.md §8.6 — `__vm_close(int handle)`: close a `Stream`/pipe-end handle. Lowers to `call.cap 0 2`
// (iface `STREAM` = 0, op 2 = close) on the runtime handle. Revokes the handle; closing a pipe **write**
// end also drops the pipe's writer count (→ EOF for its reader once all writers close). A shell closes
// its own copies of a pipe's ends after forking the stages, so the producer becomes the last writer.
static int gen_builtin_close(Node *node) {
  Node *a = node->args;
  if (!a || a->next)
    error_tok(node->tok, "codegen_ir: __vm_close(handle) expects 1 argument");
  int h = gen_expr(a); // i32 capability handle
  int r = nv++;
  cg("  v%d = call.cap 0 2 () -> (i64) v%d ()\n", r, h);
  return r; // i64 result (0); the C `int __vm_close` return narrows at the use site
}

// FORK.md §8.6 — `__vm_read(int h, void *buf, long len)` / `__vm_write(int h, void *buf, long len)`:
// read/write a **specific** `Stream`/pipe-end handle (op 0 / 1), unlike the frontend's `read`/`write`
// builtins which always hit the ambient stdin/stdout streams (they drop the fd). A shell needs these to
// pump a pipe fd it holds — e.g. draining a stage's output into a redirect file. Lowers to
// `call.cap 0 <op> (i64, i64) -> (i64) <h> (buf, len)`; returns the byte count / -errno.
static int gen_builtin_stream_handle(Node *node, int op, const char *who) {
  Node *a = node->args;
  if (!a || !a->next || !a->next->next || a->next->next->next)
    error_tok(node->tok, "codegen_ir: %s(handle, buf, len) expects 3 arguments", who);
  int h = gen_expr(a); // i32 capability handle
  int buf = widen_i64(gen_expr(a->next), a->next->ty);
  int len = widen_i64(gen_expr(a->next->next), a->next->next->ty);
  int r = nv++;
  cg("  v%d = call.cap 0 %d (i64, i64) -> (i64) v%d (v%d, v%d)\n", r, op, h, buf, len);
  return r; // i64 byte count / -errno
}

// §12 fiber builtins (stack switching). A fiber is a first-class suspendable computation
// whose continuation is its own call stack (DESIGN §6/§12). Real C reaches them through
// three intercepted calls (declared, never defined — like the stdio builtins):
//
//   int64_t __vm_fiber_new(fiber_fn f, void *stack);  // f : long(*)(long); -> i64 handle
//   long __vm_fiber_resume(int64_t k, long arg, int *done);  // -> yielded/returned value
//   long __vm_fiber_suspend(long value);                 // -> next resume's arg
//
// The fiber body is an ordinary C function `long f(long)`, which lowers to the IR entry
// signature `(i64 sp, i64 arg) -> (i64)` — `cont.new` records the funcref plus the
// caller-provided data-stack base (a fiber owns its own data stack, §3d), so the guest
// allocates each fiber a distinct stack (e.g. `malloc`). The first resume calls
// `f(stack, arg)`; later resumes deliver `arg` as the result of the body's `suspend`.
static int gen_builtin_fiber_new(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || a->next->next)
    error_tok(node->tok, "codegen_ir: __vm_fiber_new(fn, stack) expects 2 arguments");
  int fnv = gen_expr(a);             // function pointer: i64 funcref (zero-extended)
  int sp = widen_i64(gen_expr(a->next), a->next->ty); // data-stack base (i64)
  int fn32 = nv++;
  cg("  v%d = i32.wrap_i64 v%d\n", fn32, fnv); // cont.new wants the i32 funcref
  int r = nv++;
  cg("  v%d = cont.new v%d v%d\n", r, fn32, sp);
  return r; // i64 fiber handle (16-bit slot + 48-bit generation)
}

// `__vm_instantiate_join(inst, child, status)`: the §14 `join` (`Instantiator` op 1), a static
// `call.cap` like the spawn above. It answers two results, as `cont.resume` does: the value is the
// return, the status is stored through `status` (a `long *`) — 0 if the child returned, which its
// first result is the value of, else its trap's wire code (`temen_ir::trap_code`) and a 0 value. The
// child's end is never the caller's trap (#2066).
static int gen_builtin_join(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || !a->next->next || a->next->next->next)
    error_tok(node->tok, "codegen_ir: __vm_instantiate_join(inst, child, status) expects 3 arguments");
  int h = gen_expr(a);                                  // i32 Instantiator handle
  int child = widen_i64(gen_expr(a->next), a->next->ty); // child handle (i64)
  int status_ptr = gen_expr(a->next->next);             // long* — where to store the status
  int status = nv++;
  int value = nv++;
  cg("  v%d, v%d = call.cap 6 1 (i64) -> (i64, i64) v%d (v%d)\n", status, value, h, child);
  cg("  i64.store v%d v%d\n", status_ptr, status);
  return value;
}

static int gen_builtin_fiber_resume(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || !a->next->next || a->next->next->next)
    error_tok(node->tok, "codegen_ir: __vm_fiber_resume(k, arg, done) expects 3 arguments");
  int k = widen_i64(gen_expr(a), a->ty);                 // handle (i64; widened if narrower)
  int arg = widen_i64(gen_expr(a->next), a->next->ty);   // resume value (i64)
  int done = gen_expr(a->next->next);                    // int* — where to store the status
  int status = nv++;
  int value = nv++;
  cg("  v%d, v%d = cont.resume v%d v%d\n", status, value, k, arg);
  cg("  i32.store v%d v%d\n", done, status); // *done = cont.resume status: 0 suspended (guest
  // yield; value = yielded i64), 1 returned, 3 FIBER_PARKED (event-parked on a `memory.wait`
  // inside the fiber — value 0, not done; re-poll with another resume). Treating `!= 1` as
  // "suspended, take value" drops the continuation on a park (§3.6 slice 5a; temen PR #442).
  return value;                                       // the yielded/returned i64
}

static int gen_builtin_fiber_suspend(Node *node) {
  if (!node->args || node->args->next)
    error_tok(node->tok, "codegen_ir: __vm_fiber_suspend(value) expects 1 argument");
  int v = widen_i64(gen_expr(node->args), node->args->ty);
  int r = nv++;
  cg("  v%d = suspend v%d\n", r, v);
  return r; // the next resume's arg
}

// §12 real-threads + atomics builtins. A guest reaches the M:N executor and the C11-style atomics
// through intercepted calls (declared, never defined — like the stdio/fiber builtins). The thread
// body is an ordinary C `long f(long)`, lowering to the fixed thread-entry IR signature
// `(i64) -> (i64)`:
//
//   int  __vm_thread_spawn(long (*fn)(long), long arg);  // -> i32 handle (fn must be a direct name)
//   long __vm_thread_join(int handle, long *status);     // -> the thread's result; *status 0, or
//                                                        //    -EBADF for a spent handle (#2667)
//   long __vm_atomic_add  (void *p, long v);             // fetch-add, returns the old value
//   long __vm_atomic_load (void *p);
//   void __vm_atomic_store(void *p, long v);
//   int  __vm_atomic_load32 (void *p);                   // 32-bit load  (for futex words)
//   void __vm_atomic_store32(void *p, int v);            // 32-bit store (for futex words)
//   int  __vm_atomic_add32  (void *p, int v);            // 32-bit fetch-add, returns old
//   int  __vm_atomic_cas32(void *p, int expected, int desired);  // -> old (i32) — locks
//   int  __vm_wait32(void *p, int expected, long timeout_ns);    // -> 0 woken / 1 != / 2 timeout
//   int  __vm_notify(void *p, int count);                        // -> number woken

// Peel casts/address-of to find a direct function designator (for the static `thread.spawn` funcidx).
static Obj *fn_designator(Node *n) {
  while (n->kind == ND_CAST || n->kind == ND_ADDR || n->kind == ND_PREVAL)
    n = n->lhs;
  if (n->kind == ND_VAR && n->var && n->var->is_function)
    return n->var;
  return NULL;
}

static int gen_builtin_thread_spawn(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || !a->next->next || a->next->next->next)
    error_tok(node->tok, "codegen_ir: __vm_thread_spawn(fn, stack, arg) expects 3 arguments");
  Obj *fn = fn_designator(a);
  if (!fn)
    error_tok(a->tok, "codegen_ir: __vm_thread_spawn's first argument must be a function name");
  int sp = widen_i64(gen_expr(a->next), a->next->ty);          // the thread's data-stack base
  int arg = widen_i64(gen_expr(a->next->next), a->next->next->ty); // the thread's i64 argument
  int r = nv++;
  cg("  v%d = thread.spawn %d v%d v%d\n", r, func_index(fn), sp, arg);
  return r; // i32 thread handle
}

// Thread-local setup for a new thread (#1715), used by `<pthread.h>`. The same three builtins the
// LLVM on-ramp lowers (temen-llvm, NIM.md §3d), so one `<pthread.h>` serves both compilers:
//
//   long  __vm_tls_size(void);          // bytes in a thread's block (0: the program has no thread-locals)
//   void *__vm_tls_template(void);      // the pristine image a new thread's block is copied from
//   void  __vm_vcpu_tls_set(long blk);  // make blk this vCPU's block (`vcpu.tls.set`)
//
// The first two read the linker's `__tls_image`/`__tls_end` (constants whole-program), so a unit that
// only creates threads needs no thread-locals of its own.
static void gen_tls_image_end(int *img, int *end) {
  *img = nv++;
  *end = nv++;
  if (opt_emit_object) {
    cg("  v%d = data.sym \"__tls_image\" 0\n", *img);
    cg("  v%d = data.sym \"__tls_end\" 0\n", *end);
  } else {
    cg("  v%d = i64.const %d\n", *img, tls_image);
    cg("  v%d = i64.const %d\n", *end, tls_image + tls_size);
  }
}

static int gen_builtin_tls_size(Node *node) {
  if (node->args)
    error_tok(node->tok, "codegen_ir: __vm_tls_size() takes no arguments");
  int img, end;
  gen_tls_image_end(&img, &end);
  int r = nv++;
  cg("  v%d = i64.sub v%d v%d\n", r, end, img);
  return r;
}

static int gen_builtin_tls_template(Node *node) {
  if (node->args)
    error_tok(node->tok, "codegen_ir: __vm_tls_template() takes no arguments");
  int img, end;
  gen_tls_image_end(&img, &end);
  return img;
}

static int gen_builtin_vcpu_tls_set(Node *node) {
  if (!node->args || node->args->next)
    error_tok(node->tok, "codegen_ir: __vm_vcpu_tls_set(blk) expects 1 argument");
  int blk = widen_i64(gen_expr(node->args), node->args->ty);
  cg("  vcpu.tls.set v%d\n", blk);
  return 0; // void
}

// `__vm_thread_join(handle, status)`: the §12 join. It answers two results, as the §14 join does
// (#2667): the value is the return, the status is stored through `status` (a `long *`) — 0 if the
// thread returned, `-EBADF` and a 0 value if the handle is spent (already joined).
static int gen_builtin_thread_join(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || a->next->next)
    error_tok(node->tok, "codegen_ir: __vm_thread_join(handle, status) expects 2 arguments");
  int h = gen_expr(a);                // i32 handle
  int status_ptr = gen_expr(a->next); // long* — where to store the status
  int status = nv++;
  int value = nv++;
  cg("  v%d, v%d = thread.join v%d\n", status, value, h);
  cg("  i64.store v%d v%d\n", status_ptr, status);
  return value; // i64 result
}

static int gen_builtin_atomic_add(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || a->next->next)
    error_tok(node->tok, "codegen_ir: __vm_atomic_add(ptr, val) expects 2 arguments");
  int p = widen_i64(gen_expr(a), a->ty);
  int v = widen_i64(gen_expr(a->next), a->next->ty);
  int r = nv++;
  cg("  v%d = i64.atomic.rmw.add v%d v%d\n", r, p, v);
  return r; // old value
}

static int gen_builtin_atomic_load(Node *node) {
  if (!node->args || node->args->next)
    error_tok(node->tok, "codegen_ir: __vm_atomic_load(ptr) expects 1 argument");
  int p = widen_i64(gen_expr(node->args), node->args->ty);
  int r = nv++;
  cg("  v%d = i64.atomic.load v%d\n", r, p);
  return r;
}

static int gen_builtin_atomic_store(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || a->next->next)
    error_tok(node->tok, "codegen_ir: __vm_atomic_store(ptr, val) expects 2 arguments");
  int p = widen_i64(gen_expr(a), a->ty);
  int v = widen_i64(gen_expr(a->next), a->next->ty);
  cg("  i64.atomic.store v%d v%d\n", p, v);
  return 0; // void
}

static int gen_builtin_atomic_load32(Node *node) {
  if (!node->args || node->args->next)
    error_tok(node->tok, "codegen_ir: __vm_atomic_load32(ptr) expects 1 argument");
  int p = widen_i64(gen_expr(node->args), node->args->ty);
  int r = nv++;
  cg("  v%d = i32.atomic.load v%d\n", r, p);
  return r; // i32
}

static int gen_builtin_atomic_store32(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || a->next->next)
    error_tok(node->tok, "codegen_ir: __vm_atomic_store32(ptr, val) expects 2 arguments");
  int p = widen_i64(gen_expr(a), a->ty);
  int v = gen_expr(a->next); // i32 (a 4-byte store; do not widen)
  cg("  i32.atomic.store v%d v%d\n", p, v);
  return 0; // void
}

static int gen_builtin_atomic_add32(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || a->next->next)
    error_tok(node->tok, "codegen_ir: __vm_atomic_add32(ptr, val) expects 2 arguments");
  int p = widen_i64(gen_expr(a), a->ty);
  int v = gen_expr(a->next); // i32
  int r = nv++;
  cg("  v%d = i32.atomic.rmw.add v%d v%d\n", r, p, v);
  return r; // old (i32)
}

static int gen_builtin_atomic_cas32(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || !a->next->next || a->next->next->next)
    error_tok(node->tok, "codegen_ir: __vm_atomic_cas32(ptr, expected, desired) expects 3 arguments");
  int p = widen_i64(gen_expr(a), a->ty);
  int exp = gen_expr(a->next);       // i32
  int des = gen_expr(a->next->next); // i32
  int r = nv++;
  cg("  v%d = i32.atomic.cmpxchg v%d v%d v%d\n", r, p, exp, des);
  return r; // old (i32)
}

static int gen_builtin_wait32(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || !a->next->next || a->next->next->next)
    error_tok(node->tok, "codegen_ir: __vm_wait32(ptr, expected, timeout_ns) expects 3 arguments");
  int p = widen_i64(gen_expr(a), a->ty);
  int exp = gen_expr(a->next); // i32
  int to = widen_i64(gen_expr(a->next->next), a->next->next->ty); // i64 ns
  int r = nv++;
  cg("  v%d = i32.atomic.wait v%d v%d v%d\n", r, p, exp, to);
  return r; // 0 woken / 1 not-equal / 2 timed-out
}

static int gen_builtin_notify(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || a->next->next)
    error_tok(node->tok, "codegen_ir: __vm_notify(ptr, count) expects 2 arguments");
  int p = widen_i64(gen_expr(a), a->ty);
  int c = gen_expr(a->next); // i32
  int r = nv++;
  cg("  v%d = atomic.notify v%d v%d\n", r, p, c);
  return r; // number woken
}

// ---- SSE (xmmintrin.h): packed single-precision float (f32x4) intrinsics --------------------
// `__m128` is our `v128` value type. These lower the fixed set of `_ps` intrinsics the teaching
// curriculum uses to the existing `f32x4`/`v128` IR ops — no new ops, and the value flows through
// ordinary `__m128` locals (window slots, `v128.load`/`store`). Args are `__m128` (a `v128` SSA
// value), `float*` (an i64 address), or `float` scalars, per each intrinsic's prototype.

// `_mm_{add,sub,mul}_ps(__m128, __m128)` and the pseudo-min/max `_mm_{min,max}_ps` (whose
// operand-order/NaN behavior is exactly SSE `minps`/`maxps` → `f32x4.pmin`/`pmax`).
static int gen_builtin_mm_binop(Node *node, const char *op) {
  Node *a = node->args;
  if (!a || !a->next || a->next->next)
    error_tok(node->tok, "codegen_ir: _mm_*_ps binary intrinsic expects 2 __m128 arguments");
  int va = gen_expr(a);
  int vb = gen_expr(a->next);
  int r = nv++;
  cg("  v%d = f32x4.%s v%d v%d\n", r, op, va, vb);
  return r;
}

// `_mm_set1_ps(float x)` → broadcast `x` to all four lanes.
static int gen_builtin_mm_set1_ps(Node *node) {
  if (!node->args || node->args->next)
    error_tok(node->tok, "codegen_ir: _mm_set1_ps expects 1 float argument");
  int s = gen_expr(node->args); // f32
  int r = nv++;
  cg("  v%d = f32x4.splat v%d\n", r, s);
  return r;
}

// `_mm_setzero_ps()` → the all-zero vector.
static int gen_builtin_mm_setzero_ps(Node *node) {
  if (node->args)
    error_tok(node->tok, "codegen_ir: _mm_setzero_ps takes no arguments");
  int r = nv++;
  cg("  v%d = v128.const 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0\n", r);
  return r;
}

// `_mm_set_ps(e3, e2, e1, e0)` → e0 in the low lane … e3 in the high lane (Intel order).
static int gen_builtin_mm_set_ps(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || !a->next->next || !a->next->next->next ||
      a->next->next->next->next)
    error_tok(node->tok, "codegen_ir: _mm_set_ps expects 4 float arguments");
  int e3 = gen_expr(a);
  int e2 = gen_expr(a->next);
  int e1 = gen_expr(a->next->next);
  int e0 = gen_expr(a->next->next->next);
  int v = nv++;
  cg("  v%d = f32x4.splat v%d\n", v, e0); // lanes 0..3 = e0
  int v1 = nv++;
  cg("  v%d = f32x4.replace_lane 1 v%d v%d\n", v1, v, e1);
  int v2 = nv++;
  cg("  v%d = f32x4.replace_lane 2 v%d v%d\n", v2, v1, e2);
  int v3 = nv++;
  cg("  v%d = f32x4.replace_lane 3 v%d v%d\n", v3, v2, e3);
  return v3;
}

// `_mm_load_ps` / `_mm_loadu_ps(const float *p)` → load 16 bytes. Our confined `v128.load` is
// alignment-agnostic (the address is masked regardless), so both aligned and unaligned lower the
// same way — the aligned form is just a promise the guest makes, not something we must enforce.
static int gen_builtin_mm_load_ps(Node *node) {
  if (!node->args || node->args->next)
    error_tok(node->tok, "codegen_ir: _mm_load_ps expects 1 pointer argument");
  int p = widen_i64(gen_expr(node->args), node->args->ty);
  int r = nv++;
  cg("  v%d = v128.load v%d\n", r, p);
  return r;
}

// `_mm_store_ps` / `_mm_storeu_ps(float *p, __m128 v)` → store 16 bytes (void).
static int gen_builtin_mm_store_ps(Node *node) {
  Node *a = node->args;
  if (!a || !a->next || a->next->next)
    error_tok(node->tok, "codegen_ir: _mm_store_ps expects (float*, __m128)");
  int p = widen_i64(gen_expr(a), a->ty);
  int v = gen_expr(a->next);
  cg("  v128.store v%d v%d\n", p, v);
  return 0; // void
}

// #1667 — a call whose arguments branch, evaluated once, for every lowering at the same time.
//
// A builtin lowers its arguments straight into its own instruction, so an argument that opens a
// block (`&&`, `||`, `?:`) strands every value computed before it: the instruction lands in the
// merge block, where those value numbers name something else. It verified and ran — a capability
// call handed the ternary's string pointer as its *handle*. Rather than teach ~50 lowerings to
// spill, evaluate the argument list here exactly as the generic call below does (left to right,
// each spilled across the branch, all reloaded in the final block) and re-dispatch on a copy of the
// call whose arguments are those values. Every lowering then sees plain values, and an ordinary
// call's output is unchanged: this is the generic path's own spill, emitted one step earlier.
static int gen_call_preval(Node *node) {
  int argv[64], slot[64];
  Node *orig[64];
  int n = 0;
  int save = spill_top;
  for (Node *a = node->args; a; a = a->next) {
    if (n == 64)
      error_tok(node->tok, "codegen_ir: too many call arguments");
    orig[n] = a;
    argv[n] = gen_expr(a);
    slot[n] = spill(argv[n], pass_irty(a->ty));
    n++;
  }
  for (int i = 0; i < n; i++)
    argv[i] = reload(slot[i], pass_irty(orig[i]->ty));
  spill_top = save;
  Node pv[64];
  for (int i = 0; i < n; i++) {
    pv[i] = (Node){.kind = ND_PREVAL, .ty = orig[i]->ty, .tok = orig[i]->tok,
                   .lhs = orig[i], .val = argv[i]};
    pv[i].next = i + 1 < n ? &pv[i + 1] : NULL;
  }
  Node call = *node;
  call.args = n ? &pv[0] : NULL;
  return gen_expr(&call);
}

static int gen_expr(Node *node) {
  switch (node->kind) {
  case ND_PREVAL:
    return (int)node->val;
  case ND_NUM: {
    int r = nv++;
    if (is_flt(node->ty))
      cg("  v%d = %s.const %.17g\n", r, irty(node->ty), (double)node->fval);
    else
      cg("  v%d = %s.const %ld\n", r, irty(node->ty), (long)node->val);
    return r;
  }
  case ND_ADD:
    return binop(node, "add");
  case ND_SUB:
    return binop(node, "sub");
  case ND_MUL:
    return binop(node, "mul");
  case ND_DIV:
    return binop(node, is_flt(node->ty) ? "div" : node->ty->is_unsigned ? "div_u" : "div_s");
  case ND_MOD:
    return binop(node, node->ty->is_unsigned ? "rem_u" : "rem_s");
  case ND_BITAND:
    return binop(node, "and");
  case ND_BITOR:
    return binop(node, "or");
  case ND_BITXOR:
    return binop(node, "xor");
  case ND_SHL:
    return binop(node, "shl");
  case ND_SHR:
    return binop(node, node->lhs->ty->is_unsigned ? "shr_u" : "shr_s");
  case ND_EQ:
    return cmpop(node, "eq", false);
  case ND_NE:
    return cmpop(node, "ne", false);
  case ND_LT:
    return cmpop(node, "lt", true);
  case ND_LE:
    return cmpop(node, "le", true);
  case ND_NEG: {
    // Value numbers are allocated in the order their definitions are emitted: the text parser
    // numbers values by position, and `debug.var` / SSA locations name them by number.
    int a = gen_expr(node->lhs);
    char *p = irty(node->ty);
    if (is_flt(node->ty)) {
      int r = nv++;
      cg("  v%d = %s.neg v%d\n", r, p, a);
      return r;
    }
    // -x  ==  0 - x
    int z = nv++;
    cg("  v%d = %s.const 0\n", z, p);
    int r = nv++;
    cg("  v%d = %s.sub v%d v%d\n", r, p, z, a);
    return r;
  }
  case ND_NOT: {
    // !x  ==  (x == 0), result i32
    int a = gen_expr(node->lhs);
    Type *ot = node->lhs->ty;
    if (is_flt(ot)) {
      int z = nv++;
      cg("  v%d = %s.const 0\n", z, irty(ot));
      int r = nv++;
      cg("  v%d = %s.eq v%d v%d\n", r, irty(ot), a, z);
      return r;
    }
    int r = nv++;
    cg("  v%d = %s.eqz v%d\n", r, irty(ot), a);
    return r;
  }
  case ND_BITNOT: {
    // ~x  ==  x ^ -1
    int a = gen_expr(node->lhs);
    char *p = irty(node->ty);
    int m = nv++;
    cg("  v%d = %s.const -1\n", m, p);
    int r = nv++;
    cg("  v%d = %s.xor v%d v%d\n", r, p, a, m);
    return r;
  }
  case ND_CAST:
    return gen_cast(node);
  case ND_LOGAND:
    return gen_logand(node);
  case ND_LOGOR:
    return gen_logor(node);
  case ND_COND:
    return gen_cond(node);
  case ND_COMMA:
    gen_expr(node->lhs);
    return gen_expr(node->rhs);
  case ND_VAR:
    if (node->var->is_local && is_promoted(node->var))
      return curval[slot_of(node->var)]; // a promoted local is its current SSA value
    return gen_load(node->ty, gen_addr(node));
  case ND_DEREF:
    return gen_load(node->ty, gen_addr(node));
  case ND_MEMBER:
    return gen_load(node->ty, gen_addr(node));
  case ND_ADDR:
    return gen_addr(node->lhs);
  case ND_FUNCALL: {
    // A call is direct when the callee is a named function; otherwise it is an indirect
    // call through a function-pointer *value* (a funcref index, §3c).
    bool direct = node->lhs->kind == ND_VAR && node->lhs->var->is_function;
    if (direct) {
      for (Node *a = node->args; a; a = a->next)
        if (has_branch(a))
          return gen_call_preval(node); // #1667
    }
    // Intercept the stdio builtins (powerbox §3e) before treating it as a guest call.
    if (direct) {
      char *fname = node->lhs->var->name;
      if (fname) {
        // The stdio builtins (`write`/`read`/`exit`) apply only to a name that is *declared but not
        // defined* in this unit — a guest **definition** shadows the builtin (correct C: a real
        // function beats a compiler builtin). This is how a personality libc owns these names: a
        // guest `write(fd, buf, len)` that forwards (fd preserved) to a `call.import` bound to the
        // POSIX personality (PROCESS.md S15 (b)). A bare `extern write` (no body) still gets the
        // powerbox Stream builtin, so the existing fixed-powerbox programs are unchanged. The `__vm_*`
        // intrinsics below stay unconditional — they are reserved, never legitimately redefined.
        if (!node->lhs->var->is_definition) {
          if (!strcmp(fname, "write"))
            return gen_builtin_stream(node, STDOUT_SLOT, 1);
          if (!strcmp(fname, "read"))
            return gen_builtin_stream(node, STDIN_SLOT, 0);
          if (!strcmp(fname, "exit") || !strcmp(fname, "_exit"))
            return gen_builtin_exit(node);
          // `<setjmp.h>` (#795): the non-local jump. External-only, like the stdio builtins — a guest
          // definition would shadow them (though setjmp/longjmp can't be written in guest C: they need
          // the runtime op). `sigsetjmp`/`siglongjmp` share the lowering (mask ignored until #796).
          if (!strcmp(fname, "setjmp") || !strcmp(fname, "_setjmp") ||
              !strcmp(fname, "__setjmp") || !strcmp(fname, "sigsetjmp"))
            return gen_builtin_setjmp(node);
          if (!strcmp(fname, "longjmp") || !strcmp(fname, "_longjmp") ||
              !strcmp(fname, "siglongjmp"))
            return gen_builtin_longjmp(node);
        }
        if (!strcmp(fname, "__vm_map"))
          return gen_builtin_memory(node, 0, 3);
        if (!strcmp(fname, "__vm_map_any"))
          return gen_builtin_memory(node, 5, 3);
        if (!strcmp(fname, "__vm_unmap"))
          return gen_builtin_memory(node, 1, 2);
        if (!strcmp(fname, "__vm_protect"))
          return gen_builtin_memory(node, 2, 3);
        if (!strcmp(fname, "__vm_region_create"))
          return gen_builtin_region_create(node);
        if (!strcmp(fname, "__vm_region_map"))
          return gen_builtin_region_map(node);
        if (!strcmp(fname, "__vm_region_map_any"))
          return gen_builtin_region_map_any(node);
        if (!strcmp(fname, "__vm_region_unmap"))
          return gen_builtin_region_unmap(node);
        if (!strcmp(fname, "__vm_region_len"))
          return gen_builtin_region_len(node);
        if (!strcmp(fname, "__vm_region_page_size"))
          return gen_builtin_region_page_size(node);
        if (!strcmp(fname, "__vm_region_close"))
          return gen_builtin_region_close(node);
        if (!strcmp(fname, "__vm_post"))
          return gen_builtin_post(node);
        if (!strcmp(fname, "__vm_signal"))
          return gen_builtin_signal(node);
        if (!strcmp(fname, "__vm_page_size"))
          return gen_builtin_page_size(node);
        if (!strcmp(fname, "__vm_stream_write"))
          return gen_builtin_stream_raw(node, "stream_write");
        if (!strcmp(fname, "__vm_stream_read"))
          return gen_builtin_stream_raw(node, "stream_read");
        if (!strcmp(fname, "__vm_stream_write_err"))
          return gen_builtin_stream_raw(node, "stderr");
        if (!strcmp(fname, "__vm_resolve") || !strcmp(fname, "__vm_cap_resolve"))
          return gen_builtin_resolve(node);
        if (!strcmp(fname, "__vm_exec_module"))
          return gen_builtin_exec_module(node);
        if (!strcmp(fname, "__vm_instantiate_rec"))
          return gen_builtin_instantiator(node, 0, "__vm_instantiate_rec");
        if (!strcmp(fname, "__vm_instantiate_join"))
          return gen_builtin_join(node);
        if (!strcmp(fname, "__vm_budget_read"))
          return gen_builtin_cap_call(node, 10, 1, 1, "__vm_budget_read");
        if (!strcmp(fname, "__vm_budget_close"))
          return gen_builtin_cap_call(node, 10, 3, 0, "__vm_budget_close");
        if (!strcmp(fname, "__vm_module_window"))
          return gen_builtin_cap_call(node, 8, 0, 0, "__vm_module_window");
        if (!strcmp(fname, "__vm_module_unbound"))
          return gen_builtin_cap_call(node, 8, 1, 4, "__vm_module_unbound");
        if (!strcmp(fname, "__vm_pipe"))
          return gen_builtin_pipe(node);
        if (!strcmp(fname, "__vm_close"))
          return gen_builtin_close(node);
        if (!strcmp(fname, "__vm_read"))
          return gen_builtin_stream_handle(node, 0, "__vm_read");
        if (!strcmp(fname, "__vm_write"))
          return gen_builtin_stream_handle(node, 1, "__vm_write");
        if (!strcmp(fname, "__vm_fs"))
          return gen_builtin_fs(node);
        if (!strcmp(fname, "__vm_fiber_new"))
          return gen_builtin_fiber_new(node);
        if (!strcmp(fname, "__vm_fiber_resume"))
          return gen_builtin_fiber_resume(node);
        if (!strcmp(fname, "__vm_fiber_suspend"))
          return gen_builtin_fiber_suspend(node);
        if (!strcmp(fname, "__vm_thread_spawn"))
          return gen_builtin_thread_spawn(node);
        if (!strcmp(fname, "__vm_thread_join"))
          return gen_builtin_thread_join(node);
        if (!strcmp(fname, "__vm_tls_size"))
          return gen_builtin_tls_size(node);
        if (!strcmp(fname, "__vm_tls_template"))
          return gen_builtin_tls_template(node);
        if (!strcmp(fname, "__vm_vcpu_tls_set"))
          return gen_builtin_vcpu_tls_set(node);
        if (!strcmp(fname, "__vm_atomic_add"))
          return gen_builtin_atomic_add(node);
        if (!strcmp(fname, "__vm_atomic_load"))
          return gen_builtin_atomic_load(node);
        if (!strcmp(fname, "__vm_atomic_store"))
          return gen_builtin_atomic_store(node);
        if (!strcmp(fname, "__vm_atomic_load32"))
          return gen_builtin_atomic_load32(node);
        if (!strcmp(fname, "__vm_atomic_store32"))
          return gen_builtin_atomic_store32(node);
        if (!strcmp(fname, "__vm_atomic_add32"))
          return gen_builtin_atomic_add32(node);
        if (!strcmp(fname, "__vm_atomic_cas32"))
          return gen_builtin_atomic_cas32(node);
        if (!strcmp(fname, "__vm_wait32"))
          return gen_builtin_wait32(node);
        if (!strcmp(fname, "__vm_notify"))
          return gen_builtin_notify(node);
        if (!strcmp(fname, "__vm_blocking_handle"))
          return gen_builtin_blocking_handle(node);
        if (!strcmp(fname, "__vm_cap"))
          return gen_builtin_cap(node);
        if (!strcmp(fname, "__vm_cap_count"))
          return gen_builtin_cap_count(node);
        if (!strcmp(fname, "__vm_cap_at"))
          return gen_builtin_cap_at(node);
        if (!strcmp(fname, "__vm_jit_compile"))
          return gen_builtin_jit_compile(node);
        if (!strcmp(fname, "__vm_jit_compile_linked"))
          return gen_builtin_jit4(node, "vm_jit_compile_linked");
        if (!strcmp(fname, "__vm_jit_unit_info"))
          return gen_builtin_jit4(node, "vm_jit_unit_info");
        if (!strcmp(fname, "__vm_jit_invoke2"))
          return gen_builtin_jit_invoke2(node);
        if (!strcmp(fname, "__vm_jit_release"))
          return gen_builtin_jit_release(node);
        if (!strcmp(fname, "__vm_jit_install"))
          return gen_builtin_jit_install(node);
        if (!strcmp(fname, "__vm_jit_uninstall"))
          return gen_builtin_jit_uninstall(node);
        // SSE `_ps` intrinsics (xmmintrin.h) — reserved names, lowered to f32x4/v128 ops.
        if (!strcmp(fname, "_mm_add_ps"))
          return gen_builtin_mm_binop(node, "add");
        if (!strcmp(fname, "_mm_sub_ps"))
          return gen_builtin_mm_binop(node, "sub");
        if (!strcmp(fname, "_mm_mul_ps"))
          return gen_builtin_mm_binop(node, "mul");
        if (!strcmp(fname, "_mm_min_ps"))
          return gen_builtin_mm_binop(node, "pmin");
        if (!strcmp(fname, "_mm_max_ps"))
          return gen_builtin_mm_binop(node, "pmax");
        if (!strcmp(fname, "_mm_set1_ps"))
          return gen_builtin_mm_set1_ps(node);
        if (!strcmp(fname, "_mm_setzero_ps"))
          return gen_builtin_mm_setzero_ps(node);
        if (!strcmp(fname, "_mm_set_ps"))
          return gen_builtin_mm_set_ps(node);
        if (!strcmp(fname, "_mm_load_ps") || !strcmp(fname, "_mm_loadu_ps"))
          return gen_builtin_mm_load_ps(node);
        if (!strcmp(fname, "_mm_store_ps") || !strcmp(fname, "_mm_storeu_ps"))
          return gen_builtin_mm_store_ps(node);
        // §7 generic capability import: any *other* direct call to an undefined extern (no body,
        // not a recognized builtin above) is a named host capability — lower it to `call.import`
        // with arg0 as the handle. The host resolves the name at load (fail-closed if unknown), so
        // a new capability needs no frontend change. (Defined functions fall through to `call`.)
        //
        // In `--emit-object` mode this is different: an undefined extern is a **cross-TU function**,
        // not a capability. Fall through to the normal call path, which emits a `call.sym "name"`
        // function-symbol import (see the emission below) for `temen_ir::link` to resolve to a direct
        // call against the defining unit. The intercepted builtins above (`write`/`read`/`exit`,
        // `__vm_*`) still win in both modes — a personality that needs a raw capability reaches it
        // through those, exactly as it does today.
        //
        // #1524: unless the declaration said so. The two lowerings are *both* `call.sym` and both
        // intern as `ImportShape::Func`, differing only in the argument list — capability: the
        // handle operand plus the op's args; function-symbol: a placeholder handle plus the C list
        // led by the data stack pointer. Nothing downstream can recover which was meant, so if a
        // retained function-symbol import's name happens to be a powerbox row the host binds it as
        // a capability and dispatches with every argument shifted by one. `temen_cap` is how object
        // -mode C says "this extern is a capability", making the `<temen.h>` §7 late-binding pattern
        // work in both modes instead of only whole-program.
        // #2973: Universal B grouped interface op call (`__temen_op__<tag>__<op>`). Works in
        // both whole-program and `--emit-object` mode without requiring `TEMEN_CAP`.
        if (!node->lhs->var->is_definition && !strncmp(fname, "__temen_op__", 12)) {
          IrIface *iface = NULL;
          IrIfaceOp *iop = NULL;
          if (!lookup_iface_op(fname, &iface, &iop))
            error_tok(node->tok, "codegen_ir: `%s` names no op of any interface descriptor", fname);
          return gen_builtin_iface_op(node, iface, iop);
        }
        if (!node->lhs->var->is_definition &&
            (!opt_emit_object || node->lhs->var->is_temen_cap))
          return gen_builtin_import(node);
      }
    }
    // Evaluate the arguments (already cast to parameter types / default-promoted by the
    // parser). Keep their types too, for marshalling variadic args. If any argument — or,
    // for an indirect call, the callee expression — opens a block, spill each live value
    // across the rest so they all land in the final block.
    int argv[64];
    Type *argt[64];
    int n = 0;
    bool argbranch = false;
    if (!direct)
      argbranch |= has_branch(node->lhs);
    for (Node *a = node->args; a; a = a->next)
      argbranch |= has_branch(a);
    int spillsave = spill_top;
    // The indirect callee (a funcref) is evaluated first and kept live across the args.
    int fnval = 0, fnslot = 0;
    if (!direct) {
      fnval = gen_expr(node->lhs);
      if (argbranch)
        fnslot = spill(fnval, "i64");
    }
    int spillslot[64];
    for (Node *a = node->args; a; a = a->next) {
      if (n == 64)
        error_tok(node->tok, "codegen_ir: too many call arguments");
      argt[n] = a->ty;
      argv[n] = gen_expr(a); // a by-value aggregate yields its address (passed by pointer)
      if (argbranch)
        spillslot[n] = spill(argv[n], pass_irty(a->ty));
      n++;
    }
    if (argbranch) {
      if (!direct)
        fnval = reload(fnslot, "i64");
      for (int i = 0; i < n; i++)
        argv[i] = reload(spillslot[i], pass_irty(argt[i]));
      spill_top = spillsave;
    }

    // A direct call to a function this unit defines takes the definition's signature, which a call
    // parsed under an earlier unprototyped declaration (`f();`) did not see (#2163).
    Type *fty = direct && node->lhs->var->is_definition ? node->lhs->var->ty : node->func_ty;
    bool variadic = fty && fty->is_variadic;
    int nfixed = n;
    int vbuf = 0; // the marshalled-varargs buffer pointer (passed as the trailing arg)
    int extra = 0;
    if (variadic) {
      nfixed = 0;
      for (Type *pt = fty->params; pt; pt = pt->next)
        nfixed++;
      int nva = n - nfixed;
      // Marshal the variadic args into a buffer just above our frame (and below the
      // callee's): one promoted 8-byte slot each (§3d).
      int fc = nv++;
      cg("  v%d = i64.const %d\n", fc, cur_frame);
      vbuf = nv++;
      cg("  v%d = i64.add " SP " v%d\n", vbuf, fc);
      for (int j = 0; j < nva; j++) {
        int v = argv[nfixed + j];
        Type *t = argt[nfixed + j];
        int addr = vbuf;
        if (j > 0) {
          int o2 = nv++;
          cg("  v%d = i64.const %d\n", o2, j * 8);
          addr = nv++;
          cg("  v%d = i64.add v%d v%d\n", addr, vbuf, o2);
        }
        if (is_flt(t)) {
          if (!is64(t)) { // promote float -> double (defensive; parser usually did)
            int p = nv++;
            cg("  v%d = f64.promote_f32 v%d\n", p, v);
            v = p;
          }
          cg("  f64.store v%d v%d\n", addr, v);
        } else if (is64(t)) {
          cg("  i64.store v%d v%d\n", addr, v);
        } else {
          cg("  i32.store v%d v%d\n", addr, v);
        }
      }
      extra = align_to(nva * 8, 16); // the callee frame sits above the buffer
    }

    // The callee gets a fresh frame above ours (and above any varargs buffer).
    int fs = nv++;
    cg("  v%d = i64.const %d\n", fs, cur_frame + extra);
    int csp = nv++;
    cg("  v%d = i64.add " SP " v%d\n", csp, fs);

    bool is_void = node->ty->kind == TY_VOID;
    // A struct/union return uses the §3d sret ABI: the caller passes the address of its
    // return buffer as a hidden first argument (right after the data-SP), the callee writes
    // the result through it, and the IR call yields no value.
    bool agg_ret = is_agg(node->ty);
    // For an indirect call, wrap the 8-byte funcref down to the i32 table index, and (for a
    // struct return) materialize the sret buffer address — both *before* allocating the
    // result index, so block-local value numbering stays monotonic (operands precede it).
    int idx32 = -1;
    if (!direct) {
      idx32 = nv++;
      cg("  v%d = i32.wrap_i64 v%d\n", idx32, fnval);
    }
    // A direct call to a declared-but-undefined function is a cross-TU **function-symbol import**
    // (only reached under `--emit-object` — the gate above returns to `gen_builtin_import`
    // otherwise). It lowers to `call.sym "name"` with the callee's real signature; the linker's
    // `Resolved::Func` drops this placeholder handle and rewrites it to a direct `call`. Materialize
    // the (unused) handle before the result index so block-local value numbering stays monotonic.
    bool fn_import = direct && !node->lhs->var->is_definition;
    int imp_handle = -1;
    if (fn_import) {
      imp_handle = nv++;
      cg("  v%d = i32.const 0\n", imp_handle);
    }
    int sret_addr = 0;
    if (agg_ret) {
      int so = nv++;
      cg("  v%d = i64.const %d\n", so, node->ret_buffer->offset);
      sret_addr = nv++;
      cg("  v%d = i64.add " SP " v%d\n", sret_addr, so); // buffer in the caller frame
    }
    bool ir_void = is_void || agg_ret; // a struct-returning call is void at the IR level
    int r = ir_void ? 0 : nv++;
    if (fn_import) {
      // Cross-unit function-symbol import: `call.sym "name" (SIG) -> (RET) <handle> (args)`. SIG is
      // the callee's static signature, built exactly as the indirect path builds it (leading
      // data-SP i64, optional sret pointer, params, optional varargs pointer) so it matches the
      // definition emitted in the other unit. The linker binds "name" to that unit's export.
      const char *name = node->lhs->var->name;
      if (ir_void)
        cg("  call.sym \"%s\" (i64", name);
      else
        cg("  v%d = call.sym \"%s\" (i64", r, name);
      if (agg_ret)
        cg(", i64"); // the hidden sret pointer
      for (Type *pt = node->func_ty->params; pt; pt = pt->next)
        cg(", %s", pass_irty(pt));
      if (variadic)
        cg(", i64"); // the hidden varargs-buffer pointer
      cg(") -> (%s) v%d (v%d", ir_void ? "" : irty(node->ty), imp_handle, csp);
    } else if (direct) {
      int idx = func_index(node->lhs->var);
      if (ir_void)
        cg("  call %d (v%d", idx, csp);
      else
        cg("  v%d = call %d (v%d", r, idx, csp);
    } else {
      // Indirect dispatch through the function table (§3c): call with the callee's static
      // signature, which must match the target's exactly — leading data-SP i64, then the
      // hidden sret pointer (struct return), the params, and the trailing varargs pointer —
      // or the runtime type-id check traps (a forged or mismatched index is inert).
      if (ir_void)
        cg("  call.dyn (i64");
      else
        cg("  v%d = call.dyn (i64", r);
      if (agg_ret)
        cg(", i64"); // the hidden sret pointer
      for (Type *pt = node->func_ty->params; pt; pt = pt->next)
        cg(", %s", pass_irty(pt));
      if (variadic)
        cg(", i64"); // the hidden varargs-buffer pointer
      cg(") -> (%s) v%d(v%d", ir_void ? "" : irty(node->ty), idx32, csp);
    }
    if (agg_ret)
      cg(", v%d", sret_addr); // the hidden sret arg, right after the data-SP
    for (int i = 0; i < nfixed; i++)
      cg(", v%d", argv[i]);
    if (variadic)
      cg(", v%d", vbuf); // the hidden varargs-buffer pointer
    cg(")\n");
    // The call's value: a struct return is the sret buffer address; a void call's result is
    // discarded; otherwise the IR result.
    return agg_ret ? sret_addr : r;
  }
  case ND_ASSIGN: {
    // Assigning a promoted local just rebinds its current SSA value — no store. The rhs
    // was cast to the lhs type by the parser, so its IR type already matches the slot.
    if (node->lhs->kind == ND_VAR && node->lhs->var->is_local &&
        is_promoted(node->lhs->var)) {
      int val = gen_expr(node->rhs);
      set_curval(slot_of(node->lhs->var), val);
      return val;
    }
    // Whole-struct/union assignment is a byte copy (§3d D39): the rhs yields its address.
    if (is_agg(node->ty)) {
      int dst = gen_addr(node->lhs);
      int src;
      if (has_branch(node->rhs)) {
        int save = spill_top;
        int idx = spill(dst, "i64");
        src = gen_expr(node->rhs);
        dst = reload(idx, "i64");
        spill_top = save;
      } else {
        src = gen_expr(node->rhs);
      }
      gen_memcpy(dst, src, node->ty->size);
      return dst; // the assignment's value is the aggregate, used by address
    }
    int addr = gen_addr(node->lhs);
    int val;
    if (has_branch(node->rhs)) {
      int save = spill_top;
      int idx = spill(addr, "i64");
      val = gen_expr(node->rhs);
      addr = reload(idx, "i64");
      spill_top = save;
    } else {
      val = gen_expr(node->rhs);
    }
    gen_store(node->lhs->ty, addr, val);
    return val; // an assignment is an expression yielding the stored value
  }
  case ND_NULL_EXPR: {
    // "Do nothing" (e.g. a non-VLA size computation). Materialize a harmless value so
    // the (always-discarded) result index is still valid.
    int r = nv++;
    cg("  v%d = i32.const 0\n", r);
    return r;
  }
  case ND_MEMZERO: {
    // A promoted local is zero-initialized by binding it to a typed zero (no store).
    if (node->var->is_local && is_promoted(node->var)) {
      int s = slot_of(node->var);
      int z = nv++;
      cg("  v%d = %s.const 0\n", z, promo_ty[s]);
      curval[s] = z;
      return z;
    }
    // Zero-initialize the local's whole frame region (§3d data stack). ND_MEMZERO is only
    // emitted for stack locals, so the address is sp-relative: sp + (offset + i).
    int sz = node->var->ty->size;
    int base = node->var->offset;
    for (int i = 0; i < sz;) {
      int off = nv++;
      cg("  v%d = i64.const %d\n", off, base + i);
      int a = nv++;
      cg("  v%d = i64.add " SP " v%d\n", a, off);
      int z = nv++;
      if (sz - i >= 8) {
        cg("  v%d = i64.const 0\n  i64.store v%d v%d\n", z, a, z);
        i += 8;
      } else if (sz - i >= 4) {
        cg("  v%d = i32.const 0\n  i32.store v%d v%d\n", z, a, z);
        i += 4;
      } else if (sz - i >= 2) {
        cg("  v%d = i32.const 0\n  i32.store16 v%d v%d\n", z, a, z);
        i += 2;
      } else {
        cg("  v%d = i32.const 0\n  i32.store8 v%d v%d\n", z, a, z);
        i += 1;
      }
    }
    int r = nv++;
    cg("  v%d = i32.const 0\n", r); // discarded result
    return r;
  }
  default:
    error_tok(node->tok, "codegen_ir: unsupported expression (kind=%d)", node->kind);
  }
}

static void gen_stmt(Node *node);

// `if (cond) then [else els]` → a diamond of param-free blocks (state is in memory).
static void gen_if(Node *node) {
  int c = gen_truth(node->cond); // normalize to an i32 0/1 br_if condition
  int t = nb++, e = nb++, end = nb++;
  cg("  br_if v%d %d(" SP "%s) %d(" SP "%s)\n", c, t, cvals(), e, cvals());
  term = true;

  open_block(t);
  gen_stmt(node->then);
  if (!term)
    cg("  br %d(" SP "%s)\n", end, cvals());

  open_block(e);
  if (node->els)
    gen_stmt(node->els);
  if (!term)
    cg("  br %d(" SP "%s)\n", end, cvals());

  open_block(end);
}

// `for (init; cond; inc) body` (and `while`, with init/inc absent): cond/body/cont/end
// blocks with a back-edge. `continue` targets the `cont` block (which runs `inc` then
// re-tests `cond`); `break` targets `end`.
static void gen_for(Node *node) {
  if (node->init)
    gen_stmt(node->init);
  int cond = nb++, body = nb++, cont = nb++, end = nb++;
  cg("  br %d(" SP "%s)\n", cond, cvals());
  term = true;

  // The condition and the increment are expressions, not statements, so `gen_stmt` gives them no
  // line; without one each iteration's test and step are unmapped and a line step from the body
  // runs straight back into it, through the whole loop. Give each its own expression's line.
  open_block(cond);
  if (node->cond) {
    dbg_loc(node->cond->tok);
    int c = gen_truth(node->cond); // normalize to an i32 0/1 br_if condition
    // Emit the test INVERTED so the body is the fall-through (else) edge and the loop exit is the
    // taken (then) edge. temen-jit lowers a `br_if`'s second target as the fall-through, so putting
    // the body there costs one taken branch per iteration (the back-edge) instead of two (a taken
    // branch into the body *plus* the back-edge). Pure layout win — ~2x on a tight data-stack loop
    // (the `locals_c` bench) — and it mirrors what temen-wasm emits for `br_if $done`. This is the
    // test-at-top form (`for`/`while`); `do/while` already tests on the back-edge, so it's untouched.
    int nc = nv++;
    cg("  v%d = i32.eqz v%d\n", nc, c);
    cg("  br_if v%d %d(" SP "%s) %d(" SP "%s)\n", nc, end, cvals(), body, cvals());
  } else {
    cg("  br %d(" SP "%s)\n", body, cvals()); // `for(;;)` — unconditional
  }
  term = true;

  open_block(body);
  loopstk[loopsp++] = (struct LoopCtx){node->brk_label, end, node->cont_label, cont};
  gen_stmt(node->then);
  loopsp--;
  if (!term)
    cg("  br %d(" SP "%s)\n", cont, cvals());

  open_block(cont);
  if (node->inc) {
    dbg_loc(node->inc->tok);
    gen_expr(node->inc);
  }
  cg("  br %d(" SP "%s)\n", cond, cvals());

  open_block(end);
}

// `do body while (cond)`: body runs once, then `cont` re-tests. `break` → end.
static void gen_do(Node *node) {
  int body = nb++, cont = nb++, end = nb++;
  cg("  br %d(" SP "%s)\n", body, cvals());
  term = true;

  open_block(body);
  loopstk[loopsp++] = (struct LoopCtx){node->brk_label, end, node->cont_label, cont};
  gen_stmt(node->then);
  loopsp--;
  if (!term)
    cg("  br %d(" SP "%s)\n", cont, cvals());

  open_block(cont);
  dbg_loc(node->cond->tok); // an expression: no line from `gen_stmt` (see `gen_for`)
  int c = gen_truth(node->cond); // normalize to an i32 0/1 br_if condition
  cg("  br_if v%d %d(" SP "%s) %d(" SP "%s)\n", c, body, cvals(), end,
          cvals());

  open_block(end);
}

// `switch (cond) { case ...: ... }` — a dispatch chain that threads the switch value
// through `(sp, val)` compare blocks (values can't otherwise cross blocks), branching to
// each case's block; the body's ND_CASE labels open those blocks and fall through.
static void gen_switch(Node *node) {
  int v = gen_expr(node->cond);
  char *p = irty(node->cond->ty);

  for (Node *c = node->case_next; c; c = c->case_next) {
    case_node[ncase] = c;
    case_blk[ncase++] = nb++;
  }
  int end = nb++;
  int defblk = node->default_case ? nb++ : end;
  if (node->default_case) {
    case_node[ncase] = node->default_case;
    case_blk[ncase++] = defblk;
  }

  // Dispatch: each compare block carries (sp, <promoted locals>, val) and forwards the
  // value (at index MERGE_VAL, after the promoted locals) to the next compare block.
  int check = nb++;
  cg("  br %d(" SP "%s, v%d)\n", check, cvals(), v);
  term = true;
  for (Node *c = node->case_next; c; c = c->case_next) {
    open_merge(check, p);
    int val = MERGE_VAL;
    int next = nb++;
    int hit = nv++;
    if (c->begin == c->end) {
      int k = nv++;
      cg("  v%d = %s.const %ld\n", k, p, c->begin);
      cg("  v%d = %s.eq v%d v%d\n", hit, p, val, k);
    } else {
      // [GNU] case range begin..end: (val - begin) <=u (end - begin)
      int kb = nv++;
      cg("  v%d = %s.const %ld\n", kb, p, c->begin);
      int d = nv++;
      cg("  v%d = %s.sub v%d v%d\n", d, p, val, kb);
      int kr = nv++;
      cg("  v%d = %s.const %ld\n", kr, p, c->end - c->begin);
      cg("  v%d = %s.le_u v%d v%d\n", hit, p, d, kr);
    }
    cg("  br_if v%d %d(" SP "%s) %d(" SP "%s, v%d)\n", hit,
            case_block_of(c), cvals(), next, cvals(), val);
    check = next;
  }
  // No case matched → default (or break past the switch).
  open_merge(check, p);
  cg("  br %d(" SP "%s)\n", defblk, cvals());
  term = true;

  // The body: ND_CASE labels open their blocks; `break` (cont_label NULL so `continue`
  // passes through to an enclosing loop) targets `end`.
  loopstk[loopsp++] = (struct LoopCtx){node->brk_label, end, NULL, -1};
  gen_stmt(node->then);
  loopsp--;
  if (!term)
    cg("  br %d(" SP "%s)\n", end, cvals());
  open_block(end);
}

static void gen_stmt(Node *node) {
  // Record this statement's source line at the current (block, inst) for `debug.loc` (W4). A
  // compound block has no line of its own; its children record theirs.
  if (node->kind != ND_BLOCK)
    dbg_loc(node->tok);
  switch (node->kind) {
  case ND_BLOCK:
    for (Node *n = node->body; n; n = n->next) {
      // Drop dead code after a terminator — but a `case`/`default` or a `goto` label
      // reopens a reachable block, so it is always emitted.
      if (term && n->kind != ND_CASE && n->kind != ND_LABEL)
        continue;
      gen_stmt(n);
    }
    return;
  case ND_SWITCH:
    gen_switch(node);
    return;
  case ND_CASE: {
    // A case/default label: fall-through from the previous case branches in here.
    int blk = case_block_of(node);
    if (!term)
      cg("  br %d(" SP "%s)\n", blk, cvals());
    open_block(blk);
    gen_stmt(node->lhs);
    return;
  }
  case ND_EXPR_STMT:
    gen_expr(node->lhs); // value discarded
    return;
  case ND_IF:
    gen_if(node);
    return;
  case ND_FOR:
    gen_for(node);
    return;
  case ND_DO:
    gen_do(node);
    return;
  case ND_LABEL: {
    // A C label: its block is a `goto`/fall-through target. Fall into it from the
    // preceding statement (if reachable), open it, then emit the labelled statement.
    int blk = label_block_of(node->unique_label);
    if (!term)
      cg("  br %d(" SP "%s)\n", blk, cvals());
    open_block(blk);
    gen_stmt(node->lhs);
    return;
  }
  case ND_GOTO: {
    // break/continue: branch to the matching enclosing loop's break/continue block.
    for (int i = loopsp - 1; i >= 0; i--) {
      if (node->unique_label && loopstk[i].brk_label &&
          !strcmp(node->unique_label, loopstk[i].brk_label)) {
        cg("  br %d(" SP "%s)\n", loopstk[i].brk_blk, cvals());
        term = true;
        return;
      }
      if (node->unique_label && loopstk[i].cont_label &&
          !strcmp(node->unique_label, loopstk[i].cont_label)) {
        cg("  br %d(" SP "%s)\n", loopstk[i].cont_blk, cvals());
        term = true;
        return;
      }
    }
    // A general `goto`: branch to its target label's block (allocated on first reference,
    // so forward gotos resolve). The data-SP + promoted locals thread through as args.
    cg("  br %d(" SP "%s)\n", label_block_of(node->unique_label), cvals());
    term = true;
    return;
  }
  case ND_RETURN:
    if (node->lhs && is_agg(node->lhs->ty)) {
      // struct/union return: copy the result into the caller's sret buffer (§3d), then
      // return no value (the IR function is `-> ()`). Reload the sret pointer from its frame
      // slot — `sret_param` is only valid in the entry block, but a return can be in any.
      int src = gen_expr(node->lhs); // an aggregate yields its address (by_address)
      int so = nv++;
      cg("  v%d = i64.const %d\n", so, sret_slot);
      int sa = nv++;
      cg("  v%d = i64.add " SP " v%d\n", sa, so);
      int sret = nv++;
      cg("  v%d = i64.load v%d\n", sret, sa);
      gen_memcpy(sret, src, node->lhs->ty->size);
      cg("  return\n");
    } else if (node->lhs) {
      int v = gen_expr(node->lhs);
      cg("  return v%d\n", v);
    } else {
      cg("  return\n");
    }
    term = true;
    return;
  default:
    error_tok(node->tok, "codegen_ir: unsupported statement (kind=%d)", node->kind);
  }
}

// The set of locals whose address is taken (so they cannot be promoted), collected per
// function by `scan` below.
static Obj *ataken[4096];
static int n_ataken;
static void mark_ataken(Obj *v) {
  for (int i = 0; i < n_ataken; i++)
    if (ataken[i] == v)
      return;
  if (n_ataken < 4096)
    ataken[n_ataken++] = v;
}
static bool is_ataken(Obj *v) {
  for (int i = 0; i < n_ataken; i++)
    if (ataken[i] == v)
      return true;
  return false;
}

// Walk the AST and mark every local whose address is taken with `&`. Anything reachable
// only through an address (e.g. `&a[i]` reads `i` but takes the array's address) is found
// by the recursion. `&local` is the only way a *scalar* local's address escapes here.
static void scan(Node *n) {
  if (!n)
    return;
  if (n->kind == ND_ADDR && n->lhs && n->lhs->kind == ND_VAR && n->lhs->var->is_local)
    mark_ataken(n->lhs->var);
  scan(n->lhs);
  scan(n->rhs);
  scan(n->cond);
  scan(n->then);
  scan(n->els);
  scan(n->init);
  scan(n->inc);
  for (Node *b = n->body; b; b = b->next)
    scan(b);
  for (Node *a = n->args; a; a = a->next)
    scan(a);
}

// True for chibicc's synthetic unnamed locals (e.g. the `tmp = &A` temporary it injects
// for compound assignment); they have an empty name, which a real C variable never has.
static bool is_synthetic(Obj *v) { return v->is_local && v->name && v->name[0] == '\0'; }

// Within `n`, repoint any `*tmp` (DEREF of the synthetic pointer `tmp`) to the lvalue `A`.
static void repoint_deref(Node *n, Obj *tmp, Node *a) {
  if (!n)
    return;
  if (n->lhs && n->lhs->kind == ND_DEREF && n->lhs->lhs->kind == ND_VAR &&
      n->lhs->lhs->var == tmp)
    n->lhs = a;
  else
    repoint_deref(n->lhs, tmp, a);
  if (n->rhs && n->rhs->kind == ND_DEREF && n->rhs->lhs->kind == ND_VAR &&
      n->rhs->lhs->var == tmp)
    n->rhs = a;
  else
    repoint_deref(n->rhs, tmp, a);
}

// chibicc lowers `A op= B` (and `A++`/`A--`) to `tmp = &A, *tmp = *tmp op B`, taking the
// address of A so it is evaluated once. That `&A` would block promotion of A. When A is a
// plain variable its address has no side effects, so we undo the desugaring back to the
// direct `A = A op B` (no address taken) — letting loop counters and accumulators promote.
// Other lvalues (`a[i] += …`, `s.f += …`, `*p += …`) keep chibicc's form unchanged.
static Node *undo_compound(Node *n) {
  if (n->kind != ND_COMMA)
    return n;
  Node *e1 = n->lhs, *e2 = n->rhs;
  if (e1->kind != ND_ASSIGN || e1->lhs->kind != ND_VAR || !is_synthetic(e1->lhs->var))
    return n;
  // chibicc assigns `tmp = (T*)&A`, so peel the pointer cast off the `&A`.
  Node *addr = e1->rhs;
  while (addr->kind == ND_CAST)
    addr = addr->lhs;
  if (addr->kind != ND_ADDR)
    return n;
  Node *a = addr->lhs;   // the lvalue whose address was taken
  if (a->kind != ND_VAR) // only plain variables have a side-effect-free address
    return n;
  Obj *tmp = e1->lhs->var;
  if (e2->kind != ND_ASSIGN || e2->lhs->kind != ND_DEREF ||
      e2->lhs->lhs->kind != ND_VAR || e2->lhs->lhs->var != tmp)
    return n;
  // Rewrite `*tmp = *tmp op B` into `A = A op B`, reusing the existing nodes.
  e2->lhs = a;                    // assignment target: A
  repoint_deref(e2->rhs, tmp, a); // the `*tmp` operand(s) inside the op: A
  e2->next = n->next;             // preserve list position
  return e2;
}

// Run `undo_compound` over the whole tree (children first, so nested compounds collapse
// before their parents), rewriting each child slot in place.
static void rewrite(Node **pp) {
  Node *n = *pp;
  if (!n)
    return;
  rewrite(&n->lhs);
  rewrite(&n->rhs);
  rewrite(&n->cond);
  rewrite(&n->then);
  rewrite(&n->els);
  rewrite(&n->init);
  rewrite(&n->inc);
  for (Node **b = &n->body; *b; b = &(*b)->next)
    rewrite(b);
  for (Node **a = &n->args; *a; a = &(*a)->next)
    rewrite(a);
  *pp = undo_compound(n);
}

// Classify and lay out a function's locals (DESIGN §3d). First un-desugar compound
// assignment and find address-taken locals; then give each promotable scalar local an SSA
// slot (recorded as a negative `offset` sentinel) and each remaining local a frame-relative
// memory offset, with the spill scratch region reserved at the top of the frame.
static void prepare_func(Obj *fn) {
  if (!fn->is_definition)
    return;
  rewrite(&fn->body);
  n_ataken = 0;
  scan(fn->body);

  int slot = 0, off = 0;
  for (Obj *v = fn->locals; v; v = v->next) {
    // Promotion is independent of `-g`: a never-address-taken full-width scalar becomes an SSA
    // value in both the optimized and debug builds. `-g` no longer forces `-Og` — instead it emits
    // a location list (`ssalist`, S2) so the promoted scalar is debuggable *as optimized*, the
    // value-location-list tier of the W6/§19 trade (the interpreter resolves it per pc). A memory
    // local still emits `debug.var ... win <off>`.
    bool promote = promotable_ty(v->ty) && !is_ataken(v) && !is_synthetic(v) &&
                   v != fn->va_area && v != fn->alloca_bottom && slot < MAXPROMO;
    if (promote) {
      v->offset = -(slot + 1); // sentinel: a promoted local has no frame slot
      slot++;
    } else {
      off = align_to(off, v->align);
      v->offset = off;
      off += v->ty->size;
    }
  }
  // Reserve, just below the spill scratch, a hidden 8-byte slot (16-padded) for the sret
  // pointer of a struct/union-returning function — so a `return <aggregate>` from any block
  // can reload it. Then the spill scratch region at the top of the frame (see SCRATCH_BYTES).
  off = align_to(off, 16);
  if (is_agg(fn->ty->return_ty))
    off += 16;
  off += SCRATCH_BYTES;
  fn->stack_size = align_to(off, 16);
}

static void gen_func(Obj *fn) {
  if (!fn->is_definition)
    return;

  cur_func_idx = func_index(fn); // debug.loc rows are keyed by this function's module index (W4)
  nb = 0;
  nlabel = 0;
  cur_frame = fn->stack_size;
  cur_scratch = fn->stack_size - SCRATCH_BYTES; // scratch sits at the top of the frame
  spill_top = 0;
  Type *ret = fn->ty->return_ty;
  bool variadic = fn->ty->is_variadic;

  // Rebuild the promoted-slot tables from the offset sentinels set by prepare_func.
  npromo = 0;
  for (Obj *v = fn->locals; v; v = v->next)
    if (is_promoted(v)) {
      int s = slot_of(v);
      promo_ty[s] = irty(v->ty);
      if (s + 1 > npromo)
        npromo = s + 1;
    }

  // Signature: `func (i64 sp [, i64 sret], <param tys> [, i64 va_ptr]) -> (<ret ty>)`. v0
  // is the data-SP; a struct/union-returning function takes a hidden sret pointer right
  // after it and returns `()` (§3d D39); a variadic function takes a trailing pointer to
  // the marshalled args (§3d). A by-value aggregate parameter is passed by pointer (i64).
  cg("func (i64");
  if (is_agg(ret))
    cg(", i64"); // the hidden sret pointer
  for (Obj *p = guest_params(fn); p; p = p->next)
    cg(", %s", pass_irty(p->ty));
  if (variadic)
    cg(", i64");
  if (ret->kind == TY_VOID || is_agg(ret))
    cg(") -> () {\n");
  else
    cg(") -> (%s) {\n", irty(ret));

  // Entry block: params are `sp` (v0), [the sret pointer], the C params, then the va ptr.
  cur_block = 0;
  cg("block %d (" SP ": i64", nb++);
  int np = 1;
  sret_param = -1;
  sret_slot = -1;
  if (is_agg(ret)) {
    sret_param = np;
    sret_slot = fn->stack_size - SCRATCH_BYTES - 16; // the slot reserved by prepare_func
    cg(", v%d: i64", np++);
  }
  for (Obj *p = guest_params(fn); p; p = p->next)
    cg(", v%d: %s", np++, pass_irty(p->ty));
  int va_param = np;
  if (variadic)
    cg(", v%d: i64", np++);
  cg(") {\n");
  nv = np;
  term = false;
  cur_block = 0; // the entry block (open_block isn't used for it — it has the param signature)
  cur_inst = 0;  // so debug.loc (W4) keys off it as the param-prologue instructions are emitted
  // Each C parameter: a promoted param's current value *is* its incoming SSA value (no
  // store); a memory param is spilled to its frame slot (an aggregate param is a pointer
  // to the caller's value, so the callee copies it into its own frame — by-value, §3d).
  bool param_slot[MAXPROMO] = {false};
  int pi = (sret_param < 0) ? 1 : 2; // incoming param values follow sp (and sret, if any)
  for (Obj *p = guest_params(fn); p; p = p->next) {
    if (is_promoted(p)) {
      int s = slot_of(p);
      set_curval(s, pi); // a promoted param's value is its incoming block parameter
      param_slot[s] = true;
    } else {
      int off = nv++;
      cg("  v%d = i64.const %d\n", off, p->offset);
      int addr = nv++;
      cg("  v%d = i64.add " SP " v%d\n", addr, off);
      if (is_agg(p->ty))
        gen_memcpy(addr, pi, p->ty->size); // copy the caller's aggregate into our frame
      else
        gen_store(p->ty, addr, pi);
    }
    pi++;
  }
  // Stash the va pointer into __va_area__'s slot so va_start can load it.
  if (variadic) {
    int off = nv++;
    cg("  v%d = i64.const %d\n", off, fn->va_area->offset);
    int addr = nv++;
    cg("  v%d = i64.add " SP " v%d\n", addr, off);
    cg("  i64.store v%d v%d\n", addr, va_param);
  }
  // Stash the hidden sret pointer into its frame slot, so a `return <aggregate>` from any
  // block (not just the entry, where `sret_param` is the live parameter) can reload it.
  if (sret_slot >= 0) {
    int off = nv++;
    cg("  v%d = i64.const %d\n", off, sret_slot);
    int addr = nv++;
    cg("  v%d = i64.add " SP " v%d\n", addr, off);
    cg("  i64.store v%d v%d\n", addr, sret_param);
  }
  // A promoted non-parameter local starts defined (zero) so it is a valid SSA value on
  // every path before its first assignment (and this subsumes its ND_MEMZERO).
  for (Obj *v = fn->locals; v; v = v->next)
    if (is_promoted(v) && !param_slot[slot_of(v)]) {
      int s = slot_of(v);
      int z = nv++;
      cg("  v%d = %s.const 0\n", z, promo_ty[s]);
      set_curval(s, z);
    }

  gen_stmt(fn->body);
  // Falling off the end: C `main` returns 0; for other paths it is UB, and returning a
  // zero is a safe, defined value. Every block needs a terminator (§3b). The implicit return
  // sits on the closing `}` line, so stepping out of a function's last statement stops there,
  // with its locals still in view, before returning to the caller (as gdb does).
  if (!term) {
    dbg_loc(fn->body->end_tok);
    if (ret->kind == TY_VOID || is_agg(ret)) {
      cg("  return\n"); // void, or a struct-returning func that wrote via sret
    } else {
      int z = nv++;
      cg("  v%d = %s.const 0\n  return v%d\n", z, irty(ret), z);
    }
  }
  close_block();
  flush_blocks();
  cg("}\n\n");
}

// Read-only data is laid out on its own page(s) so a `data ro` segment can be protected without
// touching writable data (protection is page-granular). The runtime protects at the *host* MMU
// granularity (§4 "pin page size" → host-page default: 4 KiB on x86-64, 16 KiB on Apple Silicon,
// …). Since the frontend emits portable IR and can't know the host page, we pin this isolation
// boundary to the **largest common host page (16 KiB)**: a multiple of 4 KiB, so on a 4 KiB host
// it is merely coarser, while on a 16 KiB host the RO region shares no host page with writable
// data (otherwise the RO protection would over-protect adjacent writable globals → a spurious
// MemoryFault on the guest's own writes).
//
// Overridable via `--data-page` (`opt_data_page`): the browser runs on a 64 KiB wasm page, so a guest
// built for the playground pins this to 65536 (a `main(void)` shell that shares an RO page with a
// writable global would otherwise fault under D40 the moment it writes — the bug this closes).
extern int opt_data_page;
#define DATA_PAGE opt_data_page

// A read-only data global (§3a / D40): a string literal — an anonymous (`.L..`) char array with
// initializer bytes (this includes `__func__`/`__FUNCTION__`). chibicc tracks no `const`, and
// these are the non-modifiable data; writing to one is UB, so mapping it read-only turns that
// into a clean detect-and-kill fault.
static bool is_rodata(Obj *g) {
  return !g->is_function && g->init_data && g->name && g->name[0] == '.' && g->name[1] == 'L' &&
         g->ty->kind == TY_ARRAY && g->ty->base && g->ty->base->kind == TY_CHAR;
}

// Lay globals out at fixed window offsets; set `data_end` (the data-stack base). Writable data
// goes first from `RESERVED_BYTES` (just past the [0,RESERVED_BYTES) handle slots), then a page
// boundary, then read-only string literals on their own page(s), then another page boundary
// before the data stack — so the `data ro` segments are page-isolated for protection (§3a / D40).
// Returns true if any global.
static bool layout_globals(Obj *prog) {
  // A `main(int, char**)` program shifts its writable globals past the §3e args buffer at
  // `[POWERBOX_ARGS_BASE, POWERBOX_ARGS_END)`, so seeded argv/env never collides with a global.
  // So does every `--emit-object` unit (temen-llvm's rule since #1777). It cannot see the program it
  // is linked into, whose `_start` seeds the heap words in that page and whose host may seed argv/env
  // there, and the first unit linked keeps its offsets, so its globals would sit under those writes.
  // Everything sits one `POWERBOX_NULL_GUARD` up so `[0, guard)` stays empty for the NULL trap
  // (#964/#1059): the args buffer is at `guard + POWERBOX_ARGS_BASE` (= `temen_ir::module_args_base`).
  int off =
      POWERBOX_NULL_GUARD + (needs_argv || opt_emit_object ? POWERBOX_ARGS_END : RESERVED_BYTES);
  bool any = false;
  // Pass 1: writable globals (and BSS) packed from `off` (guard + the reserved handle region, or
  // guard + the args buffer for an argv program or a unit).
  for (Obj *g = prog; g; g = g->next) {
    if (g->is_function || g->is_tls || is_rodata(g))
      continue;
    // `--emit-object`: an `extern` global (declared here, defined in another TU) gets **no** local
    // storage — its references lower to `data.sym` and the linker resolves them to the exporter's
    // window address. Reserving a slot for it here would waste space and, worse, its `data.self`-
    // free references would silently read this unit's uninitialized slot.
    if (opt_emit_object && !g->is_definition)
      continue;
    off = align_to(off, g->align);
    g->offset = off;
    off += g->ty->size;
    any = true;
  }
  // Pass 2: read-only string literals, on a fresh page so they share no page with writable data.
  bool any_ro = false;
  for (Obj *g = prog; g; g = g->next) {
    if (!is_rodata(g))
      continue;
    if (!any_ro) {
      off = align_to(off, DATA_PAGE);
      any_ro = true;
    }
    off = align_to(off, g->align);
    g->offset = off;
    off += g->ty->size;
    any = true;
  }
  // End the RO region on a page boundary too, so the data stack never shares its page.
  if (any_ro)
    off = align_to(off, DATA_PAGE);
  // Pass 3: thread-locals, in the per-thread block's own offset space (see `tls_size`). The linker
  // gives each unit's block a 16-byte-aligned slice of the program's, so a stricter alignment could
  // not be honored in a thread's block — refuse it rather than misalign it.
  tls_size = 0;
  for (Obj *g = prog; g; g = g->next) {
    if (g->is_function || !g->is_tls || (opt_emit_object && !g->is_definition))
      continue;
    if (g->align > 16)
      error("codegen_ir: thread-local `%s` asks for %d-byte alignment; at most 16 is supported",
            g->name, g->align);
    tls_size = align_to(tls_size, g->align);
    g->offset = tls_size;
    tls_size += g->ty->size;
  }
  // Whole-program: place the image and the root block above the rest of the data, as the linker does.
  if (tls_size && !opt_emit_object) {
    tls_image = align_to(off, DATA_PAGE);
    tls_root = align_to(tls_image + tls_size, DATA_PAGE);
    off = align_to(tls_root + tls_size, DATA_PAGE);
    any = true;
  }
  data_end = align_to(off, 16);
  return any;
}

// Resolve a relocation's target symbol to the value stored in the data image: a data
// global's window offset, or a function's funcref index (§3c — a function pointer in
// memory is its function-table index). Every global offset (layout_globals) and function
// index (funcs[]) is assigned before data is emitted, so the value is a compile-time
// constant — there is no runtime relocation step.
static long symbol_value(Obj *prog, char *name) {
  for (Obj *s = prog; s; s = s->next)
    if (s->name && !strcmp(s->name, name))
      return s->is_function ? func_index(s) : s->offset;
  return 0; // unreachable for a well-formed whole-program module (defensive NULL)
}

// The Obj a relocation names, or NULL if this unit only *declares* it (a cross-TU symbol — under
// `--emit-object` the linker resolves it). Used to pick the link form for a data→data pointer.
static Obj *find_symbol(Obj *prog, char *name) {
  for (Obj *s = prog; s; s = s->next)
    if (s->name && !strcmp(s->name, name))
      return s;
  return NULL;
}

// The quoted byte string of a `data` segment: printable ASCII verbatim, `\\`/`"` escaped, the rest `\\xNN`.
static void emit_data_bytes(unsigned char *buf, int size) {
  cg("\"");
  for (int i = 0; i < size; i++) {
    unsigned char c = buf[i];
    if (c == '\\')
      cg("\\\\");
    else if (c == '"')
      cg("\\\"");
    else if (c >= 0x20 && c <= 0x7e)
      fputc(c, o);
    else
      cg("\\x%02x", c);
  }
  cg("\"\n");
}

// A pointer initializer (`&x`) whose target is a thread-local names no single address — each thread
// has its own copy — so, as in C, it is not a constant. Refuse it rather than bake one thread's copy.
static void check_reloc_target(Obj *prog, Relocation *r) {
  Obj *t = find_symbol(prog, *r->label);
  if (t && t->is_tls)
    error("codegen_ir: the address of thread-local `%s` is not a constant initializer", *r->label);
}

// The per-thread block (#1715): every thread-local's initial bytes at its `offset` (see `tls_size`),
// zeros included — the block is one segment, since the linker treats a gap as outside it. Pointer
// initializers are relocated as for plain data: whole-program bakes the target's address;
// `--emit-object` emits a zero placeholder and a `data.ptr tls` slot the linker patches.
// Whole-program writes the block twice, as the linker would: the read-only image and the root block.
static void emit_tls_block(Obj *prog) {
  if (!tls_size)
    return;
  unsigned char *buf = calloc(tls_size, 1);
  for (Obj *g = prog; g; g = g->next) {
    if (g->is_function || !g->is_tls || !g->init_data || (opt_emit_object && !g->is_definition))
      continue;
    int size = g->ty->size;
    memcpy(buf + g->offset, g->init_data, size);
    for (Relocation *r = g->rel; r; r = r->next) {
      check_reloc_target(prog, r);
      Obj *t = find_symbol(prog, *r->label);
      if (opt_emit_object && t && t->is_function)
        error("codegen_ir: `--emit-object` cannot relocate a function pointer in a thread-local "
              "initializer (`%s`)",
              *r->label);
      unsigned long val =
          opt_emit_object ? 0 : (unsigned long)(symbol_value(prog, *r->label) + r->addend);
      for (int i = 0; i < 8 && r->offset + i < size; i++)
        buf[g->offset + r->offset + i] = (unsigned char)(val >> (8 * i)); // little-endian (§3b)
    }
  }
  if (opt_emit_object) {
    cg("data tls 0 ");
    emit_data_bytes(buf, tls_size);
    for (Obj *g = prog; g; g = g->next) {
      if (g->is_function || !g->is_tls || !g->init_data || !g->is_definition)
        continue;
      for (Relocation *r = g->rel; r; r = r->next) {
        Obj *t = find_symbol(prog, *r->label);
        long at = (long)g->offset + r->offset;
        if (t && t->is_definition)
          cg("data.ptr tls %ld self %ld\n", at, (long)t->offset + r->addend);
        else
          cg("data.ptr tls %ld sym \"%s\" %ld\n", at, *r->label, r->addend);
      }
    }
  } else {
    cg("data ro %d ", tls_image);
    emit_data_bytes(buf, tls_size);
    cg("data %d ", tls_root);
    emit_data_bytes(buf, tls_size);
  }
  free(buf);
}

// Emit a module-level `data` segment (§3a) for each initialized global: the runtime copies
// the bytes into the window at instantiation, replacing the old per-byte `_start` init stores.
// Pointer initializers (`char *p = "..."`, `&global`, `&arr[k]`, function pointers, and
// arrays/structs of them) become **relocations** (§3a): each writes the 8-byte little-endian
// window address of its target symbol + addend into the image, computed here since all
// offsets/indices are known. A function pointer is the function's index, and its slot is recorded
// (`data.funcref <at>`, #1830) so the module says which data bytes name a function.
static void emit_data_segments(Obj *prog) {
  long span_top = 0;    // high-water of every defined global's window extent (`--emit-object` span)
  long covered_top = 0; // high-water of the bytes an actual `data` segment writes
  for (Obj *g = prog; g; g = g->next) {
    if (g->is_function || g->is_tls)
      continue; // thread-locals are emitted as one block below
    // `--emit-object`: an `extern` has no storage in this unit (see `layout_globals`) — skip it.
    // Otherwise every defined global counts toward the span the linker must reserve so the next
    // unit's window never overlaps this one's data (including BSS, which emits no segment below).
    if (opt_emit_object) {
      if (!g->is_definition)
        continue;
      long gt = (long)g->offset + g->ty->size;
      if (gt > span_top)
        span_top = gt;
    }
    if (!g->init_data)
      continue; // BSS: the window is zero-filled at instantiation, so no segment is needed
    int size = g->ty->size;
    unsigned char *buf = calloc(size ? size : 1, 1);
    memcpy(buf, g->init_data, size);
    // Pointer initializers become relocations. Whole-program (`--emit-ir`): bake the target's
    // absolute window value now — every offset/index is fixed. Separate compilation
    // (`--emit-object`): bake a function this unit defines as its index in the unit, which the
    // linker shifts with the unit's functions, as it does `ref.func`; leave a zero placeholder for
    // the rest, which the linker fills in once it has placed every unit (the link forms below).
    for (Relocation *r = g->rel; r; r = r->next) {
      check_reloc_target(prog, r);
      Obj *t = find_symbol(prog, *r->label);
      if (opt_emit_object && t && t->is_function && r->addend)
        error("codegen_ir: `--emit-object` cannot relocate an offset from function `%s` in static "
              "data",
              *r->label);
      unsigned long val = 0; // placeholder; the linker overwrites it
      if (!opt_emit_object || (t && t->is_function && t->is_definition))
        val = (unsigned long)(symbol_value(prog, *r->label) + r->addend);
      for (int i = 0; i < 8 && r->offset + i < size; i++)
        buf[r->offset + i] = (unsigned char)(val >> (8 * i)); // little-endian (§3b)
    }
    cg("data %s%d ", is_rodata(g) ? "ro " : "", g->offset);
    emit_data_bytes(buf, size);
    free(buf);
    if (opt_emit_object) {
      long ct = (long)g->offset + size;
      if (ct > covered_top)
        covered_top = ct;
    }
    // Each pointer's slot, now that the segment covering it exists. A function this unit defines:
    // `data.funcref <at>`, in either mode (the bytes hold its index). `--emit-object` also emits
    // the link forms: `data.funcref <at> sym` for another unit's function, and `data.ptr` `self`
    // for data defined here (relocated with ours) or `sym` for another unit's data symbol.
    for (Relocation *r = g->rel; r; r = r->next) {
      Obj *t = find_symbol(prog, *r->label);
      long at = (long)g->offset + r->offset;
      if (t && t->is_function && t->is_definition && !r->addend)
        cg("data.funcref %ld\n", at);
      else if (!opt_emit_object)
        continue;
      else if (t && t->is_function)
        cg("data.funcref %ld sym \"%s\"\n", at, *r->label);
      else if (t && t->is_definition)
        cg("data.ptr %ld self %ld\n", at, (long)t->offset + r->addend);
      else
        cg("data.ptr %ld sym \"%s\" %ld\n", at, *r->label, r->addend);
    }
  }
  // `--emit-object`: if the unit's top-most global is BSS (no segment reached `span_top`), emit a
  // 1-byte zero sentinel so the linker's data span (max segment end) covers all globals — otherwise
  // the next unit's window base would overlap this unit's trailing BSS. Whole-program needs none:
  // nothing is placed after its data.
  if (opt_emit_object && span_top > covered_top)
    cg("data %ld \"\\x00\"\n", span_top - 1);
  emit_tls_block(prog);
}

// Which fixed powerbox caps (by `VM_CAP_*`/slot index) does `n`'s subtree actually reach? Sets bit
// `i` in `*mask` for each cap a builtin call would load, so `_start` resolves *only* those by name
// (S15 (c2) follow-up): a personality-only program — whose libc calls all lower to generic imports,
// firing no powerbox builtin — reaches none, resolves nothing, and depends on no powerbox grant. The
// traversal mirrors the promotion `scan` (children + `body`/`args` lists). `__vm_cap(i)` reads an
// arbitrary slot, so it conservatively marks all. The stdio builtins are counted only for a name that
// is *declared but not defined* — a guest definition shadows them (S15 (b)), so a defined `write` is
// an ordinary guest call, not the stdout cap.
static void scan_caps(Node *n, unsigned *mask) {
  if (!n)
    return;
  if (n->kind == ND_FUNCALL && n->lhs && n->lhs->kind == ND_VAR && n->lhs->var &&
      n->lhs->var->is_function && n->lhs->var->name) {
    char *nm = n->lhs->var->name;
    if (!n->lhs->var->is_definition) {
      if (!strcmp(nm, "write"))
        *mask |= 1u << 0; // stdout
      else if (!strcmp(nm, "read"))
        *mask |= 1u << 1; // stdin
      else if (!strcmp(nm, "exit") || !strcmp(nm, "_exit"))
        *mask |= 1u << 2; // exit
    }
    if (!strcmp(nm, "__vm_map") || !strcmp(nm, "__vm_map_any") || !strcmp(nm, "__vm_unmap") ||
        !strcmp(nm, "__vm_protect") || !strcmp(nm, "__vm_page_size"))
      *mask |= 1u << 3; // memory
    else if (!strcmp(nm, "__vm_region_create"))
      *mask |= 1u << 4; // addrspace
    else if (!strcmp(nm, "__vm_blocking_handle"))
      *mask |= 1u << 6; // blocking
    else if (!strncmp(nm, "__vm_jit_", 9))
      *mask |= 1u << 7; // jit
    else if (!strcmp(nm, "__vm_cap"))
      *mask |= 0xFFu; // arbitrary slot index — conservatively resolve all
  }
  scan_caps(n->lhs, mask);
  scan_caps(n->rhs, mask);
  scan_caps(n->cond, mask);
  scan_caps(n->then, mask);
  scan_caps(n->els, mask);
  scan_caps(n->init, mask);
  scan_caps(n->inc, mask);
  for (Node *b = n->body; b; b = b->next)
    scan_caps(b, mask);
  for (Node *a = n->args; a; a = a->next)
    scan_caps(a, mask);
}

// The powerbox caps the whole program reaches (union over every defined function's body).
static unsigned scan_prog_caps(Obj *prog) {
  unsigned mask = 0;
  for (Obj *fn = prog; fn; fn = fn->next)
    if (fn->is_function && fn->is_definition)
      scan_caps(fn->body, &mask);
  return mask;
}

// Synthetic entry (function 0): resolve the powerbox capability handles **by name** into their
// reserved stash slots, then call `main` with the initial data-SP (= data_end). Global data is
// placed by module-level `data` segments (§3a, see `emit_data_segments`), not written here. The
// runtime grants the fixed powerbox and invokes this with **no** arguments (§7 name binding).
// `cap_mask` (from `scan_prog_caps`) selects which caps to resolve — only the ones the program uses.
// Emit the program's **data-stack base** into value `vn` — where `_start` builds the argv array and
// cap-name scratch, and `main`'s initial data-SP. Whole-program (`--emit-ir`): the fixed `data_end`
// (this module's top-of-data). Separate compilation (`--emit-object`): `data.top`, the link form the
// linker rewrites to the post-link top of *all* units' data — this unit's own `data_end` is only its
// own top, but the linker stacks every unit's data into one window and the stack must clear all of
// it. A single-value producer either way, so it drops into `_start`'s hand-numbered blocks 1:1.
static void emit_data_base_at(int vn) {
  if (opt_emit_object)
    cg("  v%d = data.top\n", vn);
  else
    cg("  v%d = i64.const %d\n", vn, data_end);
}

static void emit_start(Obj *main_fn, unsigned cap_mask) {
  npromo = 0; // _start is hand-written and threads no promoted locals
  Type *mret = main_fn->ty->return_ty;
  bool is_void = mret->kind == TY_VOID;
  // The powerbox is bound **by name**, not positionally (PROCESS.md S15 (c)). `_start` takes **no
  // handle parameters**; instead its prologue resolves each capability by name from the runtime's
  // §7 name directory (`self.resolve`, which the runner populates when it grants the fixed set)
  // and stashes it in the reserved slot — so every builtin below (which still *loads* the stash) is
  // unchanged, and there is no implicit guest/host slot-index agreement: the guest asks for
  // "stdout", the host answers or fails closed. A `export "_start" 0` marks func 0 as the powerbox
  // entry (the old 3-8 `i32` params that used to tag it are gone; see `is_named_powerbox_entry`).
  // Names + slot order match `temen_run::POWERBOX_CAP_NAMES` / the `VM_CAP_*` order. Only the caps the
  // program actually uses (`cap_mask`) are resolved — a personality-only program resolves none.
#define NHANDLES 8
  static const char *const cap_names[NHANDLES] = {"stdout", "stdin",  "exit",     "memory",
                                                  "addrspace", "ioring", "blocking", "jit"};
  int slots[NHANDLES] = {STDOUT_SLOT,    STDIN_SLOT,  EXIT_SLOT,     MEMORY_SLOT,
                         ADDRSPACE_SLOT, IORING_SLOT, BLOCKING_SLOT, JIT_SLOT};
  cg("export 0 func \"_start\" 0\n");
  // #964/#1094 guarded layout: the low scratch sits one guard up so `[0, POWERBOX_NULL_GUARD)` stays
  // empty and a host seeds it `Unmapped` (the args blob is placed at the shifted base). The guard is
  // unconditional now — the one canonical layout — so no `__null_guard` marker export is emitted
  // (#1094: the marker is retired).
  // A `--child-entry` module is spawned via `instantiate_module`, whose child ABI is
  // `(i64 starter) -> (i64 status)`; the top-level powerbox entry is paramless `() -> (main's ret)`.
  // The starter is ignored here (a no-capability command); `main`'s result is widened to the i64 the
  // parent reads via `join`. `cap_mask` should be 0 for such a command (it holds no powerbox), so the
  // resolve loop below is a no-op — `self.resolve` would fail in a destitute child.
  if (opt_child_entry) {
    cg("func (i64) -> (i64) {\n");
    cg("block 0 (v0: i64) {\n");
    nv = 1; // v0 is the (ignored) starter param
  } else {
    cg("func () -> (%s) {\n", is_void ? "" : irty(mret));
    cg("block 0 () {\n");
    nv = 0;
  }
  // Resolve each *used* powerbox cap by name into its stash slot. Each name's bytes are written to a
  // scratch cell at the data-stack base (`data_end`), reused per name — transient, since `main`
  // (called below with the data-SP = `data_end`) overwrites it as it grows its frame.
  for (int i = 0; i < NHANDLES; i++) {
    if (!(cap_mask & (1u << i)))
      continue;
    const char *nm = cap_names[i];
    int len = (int)strlen(nm);
    for (int k = 0; k < len; k++) {
      int vp = nv++;
      // The scratch cell base + k. `data.top` (emit-object) is only a base, so add `k`; the
      // whole-program `data_end + k` folds it into the constant.
      if (opt_emit_object) {
        cg("  v%d = data.top\n", vp);
        if (k) {
          int vk = nv++;
          cg("  v%d = i64.const %d\n", vk, k);
          int vs = nv++;
          cg("  v%d = i64.add v%d v%d\n", vs, vp, vk);
          vp = vs;
        }
      } else {
        cg("  v%d = i64.const %d\n", vp, data_end + k);
      }
      int vc = nv++;
      cg("  v%d = i32.const %d\n", vc, (unsigned char)nm[k]);
      cg("  i32.store8 v%d v%d\n", vp, vc);
    }
    int vptr = nv++;
    emit_data_base_at(vptr);
    int vlen = nv++;
    cg("  v%d = i64.const %d\n", vlen, len);
    int vh = nv++;
    cg("  v%d = self.resolve v%d v%d\n", vh, vptr, vlen);
    int vslot = nv++;
    // The handle-stash slots ride one guard up with everything else (#964/#1059) — a store into
    // `[0, guard)` would itself trap now that the region is reserved.
    cg("  v%d = i64.const %d\n", vslot, POWERBOX_NULL_GUARD + slots[i]);
    cg("  i32.store v%d v%d\n", vslot, vh);
  }
#undef NHANDLES

  // `main(int, char**)`: parse the §3e args buffer into an `argv[]` pointer array. The runtime seeds
  // `{ argc:u32, envc:u32 }` at `POWERBOX_ARGS_BASE` followed by the packed NUL-terminated strings; we
  // build `argv[]` (a `char*` per arg, plus the `argv[argc] == NULL` terminator) at `data_end` (the
  // entry SP, reused after the transient name scratch above), then call `main(main_sp, argc, argv)`
  // with `main`'s frame relocated just above the array (16-byte aligned) so it never overwrites `argv[]`. The
  // loop mirrors `temen-llvm`'s `synth_start_argv`. Block value numbers are block-local (chibicc IR).
  if (needs_argv) {
    int mi = func_index(main_fn);
    int vab = nv++;
    // The §3e args buffer is seeded at the guard-shifted base (`temen_ir::module_args_base`, #1059).
    cg("  v%d = i64.const %d\n", vab, POWERBOX_NULL_GUARD + POWERBOX_ARGS_BASE);
    int vac32 = nv++;
    cg("  v%d = i32.load v%d\n", vac32, vab); // argc (u32)
    int vac = nv++;
    cg("  v%d = i64.extend_i32_u v%d\n", vac, vac32);
    int vp0 = nv++;
    cg("  v%d = i64.const %d\n", vp0, POWERBOX_NULL_GUARD + POWERBOX_ARGS_BASE + 8); // first string
    int vi0 = nv++;
    cg("  v%d = i64.const 0\n", vi0);
    cg("  br 1(v%d, v%d, v%d)\n", vac, vi0, vp0);
    cg("  }\n");
    // loop_head(argc, i, p): while i <u argc, write argv[i] and scan; else finish. On finish, `p`
    // points just past the last argv string's NUL — i.e. the first env string — so thread it to
    // block 5 when `main` also takes `envp` (the env parse starts there).
    cg("block 1 (v0: i64, v1: i64, v2: i64) {\n");
    cg("  v3 = i64.lt_u v1 v0\n");
    cg("  br_if v3 2(v0, v1, v2) 5(v0%s)\n", needs_envp ? ", v2" : "");
    cg("  }\n");
    // body: argv[i] = p, then scan p to the byte past its NUL.
    cg("block 2 (v0: i64, v1: i64, v2: i64) {\n");
    emit_data_base_at(3); // v3 = argv[] base (data-stack base)
    cg("  v4 = i64.const 8\n");
    cg("  v5 = i64.mul v1 v4\n");
    cg("  v6 = i64.add v3 v5\n");
    cg("  i64.store v6 v2\n");
    cg("  br 3(v0, v1, v2, v2)\n");
    cg("  }\n");
    // scan(argc, i, p, q): advance q past the NUL.
    cg("block 3 (v0: i64, v1: i64, v2: i64, v3: i64) {\n");
    cg("  v4 = i32.load8_u v3\n");
    cg("  v5 = i64.const 1\n");
    cg("  v6 = i64.add v3 v5\n");
    cg("  v7 = i32.eqz v4\n");
    cg("  br_if v7 4(v0, v1, v6) 3(v0, v1, v2, v6)\n");
    cg("  }\n");
    // next: i++ and loop.
    cg("block 4 (v0: i64, v1: i64, v2: i64) {\n");
    cg("  v3 = i64.const 1\n");
    cg("  v4 = i64.add v1 v3\n");
    cg("  br 1(v0, v4, v2)\n");
    cg("  }\n");
    // done: argv[argc] = NULL, main_sp = align16(argv_base + (argc+1)*8), call main.
    // `main_sp` sits **just above** the array (16-byte aligned) — enough that `main`'s upward-growing
    // frame never overwrites `argv[]`/`envp[]`, but no higher (rounding to a full page collided with a
    // ring-mapping offset, ISSUES.md I35). 16-byte alignment is all the ABI needs.
    if (!needs_envp) {
      cg("block 5 (v0: i64) {\n");
      emit_data_base_at(1); // v1 = argv[] base (data-stack base)
      cg("  v2 = i64.const 8\n");
      cg("  v3 = i64.mul v0 v2\n");
      cg("  v4 = i64.add v1 v3\n");
      cg("  v5 = i64.const 0\n");
      cg("  i64.store v4 v5\n"); // argv[argc] = NULL
      cg("  v6 = i64.const 1\n");
      cg("  v7 = i64.add v0 v6\n");
      cg("  v8 = i64.mul v7 v2\n");
      cg("  v9 = i64.add v1 v8\n");
      cg("  v10 = i64.const 15\n");
      cg("  v11 = i64.add v9 v10\n");
      cg("  v12 = i64.const -16\n");
      cg("  v13 = i64.and v11 v12\n"); // main_sp
      cg("  v14 = i32.wrap_i64 v0\n"); // argc (i32)
      if (is_void) {
        // A child entry returns an i64 status even for a void main (0); a powerbox entry returns ().
        cg("  call %d (v13, v14, v1)\n", mi);
        cg(opt_child_entry ? "  v15 = i64.const 0\n  return v15\n" : "  return\n");
      } else if (opt_child_entry) {
        cg("  v15 = call %d (v13, v14, v1)\n", mi);
        cg("  v16 = i64.extend_i32_u v15\n  return v16\n"); // widen main's int to the i64 status
      } else {
        cg("  v15 = call %d (v13, v14, v1)\n  return v15\n", mi);
      }
      cg("  }\n");
      cg("}\n\n");
      return;
    }
    // `main(argc, argv, envp)`: after the argv terminator, parse the `envc` env strings (they follow
    // the argv strings in the §3e buffer, starting at `p` threaded from block 1) into an `envp[]`
    // pointer array placed **right after** `argv[]` (base `EB = argv_base + (argc+1)*8`), then call
    // `main(main_sp, argc, argv, envp)`. The env loop (blocks 6–9) mirrors the argv loop.
    cg("block 5 (v0: i64, v1: i64) {\n"); // (argc, envstart)
    emit_data_base_at(2);                 // v2 = argv[] base (AB)
    cg("  v3 = i64.const 8\n");
    cg("  v4 = i64.mul v0 v3\n");
    cg("  v5 = i64.add v2 v4\n");
    cg("  v6 = i64.const 0\n");
    cg("  i64.store v5 v6\n"); // argv[argc] = NULL
    cg("  v7 = i64.const %d\n", POWERBOX_NULL_GUARD + POWERBOX_ARGS_BASE + 4);
    cg("  v8 = i32.load v7\n"); // envc (u32)
    cg("  v9 = i64.extend_i32_u v8\n");
    cg("  v10 = i64.const 1\n");
    cg("  v11 = i64.add v0 v10\n");
    cg("  v12 = i64.mul v11 v3\n");
    cg("  v13 = i64.add v2 v12\n"); // EB = AB + (argc+1)*8
    cg("  v14 = i64.const 0\n");    // j = 0
    cg("  br 6(v0, v13, v9, v14, v1)\n");
    cg("  }\n");
    // env loop_head(argc, EB, envc, j, p): while j <u envc, write envp[j] and scan; else finish.
    cg("block 6 (v0: i64, v1: i64, v2: i64, v3: i64, v4: i64) {\n");
    cg("  v5 = i64.lt_u v3 v2\n");
    cg("  br_if v5 7(v0, v1, v2, v3, v4) 10(v0, v1, v2)\n");
    cg("  }\n");
    // body: envp[j] = p, then scan p to the byte past its NUL.
    cg("block 7 (v0: i64, v1: i64, v2: i64, v3: i64, v4: i64) {\n");
    cg("  v5 = i64.const 8\n");
    cg("  v6 = i64.mul v3 v5\n");
    cg("  v7 = i64.add v1 v6\n");
    cg("  i64.store v7 v4\n"); // envp[j] = p
    cg("  br 8(v0, v1, v2, v3, v4, v4)\n");
    cg("  }\n");
    // scan(argc, EB, envc, j, p, q): advance q past the NUL, then step j and loop.
    cg("block 8 (v0: i64, v1: i64, v2: i64, v3: i64, v4: i64, v5: i64) {\n");
    cg("  v6 = i32.load8_u v5\n");
    cg("  v7 = i64.const 1\n");
    cg("  v8 = i64.add v5 v7\n");
    cg("  v9 = i32.eqz v6\n");
    cg("  br_if v9 9(v0, v1, v2, v3, v8) 8(v0, v1, v2, v3, v4, v8)\n");
    cg("  }\n");
    // next: j++ and loop (p = the byte past this env string's NUL).
    cg("block 9 (v0: i64, v1: i64, v2: i64, v3: i64, v4: i64) {\n");
    cg("  v5 = i64.const 1\n");
    cg("  v6 = i64.add v3 v5\n");
    cg("  br 6(v0, v1, v2, v6, v4)\n");
    cg("  }\n");
    // env done(argc, EB, envc): envp[envc] = NULL, main_sp = align16(EB + (envc+1)*8), call main.
    cg("block 10 (v0: i64, v1: i64, v2: i64) {\n");
    cg("  v3 = i64.const 8\n");
    cg("  v4 = i64.mul v2 v3\n");
    cg("  v5 = i64.add v1 v4\n");
    cg("  v6 = i64.const 0\n");
    cg("  i64.store v5 v6\n"); // envp[envc] = NULL
    cg("  v7 = i64.const 1\n");
    cg("  v8 = i64.add v2 v7\n");
    cg("  v9 = i64.mul v8 v3\n");
    cg("  v10 = i64.add v1 v9\n");
    cg("  v11 = i64.const 15\n");
    cg("  v12 = i64.add v10 v11\n");
    cg("  v13 = i64.const -16\n");
    cg("  v14 = i64.and v12 v13\n"); // main_sp
    emit_data_base_at(15);          // v15 = argv[] base (AB)
    cg("  v16 = i32.wrap_i64 v0\n"); // argc (i32)
    if (is_void) {
      cg("  call %d (v14, v16, v15, v1)\n", mi);
      cg(opt_child_entry ? "  v17 = i64.const 0\n  return v17\n" : "  return\n");
    } else if (opt_child_entry) {
      cg("  v17 = call %d (v14, v16, v15, v1)\n", mi);
      cg("  v18 = i64.extend_i32_u v17\n  return v18\n");
    } else {
      cg("  v17 = call %d (v14, v16, v15, v1)\n  return v17\n", mi);
    }
    cg("  }\n");
    cg("}\n\n");
    return;
  }

  int sp = nv++;
  emit_data_base_at(sp);
  // `int main()` (empty parens) is variadic in chibicc, so it expects the hidden va
  // pointer; main never reads it, so any in-window pointer (the sp) does.
  char va[24] = "";
  if (main_fn->ty->is_variadic)
    snprintf(va, sizeof va, ", v%d", sp);
  if (is_void && !opt_child_entry) {
    cg("  call %d (v%d%s)\n  return\n", func_index(main_fn), sp, va);
  } else if (is_void) {
    cg("  call %d (v%d%s)\n", func_index(main_fn), sp, va);
    int r = nv++;
    cg("  v%d = i64.const 0\n  return v%d\n", r, r); // child entry: i64 status (0) for a void main
  } else {
    int r = nv++;
    cg("  v%d = call %d (v%d%s)\n", r, func_index(main_fn), sp, va);
    if (opt_child_entry) {
      int w = nv++;
      cg("  v%d = i64.extend_i32_u v%d\n  return v%d\n", w, r, w);
    } else {
      cg("  return v%d\n", r);
    }
  }
  cg("  }\n");
  cg("}\n\n");
}

// --- Debug info (DEBUGGING.md §6 waist, producer side) --------------------------------------
//
// `-g` emits the frontend-neutral debug-info section. Slice 1: `debug.var` only — one entry per
// named local, mapping its C name to the §6 `VarLoc` our promote pass already chose:
//   * a promoted scalar (offset sentinel `< 0`) lives in SSA value `v(slot+1)` — the data-SP is
//     `v0` and each promoted local is block parameter `v(slot+1)` of *every* block, so the
//     frame-value index is constant function-wide (matches `VarLoc::Ssa{value}`);
//   * a memory local lives at data-stack offset `v->offset` (matches `VarLoc::Window{off}`).
// `debug.loc` (per-op source lines) needs per-op inst counting and is a later slice.

// A neutral render-name for a C type (the §6 `TypeRef`). Composite for derived types
// (`int *`, `int[4]`, `struct Point`) so the debugger shows a readable type, not just a kind.
static const char *dbg_typename(Type *ty) {
  switch (ty->kind) {
  case TY_VOID:    return "void";
  case TY_BOOL:    return "_Bool";
  case TY_CHAR:    return ty->is_unsigned ? "unsigned char" : "char";
  case TY_SHORT:   return ty->is_unsigned ? "unsigned short" : "short";
  case TY_INT:     return ty->is_unsigned ? "unsigned int" : "int";
  case TY_LONG:    return ty->is_unsigned ? "unsigned long" : "long";
  case TY_FLOAT:   return "float";
  case TY_DOUBLE:  return "double";
  case TY_LDOUBLE: return "long double";
  case TY_V128:    return "__m128";
  case TY_ENUM:    return "enum";
  case TY_PTR:     return format("%s *", dbg_typename(ty->base));
  case TY_ARRAY:   return format("%s[%d]", dbg_typename(ty->base), ty->array_len);
  case TY_STRUCT:
  case TY_UNION: {
    const char *kw = ty->kind == TY_STRUCT ? "struct" : "union";
    return ty->tag ? format("%s %.*s", kw, ty->tag->len, ty->tag->loc) : kw;
  }
  case TY_FUNC:    return "func";
  default:         return "opaque";
  }
}

// --- Structured type table (DEBUGGING.md §6 `TypeRef`) --------------------------------------
// `-g` carries each named local's structured type so a debugger can expand aggregates (struct
// field offsets, array strides) — not just render a name. Types are interned by chibicc `Type *`
// identity (which also bounds recursion: a `struct Node { struct Node *next; }` cycles back to
// the already-reserved id), emitted as `debug.type <id> <kind> "<name>" ...` with aggregate
// members on following `debug.field <type_id> "<name>" <off> <field_ty>` lines.
enum { DT_BASE, DT_PTR, DT_ARRAY, DT_AGG, DT_OPAQUE };
enum { ENC_SIGNED, ENC_UNSIGNED, ENC_FLOAT, ENC_BOOL };
typedef struct {
  Type *ty;        // identity for dedup
  int kind;        // DT_*
  const char *name; // render name
  int enc;         // base encoding (ENC_*)
  int size;        // sizeof (base/ptr/agg/opaque); arrays carry their stride via `child`
  int child;       // ptr pointee / array element type id
  int count;       // array element count
} DbgType;
typedef struct {
  int owner;       // owning aggregate's type id
  char *name;
  int offset;
  int field_ty;
} DbgField;
static DbgType *dbg_types;
static int n_dbg_types, cap_dbg_types;
static DbgField *dbg_fields;
static int n_dbg_fields, cap_dbg_fields;

static int base_enc(Type *ty) {
  switch (ty->kind) {
  case TY_BOOL:    return ENC_BOOL;
  case TY_FLOAT:
  case TY_DOUBLE:
  case TY_LDOUBLE: return ENC_FLOAT;
  default:         return ty->is_unsigned ? ENC_UNSIGNED : ENC_SIGNED;
  }
}

// Intern `ty` into the type table, returning its dense id. Reserves the id *before* recursing into
// pointee/element/member types so a self-referential aggregate resolves to itself (no infinite
// recursion). Idempotent: a repeated `Type *` returns its cached id.
static int intern_type(Type *ty) {
  for (int i = 0; i < n_dbg_types; i++)
    if (dbg_types[i].ty == ty)
      return i;
  // Scalars: also dedup structurally — chibicc copies base `Type` structs freely (each `int`
  // decl can be a distinct pointer), so identity alone would bloat the table with clones.
  // __m128 is emitted as an *array* (below), not a base type, so exclude it here too.
  bool is_base = ty->kind != TY_PTR && ty->kind != TY_ARRAY && ty->kind != TY_STRUCT &&
                 ty->kind != TY_UNION && ty->kind != TY_FUNC && ty->kind != TY_VLA &&
                 ty->kind != TY_V128;
  if (is_base) {
    int enc = base_enc(ty);
    for (int i = 0; i < n_dbg_types; i++)
      if (dbg_types[i].kind == DT_BASE && dbg_types[i].enc == enc && dbg_types[i].size == ty->size)
        return i;
  }
  if (n_dbg_types == cap_dbg_types) {
    cap_dbg_types = cap_dbg_types ? cap_dbg_types * 2 : 64;
    dbg_types = realloc(dbg_types, cap_dbg_types * sizeof(DbgType));
  }
  int id = n_dbg_types++;
  dbg_types[id] = (DbgType){.ty = ty, .name = dbg_typename(ty), .size = ty->size};
  switch (ty->kind) {
  case TY_PTR:
    dbg_types[id].kind = DT_PTR;
    dbg_types[id].child = intern_type(ty->base); // realloc may move the array — re-index below
    break;
  case TY_ARRAY:
    dbg_types[id].kind = DT_ARRAY;
    dbg_types[id].count = ty->base->size ? ty->size / ty->base->size : 0;
    dbg_types[id].child = intern_type(ty->base);
    break;
  case TY_V128:
    // Present __m128 as four `float` lanes (the layout of an f32x4): the 16 bytes in the window
    // slot are exactly four little-endian f32s, lane 0 in the low bytes. Emitting it as an array
    // lets the debugger expand it into per-lane values with no v128-specific consumer code — how
    // real toolchains render __m128. The render name stays "__m128" (dbg_typename).
    dbg_types[id].kind = DT_ARRAY;
    dbg_types[id].count = 4;
    dbg_types[id].child = intern_type(ty_float);
    break;
  case TY_STRUCT:
  case TY_UNION:
    dbg_types[id].kind = DT_AGG;
    for (Member *m = ty->members; m; m = m->next) {
      if (!m->name)
        continue;
      int fty = intern_type(m->ty); // may realloc dbg_types and grow dbg_fields
      if (n_dbg_fields == cap_dbg_fields) {
        cap_dbg_fields = cap_dbg_fields ? cap_dbg_fields * 2 : 64;
        dbg_fields = realloc(dbg_fields, cap_dbg_fields * sizeof(DbgField));
      }
      dbg_fields[n_dbg_fields++] = (DbgField){
          .owner = id, .name = strndup(m->name->loc, m->name->len), .offset = m->offset,
          .field_ty = fty};
    }
    break;
  case TY_FUNC:
  case TY_VLA:
    dbg_types[id].kind = DT_OPAQUE;
    break;
  default:
    dbg_types[id].kind = DT_BASE;
    dbg_types[id].enc = base_enc(ty);
    break;
  }
  return id;
}

// Emit the interned type table (after files/locs, before the vars that reference it).
static void emit_type_table(void) {
  for (int i = 0; i < n_dbg_types; i++) {
    DbgType *t = &dbg_types[i];
    switch (t->kind) {
    case DT_BASE: {
      const char *enc = t->enc == ENC_SIGNED     ? "signed"
                        : t->enc == ENC_UNSIGNED ? "unsigned"
                        : t->enc == ENC_FLOAT    ? "float"
                                                 : "bool";
      cg("debug.type %d base \"%s\" %s %d\n", i, t->name, enc, t->size);
      break;
    }
    case DT_PTR:
      cg("debug.type %d ptr \"%s\" %d %d\n", i, t->name, t->child, t->size);
      break;
    case DT_ARRAY:
      cg("debug.type %d array \"%s\" %d %d\n", i, t->name, t->child, t->count);
      break;
    case DT_AGG:
      cg("debug.type %d agg \"%s\" %d\n", i, t->name, t->size);
      for (int j = 0; j < n_dbg_fields; j++)
        if (dbg_fields[j].owner == i)
          cg("debug.field %d \"%s\" %d %d\n", i, dbg_fields[j].name, dbg_fields[j].offset,
                  dbg_fields[j].field_ty);
      break;
    default:
      cg("debug.type %d opaque \"%s\" %d\n", i, t->name, t->size);
      break;
    }
  }
}

// Is this local one we emit a `debug.var` for? (Skips the data-SP, sret, varargs, and other
// synthetic/unnamed slots.)
static bool is_debuggable_local(Obj *fn, Obj *v) {
  return v->is_local && v->name && v->name[0] != '\0' && v != fn->va_area &&
         v != fn->alloca_bottom;
}

// Is this a module-scoped global we emit a `debug.var ... global ... fixed <addr>` for? A named,
// non-function definition with storage in this module — i.e. a real source global, not a function,
// an `extern` declaration, or an anonymous (`.L..`) string literal.
static bool is_debuggable_global(Obj *g) {
  return !g->is_function && g->is_definition && g->name && g->name[0] != '\0' &&
         g->name[0] != '.';
}

// Intern the structured type of every named local of `fn`, so the type table is fully populated
// before it (and the `debug.var` lines that reference it) are emitted.
static void intern_func_var_types(Obj *fn) {
  if (!fn->is_definition)
    return;
  for (Obj *v = fn->locals; v; v = v->next)
    if (is_debuggable_local(fn, v))
      intern_type(v->ty);
}

// Emit a `debug.var` for each named local of `fn` (its module index is `start_off + idx`). The
// trailing integer is the structured type id (interned in `intern_func_var_types`).
static void emit_debug_vars(Obj *fn, int func_idx) {
  if (!fn->is_definition)
    return;
  for (Obj *v = fn->locals; v; v = v->next) {
    if (!is_debuggable_local(fn, v))
      continue;
    const char *ty = dbg_typename(v->ty);
    int tid = intern_type(v->ty); // cached: returns the id assigned in the interning pass
    if (is_promoted(v)) {
      // A promoted scalar: emit the location list recorded as its current SSA value changed
      // (across blocks and writes). The interpreter resolves it nearest-preceding per pc.
      int s = slot_of(v);
      int n = 0;
      for (int i = 0; i < n_promo; i++)
        if (promo_buf[i].func == func_idx && promo_buf[i].slot == s)
          n++;
      cg("debug.var %d \"%s\" ssalist %d", func_idx, v->name, n);
      for (int i = 0; i < n_promo; i++)
        if (promo_buf[i].func == func_idx && promo_buf[i].slot == s)
          cg(" %d %d %d", promo_buf[i].block, promo_buf[i].inst, promo_buf[i].value);
      cg(" \"%s\" %d", ty, tid);
    } else {
      cg("debug.var %d \"%s\" win %d \"%s\" %d", func_idx, v->name, v->offset, ty, tid);
    }
    // §6 lexical scope (shadowing): a block-scoped local carries its source-line range; a
    // function-wide local (`scope_end_line == 0`, e.g. a top-level declaration or a parameter)
    // omits it (the consumer treats absent scope as function-wide).
    if (v->scope_end_line)
      cg(" scope %d %d", v->scope_start_line, v->scope_end_line);
    cg("\n");
  }
}

// Intern the structured type of every source global, so the type table is fully populated before
// the `debug.var ... global` lines that reference it.
static void intern_global_types(Obj *prog) {
  for (Obj *g = prog; g; g = g->next)
    if (is_debuggable_global(g))
      intern_type(g->ty);
}

// Emit a module-scoped `debug.var ... global` for each source global, visible in every frame: `fixed
// <addr>` at its window offset, or `tls <off>` within the selected thread's block for a thread-local.
static void emit_debug_globals(Obj *prog) {
  for (Obj *g = prog; g; g = g->next) {
    if (!is_debuggable_global(g))
      continue;
    const char *ty = dbg_typename(g->ty);
    int tid = intern_type(g->ty); // cached from `intern_global_types`
    cg("debug.var global \"%s\" %s %d \"%s\" %d\n", g->name, g->is_tls ? "tls" : "fixed",
       g->offset, ty, tid);
  }
  // Whole-program: the root thread's block, where a thread-local lives while `vcpu.tls` is 0. The
  // linker records it for a linked program.
  if (tls_size && !opt_emit_object)
    cg("debug.tls_root %d\n", tls_root);
}

void codegen_ir(Obj *prog, FILE *out) {
  o = out;

  // Order the function definitions with `main` first. A `_start` wrapper (function 0)
  // then sets up the data-SP and calls `main`, so real functions begin at index 1.
  //
  // Skip dead functions (`!is_live`): chibicc's `mark_live` pass (parse.c) marks every function
  // reachable from a root (any non-`static`, or non-`inline`, definition) through the call/reference
  // graph; the native `codegen.c` skips the rest, and so do we. This is what makes a `static inline`
  // library function (e.g. the playground's seeded <stdio.h>) cost nothing unless the program uses it
  // — an unused `snprintf`/`puts` is not codegen'd, emitted, or bytecode-compiled. Filtering here (not
  // just at emission) keeps `func_index` dense: a skipped function never claims an index.
  nfuncs = 0;
  for (Obj *fn = prog; fn; fn = fn->next)
    if (fn->is_function && fn->is_definition && fn->is_live && fn->name && !strcmp(fn->name, "main"))
      funcs[nfuncs++] = fn;
  for (Obj *fn = prog; fn; fn = fn->next)
    if (fn->is_function && fn->is_definition && fn->is_live && !(fn->name && !strcmp(fn->name, "main")))
      funcs[nfuncs++] = fn;

  bool has_main = nfuncs > 0 && funcs[0]->name && !strcmp(funcs[0]->name, "main");
  start_off = has_main ? 1 : 0;

  // Does `main` take `argc`/`argv` (>= 2 params)? If so, `_start` parses the §3e args buffer and the
  // globals shift past it. Must be known before `layout_globals`. (`guest_params` drops a hidden sret
  // pointer; `main` never returns an aggregate, so it's just the C params.)
  needs_argv = has_main && guest_params(funcs[0]) && guest_params(funcs[0])->next;
  // `main(argc, argv, envp)` (>= 3 params) also parses the env strings into an `envp[]` array.
  needs_envp = needs_argv && guest_params(funcs[0])->next->next;

  // `_start` stashes the capability handles in the window, so a module with an entry
  // always needs one.
  bool need_mem = layout_globals(prog) || has_main;
  for (int i = 0; i < nfuncs; i++) {
    prepare_func(funcs[i]);
    if (funcs[i]->locals)
      need_mem = true;
  }

  // Size the window to hold the globals/BSS region (`data_end`) plus a data-stack/heap
  // reserve. Small programs keep the 2^16-byte (64 KiB) default; a program with a large
  // static region (e.g. a big arena buffer) grows to the next power of two that fits. The
  // JIT only backs `mapped = 2^log2` and reserves a huge VA above it (§4), so a larger
  // window costs only the backed prefix.
  if (need_mem) {
    // Reserve stack/heap headroom sized to the *footprint above the guard* (`data_end` minus the
    // reserved `[0, POWERBOX_NULL_GUARD)` region, #1059) — not the raw `data_end`, which the guard
    // shift never lets fall below the small-program threshold: a generous flat 48 KiB for small
    // programs, or an amount equal to the globals for large ones (proportional stack).
    long footprint = data_end - POWERBOX_NULL_GUARD;
    long reserve = footprint < (16 << 10) ? (48 << 10) : footprint;
    // A `main(int, char**)` entry parks `argv[]` at `data_end` and relocates `main`'s frame a full
    // page (`POWERBOX_ARGS_END`) above it, so add that page (plus the argv-array slack) as headroom.
    if (needs_argv)
      reserve += (long)POWERBOX_ARGS_END + (16 << 10);
    // #1059: the NULL guard is 16 KiB of low window the program can no longer use, so `data_end`
    // (which already includes the guard) plus the reserve grows the window to keep the same stack/heap
    // headroom above the data — a non-argv program that just fit in 64 KiB becomes 128 KiB (the regex
    // differential genuinely needs that page). An **argv** program already carries 32 KiB of frame-
    // relocation slack above; let the guard's page come out of that slack (still 16 KiB of headroom)
    // so it does NOT jump a second power of two — that keeps a `main(argc, argv)` guest inside the
    // fork/exec managers' fixed `sl` carve (they size it for the pre-guard window), so no host-side
    // carve has to change. `reserve` stays ≥ 0: the argv branch added ≥ 2·guard just above.
    if (needs_argv)
      reserve -= POWERBOX_NULL_GUARD;
    long need = (long)data_end + reserve;
    int wlog2 = 16;
    while (((long)1 << wlog2) < need)
      wlog2++;
    cg("memory %d\n\n", wlog2);
  }

  // Global initializers become module-level `data` segments (§3a), placed by the runtime.
  emit_data_segments(prog);

  // #2973: Collect grouped interface descriptors (`__temen_iface__<tag>`), mark those actually
  // referenced by live functions, and emit `type ... interface` + `import N interface` decls.
  collect_iface_descriptors(prog);
  for (int i = 0; i < nfuncs; i++)
    scan_iface_uses_node(funcs[i]->body);
  emit_iface_imports();

  if (has_main)
    emit_start(funcs[0], scan_prog_caps(prog));
  for (int i = 0; i < nfuncs; i++)
    gen_func(funcs[i]);

  // `--emit-object`: publish this unit's external-linkage symbols so `temen_ir::link` can resolve
  // another unit's `call.sym` to a direct call. Every non-`static` function is exported by name at
  // its module index; `static` functions stay internal (unexported), so file-local statics of the
  // same name in different TUs never collide. `emit_start` already exported `_start` as export 0
  // when this unit defines `main`, so the numbering continues past it.
  if (opt_emit_object) {
    // In the entry unit, export 0 is `_start` (#1094: no `__null_guard` marker any more), so the
    // symbol exports continue at 1; a non-entry unit starts at 0.
    int k = has_main ? 1 : 0;
    for (int i = 0; i < nfuncs; i++) {
      if (funcs[i]->is_static || !funcs[i]->name)
        continue;
      cg("export %d func \"%s\" %d\n", k++, funcs[i]->name, start_off + i);
    }
    // Data-symbol exports (their own dense index sequence, § dynlink): each externally-visible
    // global — non-`static`, defined here, source-named (not a compiler-internal `.L..` string
    // literal or compound-literal temporary) — is published at its window offset so another unit's
    // `data.sym`/`data.ptr … sym` resolves to it. Internal globals stay unexported: a file-local
    // `static` global of the same name in two TUs never collides, exactly as for functions.
    int d = 0;
    for (Obj *g = prog; g; g = g->next) {
      if (g->is_function || !g->is_definition || g->is_static)
        continue;
      if (!g->name || g->name[0] == '\0' || g->name[0] == '.')
        continue;
      cg("export %d data \"%s\" %s%d\n", d++, g->name, g->is_tls ? "tls " : "", g->offset);
    }
  }

  // `-g`: the §6 debug-info section, after the functions (module-level, strippable): the source
  // file table, then `debug.loc` source lines (collected during emission), then the structured
  // type table, then `debug.var` per named local (each referencing its type id). The type table
  // is interned first so the vars resolve to dense ids. `funcs[i]` has module index
  // `start_off + i` (matching `func_index`).
  if (opt_g) {
    for (int i = 0; i < n_dbg_files; i++)
      cg("debug.file %d \"%s\"\n", i, dbg_files[i]);
    // `debug.lib <file>`: a system header's code is library code, as a resident library's is
    // (#2341, #2401), so a debugger dims its frames and `justMyCode` steps past it.
    for (int i = 0; i < n_dbg_files; i++)
      if (is_system_header(dbg_files[i]))
        cg("debug.lib %d\n", i);
    // `debug.fname <func> "<name>"`: the §6 function-name table, so a backtrace / gdb `bt` / kill
    // message reads `compute` instead of `fn3`. C function names are identifiers (no escaping). The
    // synthetic `_start` (func 0) has no source name and is left to its `fn0` fallback.
    for (int i = 0; i < nfuncs; i++)
      if (funcs[i]->name)
        cg("debug.fname %d \"%s\"\n", start_off + i, funcs[i]->name);
    for (int i = 0; i < n_dbg_loc; i++) {
      DbgLoc *l = &dbg_loc_buf[i];
      cg("debug.loc %d %d %d %d %d %d\n", l->func, l->block, l->inst, l->file, l->line,
              l->col);
    }
    for (int i = 0; i < nfuncs; i++)
      intern_func_var_types(funcs[i]);
    intern_global_types(prog);
    emit_type_table();
    for (int i = 0; i < nfuncs; i++)
      emit_debug_vars(funcs[i], start_off + i);
    emit_debug_globals(prog);
  }
}
