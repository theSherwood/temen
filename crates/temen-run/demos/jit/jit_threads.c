// Threaded guest-driven JIT (DESIGN.md §22): multiple guest **worker threads each Cranelift-compile
// their own unit concurrently**, entirely inside the sandbox.
//
// `jit_demo.c` is the single-threaded capstone (a guest that JITs itself). This is its threaded
// sibling: `NWORKERS` pthreads each build serialized Temen IR for a *distinct* unit at runtime, submit
// it through the `Jit` capability (`__vm_jit_compile`) — so several `Jit.compile`s are in flight at
// once — then `__vm_jit_invoke2` the freshly-native code and check it against a plain C reference on
// a grid of inputs. Each worker releases its handle when done.
//
// The host runs this through the JIT backend with the **per-domain serialized cap-thunk** (a
// `Mutex<Host>` engaged automatically because the guest `thread.spawn`s, DESIGN.md §22): a worker
// calling `Jit.compile` (`finalize_definitions`) while siblings run is sound because the lock
// serializes the *compiles* while execution stays fully parallel — cranelift-jit appends new
// functions to fresh arena pages and never modifies running code, so a finalize never disturbs a
// sibling's executing unit. The guest-facing iface 11 is unchanged; the serialization is an internal
// host detail.
//
// Each worker keeps its IR in its **own** stack buffer (distinct window addresses across the pthread
// stacks) and threads the emit cursor explicitly, so there is no shared-mutable-state race in the
// guest emitter either — the only concurrency the VM mediates is the call.cap into the host.
//
// The program prints the number of input mismatches across every worker — **0** when each worker's
// concurrently-JITed unit agrees with the C reference. Run it sandboxed:
//
//   cargo run -p temen-run -- crates/temen-run/demos/jit/jit_threads.c

#include <pthread.h>
#include <temen.h>

int write(int fd, char *buf, long n);

#define NWORKERS 4

static void puts1(char *s) {
  long n = 0;
  while (s[n])
    n++;
  write(1, s, n);
}

static void put_i64(long v) {
  char tmp[24];
  int i = 0;
  if (v < 0) {
    write(1, "-", 1);
    v = -v;
  }
  if (v == 0) {
    write(1, "0", 1);
    return;
  }
  while (v) {
    tmp[i++] = '0' + (v % 10);
    v /= 10;
  }
  while (i)
    write(1, &tmp[--i], 1);
}

// --- a reentrant serialized-IR emitter (no global cursor — each worker owns its `Emit`) -------
// The binary layout mirrors `crates/temen-encode` (LEB128 + one-byte opcodes), exactly as
// `jit_demo.c` builds it, but the output cursor is threaded through `Emit` so concurrent workers
// never clobber a shared `n_out`.
typedef struct {
  char *buf;
  int n;
} Emit;

static void eb(Emit *e, int v) { e->buf[e->n++] = (char)v; }

static void uleb(Emit *e, unsigned long v) {
  for (;;) {
    int b7 = v & 0x7f;
    v >>= 7;
    if (v) {
      eb(e, b7 | 0x80);
    } else {
      eb(e, b7);
      return;
    }
  }
}

static void sleb(Emit *e, long v) {
  for (;;) {
    int b7 = v & 0x7f;
    v >>= 7; // arithmetic shift: sign-extends
    int done = (v == 0 && !(b7 & 0x40)) || (v == -1 && (b7 & 0x40));
    eb(e, done ? b7 : (b7 | 0x80));
    if (done)
      return;
  }
}

// v17 (#2596): a function body follows its length in bytes. The body is written before its length
// is known, so the length is a four-byte LEB128 placeholder, patched when the body ends (a padded
// LEB128 decodes as any other).
static long body_begin(Emit *e) {
  long at = e->n;
  for (int k = 0; k < 4; k++)
    eb(e, 0);
  return at;
}

static void body_end(Emit *e, long at) {
  unsigned long n = (unsigned long)(e->n - at - 4);
  for (int k = 0; k < 4; k++)
    e->buf[at + k] = (char)(((n >> (7 * k)) & 0x7f) | (k < 3 ? 0x80 : 0));
}

// Emit a one-function unit `(i64 a, i64 b) -> (i64)` (the raw shape `__vm_jit_invoke2` calls)
// computing `a * k + b + w` as straight-line IR. `k`/`w` are worker-specific, so each worker JITs a
// genuinely distinct unit. Opcodes mirror temen-encode (v17): 0x40 = i64.add and 0x42 = i64.mul of an
// immediate (+ uleb operand index, sleb immediate); 0x4F 0x00 = i64.add of two values (+ uleb operand
// indices); 0x83 = return.
static long emit_unit(char *buf, long k, long w) {
  Emit e = {buf, 0};
  // Header: the unified TEMEN wire header (WIRE.md) — 16 bytes, little-endian:
  // magic "TEMEN\0\0\0", u16 kind (0 = module), u16 version, u32 flags (0; reserved bits
  // fail closed). Mirrors `temen_encode::wire::write_header`.
  eb(&e, 'T'); eb(&e, 'E'); eb(&e, 'M'); eb(&e, 'E'); eb(&e, 'N');
  eb(&e, 0); eb(&e, 0); eb(&e, 0);
  eb(&e, 0); eb(&e, 0);                 // kind = module
  eb(&e, (22) & 0xff); eb(&e, (22) >> 8); // version (u16)
  eb(&e, 0); eb(&e, 0); eb(&e, 0); eb(&e, 0); // flags
  // Memory descriptor: present, size_log2 17 — must match this module's window (the validator's
  // memory-match precondition), which chibicc keeps at the 64 KiB default for a small program.
  eb(&e, 1);
  eb(&e, 17);
  eb(&e, 0); // no shadow arena (v11: the durable arena is module-declared; this unit spawns nothing)
  eb(&e, 0); eb(&e, 0); // empty v20 symbol table (nsyms=0, total_bytes=0)
  eb(&e, 0); // no data segments
  eb(&e, 0); // no data-image funcref slots (v13 section)
  eb(&e, 0); // no imports — self-contained unit (v2 import section)
  eb(&e, 0); // no exports — invoked by handle, not by name (v3 export section)
  eb(&e, 0); // no interfaces (v6 interface section)
  eb(&e, 0); // no impl exports (v5 impl-export section)
  // v21 (#3493): func_sig_pool (1 entry: (i64, i64) -> (i64)) + func_sigs.
  eb(&e, 1);
  eb(&e, 2);
  eb(&e, 1);
  eb(&e, 1);
  eb(&e, 1);
  eb(&e, 1);
  eb(&e, 1); // one function
  eb(&e, 0); // func 0 -> sig 0
  long body = body_begin(&e);
  // One block (v21: entry block 0 omits its params; v22: no captures).
  eb(&e, 1);
  eb(&e, 0); // its parent: none, it is the entry (v14)
  // 3 instructions: mul by k, add b, add w.
  uleb(&e, 3);
  // v2 = i64.mul v0 k   (v22 delta at cur_val=2: v0->1)
  eb(&e, 0x42);
  uleb(&e, 1);
  sleb(&e, k);
  // v3 = i64.add v2 v1  (v22 delta at cur_val=3: v2->0, v1->1)
  eb(&e, 0x4F);
  eb(&e, 0);
  uleb(&e, 0);
  uleb(&e, 1);
  // v4 = i64.add v3 w   (v22 delta at cur_val=4: v3->0)
  eb(&e, 0x40);
  uleb(&e, 0);
  sleb(&e, w);
  // return v4           (v22 delta at cur_val=5: v4->0)
  eb(&e, 0x83);
  uleb(&e, 1);
  uleb(&e, 0);
  body_end(&e, body);
  return e.n;
}

// The C reference the JITed unit must match.
static long ref_unit(long a, long b, long k, long w) { return a * k + b + w; }

static long g_bad[NWORKERS]; // per-worker mismatch count (disjoint index, read by main after join)

// One worker: emit a distinct unit, compile it (concurrently with its siblings), invoke the native
// code across a grid, and tally any disagreement with the C reference.
static void *worker(void *arg) {
  long me = (long)arg;
  long k = 2 + me;     // a per-worker multiplier
  long w = me * 1000;  // and a per-worker bias — so every worker JITs a different function
  char buf[256];       // this worker's own blob, at its own pthread-stack address
  long n = emit_unit(buf, k, w);
  long code = __vm_jit_compile(buf, n);
  if (code < 0) {
    g_bad[me] = 1000 + (-code); // surface a compile failure as a large nonzero
    return 0;
  }
  long bad = 0;
  for (long a = -4; a <= 4; a++)
    for (long b = -4; b <= 4; b++)
      if (__vm_jit_invoke2(code, a, b) != ref_unit(a, b, k, w))
        bad++;
  __vm_jit_release(code);
  g_bad[me] = bad;
  return 0;
}

int main(void) {
  pthread_t workers[NWORKERS];
  for (long i = 0; i < NWORKERS; i++)
    pthread_create(&workers[i], 0, worker, (void *)i);
  for (int i = 0; i < NWORKERS; i++)
    pthread_join(workers[i], 0);

  long bad = 0;
  for (int i = 0; i < NWORKERS; i++)
    bad += g_bad[i];

  put_i64(bad); // 0 = every worker's concurrently-JITed unit agreed with the reference
  write(1, "\n", 1);
  return 0;
}
