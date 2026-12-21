// Auto-compacting guest-driven JIT REPL (DESIGN.md §22): the **prompt body** of a long-lived REPL
// that JITs a fresh unit every prompt — and never exhausts the code arena, because the embedder
// recompacts between prompts.
//
// `cranelift-jit`'s code arena has no per-function free: every `__vm_jit_compile` consumes arena
// bytes and nothing is returned, so a REPL that compiles each prompt would eventually hit `-ENOMEM`.
// The reclaim (DESIGN.md §22) is **whole-module recompaction** at a quiescent point — and the only sound
// quiescent point is *between* prompts, when the guest has returned to the host. So this is not a
// standalone `cargo run` program like `jit_demo.c`: it is driven by the embedder's `temen_run::JitSession`,
// which re-enters this entry once per prompt over a **persistent window** and auto-compacts when the
// live code crosses a byte watermark. The guest never observes the reclaim — its accumulator and
// every result are byte-identical with compaction off vs on.
//
// Each prompt: build serialized Temen IR for the unit `(a, b) -> a*b + 10`, `__vm_jit_compile` it (a
// *fresh* compilation — new arena bytes — even though the blob is identical), `__vm_jit_invoke2` it
// with `(x, x)` where `x = prompt + 2`, then **release** the handle (so it becomes dead code the next
// compaction reclaims) and fold the result into a running accumulator. The accumulator and the prompt
// counter live in **zero-initialized BSS** globals — no `data` segment, so they are *not* re-applied
// when the session reseeds the window each prompt; they simply persist as carried window state. The
// per-prompt result is returned, so the embedder sees the REPL transcript.
//
// Driven by `c_frontend.rs::c_guest_jit_repl_compacts`, which runs many prompts with the watermark
// off and on and asserts identical results/window while the on-run's code-arena occupancy stays
// bounded by the live set. Run standalone, it executes exactly one prompt:
//
//   cargo run -p temen-run -- crates/temen-run/demos/jit/jit_repl.c

#include <temen.h>

int write(int fd, char *buf, long n);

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

// --- a serialized-IR emitter for one unit `(i64 a, i64 b) -> (i64)` = `a*b + 10` ---------------
// The binary layout mirrors `crates/temen-encode` (LEB128 + one-byte opcodes), exactly as
// `jit_demo.c` builds it. Opcodes: 0x11 = i64.const (+ sleb), 0x40 = i64.add, 0x42 = i64.mul
// (+ uleb operand indices), 0x83 = return.
static int n_out;

static void eb(char *buf, int v) { buf[n_out++] = (char)v; }

static void uleb(char *buf, unsigned long v) {
  for (;;) {
    int b7 = v & 0x7f;
    v >>= 7;
    if (v) {
      eb(buf, b7 | 0x80);
    } else {
      eb(buf, b7);
      return;
    }
  }
}

static void sleb(char *buf, long v) {
  for (;;) {
    int b7 = v & 0x7f;
    v >>= 7; // arithmetic shift: sign-extends
    int done = (v == 0 && !(b7 & 0x40)) || (v == -1 && (b7 & 0x40));
    eb(buf, done ? b7 : (b7 | 0x80));
    if (done)
      return;
  }
}

// v17 (#2596): a function body follows its length in bytes. The body is written before its length
// is known, so the length is a four-byte LEB128 placeholder, patched when the body ends (a padded
// LEB128 decodes as any other).
static long body_begin(char *buf) {
  long at = n_out;
  for (int k = 0; k < 4; k++)
    eb(buf, 0);
  return at;
}

static void body_end(char *buf, long at) {
  unsigned long n = (unsigned long)(n_out - at - 4);
  for (int k = 0; k < 4; k++)
    buf[at + k] = (char)(((n >> (7 * k)) & 0x7f) | (k < 3 ? 0x80 : 0));
}

static long emit_unit(char *buf) {
  n_out = 0;
  // Header: the unified TEMEN wire header (WIRE.md) — 16 bytes, little-endian:
  // magic "TEMEN\0\0\0", u16 kind (0 = module), u16 version, u32 flags (0; reserved bits
  // fail closed). Mirrors `temen_encode::wire::write_header`.
  eb(buf, 'T'); eb(buf, 'E'); eb(buf, 'M'); eb(buf, 'E'); eb(buf, 'N');
  eb(buf, 0); eb(buf, 0); eb(buf, 0);
  eb(buf, 0); eb(buf, 0);                 // kind = module
  eb(buf, (21) & 0xff); eb(buf, (21) >> 8); // version (u16)
  eb(buf, 0); eb(buf, 0); eb(buf, 0); eb(buf, 0); // flags
  // Memory descriptor: present, size_log2 17 — must match this module's window (the validator's
  // memory-match precondition), which chibicc keeps at the 64 KiB default for a small program.
  eb(buf, 1);
  eb(buf, 17);
  eb(buf, 0); // no shadow arena (v11: the durable arena is module-declared; this unit spawns nothing)
  eb(buf, 0); eb(buf, 0); // empty v20 symbol table (nsyms=0, total_bytes=0)
  eb(buf, 0); // no data segments
  eb(buf, 0); // no data-image funcref slots (v13 section)
  eb(buf, 0); // no imports — self-contained unit (v2 import section)
  eb(buf, 0); // no exports — invoked by handle, not by name (v3 export section)
  eb(buf, 0); // no interfaces (v6 interface section)
  eb(buf, 0); // no impl exports (v5 impl-export section)
  // v21 (#3493): func_sig_pool (1 entry: (i64, i64) -> (i64)) + func_sigs.
  eb(buf, 1);
  eb(buf, 2);
  eb(buf, 1);
  eb(buf, 1);
  eb(buf, 1);
  eb(buf, 1);
  eb(buf, 1); // one function
  eb(buf, 0); // func 0 -> sig 0
  long body = body_begin(buf);
  // One block (v21: entry block 0 omits its params).
  eb(buf, 1);
  eb(buf, 0); // its parent: none, it is the entry (v14)
  eb(buf, 0); // no captures (v14)
  // 2 instructions: mul, add 10.
  uleb(buf, 2);
  // v2 = i64.mul v0 v1   (a * b; 0x4F: an i64 binop of two values, then the BinOp index)
  eb(buf, 0x4F);
  eb(buf, 2);
  uleb(buf, 0);
  uleb(buf, 1);
  // v3 = i64.add v2 10   (an immediate: uleb operand index, sleb immediate)
  eb(buf, 0x40);
  uleb(buf, 2);
  sleb(buf, 10);
  // return v3
  eb(buf, 0x83);
  uleb(buf, 1);
  uleb(buf, 3);
  body_end(buf, body);
  return n_out;
}

// Persistent REPL state — zero-initialized BSS (no `data` segment), so the session's per-prompt
// window reseed leaves them untouched and they carry across prompts as ordinary window bytes.
static long g_acc;    // running accumulator (the REPL's "session state")
static long g_prompt; // how many prompts have run

int main(void) {
  char buf[256];
  long x = g_prompt + 2; // this prompt's input (matches the IR-level session test: x = i + 2)
  g_prompt++;

  long n = emit_unit(buf);
  long code = __vm_jit_compile(buf, n);
  if (code < 0) {
    puts1("jit compile failed: ");
    put_i64(code);
    puts1("\n");
    return (int)code;
  }
  long r = __vm_jit_invoke2(code, x, x); // x*x + 10
  __vm_jit_release(code);                // dead code now — the next compaction reclaims it

  g_acc += r;
  puts1("prompt ");
  put_i64(g_prompt);
  puts1(": +");
  put_i64(r);
  puts1(" -> acc=");
  put_i64(g_acc);
  puts1("\n");
  return (int)g_acc;
}
