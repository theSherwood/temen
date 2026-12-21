// **Hot reload / live patching** over the in-guest dynamic linker (DESIGN.md §22): redefining a
// symbol gives it a *new* slot, but units already linked to the *old* one keep their binding — old
// callers stay pinned to the old version, new callers bind to the new. This is the slot model's
// live-patch behaviour, made concrete.
//
//   vm_dlopen("f", a+100)   — f v1
//   vm_dlopen("g", caller)  — g calls f BY NAME → binds f v1's slot
//   vm_dlopen("f", a+200)   — HOT RELOAD: f v2 at a new slot (v1's slot stays installed for g)
//   vm_dlopen("h", caller)  — h calls f BY NAME → binds f v2's slot
//   g(5) = 105   (pinned to f v1: a+100)
//   h(5) = 205   (sees f v2: a+200)
//
// `g` and `h` are the *same* unit bytes loaded at different times; the only difference is which `f`
// was current when each was linked. Driven by `c_frontend.rs::c_guest_jit_hotreload_demo`
// (interp == JIT). Run standalone:
//
//   cargo run -p temen-run -- crates/temen-run/demos/jit/jit_hotreload.c

#include <temen.h>
#include <vm_dl.h>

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

// --- the byte emitter (serialized Temen IR v2), as in the other jit demos -----------------------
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
    v >>= 7;
    int done = (v == 0 && !(b7 & 0x40)) || (v == -1 && (b7 & 0x40));
    eb(buf, done ? b7 : (b7 | 0x80));
    if (done)
      return;
  }
}
static void emit_header(char *buf) {
  n_out = 0;
  // Header: the unified TEMEN wire header (WIRE.md) — 16 bytes, little-endian:
  // magic "TEMEN\0\0\0", u16 kind (0 = module), u16 version, u32 flags (0; reserved bits
  // fail closed). Mirrors `temen_encode::wire::write_header`.
  eb(buf, 'T'); eb(buf, 'E'); eb(buf, 'M'); eb(buf, 'E'); eb(buf, 'N');
  eb(buf, 0); eb(buf, 0); eb(buf, 0);
  eb(buf, 0); eb(buf, 0);                 // kind = module
  eb(buf, (22) & 0xff); eb(buf, (22) >> 8); // version (u16)
  eb(buf, 0); eb(buf, 0); eb(buf, 0); eb(buf, 0); // flags
  eb(buf, 1);
  eb(buf, 17);
  eb(buf, 0); // no shadow arena (v11: the durable arena is module-declared; this unit spawns nothing)
}
static void emit_i64_pair_sig(char *buf) {
  eb(buf, 2);
  eb(buf, 1);
  eb(buf, 1);
  eb(buf, 1);
  eb(buf, 1);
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

// `f(a, b) = a + k`, self-contained. Values: v0,v1 = params; v2 = a + k.
static long emit_adder(char *buf, long k) {
  emit_header(buf);
  eb(buf, 0); eb(buf, 0); // empty v20 symbol table (nsyms=0, total_bytes=0)
  eb(buf, 0); // no data segments
  eb(buf, 0); // no data-image funcref slots (v13 section)
  eb(buf, 0); // 0 imports
  eb(buf, 0); // 0 exports (v3 export section)
  eb(buf, 0); // 0 interfaces (v6 interface section)
  eb(buf, 0); // 0 impl exports (v5 impl-export section)
  eb(buf, 1); // 1 pooled func sig (v21)
  emit_i64_pair_sig(buf);
  eb(buf, 1); // 1 function
  eb(buf, 0); // func 0 -> sig 0
  long body = body_begin(buf);
  eb(buf, 1); // 1 block (v21: entry block 0 omits its params; v22: no captures)
  eb(buf, 0); // its parent: none, it is the entry (v14)
  eb(buf, 1);    // 1 instruction
  eb(buf, 0x40); // v2 = i64.add v0 k (v22 delta at cur_val=2: v0->1)
  uleb(buf, 1);
  sleb(buf, k);
  eb(buf, 0x83); // return v2         (v22 delta at cur_val=3: v2->0)
  uleb(buf, 1);
  uleb(buf, 0);
  body_end(buf, body);
  return n_out;
}
// `caller(a, b) = f(a, b)` — imports `f` by name (idx 0) and forwards. The *same* bytes are loaded
// as `g` and `h`; each binds to whichever `f` is current at load. Values: v2 = handle const; v3 = f.
static long emit_caller(char *buf) {
  emit_header(buf);
  // v20 symbol table: 1 symbol ("f"), total_bytes=1, len[0]=1, blob="f".
  eb(buf, 1); eb(buf, 1); eb(buf, 1); eb(buf, 'f');
  eb(buf, 0); // no data segments
  eb(buf, 0); // no data-image funcref slots (v13 section)
  eb(buf, 1); // 1 import: SymId 0 ("f") -> func type 0 (v20)
  uleb(buf, 0); // SymId 0 ("f")
  eb(buf, 0);   // shape tag: func
  uleb(buf, 0); //   -> type entry 0
  eb(buf, 0);   // mode: required (v4)
  eb(buf, 0); // 0 exports (v3 export section)
  eb(buf, 1); // 1 type entry (v7 type section)
  eb(buf, 0); //   tag: Func
  emit_i64_pair_sig(buf);
  eb(buf, 0); // 0 impl exports (v5 impl-export section)
  eb(buf, 1); // 1 pooled func sig (v21)
  emit_i64_pair_sig(buf);
  eb(buf, 1); // 1 function
  eb(buf, 0); // func 0 -> sig 0
  long body = body_begin(buf);
  eb(buf, 1); // 1 block (v21: entry block 0 omits its params; v22: no captures)
  eb(buf, 0); // its parent: none, it is the entry (v14)
  eb(buf, 2);    // 2 instructions
  eb(buf, 0x10); // v2 = i32.const 0  (import handle placeholder)
  sleb(buf, 0);
  eb(buf, 0x7B); // v3 = call.sym "f" (v22 delta at cur_val=3: v2->0, v0->2, v1->1)
  uleb(buf, 0);
  uleb(buf, 0); // handle = v2
  eb(buf, 2);   // 2 args
  uleb(buf, 2);
  uleb(buf, 1);
  eb(buf, 0x83); // return v3         (v22 delta at cur_val=4: v3->0)
  uleb(buf, 1);
  uleb(buf, 0);
  body_end(buf, body);
  return n_out;
}

int main() {
  static char buf[256];

  if (vm_dlopen("f", buf, emit_adder(buf, 100)) < 0) { // f v1 = a + 100
    puts1("f v1 load failed\n");
    return 1;
  }
  if (vm_dlopen("g", buf, emit_caller(buf)) < 0) { // g links to f v1 by name
    puts1("g load failed\n");
    return 1;
  }
  if (vm_dlopen("f", buf, emit_adder(buf, 200)) < 0) { // HOT RELOAD: f v2 = a + 200
    puts1("f v2 reload failed\n");
    return 1;
  }
  if (vm_dlopen("h", buf, emit_caller(buf)) < 0) { // h links to f v2 by name
    puts1("h load failed\n");
    return 1;
  }

  puts1("g(5) = ");
  put_i64(vm_dlcall2("g", 5, 0)); // f v1: 5 + 100 = 105
  puts1("  [pinned to f v1: a+100]\n");
  puts1("h(5) = ");
  put_i64(vm_dlcall2("h", 5, 0)); // f v2: 5 + 200 = 205
  puts1("  [sees f v2: a+200]\n");
  puts1("hot reload: old callers keep the old binding\n");
  return 0;
}
