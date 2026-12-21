// A guest-side **linking loader** in C (DESIGN.md §22): build up a set of functions at runtime where
// each one may call earlier ones **by name**, using the `vm_dlopen`/`vm_dlsym`/`vm_dlclose` library
// (`<vm_dl.h>`) over the `Jit` capability. This is the guest-C twin of the `dynlink_repl.rs` harness:
// a growing symbol table where definitions persist and compose by name — `dlopen` for Temen, in-sandbox.
//
// The guest emits three units and `vm_dlopen`s each under a name:
//   * `add(a, b) = a + b`                       — a leaf (no imports)
//   * `mul(a, b) = a * b`                        — a leaf
//   * `poly(a, b) = add(mul(a, a), b) = a*a + b` — imports `mul` AND `add` **by name**
// `poly`'s imports are resolved against the loader's registry, re-verified, and installed; calling it
// dispatches through the shared table to the installed `add`/`mul`. `poly(5,2)=27`, `poly(3,4)=13`.
// Then `vm_dlclose("poly")` unloads it and `vm_dlsym` confirms it's gone.
//
// Driven by `c_frontend.rs::c_guest_jit_dlopen_demo` (interp == JIT differential). Run standalone:
//
//   cargo run -p temen-run -- crates/temen-run/demos/jit/jit_dlopen.c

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

// --- the byte emitter: serialized Temen IR (binary `temen-encode` v2), as in jit_link.c -----------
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
// Magic + version + memory(16) + 0 data segments + 0 funcref slots (common to every unit).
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
// A `(i64, i64) -> (i64)` signature.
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

// `(a, b) -> a <op> b`, self-contained: 0x4F (an i64 binop of two values), then the BinOp index
// `op` (0 = add, 2 = mul).
static long emit_binop(char *buf, int op) {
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
  eb(buf, 1);      // 1 instruction
  eb(buf, 0x4F); // v2 = <op> v0 v1 (v22 delta at cur_val=2: v0->1, v1->0)
  eb(buf, op);
  uleb(buf, 1);
  uleb(buf, 0);
  eb(buf, 0x83); // return v2       (v22 delta at cur_val=3: v2->0)
  uleb(buf, 1);
  uleb(buf, 0);
  body_end(buf, body);
  return n_out;
}
// `poly(a, b) = add(mul(a, a), b)` — imports `mul` (idx 0) and `add` (idx 1) by name.
// Values: v0,v1 = params; v2 = handle const; v3 = mul(a,a); v4 = handle const; v5 = add(v3,b).
static long emit_poly(char *buf) {
  emit_header(buf);
  // v20 symbol table: 2 symbols ("mul", "add"), total_bytes=6, lens=[3, 3], blob="muladd".
  eb(buf, 2); eb(buf, 6); eb(buf, 3); eb(buf, 3);
  eb(buf, 'm'); eb(buf, 'u'); eb(buf, 'l');
  eb(buf, 'a'); eb(buf, 'd'); eb(buf, 'd');
  eb(buf, 0); // no data segments
  eb(buf, 0); // no data-image funcref slots (v13 section)
  eb(buf, 2); // 2 imports (v20 SymId + shape ref)
  uleb(buf, 0); // SymId 0 ("mul")
  eb(buf, 0);   // shape tag: func
  uleb(buf, 0); //   -> type entry 0
  eb(buf, 0);   // mode: required (v4)
  uleb(buf, 1); // SymId 1 ("add")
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
  eb(buf, 4);    // 4 instructions
  eb(buf, 0x10); // v2 = i32.const 0  (import handle placeholder)
  sleb(buf, 0);
  eb(buf, 0x7B); // v3 = call.sym "mul" (v22 delta at cur_val=3: v2->0, v0->2, v0->2)
  uleb(buf, 0);
  uleb(buf, 0); // handle = v2
  eb(buf, 2);   // 2 args
  uleb(buf, 2);
  uleb(buf, 2);
  eb(buf, 0x10); // v4 = i32.const 0  (import handle placeholder)
  sleb(buf, 0);
  eb(buf, 0x7B); // v5 = call.sym "add" (v22 delta at cur_val=5: v4->0, v3->1, v1->3)
  uleb(buf, 1);
  uleb(buf, 0); // handle = v4
  eb(buf, 2);   // 2 args
  uleb(buf, 1);
  uleb(buf, 3);
  eb(buf, 0x83); // return v5           (v22 delta at cur_val=6: v5->0)
  uleb(buf, 1);
  uleb(buf, 0);
  body_end(buf, body);
  return n_out;
}

int main() {
  static char buf[256];

  // Load the two leaves, then `poly` — which links to both **by name** at load.
  if (vm_dlopen("add", buf, emit_binop(buf, 0)) < 0 ||
      vm_dlopen("mul", buf, emit_binop(buf, 2)) < 0) {
    puts1("leaf load failed\n");
    return 1;
  }
  long ps = vm_dlopen("poly", buf, emit_poly(buf));
  if (ps < 0) {
    puts1("poly load failed: ");
    put_i64(ps);
    puts1("\n");
    return 1;
  }

  puts1("poly(5, 2) = ");
  put_i64(vm_dlcall2("poly", 5, 2)); // add(mul(5,5),2) = 27
  puts1("\n");
  puts1("poly(3, 4) = ");
  put_i64(vm_dlcall2("poly", 3, 4)); // add(mul(3,3),4) = 13
  puts1("\n");

  // `vm_dlclose` unloads a symbol; `vm_dlsym` then reports it gone.
  vm_dlclose("poly");
  puts1(vm_dlsym("poly") < 0 ? "poly unloaded; dlsym -> -1\n" : "poly STILL loaded\n");
  puts1("linked by name via vm_dlopen/vm_dlsym/vm_dlclose\n");
  return 0;
}
