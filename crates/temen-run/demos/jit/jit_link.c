// Guest-side **dynamic linking** in C (DESIGN.md §22): a guest program that loads a separately
// "compiled" code unit which references another unit **by name**, and links them at runtime — the
// `dlopen`/`dlsym` story, done entirely inside the sandbox over the `Jit` capability.
//
// The guest emits two serialized Temen IR units byte-by-byte (the binary `temen-encode` v2 format):
//   * `service(a, b) = a*a + b`            — self-contained; compiled then **installed** into the
//                                            shared call.dyn table, yielding a slot.
//   * `client(a, b) = F(a, b) + 100`       — carries an **unresolved import** `F`; it knows the
//                                            service only by the name "F".
// The guest then builds a tiny **symbol table** binding "F" -> the service's slot and hands the
// client + table to `__vm_jit_compile_linked` (iface 11 op 5). The host resolves the import by
// name, **re-verifies**, and compiles — so the client reaches the service through the table by name,
// exactly like a loaded `.so` calling a symbol the loader resolved. `client(5, 2) = (25+2)+100 = 127`.
//
// Driven by `c_frontend.rs::c_guest_jit_link_demo` (interp == JIT differential). Run standalone:
//
//   cargo run -p temen-run -- crates/temen-run/demos/jit/jit_link.c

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

// --- the byte emitter: serialized Temen IR (binary `temen-encode` v2) ---------------------------
// One-byte opcodes + LEB128, mirroring `crates/temen-encode`. Value operands are block-local indices
// (block params first, then each instruction's result). `n_out` is the running write cursor.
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

// The header common to every unit: magic + version + memory(16) + 0 data segments + 0 funcref
// slots. Leaves the import count, function count, and bodies to the caller (they differ between
// service and client).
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
  eb(buf, 1);  // memory present
  eb(buf, 17); // size_log2 = 17 (must match this module's 128 KiB window, #1059 NULL guard)
  eb(buf, 0); // no shadow arena (v11: the durable arena is module-declared; this unit spawns nothing)
}

// A `(i64, i64) -> (i64)` signature: params (count 2, both i64=1), results (count 1, i64).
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

// `service(a, b) = a*a + b` — a self-contained unit (no imports). Opcodes: 0x42 = i64.mul,
// 0x40 = i64.add, 0x83 = return. Values: v0,v1 = params; v2 = mul; v3 = add.
static long emit_service(char *buf) {
  emit_header(buf);
  eb(buf, 0); eb(buf, 0); // empty v20 symbol table (nsyms=0, total_bytes=0)
  eb(buf, 0); // no data segments
  eb(buf, 0); // no data-image funcref slots (v13 section)
  eb(buf, 0); // 0 imports
  eb(buf, 0); // 0 exports (v3 export section)
  eb(buf, 0); // 0 interfaces (v6)
  eb(buf, 0); // 0 impl exports (v5 impl-export section)
  eb(buf, 1); // 1 pooled func sig (v21)
  emit_i64_pair_sig(buf);
  eb(buf, 1); // 1 function
  eb(buf, 0); // func 0 -> sig 0
  long body = body_begin(buf);
  eb(buf, 1); // 1 block (v21: entry block 0 omits its params; v22: no captures)
  eb(buf, 0); // its parent: none, it is the entry (v14)
  eb(buf, 2);     // 2 instructions
  eb(buf, 0x4F);  // v2 = i64.mul v0 v0 (v22 delta at cur_val=2: v0->1, v0->1)
  eb(buf, 2);
  uleb(buf, 1);
  uleb(buf, 1);
  eb(buf, 0x4F);  // v3 = i64.add v2 v1 (v22 delta at cur_val=3: v2->0, v1->1)
  eb(buf, 0);
  uleb(buf, 0);
  uleb(buf, 1);
  eb(buf, 0x83);  // return v3          (v22 delta at cur_val=4: v3->0)
  uleb(buf, 1);
  uleb(buf, 0);
  body_end(buf, body);
  return n_out;
}

// `client(a, b) = F(a, b) + 100`, where `F` is an **unresolved symbol** the loader binds by name.
// Opcodes: 0x10 = i32.const (the symbol's handle placeholder — patched to the resolved slot and
// reused as the call.dyn index), 0x7B = call.sym (v8 link form), 0x40 = i64.add of an immediate.
// Values: v0,v1 = params; v2 = handle const; v3 = F(a,b); v4 = v3+100.
static long emit_client(char *buf) {
  emit_header(buf);
  // v20 symbol table: 1 symbol ("F"), total_bytes=1, len[0]=1, blob="F".
  eb(buf, 1); eb(buf, 1); eb(buf, 1); eb(buf, 'F');
  eb(buf, 0); // no data segments
  eb(buf, 0); // no data-image funcref slots (v13 section)
  // Import section (v8; v20 SymId): one import, SymId 0 ("F") : func -> type entry 0.
  eb(buf, 1); // 1 import
  uleb(buf, 0);           // SymId 0 ("F")
  eb(buf, 0);             // shape tag: func
  uleb(buf, 0);           //   -> type entry 0
  eb(buf, 0);             // mode: required (v4)
  eb(buf, 0);             // 0 exports (v3 export section)
  eb(buf, 1);             // 1 type entry (v7 type section)
  eb(buf, 0);             //   tag: Func
  emit_i64_pair_sig(buf); //   (i64, i64) -> (i64)
  eb(buf, 0);             // 0 impl exports (v5 impl-export section)
  eb(buf, 1);             // 1 pooled func sig (v21)
  emit_i64_pair_sig(buf);
  eb(buf, 1);             // 1 function
  eb(buf, 0);             // func 0 -> sig 0
  long body = body_begin(buf);
  eb(buf, 1); // 1 block (v21: entry block 0 omits its params; v22: no captures)
  eb(buf, 0); // its parent: none, it is the entry (v14)
  eb(buf, 3);    // 3 instructions
  eb(buf, 0x10); // v2 = i32.const 0  (import handle placeholder)
  sleb(buf, 0);
  eb(buf, 0x7B);          // v3 = call.sym "F" (v22 delta at cur_val=3: v2->0, v0->2, v1->1)
  uleb(buf, 0);           //   import index 0
  uleb(buf, 0);           //   handle operand = v2
  eb(buf, 2);             //   2 args
  uleb(buf, 2);           //     v0
  uleb(buf, 1);           //     v1
  eb(buf, 0x40); // v4 = i64.add v3 100 (v22 delta at cur_val=4: v3->0)
  uleb(buf, 0);
  sleb(buf, 100);
  eb(buf, 0x83); // return v4           (v22 delta at cur_val=5: v4->0)
  uleb(buf, 1);
  uleb(buf, 0);
  body_end(buf, body);
  return n_out;
}

int main() {
  static char svc_buf[128];
  static char cli_buf[128];
  static char symtab[16];

  // 1) Compile + install the service → its call.dyn table slot.
  long svc_len = emit_service(svc_buf);
  long svc = __vm_jit_compile(svc_buf, svc_len);
  if (svc < 0) {
    puts1("service compile failed: ");
    put_i64(svc);
    puts1("\n");
    return 1;
  }
  long slot = __vm_jit_install(svc);
  if (slot < 0) {
    puts1("service install failed: ");
    put_i64(slot);
    puts1("\n");
    return 1;
  }

  // 2) Build the symbol table binding "F" -> that slot (the loader's registry), using the slot the
  //    install actually returned — `[count=1][namelen=1]['F'][kind=0/Slot][slot uleb]`.
  n_out = 0;
  uleb(symtab, 1);            // 1 entry
  uleb(symtab, 1);            // name length
  eb(symtab, 'F');           // name
  eb(symtab, 0);             // kind 0 = Slot
  uleb(symtab, (unsigned long)slot);
  long st_len = n_out;

  // 3) Compile the client, resolving its import `F` by name against the table — host-assisted.
  long cli_len = emit_client(cli_buf);
  long cli = __vm_jit_compile_linked(cli_buf, cli_len, symtab, st_len);
  if (cli < 0) {
    puts1("linked compile failed: ");
    put_i64(cli);
    puts1("\n");
    return 1;
  }

  // 4) Invoke the client — it reaches the installed service through the table, by name.
  long r = __vm_jit_invoke2(cli, 5, 2);
  puts1("client(5, 2) = ");
  put_i64(r);
  puts1(r == 127 ? "  [linked by name: service(5,2)+100]\n" : "  [WRONG]\n");
  return r == 127 ? 0 : 1;
}
