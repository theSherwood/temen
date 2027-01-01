/* Probe for the **configurable Fs capability** (temen-run's `fs::mem_fs`/`fs::host_fs`): resolve the
 * embedder-granted capability by name (`__vm_cap_resolve`, §7 self.resolve) and drive the whole
 * op protocol through `__vm_host_call` (§7 host-defined capability, the wasm-import analogue) —
 * open/write/close, reopen/seek/read-back, rename, append, remove, truncate (shrink-discard /
 * grow-zero-fill / read-only refusal), sync, replace, and the attenuation refusals (`..`/absolute
 * paths). Exit 0 iff every step behaved; any failure returns its step number.
 *
 * The committed `fs_probe.ll` is this file compiled with clang 18, from the repository root:
 * `clang -O2 -emit-llvm -c crates/temen-llvm/tests/fixtures/fs_probe.c -o fs_probe.bc`, then
 * `llvm-dis fs_probe.bc -o crates/temen-llvm/tests/fixtures/fs_probe.ll` (regenerate the same way
 * after editing).
 *
 * Phase B (host-fs verification) is keyed on a `seed.txt` the embedder may pre-place in the granted
 * root: when present, its content is verified and an `out.txt` is written AND LEFT BEHIND, so the
 * Rust test can assert the bytes really landed in the real directory. Under `mem_fs` (fresh, empty)
 * the phase is skipped — the same binary runs against both backends. */

extern int __vm_cap_resolve(const char *name, long len);
extern long __vm_region_len(int r);
extern long __vm_region_map_any(int r, long off, long len, int prot, int repeat);
int printf(const char *, ...);

const char __temen_iface__fs[] =
    "fs { open: (i64, i64, i64) -> (i64); read: (i64, i64, i64) -> (i64); "
    "write: (i64, i64, i64) -> (i64); seek: (i64, i64, i64) -> (i64); "
    "close: (i64) -> (i64); remove: (i64, i64) -> (i64); "
    "rename: (i64, i64, i64, i64) -> (i64); truncate: (i64, i64) -> (i64); "
    "sync: (i64) -> (i64); replace: (i64, i64, i64, i64) -> (i64) }";
extern long __temen_op__fs__open(long path_off, long path_len, long flags);
extern long __temen_op__fs__read(long fd, long buf_off, long len);
extern long __temen_op__fs__write(long fd, long buf_off, long len);
extern long __temen_op__fs__seek(long fd, long whence, long off);
extern long __temen_op__fs__close(long fd);
extern long __temen_op__fs__remove(long path_off, long path_len);
extern long __temen_op__fs__rename(long from_off, long from_len, long to_off, long to_len);
extern long __temen_op__fs__truncate(long fd, long len);
extern long __temen_op__fs__sync(long fd);
extern long __temen_op__fs__replace(long path_off, long path_len, long data_off, long data_len);

enum { O_READ = 1, O_WRITE = 2, O_APPEND = 4, O_TRUNC = 8, O_CREATE = 16 };

static char *msg;
static long msg_cap;

static void put_bytes(long off, const char *s, long n) {
  for (long i = 0; i < n; i++) msg[off + i] = s[i];
}
static long fs_open(const char *p, long pl, long fl) {
  put_bytes(0, p, pl);
  return __temen_op__fs__open(0, pl, fl);
}
static long fs_write(long fd, const char *s, long n) {
  put_bytes(0, s, n);
  return __temen_op__fs__write(fd, 0, n);
}
static long fs_read(long fd, char *dst, long n) {
  long r = __temen_op__fs__read(fd, 0, n);
  if (r > 0) {
    for (long i = 0; i < r; i++) dst[i] = msg[i];
  }
  return r;
}
static long fs_rename(const char *a, long al, const char *b, long bl) {
  put_bytes(0, a, al);
  put_bytes(al, b, bl);
  return __temen_op__fs__rename(0, al, al, bl);
}
static long fs_remove(const char *p, long pl) {
  put_bytes(0, p, pl);
  return __temen_op__fs__remove(0, pl);
}
static long fs_replace(const char *p, long pl, const char *d, long dl) {
  put_bytes(0, p, pl);
  put_bytes(pl, d, dl);
  return __temen_op__fs__replace(0, pl, pl, dl);
}

int main(void) {
  int r = __vm_cap_resolve("fs.msg", 6);
  if (r < 0) return 1;
  msg_cap = __vm_region_len(r);
  long base = msg_cap > 0 ? __vm_region_map_any(r, 0, msg_cap, 3, 1) : -1;
  if (base < 0) return 1;
  msg = (char *)base;

  /* create + write */
  long fd = fs_open("hello.txt", 9, O_WRITE | O_CREATE | O_TRUNC);
  if (fd < 0) return 2;
  if (fs_write(fd, "hello, fs!", 10) != 10) return 3;
  if (__temen_op__fs__close(fd) != 0) return 4;

  /* reopen read-only: size via seek-end, absolute seek, read-back */
  fd = fs_open("hello.txt", 9, O_READ);
  if (fd < 0) return 5;
  if (__temen_op__fs__seek(fd, 2, 0) != 10) return 6;
  if (__temen_op__fs__seek(fd, 0, 7) != 7) return 7;
  char buf[16];
  long n = fs_read(fd, buf, 16);
  if (n != 3) return 8;
  if (buf[0] != 'f' || buf[1] != 's' || buf[2] != '!') return 9;
  if (fs_read(fd, buf, 16) != 0) return 10; /* EOF */
  if (fs_write(fd, "x", 1) >= 0) return 11; /* read-only fd refuses writes */
  if (__temen_op__fs__close(fd) != 0) return 12;

  /* rename: old name gone, new name readable */
  if (fs_rename("hello.txt", 9, "world.txt", 9) != 0) return 13;
  if (fs_open("hello.txt", 9, O_READ) >= 0) return 14;
  fd = fs_open("world.txt", 9, O_READ);
  if (fd < 0) return 15;
  if (__temen_op__fs__close(fd) != 0) return 16;

  /* append grows the file at its end */
  fd = fs_open("world.txt", 9, O_APPEND | O_CREATE);
  if (fd < 0) return 17;
  if (fs_write(fd, "++", 2) != 2) return 18;
  if (__temen_op__fs__close(fd) != 0) return 19;
  fd = fs_open("world.txt", 9, O_READ);
  if (__temen_op__fs__seek(fd, 2, 0) != 12) return 20;
  if (__temen_op__fs__close(fd) != 0) return 21;

  /* remove: gone afterwards; missing files stay errors */
  if (fs_remove("world.txt", 9) != 0) return 22;
  if (fs_open("world.txt", 9, O_READ) >= 0) return 23;
  if (fs_remove("world.txt", 9) >= 0) return 24;

  /* truncate: shrink discards, grow zero-fills; read-only fds refuse; sync succeeds on any fd */
  fd = fs_open("trunc.txt", 9, O_READ | O_WRITE | O_CREATE | O_TRUNC);
  if (fd < 0) return 34;
  if (fs_write(fd, "0123456789", 10) != 10) return 35;
  if (__temen_op__fs__truncate(fd, 4) != 0) return 36;
  if (__temen_op__fs__sync(fd) != 0) return 37;
  if (__temen_op__fs__seek(fd, 2, 0) != 4) return 38; /* shrunk */
  if (__temen_op__fs__truncate(fd, 6) != 0) return 39;
  if (__temen_op__fs__seek(fd, 0, 3) != 3) return 40;
  n = fs_read(fd, buf, 16);
  if (n != 3) return 41;
  if (buf[0] != '3' || buf[1] != 0 || buf[2] != 0) return 42; /* grow zero-filled */
  if (__temen_op__fs__close(fd) != 0) return 43;
  fd = fs_open("trunc.txt", 9, O_READ);
  if (fd < 0) return 44;
  if (__temen_op__fs__truncate(fd, 0) >= 0) return 45; /* read-only fd refuses truncate */
  if (__temen_op__fs__close(fd) != 0) return 46;
  if (fs_remove("trunc.txt", 9) != 0) return 47;

  /* replace (#2510): the file holds exactly the new bytes, a descriptor open on the old bytes
   * keeps them, and a directory is refused (-EISDIR) */
  fd = fs_open("rep.txt", 7, O_WRITE | O_CREATE | O_TRUNC);
  if (fd < 0) return 48;
  if (fs_write(fd, "old!", 4) != 4) return 49;
  if (__temen_op__fs__close(fd) != 0) return 50;
  long old = fs_open("rep.txt", 7, O_READ);
  if (old < 0) return 51;
  if (fs_replace("rep.txt", 7, "brand new", 9) != 0) return 52;
  fd = fs_open("rep.txt", 7, O_READ);
  if (fs_read(fd, buf, 16) != 9 || buf[0] != 'b' || buf[8] != 'w') return 53;
  if (__temen_op__fs__close(fd) != 0) return 54;
  if (fs_read(old, buf, 16) != 4 || buf[0] != 'o' || buf[3] != '!') return 55;
  if (__temen_op__fs__close(old) != 0) return 56;
  if (fs_replace(".", 1, "x", 1) != -21) return 57;
  if (fs_remove("rep.txt", 7) != 0) return 58;

  /* attenuation: `..` and absolute paths are refused by protocol, on every backend */
  if (fs_open("../escape", 9, O_WRITE | O_CREATE) >= 0) return 25;
  if (fs_open("/etc/pass", 9, O_READ) >= 0) return 26;
  if (fs_open("a/../b.txt", 10, O_WRITE | O_CREATE) >= 0) return 27;

  /* phase B (host-fs only): verify a pre-seeded file, leave `out.txt` for the host to inspect */
  fd = fs_open("seed.txt", 8, O_READ);
  if (fd >= 0) {
    n = fs_read(fd, buf, 16);
    if (n != 4) return 28;
    if (buf[0] != 'S' || buf[1] != 'E' || buf[2] != 'E' || buf[3] != 'D') return 29;
    if (__temen_op__fs__close(fd) != 0) return 30;
    fd = fs_open("out.txt", 7, O_WRITE | O_CREATE | O_TRUNC);
    if (fd < 0) return 31;
    if (fs_write(fd, "GUEST", 5) != 5) return 32;
    if (__temen_op__fs__close(fd) != 0) return 33;
  }

  printf("fs probe ok\n");
  return 0;
}
