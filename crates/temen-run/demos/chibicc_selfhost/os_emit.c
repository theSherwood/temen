/* Emit-object os bottom edge (SELFHOST_C.md §7, #3568) — the file-descriptor syscalls chibicc's
 * stdio (`chibicc_extra.c`) and `cc1_main.c` (`file_exists` → `stat`) call, for the path where
 * *chibicc itself* compiles the libc.
 *
 *   * **Stream** (fd 0/1/2) — `__vm_stream_write`/`__vm_stream_read` → the powerbox `Stream` cap.
 *   * **Filesystem** (fd≥3) — Universal B grouped `fs` interface + companion `fs.msg` `SharedRegion`.
 */

#include <sys/stat.h>

extern long __vm_stream_write(const void *buf, unsigned long n); /* → Stream op1 (stdout/stderr) */
extern long __vm_stream_read(void *buf, unsigned long n);        /* → Stream op0 (stdin) */
extern long __vm_resolve(const char *name, long len);
extern long __vm_region_len(int r);
extern long __vm_region_map_any(int r, long off, long len, int prot, int repeat);

const char __temen_iface__fs[] =
    "fs { open: (i64, i64, i64) -> (i64); read: (i64, i64, i64) -> (i64); "
    "write: (i64, i64, i64) -> (i64); seek: (i64, i64, i64) -> (i64); "
    "close: (i64) -> (i64); stat: (i64, i64, i64, i64) -> (i64) }";
extern long __temen_op__fs__open(long path_off, long path_len, long flags);
extern long __temen_op__fs__read(long fd, long buf_off, long len);
extern long __temen_op__fs__write(long fd, long buf_off, long len);
extern long __temen_op__fs__seek(long fd, long whence, long off);
extern long __temen_op__fs__close(long fd);
extern long __temen_op__fs__stat(long path_off, long path_len, long stat_off, long stat_cap);

enum { FS_O_READ = 1, FS_O_WRITE = 2, FS_O_APPEND = 4, FS_O_TRUNC = 8, FS_O_CREATE = 16 };

extern unsigned long strlen(const char *); /* mem_shim.c (same unity TU) */

static char *g_fs_msg;
static unsigned long g_fs_msg_cap;

static int fs_msg_ensure(void) {
  if (g_fs_msg)
    return 1;
  int r = (int)__vm_resolve("fs.msg", 6);
  if (r < 0)
    return 0;
  long cap = __vm_region_len(r);
  if (cap <= 0)
    return 0;
  long base = __vm_region_map_any(r, 0, cap, 3, 1);
  if (base < 0)
    return 0;
  g_fs_msg = (char *)base;
  g_fs_msg_cap = (unsigned long)cap;
  return 1;
}

static void fs_copy_bytes(char *dst, const char *src, unsigned long n) {
  for (unsigned long i = 0; i < n; i++)
    dst[i] = src[i];
}

/* The fs cap is rooted (it rejects absolute paths and `..` — the confinement seam in fs.rs), but chibicc
 * opens guest-absolute paths (`/in.c`, `/include/foo.h`). Strip leading slashes so "/" *is* the cap root;
 * confinement is unchanged (the cap still forbids `..`). A path that collapses to "" becomes ".". */
static const char *fs_norm(const char *path) {
  if (!path)
    return path;
  const char *p = path;
  while (*p == '/')
    p++;
  return *p ? p : ".";
}

/* ---- stream + file read/write: fd-dispatch (0/1/2 → Stream, ≥3 → fs cap) --------------------- */
long write(int fd, const void *buf, unsigned long n) {
  if (fd == 1 || fd == 2)
    return __vm_stream_write(buf, n);
  if (!fs_msg_ensure())
    return -38;
  const char *src = (const char *)buf;
  unsigned long done = 0;
  while (done < n) {
    unsigned long chunk = n - done;
    if (chunk > g_fs_msg_cap)
      chunk = g_fs_msg_cap;
    fs_copy_bytes(g_fs_msg, src + done, chunk);
    long rc = __temen_op__fs__write(fd, 0, (long)chunk);
    if (rc < 0)
      return done ? (long)done : rc;
    done += (unsigned long)rc;
    if ((unsigned long)rc < chunk)
      break;
  }
  return (long)done;
}

long read(int fd, void *buf, unsigned long n) {
  if (fd == 0)
    return __vm_stream_read(buf, n);
  if (!fs_msg_ensure())
    return -38;
  char *dst = (char *)buf;
  unsigned long done = 0;
  while (done < n) {
    unsigned long chunk = n - done;
    if (chunk > g_fs_msg_cap)
      chunk = g_fs_msg_cap;
    long rc = __temen_op__fs__read(fd, 0, (long)chunk);
    if (rc < 0)
      return done ? (long)done : rc;
    if (rc == 0)
      break;
    fs_copy_bytes(dst + done, g_fs_msg, (unsigned long)rc);
    done += (unsigned long)rc;
    if ((unsigned long)rc < chunk)
      break;
  }
  return (long)done;
}

/* ---- files ---------------------------------------------------------------------------------- */
int open(const char *path, int flags, ...) {
  if (!fs_msg_ensure())
    return -38;
  const char *p = fs_norm(path);
  unsigned long plen = strlen(p);
  if (plen > g_fs_msg_cap)
    return -36; /* ENAMETOOLONG */
  fs_copy_bytes(g_fs_msg, p, plen);
  long f = 0;
  int acc = flags & 03; /* O_ACCMODE */
  if (acc == 0 || acc == 02)
    f |= FS_O_READ; /* RDONLY or RDWR */
  if (acc == 01 || acc == 02)
    f |= FS_O_WRITE; /* WRONLY or RDWR */
  if (flags & 02000)
    f |= FS_O_APPEND;
  if (flags & 01000)
    f |= FS_O_TRUNC;
  if (flags & 0100)
    f |= FS_O_CREATE;
  long rc = __temen_op__fs__open(0, (long)plen, f);
  return (int)rc;
}

int close(int fd) { return (int)__temen_op__fs__close(fd); }

long lseek(int fd, long off, int whence) {
  return __temen_op__fs__seek(fd, whence, off);
}

int stat(const char *path, struct stat *st) {
  if (!fs_msg_ensure())
    return -1;
  const char *p = fs_norm(path);
  unsigned long plen = strlen(p);
  unsigned long stat_off = (plen + 7UL) & ~7UL;
  if (stat_off + 72UL > g_fs_msg_cap)
    return -1;
  fs_copy_bytes(g_fs_msg, p, plen);
  long rc = __temen_op__fs__stat(0, (long)plen, (long)stat_off, 72);
  if (rc != 0)
    return -1;
  const unsigned char *b = (const unsigned char *)(g_fs_msg + stat_off);
  for (unsigned i = 0; i < sizeof *st; i++)
    ((char *)st)[i] = 0;
  unsigned mode = (unsigned)b[0] | (unsigned)b[1] << 8 | (unsigned)b[2] << 16 | (unsigned)b[3] << 24;
  long size = 0, mtime = 0;
  for (int i = 0; i < 8; i++) {
    size |= (long)b[8 + i] << (8 * i);
    mtime |= (long)b[16 + i] << (8 * i);
  }
  st->st_mode = mode;
  st->st_size = size;
  st->st_mtime = mtime;
  return 0;
}
