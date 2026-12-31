#ifndef __UNISTD_H
#define __UNISTD_H
// <unistd.h> — the playground's **powerbox syscall layer**: the raw capability edge the frontend
// recognizes, plus the POSIX file-descriptor surface built on it. <stdio.h> includes this header for
// the edge rather than declaring it a second time, so there is one definition site per syscall and
// the two co-include cleanly. Also carries inert stubs for the driver-only calls (fork/exec) so
// chibicc.h parses; a cc1 --emit-ir compile uses none of the process calls.
#include <__pg_linkage.h>
#include <stddef.h>
typedef long ssize_t;
typedef int pid_t;

// ---- the raw powerbox edge (recognized builtins, never real calls) ------------------------------
// `__vm_stream_write(buf, len)` / `__vm_stream_read(buf, len)` lower to `call.sym
// "stream_write"/"stream_read"` on the ambient Stream cap (stdout / stdin). They exist as *distinct
// names* from the fd-less `write`/`read` builtins precisely because this header **defines**
// `write`/`read` to fd-dispatch: chibicc substitutes a builtin only for a name that is declared and
// not defined in the translation unit (`codegen_ir.c`), so the definitions below shadow them — and a
// dispatcher that reached stdout by calling `write` would recurse into itself.
extern long __vm_stream_write(const void *buf, unsigned long n);
extern long __vm_stream_write_err(const void *buf, unsigned long n); // the stderr stream
extern long __vm_stream_read(void *buf, unsigned long n);

// Universal B `fs` capability (#3568 / #3569): grouped interface `"fs"` paired with the `"fs.msg"`
// SharedRegion (managed via `temen_msg.h`). fd 0/1/2 are the ambient Stream; file fds (>= 3,
// minted by `fs.open`) reach the granted filesystem (`mem_fs`, `host_fs`, or a guest VFS servicer).
enum { __FS_O_READ = 1, __FS_O_WRITE = 2, __FS_O_APPEND = 4, __FS_O_TRUNC = 8, __FS_O_CREATE = 16 };
#ifndef SEEK_SET
#define SEEK_SET 0
#define SEEK_CUR 1
#define SEEK_END 2
#endif

#ifdef __PG_LIBC_DECLS_ONLY
long __pg_fs_open(const char *path, long len, long flags);
long __pg_fs_read(long fd, void *buf, long n);
long __pg_fs_write(long fd, const void *buf, long n);
long __pg_fs_seek(long fd, long whence, long off);
long __pg_fs_close(long fd);
long __pg_fs_sync(long fd);
long __pg_fs_map_region(long fd, long off, long len);
void __pg_mmap_track(char *base, long len, int fd, long file_off, int region);
int __pg_mmap_msync(void *addr, long len);
int __pg_mmap_munmap(void *addr);
#else
#include <temen_msg.h>

#ifndef TEMEN_INTERFACE
#define TEMEN_INTERFACE(name, ops) static const char __temen_iface__##name[] = ops
#define TEMEN_OP(iface, op) __temen_op__##iface##__##op
#endif

TEMEN_INTERFACE(fs, "fs { \
  open: (i64, i64, i64) -> (i64); \
  read: (i64, i64, i64) -> (i64); \
  write: (i64, i64, i64) -> (i64); \
  seek: (i64, i64, i64) -> (i64); \
  close: (i64) -> (i64); \
  remove: (i64, i64) -> (i64); \
  rename: (i64, i64, i64, i64) -> (i64); \
  truncate: (i64, i64) -> (i64); \
  sync: (i64) -> (i64); \
  crash_arm: (i64) -> (i64); \
  map_region: (i64, i64, i64) -> (i64); \
  stat: (i64, i64, i64, i64) -> (i64); \
  mkdir: (i64, i64) -> (i64); \
  rmdir: (i64, i64) -> (i64); \
  opendir: (i64, i64, i64) -> (i64); \
  readdir: (i64, i64, i64) -> (i64); \
  closedir: (i64) -> (i64); \
  replace: (i64, i64, i64, i64) -> (i64); \
  readdir_stat: (i64, i64, i64) -> (i64) \
}");

extern long TEMEN_OP(fs, open)(long path_off, long path_len, long flags);
extern long TEMEN_OP(fs, read)(long fd, long buf_off, long len);
extern long TEMEN_OP(fs, write)(long fd, long buf_off, long len);
extern long TEMEN_OP(fs, seek)(long fd, long whence, long off);
extern long TEMEN_OP(fs, close)(long fd);
extern long TEMEN_OP(fs, sync)(long fd);
extern long TEMEN_OP(fs, map_region)(long fd, long off, long len);
extern long __vm_region_unmap(int region, long win_off, long len);
extern long __vm_region_close(int region);

static struct temen_msg_pool __pg_fs_pool;

struct __pg_mmap_ent {
  char *base;
  long len;
  int fd;
  long file_off;
  int region;        // >= 0: zero-copy SharedRegion handle; -1: guest-side copy-back fallback
  int pending_close; // 1 if close(fd) happened while this mapping was still live
};
static struct __pg_mmap_ent __pg_mmaps[16];

static inline int __pg_fs_ready(void) {
  return temen_msg_init(&__pg_fs_pool, "fs.msg", 6, 8);
}

__PG_FN long __pg_fs_open(const char *path, long len, long flags) {
  if (!path || len < 0) return -22;
  if (__pg_fs_ready() < 0) return -1;
  struct temen_msg_slot s = temen_msg_alloc(&__pg_fs_pool);
  if (s.idx < 0) return -12;
  if (len > s.cap) {
    temen_msg_free(&__pg_fs_pool, s);
    return -22;
  }
  for (long i = 0; i < len; i++) s.ptr[i] = path[i];
  long r = TEMEN_OP(fs, open)(s.off, len, flags);
  temen_msg_free(&__pg_fs_pool, s);
  return r;
}

__PG_FN long __pg_fs_read(long fd, void *buf, long n) {
  if (n < 0) return -22;
  if (n == 0) return 0;
  if (__pg_fs_ready() < 0) return -1;
  struct temen_msg_slot s = temen_msg_alloc(&__pg_fs_pool);
  if (s.idx < 0) return -12;
  char *dst = (char *)buf;
  long done = 0;
  while (done < n) {
    long chunk = n - done;
    if (chunk > s.cap) chunk = s.cap;
    long r = TEMEN_OP(fs, read)(fd, s.off, chunk);
    if (r < 0) {
      temen_msg_free(&__pg_fs_pool, s);
      return done > 0 ? done : r;
    }
    if (r == 0) break;
    for (long i = 0; i < r; i++) dst[done + i] = s.ptr[i];
    done += r;
    if (r < chunk) break;
  }
  temen_msg_free(&__pg_fs_pool, s);
  return done;
}

__PG_FN long __pg_fs_write(long fd, const void *buf, long n) {
  if (n < 0) return -22;
  if (n == 0) return 0;
  if (__pg_fs_ready() < 0) return -1;
  struct temen_msg_slot s = temen_msg_alloc(&__pg_fs_pool);
  if (s.idx < 0) return -12;
  const char *src = (const char *)buf;
  long done = 0;
  while (done < n) {
    long chunk = n - done;
    if (chunk > s.cap) chunk = s.cap;
    for (long i = 0; i < chunk; i++) s.ptr[i] = src[done + i];
    long r = TEMEN_OP(fs, write)(fd, s.off, chunk);
    if (r < 0) {
      temen_msg_free(&__pg_fs_pool, s);
      return done > 0 ? done : r;
    }
    done += r;
    if (r < chunk) break;
  }
  temen_msg_free(&__pg_fs_pool, s);
  return done;
}

__PG_FN long __pg_fs_seek(long fd, long whence, long off) {
  return TEMEN_OP(fs, seek)(fd, whence, off);
}

__PG_FN long __pg_fs_sync(long fd) {
  return TEMEN_OP(fs, sync)(fd);
}

__PG_FN long __pg_fs_map_region(long fd, long off, long len) {
  return TEMEN_OP(fs, map_region)(fd, off, len);
}

static inline long __pg_mmap_flush_range(int fd, long file_off, const char *src, long len) {
  long pos = TEMEN_OP(fs, seek)(fd, SEEK_CUR, 0);
  if (TEMEN_OP(fs, seek)(fd, SEEK_SET, file_off) < 0) return -1;
  long r = __pg_fs_write(fd, src, len);
  TEMEN_OP(fs, sync)(fd);
  if (pos >= 0) TEMEN_OP(fs, seek)(fd, SEEK_SET, pos);
  return r < 0 ? r : 0;
}

__PG_FN void __pg_mmap_track(char *base, long len, int fd, long file_off, int region) {
  for (int i = 0; i < 16; i++) {
    if (!__pg_mmaps[i].base) {
      __pg_mmaps[i].base = base;
      __pg_mmaps[i].len = len;
      __pg_mmaps[i].fd = fd;
      __pg_mmaps[i].file_off = file_off;
      __pg_mmaps[i].region = region;
      __pg_mmaps[i].pending_close = 0;
      return;
    }
  }
}

__PG_FN int __pg_mmap_msync(void *addr, long len) {
  char *p = (char *)addr;
  if (len < 0) return -1;
  for (int i = 0; i < 16; i++) {
    struct __pg_mmap_ent *e = &__pg_mmaps[i];
    if (e->base && p >= e->base && p < e->base + e->len) {
      if (e->region >= 0) return TEMEN_OP(fs, sync)(e->fd) < 0 ? -1 : 0;
      long off = (long)(p - e->base);
      long n = len;
      if (off + n > e->len) n = e->len - off;
      return __pg_mmap_flush_range(e->fd, e->file_off + off, p, n) < 0 ? -1 : 0;
    }
  }
  return -1;
}

__PG_FN int __pg_mmap_munmap(void *addr) {
  char *p = (char *)addr;
  for (int i = 0; i < 16; i++) {
    struct __pg_mmap_ent *e = &__pg_mmaps[i];
    if (e->base == p) {
      int fd = e->fd;
      int pending = e->pending_close;
      if (e->region >= 0) {
        __vm_region_unmap(e->region, (long)e->base, e->len);
        __vm_region_close(e->region);
      } else {
        __pg_mmap_flush_range(fd, e->file_off, e->base, e->len);
      }
      e->base = 0;
      e->pending_close = 0;
      if (pending) {
        int still_used = 0;
        for (int j = 0; j < 16; j++) {
          if (__pg_mmaps[j].base && __pg_mmaps[j].region < 0 && __pg_mmaps[j].fd == fd)
            still_used = 1;
        }
        if (!still_used) TEMEN_OP(fs, close)(fd);
      }
      return 0;
    }
  }
  return 0;
}

__PG_FN long __pg_fs_close(long fd) {
  int held = 0;
  for (int i = 0; i < 16; i++) {
    struct __pg_mmap_ent *e = &__pg_mmaps[i];
    if (e->base && e->region < 0 && e->fd == (int)fd) {
      __pg_mmap_flush_range(e->fd, e->file_off, e->base, e->len);
      e->pending_close = 1;
      held = 1;
    }
  }
  if (held) return 0;
  return TEMEN_OP(fs, close)(fd);
}
#endif

// ---- the POSIX fd surface ----------------------------------------------------------------------
// These are `static inline` in *every* compile mode, unlike the rest of the seeded libc, whose bodies
// move into the prebuilt libc unit (#1392, `__pg_linkage.h`). That is deliberate and `write`/`read`
// force it: they must be **definitions** in whatever unit calls them, or the frontend substitutes
// its fd-less builtins and the fd is silently dropped — a `write(fd, …)` to a file would land on
// stdout. A decls-only program unit is exactly the case where a linked body leaves nothing behind
// but a prototype, so deferring these would break the shape c_interpret and the play card use.
// `open`/`close`/`lseek` follow them for symmetry.
static inline int write(int fd, char *buf, long n) {
  if (fd > 2) return (int)__pg_fs_write(fd, buf, n); // file fd → Universal B `fs`
  if (fd == 2) return (int)__vm_stream_write_err(buf, (unsigned long)n); // → the stderr Stream
  return (int)__vm_stream_write(buf, (unsigned long)n);             // 0/1 → the ambient Stream
}
static inline int read(int fd, char *buf, long n) {
  if (fd > 2) return (int)__pg_fs_read(fd, buf, n);
  return (int)__vm_stream_read(buf, (unsigned long)n);
}
// `open`'s flags reach the cap **untranslated**: <fcntl.h> defines the POSIX `O_*` names as the fs
// cap's own bit values, so there is no mapping here to drift out of step (see that header for why
// the values are the cap's and not Linux's). Bits the cap does not define it ignores, and the
// trailing `mode` argument (`0644` &c.) has no meaning in the memfs. Returns a fd >= 3, or -errno.
static inline int open(const char *path, int flags, ...) {
  long n = 0;
  while (path[n]) n++;
  return (int)__pg_fs_open(path, n, flags);
}
static inline int close(int fd) {
  if (fd <= 2) return 0; // leave the ambient stream fds open, as fclose does
  return (int)__pg_fs_close(fd);
}
// SEEK_SET/CUR/END == 0/1/2 == the cap's `whence`.
static inline long lseek(int fd, long off, int whence) {
  return __pg_fs_seek(fd, whence, off);
}

static inline int unlink(const char *p) { (void)p; return 0; }
static inline int access(const char *p, int m) { (void)p; (void)m; return -1; }
static inline pid_t fork(void) { return -1; }
static inline pid_t getpid(void) { return 1; }
static inline int isatty(int fd) { (void)fd; return 0; }
#endif
