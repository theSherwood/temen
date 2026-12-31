/* Guest OS-shim — the POSIX file/directory syscalls over the `fs` capability (slice CA, gap #11b).
 *
 * Postgres (unlike SQLite, which funnels all I/O through one `sqlite3_vfs` seam) calls the libc
 * syscall wrappers — `open`/`read`/`pread`/`write`/`pwrite`/`lseek`/`stat`/`fstat`/`opendir`/
 * `readdir`/`mkdir`/… — directly, all over `fd.c`/`md.c`/`xlog.c`. In the whole-program bitcode
 * those are *undefined externals* (the guest links no libc), so under `--stub-externs` each is a
 * trap-if-called stub. This file **defines** them for a guest build, bridging every one to
 * `__vm_cap_resolve("fs")` + `__vm_host_call` — the same embedder-granted `fs` capability SQLite
 * Phase B and LMDB use (`crates/temen-run/src/fs.rs`), now with the metadata + directory surface
 * (slice BZ: `stat`/`mkdir`/`rmdir`/`opendir`/`readdir`). No ambient authority: no `fs` cap, no
 * bytes.
 *
 * Scope: the file + directory surface, all of it exercised by the `os_probe.c` differential. The
 * proc/time/signal stubs (`getpid`/`clock_gettime`/`sigaction`/…) and the pure-libc surface
 * (stdio `FILE*`, locale, ctype, `strtod`/`snprintf`) are later slices.
 *
 * Built by being `#include`d into a driver under `-DTEMEN_GUEST` (like SQLite's cap VFS) — a single
 * translation unit, so the on-ramp sees these definitions satisfy the driver's libc calls. The
 * native oracle omits this file and uses the real glibc.
 */

#include <dirent.h>
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

/* Universal B `fs` interface + companion `fs.msg` SharedRegion (`#3568`). */
extern int __vm_cap_resolve(const char *name, long len);
extern long __vm_region_len(int r);
extern long __vm_region_map_any(int r, long off, long len, int prot, int repeat);
/* Direct powerbox-stream access (on-ramp builtins): the fds the sandbox owns — 0 = stdin, 1 = stdout,
 * 2 = stderr — reach the Stream cap, not the fs cap. `write`/`read` below fd-dispatch to these so the
 * shim can serve *file* fds through the capability while stdout/stderr/stdin stay the real streams. */
extern long __vm_stream_write(long buf, long len);
extern long __vm_stream_read(long buf, long len);

const char __temen_iface__fs[] =
    "optional fs { open: (i64, i64, i64) -> (i64); read: (i64, i64, i64) -> (i64); "
    "write: (i64, i64, i64) -> (i64); seek: (i64, i64, i64) -> (i64); "
    "close: (i64) -> (i64); remove: (i64, i64) -> (i64); "
    "rename: (i64, i64, i64, i64) -> (i64); truncate: (i64, i64) -> (i64); "
    "sync: (i64) -> (i64); stat: (i64, i64, i64, i64) -> (i64); "
    "mkdir: (i64, i64) -> (i64); rmdir: (i64, i64) -> (i64); "
    "opendir: (i64, i64, i64) -> (i64); readdir: (i64, i64, i64) -> (i64); "
    "closedir: (i64) -> (i64) }";
extern long __temen_op__fs__open(long path_off, long path_len, long flags);
extern long __temen_op__fs__read(long fd, long buf_off, long len);
extern long __temen_op__fs__write(long fd, long buf_off, long len);
extern long __temen_op__fs__seek(long fd, long whence, long off);
extern long __temen_op__fs__close(long fd);
extern long __temen_op__fs__remove(long path_off, long path_len);
extern long __temen_op__fs__rename(long from_off, long from_len, long to_off, long to_len);
extern long __temen_op__fs__truncate(long fd, long len);
extern long __temen_op__fs__sync(long fd);
extern long __temen_op__fs__stat(long path_off, long path_len, long stat_off, long stat_cap);
extern long __temen_op__fs__mkdir(long path_off, long path_len);
extern long __temen_op__fs__rmdir(long path_off, long path_len);
extern long __temen_op__fs__opendir(long path_off, long path_len, long flags);
extern long __temen_op__fs__readdir(long dh, long name_off, long name_cap);
extern long __temen_op__fs__closedir(long dh);

enum { FS_O_READ = 1, FS_O_WRITE = 2, FS_O_APPEND = 4, FS_O_TRUNC = 8, FS_O_CREATE = 16 };
#define FS_STATBUF_LEN 72

/* errno: glibc's `errno` macro expands to `*__errno_location()`. The accessor + storage live in a
 * shared, include-guarded header so a driver that pulls in several shims defines them exactly once. */
#include "shim_errno.h"

/* Map `fs.msg` once (lazily), then every file/dir op marshals paths and buffers through it. */
static char *g_fs_msg = (char *)0;
static long g_fs_msg_cap = 0;
static int g_fs_msg_init = 0;
static int fs_msg_ensure(void) {
  if (!g_fs_msg_init) {
    g_fs_msg_init = 1;
    int r = __vm_cap_resolve("fs.msg", 6);
    if (r >= 0) {
      long cap = __vm_region_len(r);
      long base = cap > 0 ? __vm_region_map_any(r, 0, cap, 3, 1) : -1;
      if (base >= 0) {
        g_fs_msg = (char *)base;
        g_fs_msg_cap = cap;
      }
    }
  }
  return g_fs_msg != (char *)0;
}

/* Every wrapper turns a negative cap return (`-errno`) into the POSIX `-1` + `errno`. */
static long fail(long rc) { shim_errno = (int)(-rc); return -1; }

/* **The fs-cap root is the guest's filesystem root.** The `fs` capability is rooted (it rejects
 * absolute paths and `..` — the confinement seam in fs.rs), but Postgres opens *absolute* paths for
 * its install tree (`<prefix>/share/postgresql/timezone`, `…/timezonesets`, …) and derives absolute
 * paths from `realpath`. So map a guest-absolute path to cap-relative here — strip the leading slashes,
 * so "/" *is* the cap root. Confinement is unchanged: the cap still forbids `..`, so this can only ever
 * name something *inside* the granted root (the sandbox provides the install tree there). A path that
 * collapses to "" (the root itself) becomes ".". Relative paths pass through untouched. */
static const char *norm(const char *path) {
  if (!path) return path;
  const char *p = path;
  while (*p == '/') p++;
  return *p ? p : ".";
}

/* ---- little-endian readers for the 72-byte StatBuf the FS_STAT op fills ---------------------- */
static unsigned ld_u32(const unsigned char *p) {
  return (unsigned)p[0] | (unsigned)p[1] << 8 | (unsigned)p[2] << 16 | (unsigned)p[3] << 24;
}
static long ld_i64(const unsigned char *p) {
  long v = 0;
  for (int i = 0; i < 8; i++) v |= (long)p[i] << (8 * i);
  return v;
}
/* StatBuf layout (fs.rs::stat_bytes): 0:mode 4:nlink 8:size 16:mtime_s 24:mtime_ns 32:ino 40:dev
 * 48:uid 52:gid 56:blksize 64:blocks. Copy into the guest's glibc `struct stat` by field name. */
static void fill_stat(struct stat *st, const unsigned char *b) {
  memset(st, 0, sizeof *st);
  st->st_mode = ld_u32(b + 0);
  st->st_nlink = ld_u32(b + 4);
  st->st_size = ld_i64(b + 8);
  st->st_mtime = ld_i64(b + 16);
  st->st_ino = (unsigned long)ld_i64(b + 32);
  st->st_dev = (unsigned long)ld_i64(b + 40);
  /* The sandbox has a single identity and no real file ownership: report every file as owned by the
   * effective user (1000, matching `proc_shim.c`'s `geteuid`/`getegid`), so Postgres' data-directory
   * ownership check (`checkDataDir`: `st_uid == geteuid()`) passes. The cap's host `uid`/`gid` (bytes
   * 48/52) are meaningless inside the sandbox. A literal (not a `geteuid()` call) keeps `os_shim.c`
   * self-contained — the standalone probes include it without `proc_shim.c`. */
  st->st_uid = 1000;
  st->st_gid = 1000;
  st->st_blksize = ld_i64(b + 56);
  st->st_blocks = ld_i64(b + 64);
}

/* ---- files ----------------------------------------------------------------------------------- */
int open(const char *path, int flags, ...) {
  if (!fs_msg_ensure()) return (int)fail(-13); /* EACCES */
  path = norm(path);
  long plen = (long)strlen(path);
  if (plen > g_fs_msg_cap) return (int)fail(-36); /* ENAMETOOLONG */
  memcpy(g_fs_msg, path, (size_t)plen);
  long f = 0;
  int acc = flags & O_ACCMODE;
  if (acc == O_RDONLY || acc == O_RDWR) f |= FS_O_READ;
  if (acc == O_WRONLY || acc == O_RDWR) f |= FS_O_WRITE;
  if (flags & O_APPEND) f |= FS_O_APPEND;
  if (flags & O_TRUNC) f |= FS_O_TRUNC;
  if (flags & O_CREAT) f |= FS_O_CREATE;
  long rc = __temen_op__fs__open(0, plen, f);
  return rc < 0 ? (int)fail(rc) : (int)rc;
}
int openat(int dirfd, const char *path, int flags, ...) {
  /* Postgres opens with AT_FDCWD; the cap root *is* the working directory. */
  (void)dirfd;
  return open(path, flags);
}
ssize_t read(int fd, void *buf, size_t n) {
  if (fd == 0) return __vm_stream_read((long)buf, (long)n); /* stdin → powerbox Stream */
  if (!fs_msg_ensure()) return fail(-13);
  char *dst = (char *)buf;
  size_t done = 0;
  while (done < n) {
    long chunk = (long)(n - done);
    if (chunk > g_fs_msg_cap) chunk = g_fs_msg_cap;
    long rc = __temen_op__fs__read(fd, 0, chunk);
    if (rc < 0) return done > 0 ? (ssize_t)done : fail(rc);
    if (rc == 0) break;
    memcpy(dst + done, g_fs_msg, (size_t)rc);
    done += (size_t)rc;
    if (rc < chunk) break;
  }
  return (ssize_t)done;
}
ssize_t write(int fd, const void *buf, size_t n) {
  if (fd == 1 || fd == 2) return __vm_stream_write((long)buf, (long)n); /* stdout/stderr → Stream */
  if (!fs_msg_ensure()) return fail(-13);
  const char *src = (const char *)buf;
  size_t done = 0;
  while (done < n) {
    long chunk = (long)(n - done);
    if (chunk > g_fs_msg_cap) chunk = g_fs_msg_cap;
    memcpy(g_fs_msg, src + done, (size_t)chunk);
    long rc = __temen_op__fs__write(fd, 0, chunk);
    if (rc < 0) return done > 0 ? (ssize_t)done : fail(rc);
    if (rc == 0) break;
    done += (size_t)rc;
  }
  return (ssize_t)done;
}
off_t lseek(int fd, off_t off, int whence) {
  long rc = __temen_op__fs__seek(fd, whence, (long)off); /* SEEK_SET/CUR/END == 0/1/2 == cap whence */
  return rc < 0 ? fail(rc) : rc;
}
ssize_t pread(int fd, void *buf, size_t n, off_t off) {
  long rc = __temen_op__fs__seek(fd, 0, (long)off);
  if (rc < 0) return fail(rc);
  return read(fd, buf, n);
}
ssize_t pwrite(int fd, const void *buf, size_t n, off_t off) {
  long rc = __temen_op__fs__seek(fd, 0, (long)off);
  if (rc < 0) return fail(rc);
  return write(fd, buf, n);
}
int close(int fd) {
  long rc = __temen_op__fs__close(fd);
  return rc < 0 ? (int)fail(rc) : 0;
}
int fsync(int fd) {
  long rc = __temen_op__fs__sync(fd);
  return rc < 0 ? (int)fail(rc) : 0;
}
int fdatasync(int fd) { return fsync(fd); }
/* sync_file_range / posix_fadvise / readahead: writeback + access *hints* — advisory only, so a no-op
 * is a valid implementation (the fs cap already persists on write). `pg_flush_data` calls the first. */
int sync_file_range(int fd, off_t offset, off_t nbytes, unsigned int flags) {
  (void)fd;
  (void)offset;
  (void)nbytes;
  (void)flags;
  return 0;
}
int ftruncate(int fd, off_t len) {
  long rc = __temen_op__fs__truncate(fd, (long)len);
  return rc < 0 ? (int)fail(rc) : 0;
}
int unlink(const char *path) {
  if (!fs_msg_ensure()) return (int)fail(-13);
  path = norm(path);
  long plen = (long)strlen(path);
  if (plen > g_fs_msg_cap) return (int)fail(-36);
  memcpy(g_fs_msg, path, (size_t)plen);
  long rc = __temen_op__fs__remove(0, plen);
  return rc < 0 ? (int)fail(rc) : 0;
}
int rename(const char *from, const char *to) {
  if (!fs_msg_ensure()) return (int)fail(-13);
  from = norm(from);
  to = norm(to);
  long fl = (long)strlen(from);
  long tl = (long)strlen(to);
  if (fl + tl > g_fs_msg_cap) return (int)fail(-36);
  memcpy(g_fs_msg, from, (size_t)fl);
  memcpy(g_fs_msg + fl, to, (size_t)tl);
  long rc = __temen_op__fs__rename(0, fl, fl, tl);
  return rc < 0 ? (int)fail(rc) : 0;
}

/* ---- metadata -------------------------------------------------------------------------------- */
int stat(const char *path, struct stat *st) {
  if (!fs_msg_ensure()) return (int)fail(-13);
  path = norm(path);
  long plen = (long)strlen(path);
  if (plen + FS_STATBUF_LEN > g_fs_msg_cap) return (int)fail(-36);
  memcpy(g_fs_msg, path, (size_t)plen);
  long rc = __temen_op__fs__stat(0, plen, plen, FS_STATBUF_LEN);
  if (rc < 0) return (int)fail(rc);
  fill_stat(st, (const unsigned char *)(g_fs_msg + plen));
  return 0;
}
/* The cap's FS_STAT already has lstat semantics (symlinks are not followed). */
int lstat(const char *path, struct stat *st) { return stat(path, st); }
int fstat(int fd, struct stat *st) {
  /* No fstat-by-fd op yet: an open fd is a regular file here, and its size is SEEK_END. */
  long cur = __temen_op__fs__seek(fd, 1, 0);
  long end = __temen_op__fs__seek(fd, 2, 0);
  if (end < 0) return (int)fail(end);
  __temen_op__fs__seek(fd, 0, cur); /* restore the cursor */
  memset(st, 0, sizeof *st);
  st->st_mode = 0100644; /* S_IFREG | 0644 */
  st->st_nlink = 1;
  st->st_size = end;
  st->st_blksize = 4096;
  st->st_blocks = (end + 511) / 512;
  return 0;
}
int access(const char *path, int mode) {
  /* Existence only; the rooted cap grants R/W/X uniformly, so mode bits don't gate. */
  (void)mode;
  if (!fs_msg_ensure()) return (int)fail(-13);
  path = norm(path);
  long plen = (long)strlen(path);
  if (plen + FS_STATBUF_LEN > g_fs_msg_cap) return (int)fail(-36);
  memcpy(g_fs_msg, path, (size_t)plen);
  long rc = __temen_op__fs__stat(0, plen, plen, FS_STATBUF_LEN);
  return rc < 0 ? (int)fail(rc) : 0;
}

/* ---- directories ----------------------------------------------------------------------------- */
int mkdir(const char *path, mode_t mode) {
  (void)mode; /* the granted root's umask governs */
  if (!fs_msg_ensure()) return (int)fail(-13);
  path = norm(path);
  long plen = (long)strlen(path);
  if (plen > g_fs_msg_cap) return (int)fail(-36);
  memcpy(g_fs_msg, path, (size_t)plen);
  long rc = __temen_op__fs__mkdir(0, plen);
  return rc < 0 ? (int)fail(rc) : 0;
}
int rmdir(const char *path) {
  if (!fs_msg_ensure()) return (int)fail(-13);
  path = norm(path);
  long plen = (long)strlen(path);
  if (plen > g_fs_msg_cap) return (int)fail(-36);
  memcpy(g_fs_msg, path, (size_t)plen);
  long rc = __temen_op__fs__rmdir(0, plen);
  return rc < 0 ? (int)fail(rc) : 0;
}

/* A guest DIR is just the cap's dir handle plus a `dirent` scratch buffer for the last name. */
typedef struct {
  int dh;
  struct dirent de;
} ShimDir;

DIR *opendir(const char *path) {
  if (!fs_msg_ensure()) {
    fail(-13);
    return (DIR *)0;
  }
  path = norm(path);
  long plen = (long)strlen(path);
  if (plen > g_fs_msg_cap) {
    fail(-36);
    return (DIR *)0;
  }
  memcpy(g_fs_msg, path, (size_t)plen);
  long dh = __temen_op__fs__opendir(0, plen, 0);
  if (dh < 0) {
    fail(dh);
    return (DIR *)0;
  }
  ShimDir *d = (ShimDir *)malloc(sizeof *d);
  if (!d) return (DIR *)0;
  d->dh = (int)dh;
  return (DIR *)d;
}
struct dirent *readdir(DIR *dp) {
  if (!fs_msg_ensure()) return (struct dirent *)0;
  ShimDir *d = (ShimDir *)dp;
  long cap = (long)sizeof d->de.d_name - 1;
  if (cap > g_fs_msg_cap) cap = g_fs_msg_cap;
  long n = __temen_op__fs__readdir(d->dh, 0, cap);
  if (n <= 0) return (struct dirent *)0; /* 0 = exhausted; the cap omits "." and ".." */
  memcpy(d->de.d_name, g_fs_msg, (size_t)n);
  d->de.d_name[n] = 0;
  d->de.d_ino = 1;  /* nonzero: some callers treat 0 as a tombstone */
  d->de.d_type = 0; /* DT_UNKNOWN → the caller stats to learn the type */
  return &d->de;
}
int closedir(DIR *dp) {
  ShimDir *d = (ShimDir *)dp;
  long rc = __temen_op__fs__closedir(d->dh);
  free(d);
  return rc < 0 ? (int)fail(rc) : 0;
}

/* The cap root *is* the working directory: chdir into the data dir is a no-op success, and `.`
 * names the root. (Postgres chdir's to DataDir at startup, then uses paths relative to it.) */
int chdir(const char *path) {
  (void)path;
  return 0;
}
/* #986: return the ABSOLUTE root ("/"), not "." — `make_absolute_path` trusts getcwd to absolutize,
 * and a relative cwd left `ConfigFileName` relative, sending `AbsoluteConfigLocation` down its
 * `DataDir` branch while DataDir was still NULL (a NULL `strlcpy` read — tolerated as zeros on the
 * legacy layout, a trap under the #964 NULL guard). The open/stat boundary maps guest-absolute
 * paths back to cap-relative (strip leading slashes), so "/" round-trips. */
char *getcwd(char *buf, size_t size) {
  if (!buf || size < 2) {
    shim_errno = 34; /* ERANGE */
    return (char *)0;
  }
  buf[0] = '/';
  buf[1] = 0;
  return buf;
}

/* realpath(3), POSIX.1-2008 semantics (what Postgres' `pg_realpath` needs to resolve the executable
 * path in `find_my_exec`): return a canonical **absolute** path for an existing file. The cap root is
 * the working directory ("/"), the cap forbids `..`/absolute escapes, and FS_STAT is lstat with no
 * symlinks to chase — so "canonical" here is the input made absolute and lexically cleaned (strip a
 * leading "./", collapse "//" and "/./", drop a trailing "/"). Existence is required (realpath fails
 * ENOENT on a missing path), so we stat first through the cap. `resolved == NULL` mallocs the result
 * (the POSIX.1-2008 form Postgres calls first); a caller-provided buffer is assumed >= 4096. */
char *realpath(const char *path, char *resolved) {
  if (!path || !*path) {
    shim_errno = 2; /* ENOENT */
    return (char *)0;
  }
  if (!fs_msg_ensure()) {
    fail(-13);
    return (char *)0;
  }
  const char *np = norm(path); /* existence check over the cap (rooted); the return stays absolute */
  long plen = (long)strlen(np);
  if (plen + FS_STATBUF_LEN > g_fs_msg_cap) {
    fail(-36);
    return (char *)0;
  }
  memcpy(g_fs_msg, np, (size_t)plen);
  long rc = __temen_op__fs__stat(0, plen, plen, FS_STATBUF_LEN);
  if (rc < 0) {
    fail(rc);
    return (char *)0;
  }
  char *out = resolved ? resolved : (char *)malloc(4096);
  if (!out) {
    shim_errno = 12; /* ENOMEM */
    return (char *)0;
  }
  const char *s = path;
  while (s[0] == '.' && s[1] == '/') s += 2; /* strip leading "./" segments */
  while (*s == '/') s++;                      /* and any leading slashes (already rooted) */
  size_t j = 0;
  out[j++] = '/'; /* absolute, rooted at the cap root */
  for (const char *p = s; *p && j < 4094;) {
    if (p[0] == '/' && p[1] == '/') { /* collapse "//" */
      p++;
      continue;
    }
    if (p[0] == '/' && p[1] == '.' && (p[2] == '/' || p[2] == 0)) { /* collapse "/./" and trailing "/." */
      p += 2;
      continue;
    }
    out[j++] = *p++;
  }
  if (j > 1 && out[j - 1] == '/') j--; /* drop a trailing slash (but keep the root "/") */
  out[j] = 0;
  return out;
}
