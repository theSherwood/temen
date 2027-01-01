#ifndef __SYS_MMAN_H
#define __SYS_MMAN_H

// <sys/mman.h> for the playground: memory mapping over the granted Memory capability, and over the
// Universal B `fs` capability for a file (zero-copy `map_region` when offered, guest-side
// read/write/sync fallback otherwise).
#include <stdlib.h> // size_t, calloc, __vm_page_size
#include <unistd.h> // __pg_fs_*, __pg_mmap_*

#define PROT_NONE 0x0
#define PROT_READ 0x1
#define PROT_WRITE 0x2
#define PROT_EXEC 0x4

#define MAP_SHARED 0x01
#define MAP_PRIVATE 0x02
#define MAP_FIXED 0x10
#define MAP_ANONYMOUS 0x20
#define MAP_ANON 0x20

#define MS_ASYNC 1
#define MS_INVALIDATE 2
#define MS_SYNC 4

#define MAP_FAILED ((void *)-1L)

extern long __vm_region_map_any(int r, long region_off, long len, int prot, int repeat);
extern long __vm_region_close(int r);

// `len` bytes of fresh, zero-filled, page-aligned memory: whole pages, as `mmap` promises.
static inline char *__mmap_pages(size_t len) {
  long pg = __vm_page_size();
  if (pg <= 0) pg = 4096;
  char *raw = (char *)calloc(1, len + (size_t)pg);
  if (!raw) return 0;
  return (char *)(((long)raw + pg - 1) & ~(pg - 1));
}

// `mmap(addr, len, prot, flags, fd, offset)`. `addr` and `prot` are accepted and ignored. Returns the
// mapping, or `MAP_FAILED` (a zero length, a bad descriptor, or no memory left).
static inline void *mmap(void *addr, size_t len, int prot, int flags, int fd, long offset) {
  (void)addr;
  (void)prot;
  if (len == 0) return MAP_FAILED;
  if (flags & MAP_ANONYMOUS) {
    if (fd != -1) return MAP_FAILED;
    char *p = __mmap_pages(len);
    return p ? (void *)p : MAP_FAILED;
  }
  if (fd < 3 || offset < 0) return MAP_FAILED;
  if ((flags & MAP_SHARED) && offset == 0) {
    // Try zero-copy file-backed SharedRegion first (`host_fs_mmap`).
    long reg = __pg_fs_map_region(fd, 0, (long)len);
    if (reg >= 0) {
      long base = __vm_region_map_any((int)reg, 0, (long)len, 3, 1);
      if (base >= 0) {
        __pg_mmap_track((char *)base, (long)len, fd, 0, (int)reg);
        return (void *)base;
      }
      __vm_region_close((int)reg);
    }
  }
  // Guest-side copy-in over Universal B `fs.seek` + `fs.read` (used for MAP_PRIVATE and for
  // MAP_SHARED when `map_region` is unavailable). Preserves the fd's cursor.
  char *p = __mmap_pages(len);
  if (!p) return MAP_FAILED;
  long pos = __pg_fs_seek(fd, SEEK_CUR, 0);
  if (pos < 0 || __pg_fs_seek(fd, SEEK_SET, offset) < 0) return MAP_FAILED;
  long got = 0;
  while (got < (long)len) {
    long r = __pg_fs_read(fd, p + got, (long)len - got);
    if (r < 0) {
      __pg_fs_seek(fd, SEEK_SET, pos);
      return MAP_FAILED;
    }
    if (r == 0) break;
    got += r;
  }
  __pg_fs_seek(fd, SEEK_SET, pos);
  if (flags & MAP_SHARED)
    __pg_mmap_track(p, (long)len, fd, offset, -1);
  return (void *)p;
}

static inline int munmap(void *addr, size_t len) {
  (void)len;
  return __pg_mmap_munmap(addr);
}

static inline int msync(void *addr, size_t len, int flags) {
  (void)flags;
  return __pg_mmap_msync(addr, (long)len);
}

static inline int mprotect(void *addr, size_t len, int prot) {
  (void)addr;
  (void)len;
  (void)prot;
  return 0;
}

#endif
