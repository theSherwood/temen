/* Shared AddressSpace-backed guest allocator core (#3271, #3447, Invariant 15).
 *
 * Included by:
 *   - `crates/temen-llvm/dlmalloc/libtemen_alloc.c` -> `crates/temen-runtime/assets/libtemen_alloc.temeno`
 *     (the standard compile-once Stage 4 PIC guest allocator: exports `malloc`, `free`, `calloc`,
 *      `realloc`, `aligned_alloc`, `malloc_trim`, `malloc_usable_size`, `temen_alloc_init`;
 *      imports `vm_map`, `vm_map_any`, `vm_unmap`, `vm_page_size`).
 *   - `browser/playground-heap/pg_heap.c` -> `browser/web/assets/pg_heap.temeno`
 *     (the C playground heap, parameterized via `TEMEN_ALLOC_PLAYGROUND` to keep glibc-style
 *      `free()` diagnostics and `POWERBOX_HEAP_BRK`/`TOP` seeding).
 *   - `crates/temen-llvm/dlmalloc/temen_dlmalloc.c` -> `crates/temen-llvm/dlmalloc/dlmalloc.ll`
 *     (the whole-program LLVM on-ramp's auto-linked C heap (`link_heap`), parameterized via
 *      `TEMEN_ALLOC_NO_EXPLICIT` + non-static `DLMALLOC_EXPORT` and `POWERBOX_HEAP_BRK`/`TOP`
 *      high-water tracking so it coexists cleanly with `libtemen_gc` and all `map_any` allocators).
 *
 * Strictly mechanism-level memory allocation over `AddressSpace`: implements no GC and no object
 * model (`GC.md`). Reclaims freed pages back to `Budget.mem` via `__vm_unmap` (both on large-chunk
 * frees and via `sys_trim` / `release_unused_segments`) and requests VA spans from the kernel
 * `__vm_map_any` broker so independent allocators never collide.
 */
#ifndef TEMEN_ALLOC_CORE_H
#define TEMEN_ALLOC_CORE_H

#include <stddef.h>
#include <stdint.h>

long __vm_map(long off, long len, int prot);
long __vm_map_any(long len, long align, int prot);
long __vm_unmap(long off, long len);
long __vm_page_size(void);

#define TEMEN_EEXIST (-17L)
#define TEMEN_VA_MAX_SKIPS 65536U

static volatile int temen_va_lock_word = 0;
static size_t temen_page_sz = 0;
static int temen_va_inited = 0;
static int temen_va_explicit = 0;
static size_t temen_va_base = 0;
static size_t temen_va_cursor = 0;
static size_t temen_va_limit = 0;

static void temen_va_lock(void) {
  while (__sync_lock_test_and_set(&temen_va_lock_word, 1) != 0) {
    while (temen_va_lock_word != 0) {
    }
  }
}

static void temen_va_unlock(void) {
  __sync_lock_release(&temen_va_lock_word);
}

static size_t temen_page_size(void) {
  size_t p = temen_page_sz;
  if (p == 0) {
    long raw = __vm_page_size();
    if (raw < 4096 || (raw & (raw - 1)) != 0)
      raw = 4096;
    p = (size_t)raw;
    temen_page_sz = p;
  }
  return p;
}

static size_t temen_align_up(size_t x, size_t align) {
  size_t mask = align - 1;
  if (x > ~(size_t)0 - mask)
    return 0;
  return (x + mask) & ~mask;
}

/* dlmalloc `MMAP` / `DIRECT_MMAP` hook (#3447): request page-aligned anonymous memory from the
 * kernel VA broker (`__vm_map_any`) so `libtemen_alloc` coexists automatically with `libtemen_gc`,
 * `temen_arena`/`temen_pool`/`temen_ring`, and `SharedRegion`s with zero guest VA probing.
 * If `temen_alloc_init(base, limit)` pinned an explicit sub-range, probe inside `[base, limit)`.
 * Returns `(void *)-1` (`MFAIL`) on budget/window exhaustion. */
static void *temen_mmap(size_t req_size) {
  if (req_size == 0)
    return (void *)(intptr_t)-1;
  temen_va_lock();
  temen_va_inited = 1;
  size_t page = temen_page_size();
  size_t size = temen_align_up(req_size, page);
  if (size == 0) {
    temen_va_unlock();
    return (void *)(intptr_t)-1;
  }

  size_t addr = 0;
  if (!temen_va_explicit) {
    long r = __vm_map_any((long)size, (long)page, 3);
    if (r < 0) {
      temen_va_unlock();
      return (void *)(intptr_t)-1;
    }
    addr = (size_t)r;
  } else {
    for (unsigned skips = 0; skips < TEMEN_VA_MAX_SKIPS; skips++) {
      if (temen_va_cursor > ~(size_t)0 - size)
        break;
      size_t end = temen_va_cursor + size;
      if (temen_va_limit != 0 && end > temen_va_limit)
        break;
      long r = __vm_map((long)temen_va_cursor, (long)size, 3);
      if (r == 0) {
        addr = temen_va_cursor;
        temen_va_cursor = end;
        break;
      }
      if (r == TEMEN_EEXIST) {
        if (temen_va_cursor > ~(size_t)0 - page)
          break;
        temen_va_cursor += page;
        continue;
      }
      break;
    }
    if (addr == 0) {
      temen_va_unlock();
      return (void *)(intptr_t)-1;
    }
  }

#ifdef TEMEN_ALLOC_ON_MMAP
  TEMEN_ALLOC_ON_MMAP(addr, size);
#endif
  temen_va_unlock();
  return (void *)(uintptr_t)addr;
}

/* dlmalloc `MUNMAP` hook: unmap `[ptr, ptr + size)` back to `AddressSpace` (immediately refunding
 * `Budget.mem` and returning the virtual span to the kernel `map_any` broker). */
static int temen_munmap(void *ptr, size_t req_size) {
  if (req_size == 0)
    return 0;
  temen_va_lock();
  size_t page = temen_page_size();
  size_t size = temen_align_up(req_size, page);
  if (size == 0) {
    temen_va_unlock();
    return -1;
  }
  size_t addr = (size_t)(uintptr_t)ptr;
  if (__vm_unmap((long)addr, (long)size) != 0) {
    temen_va_unlock();
    return -1;
  }
  if (temen_va_explicit && addr >= temen_va_base && addr < temen_va_cursor) {
    if (addr + size == temen_va_cursor) {
      temen_va_cursor = addr;
    }
  }
#ifdef TEMEN_ALLOC_ON_MUNMAP
  TEMEN_ALLOC_ON_MUNMAP(addr, size);
#endif
  temen_va_unlock();
  return 0;
}

#if !defined(TEMEN_ALLOC_PLAYGROUND) && !defined(TEMEN_ALLOC_NO_EXPLICIT)
/* Optional explicit initialization before the first allocation:
 * - `temen_alloc_init(0, 0)`: explicit zero-config kernel-brokered `map_any` mode.
 * - `temen_alloc_init(base, limit)` (`base != 0`): confine mappings to `[base, limit)` for
 *   attenuated `AddressSpace { base, size }` grants or explicit sub-arenas.
 * Returns 0 on success, -1 if already initialized or arguments are invalid. */
static int temen_alloc_init_impl(size_t base, size_t limit) {
  temen_va_lock();
  if (temen_va_inited) {
    temen_va_unlock();
    return -1;
  }
  if (base == 0 && limit == 0) {
    temen_va_explicit = 0;
    temen_va_inited = 1;
    temen_va_unlock();
    return 0;
  }
  size_t page = temen_page_size();
  size_t aligned_base = temen_align_up(base, page);
  if (aligned_base == 0) {
    temen_va_unlock();
    return -1;
  }
  size_t aligned_limit = 0;
  if (limit != 0) {
    aligned_limit = limit & ~(page - 1);
    if (aligned_limit <= aligned_base) {
      temen_va_unlock();
      return -1;
    }
  }
  temen_va_explicit = 1;
  temen_va_base = aligned_base;
  temen_va_cursor = aligned_base;
  temen_va_limit = aligned_limit;
  temen_va_inited = 1;
  temen_va_unlock();
  return 0;
}
#endif

/* Configure Doug Lea's dlmalloc 2.8.6 (`malloc.c`, vendored verbatim, MIT-0).
 * By default all internal entry points remain `static` so the wrapper controls the exact export
 * surface; `temen_dlmalloc.c` overrides `DLMALLOC_EXPORT` to empty for `gen.sh` internalization. */
#define USE_DL_PREFIX 1
#ifndef DLMALLOC_EXPORT
#define DLMALLOC_EXPORT static
#define TEMEN_ALLOC_STATIC_USABLE_SIZE 1
#endif
#define HAVE_MORECORE 0
#define HAVE_MMAP 1
#define HAVE_MREMAP 0
#define LACKS_SYS_MMAN_H 1
#define LACKS_FCNTL_H 1
#define LACKS_UNISTD_H 1
#define DEFAULT_GRANULARITY ((size_t)64U * (size_t)1024U)
#define DEFAULT_MMAP_THRESHOLD ((size_t)128U * (size_t)1024U)
#define DEFAULT_TRIM_THRESHOLD ((size_t)128U * (size_t)1024U)
#define malloc_getpagesize temen_page_size()
#define MMAP(s) temen_mmap(s)
#define DIRECT_MMAP(s) temen_mmap(s)
#define MUNMAP(a, s) temen_munmap((a), (s))
#define USE_LOCKS 1
#define USE_SPIN_LOCKS 1
#define LACKS_SCHED_H 1
#define LACKS_TIME_H 1
#define NO_MALLOC_STATS 1
#define NO_MALLINFO 1
#define MALLOC_FAILURE_ACTION
#ifndef ABORT
#define ABORT __builtin_trap()
#endif

#ifdef TEMEN_ALLOC_STATIC_USABLE_SIZE
static size_t dlmalloc_usable_size(void *mem);
#endif
#include "malloc.c"

#endif /* TEMEN_ALLOC_CORE_H */
