/* Shared AddressSpace-backed guest allocator core (#3271, Invariant 15).
 *
 * Included by both:
 *   - `crates/temen-llvm/dlmalloc/libtemen_alloc.c` -> `crates/temen-runtime/assets/libtemen_alloc.temeno`
 *     (the standard compile-once Stage 4 PIC guest allocator: exports `malloc`, `free`, `calloc`,
 *      `realloc`, `aligned_alloc`, `malloc_trim`, `malloc_usable_size`, `temen_alloc_init`;
 *      imports only `vm_map`, `vm_unmap`, `vm_page_size`).
 *   - `browser/playground-heap/pg_heap.c` -> `browser/web/assets/pg_heap.temeno`
 *     (the C playground heap, parameterized via `TEMEN_ALLOC_PLAYGROUND` to keep glibc-style
 *      `free()` diagnostics and `POWERBOX_HEAP_BRK`/`TOP` seeding).
 *
 * Strictly mechanism-level memory allocation over `AddressSpace`: implements no GC and no object
 * model (`GC.md`). Reclaims freed pages back to `Budget.mem` via `__vm_unmap` (both on large-chunk
 * frees and via `sys_trim` / `release_unused_segments`) and skips `-EEXIST` collisions with
 * `SharedRegion` mappings (#3173).
 */
#ifndef TEMEN_ALLOC_CORE_H
#define TEMEN_ALLOC_CORE_H

#include <stddef.h>
#include <stdint.h>

long __vm_map(long off, long len, int prot);
long __vm_unmap(long off, long len);
long __vm_page_size(void);

#define TEMEN_EEXIST (-17L)
#define TEMEN_VA_FREE_CAP 128U
#define TEMEN_VA_MAX_SKIPS 65536U

#ifdef TEMEN_ALLOC_PLAYGROUND
/* Playground `_start` seeds `POWERBOX_HEAP_BRK` (`16384 + 32`) and `POWERBOX_HEAP_TOP`
 * (`16384 + 40`) to the window's initial mapped boundary. Reading these instead of the linker
 * symbol `__heap_base` keeps `pg_heap.temeno` eligible for `temen_ir::link_base`'s resident
 * pre-link fast path in the browser playground. */
#define TEMEN_PG_HEAP_BRK ((volatile long *)(16384 + 32))
#define TEMEN_PG_HEAP_TOP ((volatile long *)(16384 + 40))
#else
/* Linker-defined initial mapped window boundary (`temen_ir::HEAP_BASE_SYM` = `1 << memory_size_log2`),
 * resolved dynamically through the library GOT by `temen_runtime::link_libraries` (Stage 4 PIC)
 * and statically by `temen_ir::link_with_manifest`. */
extern char __heap_base[];
#endif

struct temen_va_span {
  size_t base;
  size_t size;
};

static volatile int temen_va_lock_word = 0;
static size_t temen_va_base = 0;
static size_t temen_va_cursor = 0;
static size_t temen_va_peak = 0;
static size_t temen_va_limit = 0;
static size_t temen_page_sz = 0;
static int temen_va_inited = 0;
static struct temen_va_span temen_va_free[TEMEN_VA_FREE_CAP];
static size_t temen_va_free_len = 0;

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

static int temen_ensure_va_base_locked(void) {
  if (temen_va_inited)
    return 1;
  size_t page = temen_page_size();
#ifdef TEMEN_ALLOC_PLAYGROUND
  long brk = *TEMEN_PG_HEAP_BRK;
  if (brk <= 0)
    return 0;
  size_t base = temen_align_up((size_t)brk, page);
#else
  size_t raw = (size_t)(uintptr_t)__heap_base;
  if (raw == 0)
    return 0;
  size_t base = temen_align_up(raw, page);
#endif
  if (base == 0)
    return 0;
  temen_va_base = base;
  temen_va_cursor = base;
  temen_va_peak = base;
  temen_va_inited = 1;
  return 1;
}

#ifdef TEMEN_ALLOC_PLAYGROUND
static void temen_sync_pg_words_locked(void) {
  *TEMEN_PG_HEAP_BRK = (long)temen_va_cursor;
  *TEMEN_PG_HEAP_TOP = (long)temen_va_cursor;
}
#endif

static void temen_va_free_remove_locked(size_t idx) {
  for (size_t j = idx + 1; j < temen_va_free_len; j++)
    temen_va_free[j - 1] = temen_va_free[j];
  temen_va_free_len--;
}

static void temen_va_retract_cursor_locked(void) {
  while (temen_va_free_len > 0) {
    struct temen_va_span *last = &temen_va_free[temen_va_free_len - 1];
    if (last->base + last->size == temen_va_cursor) {
      temen_va_cursor = last->base;
      temen_va_free_len--;
    } else {
      break;
    }
  }
}

static void temen_va_free_insert_locked(size_t addr, size_t size) {
  if (addr + size == temen_va_cursor) {
    temen_va_cursor = addr;
    temen_va_retract_cursor_locked();
    return;
  }

  /* Find sorted insertion position `pos` where temen_va_free[pos].base > addr. */
  size_t pos = 0;
  while (pos < temen_va_free_len && temen_va_free[pos].base < addr)
    pos++;

  int merge_left = (pos > 0 &&
                    temen_va_free[pos - 1].base + temen_va_free[pos - 1].size == addr);
  int merge_right = (pos < temen_va_free_len &&
                     addr + size == temen_va_free[pos].base);

  if (merge_left && merge_right) {
    temen_va_free[pos - 1].size += size + temen_va_free[pos].size;
    temen_va_free_remove_locked(pos);
  } else if (merge_left) {
    temen_va_free[pos - 1].size += size;
  } else if (merge_right) {
    temen_va_free[pos].base = addr;
    temen_va_free[pos].size += size;
  } else {
    if (temen_va_free_len == TEMEN_VA_FREE_CAP) {
      /* Table full: evict the smallest hole (its pages are already unmapped). */
      size_t victim = 0;
      for (size_t i = 1; i < temen_va_free_len; i++) {
        if (temen_va_free[i].size < temen_va_free[victim].size)
          victim = i;
      }
      if (size <= temen_va_free[victim].size)
        return;
      temen_va_free_remove_locked(victim);
      if (victim < pos)
        pos--;
    }
    for (size_t j = temen_va_free_len; j > pos; j--)
      temen_va_free[j] = temen_va_free[j - 1];
    temen_va_free[pos].base = addr;
    temen_va_free[pos].size = size;
    temen_va_free_len++;
  }

  temen_va_retract_cursor_locked();
}

/* dlmalloc `MMAP` / `DIRECT_MMAP` hook: allocate a page-aligned anonymous region via `__vm_map`,
 * reusing previously unmapped VA holes first and cleanly skipping `-EEXIST` `SharedRegion`
 * mappings (#3173). Returns `(void *)-1` (`MFAIL`) on budget/window exhaustion. */
static void *temen_mmap(size_t req_size) {
  if (req_size == 0)
    return (void *)(intptr_t)-1;
  temen_va_lock();
  if (!temen_ensure_va_base_locked()) {
    temen_va_unlock();
    return (void *)(intptr_t)-1;
  }
  size_t page = temen_page_size();
  size_t size = temen_align_up(req_size, page);
  if (size == 0) {
    temen_va_unlock();
    return (void *)(intptr_t)-1;
  }

  /* 1. Try reusing an unmapped VA hole below `temen_va_cursor`. */
  for (size_t i = 0; i < temen_va_free_len; ) {
    if (temen_va_free[i].size < size) {
      i++;
      continue;
    }
    size_t addr = temen_va_free[i].base;
    long r = __vm_map((long)addr, (long)size, 3);
    if (r == 0) {
      if (temen_va_free[i].size == size) {
        temen_va_free_remove_locked(i);
      } else {
        temen_va_free[i].base += size;
        temen_va_free[i].size -= size;
      }
      temen_va_unlock();
      return (void *)(uintptr_t)addr;
    }
    if (r == TEMEN_EEXIST) {
      /* A `SharedRegion` was mapped inside this unmapped VA hole since we freed it:
       * trim one page off the front of the hole and retry. */
      if (temen_va_free[i].size <= page) {
        temen_va_free_remove_locked(i);
      } else {
        temen_va_free[i].base += page;
        temen_va_free[i].size -= page;
      }
      continue;
    }
    temen_va_unlock();
    return (void *)(intptr_t)-1;
  }

  /* 2. Extend `temen_va_cursor`, skipping any `-EEXIST` `SharedRegion` collisions (#3173). */
  size_t gran = page > 65536U ? page : 65536U;
  for (unsigned skips = 0; skips < TEMEN_VA_MAX_SKIPS; skips++) {
    size_t addr = temen_va_cursor;
    if (addr > ~(size_t)0 - size)
      break;
    size_t end = addr + size;
    if (temen_va_limit != 0 && end > temen_va_limit)
      break;
    long r = __vm_map((long)addr, (long)size, 3);
    if (r == 0) {
      temen_va_cursor = end;
      if (end > temen_va_peak)
        temen_va_peak = end;
#ifdef TEMEN_ALLOC_PLAYGROUND
      temen_sync_pg_words_locked();
#endif
      temen_va_unlock();
      return (void *)(uintptr_t)addr;
    }
    if (r == TEMEN_EEXIST) {
      size_t step = (size > gran && skips >= 16U) ? size : gran;
      if (temen_va_cursor > ~(size_t)0 - step)
        break;
      temen_va_cursor += step;
      if (temen_va_cursor > temen_va_peak)
        temen_va_peak = temen_va_cursor;
#ifdef TEMEN_ALLOC_PLAYGROUND
      temen_sync_pg_words_locked();
#endif
      continue;
    }
    break;
  }

  temen_va_unlock();
  return (void *)(intptr_t)-1;
}

/* dlmalloc `MUNMAP` hook: unmap `[ptr, ptr + size)` back to `AddressSpace` (immediately refunding
 * `Budget.mem` on tail pages) and recycle the virtual address span. */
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
  temen_va_free_insert_locked(addr, size);
#ifdef TEMEN_ALLOC_PLAYGROUND
  temen_sync_pg_words_locked();
#endif
  temen_va_unlock();
  return 0;
}

#ifndef TEMEN_ALLOC_PLAYGROUND
/* Optional explicit arena initialization (e.g. for attenuated `AddressSpace { base, size }` grants
 * or custom layouts). Must be called before the first allocation; returns 0 on success, -1 if
 * already initialized or arguments are invalid. `limit == 0` leaves the upper bound to the
 * `AddressSpace` capability. */
static int temen_alloc_init_impl(size_t base, size_t limit) {
  temen_va_lock();
  if (temen_va_inited) {
    temen_va_unlock();
    return -1;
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
  temen_va_base = aligned_base;
  temen_va_cursor = aligned_base;
  temen_va_peak = aligned_base;
  temen_va_limit = aligned_limit;
  temen_va_inited = 1;
  temen_va_unlock();
  return 0;
}
#endif

/* Configure Doug Lea's dlmalloc 2.8.6 (`malloc.c`, vendored verbatim, MIT-0).
 * All internal entry points remain `static` so the wrapper controls the exact export surface. */
#define USE_DL_PREFIX 1
#define DLMALLOC_EXPORT static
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

static size_t dlmalloc_usable_size(void *mem);
#include "malloc.c"

#endif /* TEMEN_ALLOC_CORE_H */
