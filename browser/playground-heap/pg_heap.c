/* The playground's C heap (#2172), unified with `libtemen_alloc` on the shared `AddressSpace`
 * allocator core (`crates/temen-llvm/dlmalloc/temen_alloc_core.h`, #3271, Invariant 15).
 *
 * Built by `scripts/rebuild-assets.sh` (`pg_heap`) via clang +
 * `temen-llvm-translate --link-unit --host-page 65536` into `browser/web/assets/pg_heap.temeno`.
 * Every C card program links it beside `pg_libc.temeno`, which only declares
 * `malloc`/`free`/`calloc`/`realloc`. */
#include <stddef.h>
#include <stdint.h>

long __vm_write_stderr(long buf, long len);
void exit(int code);

/* A misused `free` or `realloc` aborts with glibc's words, which the playground's lessons teach: a
 * chunk inside the heap that is not in use was already freed; anything else is not a pointer
 * `malloc` returned. `exit(134)` is what `abort` does (as SIGABRT reads). */
static void pg_bad_free(int in_heap) {
  const char *msg = in_heap ? "free(): double free detected\n" : "free(): invalid pointer\n";
  long n = 0;
  while (msg[n])
    n++;
  __vm_write_stderr((long)msg, n);
  exit(134);
}

#define TEMEN_PG_HEAP_BRK ((volatile long *)(16384 + 32))
#define TEMEN_PG_HEAP_TOP ((volatile long *)(16384 + 40))
#define PG_SPAN_CAP 256U

struct pg_span {
  size_t base;
  size_t size;
  int live;
};

static struct pg_span pg_spans[PG_SPAN_CAP];
static size_t pg_spans_len = 0;
static size_t pg_heap_high = 0;

static void pg_on_mmap_locked(size_t addr, size_t size) {
  size_t end = addr + size;
  if (end > pg_heap_high) {
    pg_heap_high = end;
    *TEMEN_PG_HEAP_BRK = (long)pg_heap_high;
    *TEMEN_PG_HEAP_TOP = (long)pg_heap_high;
  }
  /* Reuse any freed record covering this exact range or any non-live slot when full. */
  for (size_t i = 0; i < pg_spans_len; i++) {
    if (!pg_spans[i].live && pg_spans[i].base == addr && pg_spans[i].size == size) {
      pg_spans[i].live = 1;
      return;
    }
  }
  if (pg_spans_len < PG_SPAN_CAP) {
    pg_spans[pg_spans_len].base = addr;
    pg_spans[pg_spans_len].size = size;
    pg_spans[pg_spans_len].live = 1;
    pg_spans_len++;
    return;
  }
  for (size_t i = 0; i < pg_spans_len; i++) {
    if (!pg_spans[i].live) {
      pg_spans[i].base = addr;
      pg_spans[i].size = size;
      pg_spans[i].live = 1;
      return;
    }
  }
}

static void pg_on_munmap_locked(size_t addr, size_t size) {
  for (size_t i = 0; i < pg_spans_len; i++) {
    if (pg_spans[i].live && pg_spans[i].base == addr && pg_spans[i].size == size) {
      pg_spans[i].live = 0;
      return;
    }
  }
}

#define TEMEN_ALLOC_PLAYGROUND 1
#define TEMEN_ALLOC_ON_MMAP(addr, size) pg_on_mmap_locked((addr), (size))
#define TEMEN_ALLOC_ON_MUNMAP(addr, size) pg_on_munmap_locked((addr), (size))
#define USAGE_ERROR_ACTION(m, p) pg_bad_free(ok_address(m, p))
#define ABORT pg_bad_free(0)
#include "temen_alloc_core.h"

/* Only a 16-byte-aligned address inside a currently mapped heap span can be a live block `malloc`
 * returned. Check before calling into dlmalloc so:
 *   1. freeing a stack/global pointer (never in any mapped span) reports "invalid pointer", and
 *   2. double-freeing a large/trimmed block whose pages were already unmapped via `__vm_unmap`
 *      reports "double free detected" instead of faulting on the unmapped page. */
static void pg_check_block(void *p) {
  if (!p)
    return;
  size_t a = (size_t)(uintptr_t)p;
  if ((a & 15U) != 0)
    pg_bad_free(0);
  temen_va_lock();
  int in_live = 0;
  int in_freed = 0;
  for (size_t i = 0; i < pg_spans_len; i++) {
    size_t b = pg_spans[i].base;
    size_t e = b + pg_spans[i].size;
    if (a >= b && a < e) {
      if (pg_spans[i].live) {
        in_live = 1;
        break;
      } else {
        in_freed = 1;
      }
    }
  }
  temen_va_unlock();
  if (in_live)
    return;
  if (in_freed)
    pg_bad_free(1);
  pg_bad_free(0);
}

void *malloc(size_t n) {
  return dlmalloc(n);
}

void free(void *p) {
  pg_check_block(p);
  dlfree(p);
}

void *calloc(size_t n, size_t size) {
  return dlcalloc(n, size);
}

void *realloc(void *p, size_t n) {
  pg_check_block(p);
  return dlrealloc(p, n);
}
