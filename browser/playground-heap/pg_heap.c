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

#define TEMEN_ALLOC_PLAYGROUND 1
#define USAGE_ERROR_ACTION(m, p) pg_bad_free(ok_address(m, p))
#define ABORT pg_bad_free(0)
#include "temen_alloc_core.h"

/* Only a 16-byte-aligned address inside a currently mapped heap span can be a live block `malloc`
 * returned. Check before calling into dlmalloc so:
 *   1. freeing a stack/global pointer before any `malloc` (or outside `[va_base, va_peak)`) reports
 *      "invalid pointer" instead of dereferencing an arbitrary header, and
 *   2. double-freeing a large/trimmed block whose pages were already unmapped via `__vm_unmap`
 *      reports "double free detected" instead of faulting on the unmapped page. */
static void pg_check_block(void *p) {
  if (!p)
    return;
  size_t a = (size_t)(uintptr_t)p;
  temen_va_lock();
  size_t base = temen_va_base;
  size_t cursor = temen_va_cursor;
  size_t peak = temen_va_peak;
  int in_unmapped_hole = 0;
  if (base != 0 && a >= base && a < peak) {
    if (a >= cursor) {
      in_unmapped_hole = 1;
    } else {
      for (size_t i = 0; i < temen_va_free_len; i++) {
        size_t hb = temen_va_free[i].base;
        size_t he = hb + temen_va_free[i].size;
        if (a >= hb && a < he) {
          in_unmapped_hole = 1;
          break;
        }
        if (hb > a)
          break;
      }
    }
  }
  temen_va_unlock();
  if ((a & 15U) != 0 || base == 0 || a < base || a >= peak)
    pg_bad_free(0);
  if (in_unmapped_hole)
    pg_bad_free(1);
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
