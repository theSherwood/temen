/* The on-ramp's C heap: Doug Lea's dlmalloc 2.8.6 (`malloc.c`, vendored verbatim, MIT-0), unified
 * with `libtemen_alloc` and `pg_heap` on `temen_alloc_core.h` (#3271, #3447, Invariant 15).
 * `gen.sh` compiles this file to `dlmalloc.ll`, which `link_heap` merges into any whole-program
 * guest that calls the `malloc` family without defining it.
 *
 * Pages come from the kernel VA broker (`__vm_map_any`) and return via `__vm_unmap`, so `malloc`
 * coexists automatically with `libtemen_gc`, `temen_arena`/`temen_pool`/`temen_ring`, and
 * `SharedRegion`s without colliding at `1 << size_log2`. */
#include <stddef.h>
#include <stdint.h>

/* Keep `POWERBOX_HEAP_BRK`/`TOP` (`POWERBOX_NULL_GUARD + 32`/`40`) tracking the mapped heap
 * high-water mark so warm-snapshot tooling (`qjs_snapshot`) and the DAP heap view work as before. */
#define TEMEN_HEAP_BRK ((volatile long *)(16384 + 32))
#define TEMEN_HEAP_TOP ((volatile long *)(16384 + 40))

static size_t temen_heap_high = 0;

static void temen_on_mmap_locked(size_t addr, size_t size) {
  size_t end = addr + size;
  if (end > temen_heap_high) {
    temen_heap_high = end;
    *TEMEN_HEAP_BRK = (long)temen_heap_high;
    *TEMEN_HEAP_TOP = (long)temen_heap_high;
  }
}

#define TEMEN_ALLOC_NO_EXPLICIT 1
#define TEMEN_ALLOC_ON_MMAP(addr, size) temen_on_mmap_locked((addr), (size))
/* Export `dlmalloc`, `dlfree`, … non-statically so `gen.sh`'s `internalize` pass keeps only the
 * `HEAP_API` entry points and prefixes every symbol into `__temen_dl.*`. */
#define DLMALLOC_EXPORT
#include "temen_alloc_core.h"
