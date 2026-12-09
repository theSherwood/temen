/* Standard Stage 4 PIC guest allocator library (`libtemen_alloc`, #3271).
 *
 * Built by `scripts/rebuild-assets.sh` (`libtemen_alloc`) via clang +
 * `temen-llvm-translate --link-unit --host-page 65536` into
 * `crates/temen-runtime/assets/libtemen_alloc.temeno`.
 *
 * Exports:
 *   malloc, free, calloc, realloc, aligned_alloc, malloc_trim, malloc_usable_size, temen_alloc_init
 * Imports (only):
 *   vm_map, vm_unmap, vm_page_size (`AddressSpace` ops 0, 1, 3)
 * Data exports:
 *   none (all allocator state is per-domain private static data relocated via the library GOT)
 *
 * Strictly mechanism-level allocation over `AddressSpace` (no GC, no object model; `GC.md`).
 */
#include "temen_alloc_core.h"

int temen_alloc_init(size_t base, size_t limit) {
  return temen_alloc_init_impl(base, limit);
}

void *malloc(size_t n) {
  return dlmalloc(n);
}

void free(void *p) {
  dlfree(p);
}

void *calloc(size_t n, size_t size) {
  return dlcalloc(n, size);
}

void *realloc(void *p, size_t n) {
  return dlrealloc(p, n);
}

void *aligned_alloc(size_t alignment, size_t size) {
  if (alignment == 0 || (alignment & (alignment - 1)) != 0)
    return 0;
  return dlmemalign(alignment, size);
}

int malloc_trim(size_t pad) {
  return dlmalloc_trim(pad);
}

size_t malloc_usable_size(void *p) {
  return dlmalloc_usable_size(p);
}
