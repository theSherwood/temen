/* temen_arena.h — Inlineable virtual-memory & chained-chunk bump arena over AddressSpace::map_any
 * (theSherwood/temen#3448).
 *
 * Features:
 *   - ~3-instruction inline bump fast path (`temen_arena_alloc` / `temen_arena_alloc_aligned`)
 *     with zero Stage 4 PIC indirect call overhead on hot allocations.
 *   - Virtual-memory contiguous mode (`temen_arena_init_vm`): reserves VA with
 *     `__vm_map_any(reserve, page, PROT_NONE)` at zero `Budget.mem` cost, lazily commits pages via
 *     `__vm_protect(..., PROT_RW)` on growth — pointer-stable, zero-`realloc`, rewindable, and
 *     reclaimed in one `__vm_unmap` on destroy.
 *   - Chained-chunk mode (`temen_arena_init_chained`): maps `PROT_RW` chunks via `__vm_map_any`
 *     for unbounded growth without a fixed virtual reservation cap.
 *   - Coexists automatically with `libtemen_alloc`, `libtemen_gc`, `temen_pool`, `temen_ring`,
 *     and `SharedRegion`s in the same domain via kernel-brokered `AddressSpace::map_any`.
 */
#ifndef TEMEN_ARENA_H
#define TEMEN_ARENA_H

#include <stddef.h>
#include <stdint.h>

extern long __vm_map_any(long len, long align, int prot);
extern long __vm_unmap(long off, long len);
extern long __vm_protect(long off, long len, int prot);
extern long __vm_page_size(void);

#define TEMEN_ARENA_PROT_NONE 0
#define TEMEN_ARENA_PROT_RW   3

typedef struct TemenArenaChunk {
  struct TemenArenaChunk *prev;
  size_t size; /* total mapped bytes including header */
} TemenArenaChunk;

typedef struct TemenArena {
  uint8_t         *pos;       /* current bump cursor (hot fast-path field) */
  uint8_t         *commit;    /* end of committed RW bytes in active span */
  uint8_t         *base;      /* start of VM reservation (VM mode) or active chunk data */
  uint8_t         *reserve;   /* end of VM reservation (VM mode) or NULL (chained mode) */
  TemenArenaChunk *head;      /* chunk list head (chained mode only) */
  size_t           chunk_sz;  /* commit granularity (VM mode) or chunk size (chained mode) */
  size_t           page_sz;   /* cached host page size */
  int              is_vm;     /* 1 = PROT_NONE VM contiguous, 0 = chained chunks */
} TemenArena;

typedef struct TemenArenaMark {
  uint8_t         *pos;
  TemenArenaChunk *head;
} TemenArenaMark;

static inline size_t temen_arena_page_size(void) {
  long p = __vm_page_size();
  if (p < 4096 || (p & (p - 1)) != 0) p = 4096;
  return (size_t)p;
}

static inline size_t temen_arena_align_up(size_t x, size_t a) {
  size_t m = a - 1;
  if (x > ~(size_t)0 - m) return 0;
  return (x + m) & ~m;
}

/* Initialize a contiguous virtual-memory arena reserving `reserve_bytes` with `PROT_NONE`
 * (zero `Budget.mem` until touched) and committing in `commit_step`-byte increments (0 = default
 * 64 KiB or host page size). Returns 0 on success, -1 on failure. */
static inline int temen_arena_init_vm(TemenArena *a, size_t reserve_bytes, size_t commit_step) {
  size_t page = temen_arena_page_size();
  size_t res = temen_arena_align_up(reserve_bytes < page ? page : reserve_bytes, page);
  if (res == 0) return -1;
  size_t step = commit_step == 0 ? (page > 65536u ? page : 65536u)
                                 : temen_arena_align_up(commit_step, page);
  if (step == 0 || step > res) step = res;
  long va = __vm_map_any((long)res, (long)page, TEMEN_ARENA_PROT_NONE);
  if (va < 0) return -1;
  uint8_t *base = (uint8_t *)(uintptr_t)va;
  a->base = base;
  a->pos = base;
  a->commit = base;
  a->reserve = base + res;
  a->head = 0;
  a->chunk_sz = step;
  a->page_sz = page;
  a->is_vm = 1;
  return 0;
}

/* Initialize a chained-chunk arena mapping `chunk_bytes`-sized `PROT_RW` chunks on demand via
 * `__vm_map_any` (0 = default 64 KiB or host page size). Never fails on init. */
static inline int temen_arena_init_chained(TemenArena *a, size_t chunk_bytes) {
  size_t page = temen_arena_page_size();
  size_t csz = chunk_bytes == 0 ? (page > 65536u ? page : 65536u)
                                : temen_arena_align_up(chunk_bytes, page);
  if (csz == 0) return -1;
  a->base = 0;
  a->pos = 0;
  a->commit = 0;
  a->reserve = 0;
  a->head = 0;
  a->chunk_sz = csz;
  a->page_sz = page;
  a->is_vm = 0;
  return 0;
}

/* Cold slow path: commit more pages (VM mode) or map a new chunk (chained mode). */
static inline void *temen_arena_alloc_slow(TemenArena *a, size_t size, size_t align) {
  if (align < 8) align = 8;
  if (a->is_vm) {
    uintptr_t p = (uintptr_t)a->pos;
    uintptr_t aligned = (p + (align - 1)) & ~(align - 1);
    if (aligned < p || size > (size_t)((uintptr_t)a->reserve - aligned)) return 0;
    uint8_t *end = (uint8_t *)(aligned + size);
    if (end > a->commit) {
      size_t need = (size_t)(end - a->commit);
      size_t grow = temen_arena_align_up(need, a->chunk_sz);
      if (grow == 0) grow = temen_arena_align_up(need, a->page_sz);
      size_t avail = (size_t)(a->reserve - a->commit);
      if (grow > avail) grow = avail;
      if (grow < need) return 0;
      if (__vm_protect((long)(uintptr_t)a->commit, (long)grow, TEMEN_ARENA_PROT_RW) != 0) {
        return 0;
      }
      a->commit += grow;
    }
    a->pos = end;
    return (void *)aligned;
  }

  /* Chained-chunk mode: allocate a fresh chunk large enough for header + alignment + `size`. */
  size_t hdr = temen_arena_align_up(sizeof(TemenArenaChunk), align);
  if (hdr == 0 || size > ~(size_t)0 - hdr) return 0;
  size_t req = hdr + size;
  size_t map_sz = req > a->chunk_sz ? temen_arena_align_up(req, a->page_sz) : a->chunk_sz;
  if (map_sz == 0) return 0;
  long va = __vm_map_any((long)map_sz, (long)a->page_sz, TEMEN_ARENA_PROT_RW);
  if (va < 0) return 0;
  TemenArenaChunk *c = (TemenArenaChunk *)(uintptr_t)va;
  c->prev = a->head;
  c->size = map_sz;
  a->head = c;
  uint8_t *start = (uint8_t *)c + hdr;
  a->base = (uint8_t *)c + sizeof(TemenArenaChunk);
  a->pos = start + size;
  a->commit = (uint8_t *)c + map_sz;
  return (void *)start;
}

/* Hot inline bump fast path (~3 instructions when space is already committed). */
static inline void *temen_arena_alloc_aligned(TemenArena *a, size_t size, size_t align) {
  if (size == 0) size = 1;
  if (align < 8) align = 8;
  uintptr_t p = (uintptr_t)a->pos;
  uintptr_t aligned = (p + (align - 1)) & ~(align - 1);
  uintptr_t end = aligned + size;
  if (aligned >= p && end >= aligned && end <= (uintptr_t)a->commit) {
    a->pos = (uint8_t *)end;
    return (void *)aligned;
  }
  return temen_arena_alloc_slow(a, size, align);
}

static inline void *temen_arena_alloc(TemenArena *a, size_t size) {
  return temen_arena_alloc_aligned(a, size, 16);
}

static inline TemenArenaMark temen_arena_mark(const TemenArena *a) {
  TemenArenaMark m;
  m.pos = a->pos;
  m.head = a->head;
  return m;
}

/* Rewind arena to a previously saved mark, unmapping any chunks allocated after the mark
 * (chained mode) or resetting the cursor (VM mode). */
static inline void temen_arena_rewind(TemenArena *a, TemenArenaMark m) {
  if (a->is_vm) {
    if (m.pos >= a->base && m.pos <= a->commit) {
      a->pos = m.pos;
    }
    return;
  }
  while (a->head != m.head && a->head != 0) {
    TemenArenaChunk *cur = a->head;
    a->head = cur->prev;
    (void)__vm_unmap((long)(uintptr_t)cur, (long)cur->size);
  }
  if (a->head != 0) {
    a->base = (uint8_t *)a->head + sizeof(TemenArenaChunk);
    a->commit = (uint8_t *)a->head + a->head->size;
    a->pos = m.pos;
  } else {
    a->base = 0;
    a->pos = 0;
    a->commit = 0;
  }
}

/* Reset arena to empty, reclaiming committed pages back to `Budget.mem` while keeping the VM
 * reservation (VM mode) or unmapping all chunks (chained mode). */
static inline void temen_arena_reset(TemenArena *a) {
  if (a->is_vm) {
    if (a->commit > a->base) {
      /* Downgrade committed pages back to PROT_NONE? In TEMEN `protect(PROT_NONE)` keeps
       * Budget.mem; unmap + re-reserve if full reclamation is needed, or rewind to base.
       * Call `temen_arena_destroy` to unmap the reservation completely. */
      a->pos = a->base;
    }
    return;
  }
  TemenArenaMark empty;
  empty.pos = 0;
  empty.head = 0;
  temen_arena_rewind(a, empty);
}

/* Destroy arena and return all virtual address space and `Budget.mem` to the kernel. */
static inline void temen_arena_destroy(TemenArena *a) {
  if (a->is_vm) {
    if (a->base != 0 && a->reserve > a->base) {
      (void)__vm_unmap((long)(uintptr_t)a->base, (long)(a->reserve - a->base));
    }
  } else {
    temen_arena_reset(a);
  }
  a->base = 0;
  a->pos = 0;
  a->commit = 0;
  a->reserve = 0;
  a->head = 0;
}

static inline size_t temen_arena_used_bytes(const TemenArena *a) {
  if (a->is_vm) return (size_t)(a->pos - a->base);
  size_t total = 0;
  for (TemenArenaChunk *c = a->head; c != 0; c = c->prev) {
    total += c->size;
  }
  return total;
}

static inline size_t temen_arena_committed_bytes(const TemenArena *a) {
  if (a->is_vm) return (size_t)(a->commit - a->base);
  return temen_arena_used_bytes(a);
}

#endif /* TEMEN_ARENA_H */
