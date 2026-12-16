/* temen_pool.h — Inlineable fixed-size slab object pool over AddressSpace::map_any
 * (theSherwood/temen#3448).
 *
 * Features:
 *   - ~4-instruction inline freelist pop/push fast path (`temen_pool_alloc` / `temen_pool_free`).
 *   - Power-of-two naturally aligned slabs (`__vm_map_any(slab_bytes, slab_bytes, PROT_RW)`) so
 *     finding any object's owning slab header is O(1) via `ptr & ~(slab_bytes - 1)`.
 *   - Tracks per-slab `live_count` and automatically unmaps completely empty slabs via
 *     `__vm_unmap`, immediately refunding `Budget.mem` and releasing VA back to `map_any`.
 *   - Coexists automatically with `libtemen_alloc`, `libtemen_gc`, `temen_arena`, `temen_ring`,
 *     and `SharedRegion`s in the same domain.
 */
#ifndef TEMEN_POOL_H
#define TEMEN_POOL_H

#include <stddef.h>
#include <stdint.h>

extern long __vm_map_any(long len, long align, int prot);
extern long __vm_unmap(long off, long len);
extern long __vm_page_size(void);

#define TEMEN_POOL_PROT_RW 3

typedef struct TemenPoolSlot {
  struct TemenPoolSlot *next;
} TemenPoolSlot;

typedef struct TemenPoolSlab {
  struct TemenPoolSlab *prev;
  struct TemenPoolSlab *next;
  TemenPoolSlot        *free_head;
  uint32_t              live_count;
  uint32_t              capacity;
} TemenPoolSlab;

typedef struct TemenPool {
  TemenPoolSlab *partial;     /* slabs with at least one free slot (hot fast-path head) */
  TemenPoolSlab *full;        /* completely full slabs */
  size_t         stride;      /* per-object stride (>= sizeof(void*), aligned) */
  size_t         slab_bytes;  /* power-of-two slab size (>= host page size) */
  size_t         slab_mask;   /* ~(slab_bytes - 1) for O(1) slab header lookup */
  size_t         data_off;    /* byte offset of first slot inside slab */
  size_t         slab_count;  /* currently mapped slabs */
  size_t         live_objs;   /* currently live objects across all slabs */
} TemenPool;

static inline size_t temen_pool_page_size(void) {
  long p = __vm_page_size();
  if (p < 4096 || (p & (p - 1)) != 0) p = 4096;
  return (size_t)p;
}

static inline size_t temen_pool_next_pow2(size_t x) {
  if (x <= 1) return 1;
  size_t p = 1;
  while (p < x) {
    if (p > (~(size_t)0 >> 1)) return 0;
    p <<= 1;
  }
  return p;
}

/* Initialize a fixed-size pool for objects of `obj_size` bytes aligned to `align` (power of two;
 * 0 = default 16 B) in naturally aligned slabs of `slab_bytes` (0 = default 64 KiB or host page).
 * Returns 0 on success, -1 on invalid arguments. */
static inline int temen_pool_init(
    TemenPool *p, size_t obj_size, size_t align, size_t slab_bytes) {
  size_t page = temen_pool_page_size();
  if (align == 0) align = 16;
  if ((align & (align - 1)) != 0) return -1;
  if (align < sizeof(TemenPoolSlot)) align = sizeof(TemenPoolSlot);
  if (obj_size < sizeof(TemenPoolSlot)) obj_size = sizeof(TemenPoolSlot);
  size_t stride = (obj_size + (align - 1)) & ~(align - 1);
  if (stride == 0) return -1;

  size_t data_off = (sizeof(TemenPoolSlab) + (align - 1)) & ~(align - 1);
  size_t min_slab = page > 65536u ? page : 65536u;
  if (slab_bytes != 0) {
    min_slab = slab_bytes < page ? page : slab_bytes;
  }
  size_t need = data_off + stride;
  if (need > min_slab) min_slab = need;
  size_t sbytes = temen_pool_next_pow2(min_slab);
  if (sbytes == 0 || sbytes < need) return -1;

  p->partial = 0;
  p->full = 0;
  p->stride = stride;
  p->slab_bytes = sbytes;
  p->slab_mask = ~(sbytes - 1);
  p->data_off = data_off;
  p->slab_count = 0;
  p->live_objs = 0;
  return 0;
}

static inline void temen_pool_list_remove(TemenPoolSlab **head, TemenPoolSlab *s) {
  if (s->prev) s->prev->next = s->next;
  else *head = s->next;
  if (s->next) s->next->prev = s->prev;
  s->prev = 0;
  s->next = 0;
}

static inline void temen_pool_list_push(TemenPoolSlab **head, TemenPoolSlab *s) {
  s->prev = 0;
  s->next = *head;
  if (*head) (*head)->prev = s;
  *head = s;
}

static inline void *temen_pool_alloc_slow(TemenPool *p) {
  long va = __vm_map_any((long)p->slab_bytes, (long)p->slab_bytes, TEMEN_POOL_PROT_RW);
  if (va < 0) return 0;
  TemenPoolSlab *s = (TemenPoolSlab *)(uintptr_t)va;
  s->prev = 0;
  s->next = 0;
  size_t cap = (p->slab_bytes - p->data_off) / p->stride;
  s->capacity = (uint32_t)cap;
  s->live_count = 1;
  uint8_t *first = (uint8_t *)s + p->data_off;
  TemenPoolSlot *head = 0;
  for (size_t i = cap; i > 1; i--) {
    TemenPoolSlot *slot = (TemenPoolSlot *)(first + (i - 1) * p->stride);
    slot->next = head;
    head = slot;
  }
  s->free_head = head;
  p->slab_count++;
  p->live_objs++;
  if (head != 0) {
    temen_pool_list_push(&p->partial, s);
  } else {
    temen_pool_list_push(&p->full, s);
  }
  return (void *)first;
}

/* Hot inline pop fast path (~4 instructions from `p->partial->free_head`). */
static inline void *temen_pool_alloc(TemenPool *p) {
  TemenPoolSlab *s = p->partial;
  if (s != 0) {
    TemenPoolSlot *slot = s->free_head;
    s->free_head = slot->next;
    s->live_count++;
    p->live_objs++;
    if (s->free_head == 0) {
      temen_pool_list_remove(&p->partial, s);
      temen_pool_list_push(&p->full, s);
    }
    return (void *)slot;
  }
  return temen_pool_alloc_slow(p);
}

/* Hot inline free with O(1) aligned slab lookup; automatically unmaps empty slabs back to
 * `Budget.mem`. */
static inline void temen_pool_free(TemenPool *p, void *ptr) {
  if (!ptr) return;
  TemenPoolSlab *s = (TemenPoolSlab *)((uintptr_t)ptr & p->slab_mask);
  int was_full = (s->free_head == 0);
  TemenPoolSlot *slot = (TemenPoolSlot *)ptr;
  slot->next = s->free_head;
  s->free_head = slot;
  s->live_count--;
  p->live_objs--;
  if (s->live_count == 0) {
    if (was_full) temen_pool_list_remove(&p->full, s);
    else temen_pool_list_remove(&p->partial, s);
    p->slab_count--;
    (void)__vm_unmap((long)(uintptr_t)s, (long)p->slab_bytes);
  } else if (was_full) {
    temen_pool_list_remove(&p->full, s);
    temen_pool_list_push(&p->partial, s);
  }
}

/* Unmap every slab owned by `p` (returning all pages to `Budget.mem`). */
static inline void temen_pool_destroy(TemenPool *p) {
  TemenPoolSlab *lists[2] = { p->partial, p->full };
  p->partial = 0;
  p->full = 0;
  for (int k = 0; k < 2; k++) {
    TemenPoolSlab *cur = lists[k];
    while (cur != 0) {
      TemenPoolSlab *next = cur->next;
      (void)__vm_unmap((long)(uintptr_t)cur, (long)p->slab_bytes);
      cur = next;
    }
  }
  p->slab_count = 0;
  p->live_objs = 0;
}

#endif /* TEMEN_POOL_H */
