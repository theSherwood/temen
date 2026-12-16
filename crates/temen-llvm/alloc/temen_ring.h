/* temen_ring.h — Zero-copy double-mapped circular queue over SharedRegion::map_any(..., repeat=2)
 * (theSherwood/temen#3448).
 *
 * Maps a `SharedRegion` of size `cap` (a multiple of `region_page_size()`) twice back-to-back at
 * `[buf, buf + cap)` and `[buf + cap, buf + 2*cap)` atomically via `__vm_region_map_any`. Any read
 * or write of length `<= cap` starting at `head % cap` or `tail % cap` is a single contiguous
 * pointer slice with zero wrap-around splitting — across Bytecode, Cranelift, and wasm32 SoftMMU!
 */
#ifndef TEMEN_RING_H
#define TEMEN_RING_H

#include <stddef.h>
#include <stdint.h>

extern long __vm_region_create(long len);
extern long __vm_region_page_size(int r);
extern long __vm_region_map_any(int r, long region_off, long len, int prot, int repeat);
extern long __vm_region_unmap(int r, long win_off, long len);
extern long __vm_region_close(int r);

#define TEMEN_RING_PROT_RW 3

typedef struct TemenRing {
  uint8_t *buf;           /* base of 2*cap double-mapped virtual span */
  size_t   cap;           /* ring capacity in bytes (multiple of region_page_size) */
  size_t   head;          /* monotonic read byte counter */
  size_t   tail;          /* monotonic write byte counter */
  int      region_handle; /* owning SharedRegion capability handle */
} TemenRing;

static inline size_t temen_ring_align_up(size_t x, size_t a) {
  size_t m = a - 1;
  if (x > ~(size_t)0 - m) return 0;
  return (x + m) & ~m;
}

/* Create and double-map a circular queue of at least `min_bytes` bytes (rounded up to the host
 * `SharedRegion` mapping granularity: 4 KiB Linux, 16 KiB macOS/wasm32, 64 KiB Windows).
 * Returns 0 on success, -1 on error (OOM / Budget.mem / capability absent). */
static inline int temen_ring_init(TemenRing *ring, size_t min_bytes) {
  /* 64 KiB is a multiple of 4 KiB, 16 KiB, and 64 KiB on every TEMEN host. */
  size_t cap = temen_ring_align_up(min_bytes < 65536u ? 65536u : min_bytes, 65536u);
  if (cap == 0) return -1;
  long h = __vm_region_create((long)cap);
  if (h < 0) return -1;
  long gran = __vm_region_page_size((int)h);
  if (gran <= 0) {
    (void)__vm_region_close((int)h);
    return -1;
  }
  if ((cap % (size_t)gran) != 0) {
    (void)__vm_region_close((int)h);
    cap = temen_ring_align_up(cap, (size_t)gran);
    if (cap == 0) return -1;
    h = __vm_region_create((long)cap);
    if (h < 0) return -1;
  }
  long va = __vm_region_map_any((int)h, 0, (long)cap, TEMEN_RING_PROT_RW, 2);
  if (va < 0) {
    (void)__vm_region_close((int)h);
    return -1;
  }
  ring->buf = (uint8_t *)(uintptr_t)va;
  ring->cap = cap;
  ring->head = 0;
  ring->tail = 0;
  ring->region_handle = (int)h;
  return 0;
}

static inline size_t temen_ring_readable(const TemenRing *ring) {
  return ring->tail - ring->head;
}

static inline size_t temen_ring_writable(const TemenRing *ring) {
  return ring->cap - (ring->tail - ring->head);
}

/* Contiguous writable pointer for up to `temen_ring_writable(ring)` bytes (wraps automatically
 * through the mirrored second half of `[buf, buf + 2*cap)`). */
static inline uint8_t *temen_ring_write_ptr(const TemenRing *ring) {
  return ring->buf + (ring->tail % ring->cap);
}

static inline void temen_ring_commit_write(TemenRing *ring, size_t n) {
  ring->tail += n;
}

/* Contiguous readable pointer for up to `temen_ring_readable(ring)` bytes (wraps automatically). */
static inline const uint8_t *temen_ring_read_ptr(const TemenRing *ring) {
  return ring->buf + (ring->head % ring->cap);
}

static inline void temen_ring_commit_read(TemenRing *ring, size_t n) {
  ring->head += n;
}

/* Copy `len` bytes into the ring in one contiguous pass; returns `len` or 0 if insufficient space. */
static inline size_t temen_ring_write(TemenRing *ring, const void *src, size_t len) {
  if (len > temen_ring_writable(ring)) return 0;
  uint8_t *dst = temen_ring_write_ptr(ring);
  const uint8_t *s = (const uint8_t *)src;
  for (size_t i = 0; i < len; i++) dst[i] = s[i];
  ring->tail += len;
  return len;
}

/* Copy `len` bytes out of the ring in one contiguous pass; returns `len` or 0 if insufficient data. */
static inline size_t temen_ring_read(TemenRing *ring, void *dst, size_t len) {
  if (len > temen_ring_readable(ring)) return 0;
  const uint8_t *s = temen_ring_read_ptr(ring);
  uint8_t *d = (uint8_t *)dst;
  for (size_t i = 0; i < len; i++) d[i] = s[i];
  ring->head += len;
  return len;
}

/* Unmap both mirrored halves and release the underlying `SharedRegion` back to `Budget.mem`. */
static inline void temen_ring_destroy(TemenRing *ring) {
  if (ring->buf != 0 && ring->cap != 0 && ring->region_handle >= 0) {
    (void)__vm_region_unmap(ring->region_handle, (long)(uintptr_t)ring->buf, (long)ring->cap);
    (void)__vm_region_unmap(
        ring->region_handle, (long)((uintptr_t)ring->buf + ring->cap), (long)ring->cap);
    (void)__vm_region_close(ring->region_handle);
  }
  ring->buf = 0;
  ring->cap = 0;
  ring->head = 0;
  ring->tail = 0;
  ring->region_handle = -1;
}

#endif /* TEMEN_RING_H */
