/* temen_msg.h — Lock-free slab allocator over a Universal B `<slot>.msg` SharedRegion (#3571).
 *
 * Self-contained header-only helper (zero libc dependencies) compatible with both clang
 * (`temen-llvm`) and `chibicc` (whole-program and `--emit-object`).
 *
 * Usage:
 *   static struct temen_msg_pool exec_pool;
 *   if (temen_msg_init(&exec_pool, "exec.msg", 8, 16) < 0) return -1;
 *   struct temen_msg_slot s = temen_msg_alloc(&exec_pool);
 *   // stage input in s.ptr[0..n], call TEMEN_OP(exec, run)(s.off, ...), read output from s.ptr
 *   temen_msg_free(&exec_pool, s);
 */
#ifndef __TEMEN_MSG_H
#define __TEMEN_MSG_H

extern int __vm_cap_resolve(const char *name, long len);
extern long __vm_region_len(int r);
extern long __vm_region_map_any(int r, long region_off, long len, int prot, int repeat);
extern int __vm_atomic_load32(void *p);
extern void __vm_atomic_store32(void *p, int v);
extern int __vm_atomic_add32(void *p, int v);
extern int __vm_atomic_cas32(void *p, int expected, int desired);
extern int __vm_wait32(void *p, int expected, long timeout_ns);
extern int __vm_notify(void *p, int count);

struct temen_msg_pool {
  int state;       /* 0 = uninit, 1 = initializing, 2 = ready, -1 = failed */
  int mask;        /* occupancy bitmask: bit i == 1 => slab i is in use (max 31 slabs) */
  int waiters;     /* threads currently waiting on `mask` */
  int nslots;      /* active slab count in [1, 31] */
  char *base;      /* mapped guest VA of `<slot>.msg` */
  long region_len; /* byte length reported by `__vm_region_len` */
  long slot_size;  /* 64-byte-aligned byte capacity per slab */
};

struct temen_msg_slot {
  char *ptr; /* `base + off` */
  long off;  /* byte offset inside `<slot>.msg` to pass to interface ops */
  long cap;  /* usable byte capacity (`slot_size`) */
  int idx;   /* slab index in [0, nslots), or < 0 on failure */
};

/* Thread-safe one-time init: resolves `region_name`, discovers its byte length via
 * `__vm_region_len`, maps it via `__vm_region_map_any`, and partitions it into up to
 * `desired_slots` (clamped to [1, 31]) 64-byte-aligned slabs. Returns 0 on success, < 0 on error. */
static inline int temen_msg_init(struct temen_msg_pool *p, const char *region_name, long name_len,
                                 int desired_slots) {
  int st = __vm_atomic_load32(&p->state);
  if (st == 2)
    return 0;
  if (st == -1)
    return -1;
  if (__vm_atomic_cas32(&p->state, 0, 1) == 0) {
    int h = __vm_cap_resolve(region_name, name_len);
    if (h < 0) {
      __vm_atomic_store32(&p->state, -1);
      __vm_notify(&p->state, 0x7fffffff);
      return h;
    }
    long len = __vm_region_len(h);
    if (len < 64) {
      __vm_atomic_store32(&p->state, -1);
      __vm_notify(&p->state, 0x7fffffff);
      return -22; /* -EINVAL */
    }
    long base = __vm_region_map_any(h, 0, len, 3, 1);
    if (base < 0) {
      __vm_atomic_store32(&p->state, -1);
      __vm_notify(&p->state, 0x7fffffff);
      return (int)base;
    }
    int n = desired_slots;
    if (n < 1)
      n = 1;
    if (n > 31)
      n = 31;
    while (n > 1 && (len / (long)n) < 64)
      n--;
    long stride = (len / (long)n) & ~63L;
    if (stride < 64) {
      n = 1;
      stride = len;
    }
    p->base = (char *)base;
    p->region_len = len;
    p->nslots = n;
    p->slot_size = stride;
    __vm_atomic_store32(&p->mask, 0);
    __vm_atomic_store32(&p->waiters, 0);
    __vm_atomic_store32(&p->state, 2);
    __vm_notify(&p->state, 0x7fffffff);
    return 0;
  }
  while ((st = __vm_atomic_load32(&p->state)) == 1)
    __vm_wait32(&p->state, 1, -1);
  return st == 2 ? 0 : -1;
}

/* Non-blocking lock-free slab claim. Returns `idx >= 0` on success, or `idx = -1` if all slabs
 * are currently in use (or the pool is uninitialized). */
static inline struct temen_msg_slot temen_msg_try_alloc(struct temen_msg_pool *p) {
  struct temen_msg_slot out;
  out.ptr = (char *)0;
  out.off = 0;
  out.cap = 0;
  out.idx = -1;
  if (__vm_atomic_load32(&p->state) != 2)
    return out;
  int n = p->nslots;
  unsigned int full = (1u << (unsigned int)n) - 1u;
  for (;;) {
    unsigned int m = (unsigned int)__vm_atomic_load32(&p->mask);
    unsigned int avail = (~m) & full;
    if (avail == 0u)
      return out;
    int idx = 0;
    while (((avail >> (unsigned int)idx) & 1u) == 0u)
      idx++;
    unsigned int next = m | (1u << (unsigned int)idx);
    if (__vm_atomic_cas32(&p->mask, (int)m, (int)next) == (int)m) {
      long off = (long)idx * p->slot_size;
      out.ptr = p->base + off;
      out.off = off;
      out.cap = p->slot_size;
      out.idx = idx;
      return out;
    }
  }
}

/* Blocking lock-free slab claim: parks via `__vm_wait32` if all slabs are busy until another
 * thread calls `temen_msg_free`. */
static inline struct temen_msg_slot temen_msg_alloc(struct temen_msg_pool *p) {
  struct temen_msg_slot out;
  out.ptr = (char *)0;
  out.off = 0;
  out.cap = 0;
  out.idx = -1;
  if (__vm_atomic_load32(&p->state) != 2)
    return out;
  unsigned int full = (1u << (unsigned int)p->nslots) - 1u;
  for (;;) {
    out = temen_msg_try_alloc(p);
    if (out.idx >= 0)
      return out;
    __vm_atomic_add32(&p->waiters, 1);
    if ((unsigned int)__vm_atomic_load32(&p->mask) == full)
      __vm_wait32(&p->mask, (int)full, -1);
    __vm_atomic_add32(&p->waiters, -1);
  }
}

/* Release a previously claimed slab and wake one parked waiter if any exist. */
static inline void temen_msg_free(struct temen_msg_pool *p, struct temen_msg_slot s) {
  if (s.idx < 0 || s.idx >= p->nslots)
    return;
  unsigned int bit = 1u << (unsigned int)s.idx;
  for (;;) {
    unsigned int m = (unsigned int)__vm_atomic_load32(&p->mask);
    unsigned int next = m & ~bit;
    if (__vm_atomic_cas32(&p->mask, (int)m, (int)next) == (int)m)
      break;
  }
  if (__vm_atomic_load32(&p->waiters) > 0)
    __vm_notify(&p->mask, 1);
}

#endif /* __TEMEN_MSG_H */
