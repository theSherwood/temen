/* Standard Stage 4 PIC non-moving GC library (`libtemen_gc`, theSherwood/temen#3427).
 *
 * Built by `scripts/rebuild-assets.sh` (`ONLY=libtemen_gc`) via clang +
 * `temen-llvm-translate --link-unit --host-page 65536` into
 * `crates/temen-runtime/assets/libtemen_gc.temeno`.
 *
 * Architecture:
 *   - Segmented non-moving mark-sweep heap over TEMEN's `AddressSpace` capability
 *     (`__vm_map` / `__vm_unmap` / `__vm_page_size`, ops 0/1/3 — identical minimal import
 *     surface to `libtemen_alloc`).
 *   - Skips `-EEXIST` collisions with `SharedRegion`s; coexists with co-linked allocators
 *     (`libtemen_alloc`) via explicit `temen_gc_init` / `temen_alloc_init` ranges (automatic
 *     multi-allocator VA reservation is tracked in `#3428`).
 *   - Unmaps empty segments (and swept large-object segments) via `__vm_unmap` so freed memory
 *     immediately refunds `Budget.mem`.
 *   - Per-segment inline 16-byte granule object-start bitmap for fast O(1)/bounded-backscan
 *     interior pointer resolution.
 *   - Size-class free lists (16..2048 B in 16-byte granules) + per-segment bump allocation +
 *     dedicated page-aligned segments for large objects (> 2048 B or > segment capacity).
 *   - Explicit mark stack with overflow-recovery heap rescan (never silently drops gray objects).
 *   - Built-in `TEMEN_GC_FLAG_SECRET` volatile zeroization on sweep/unmap.
 *   - Per-vCPU shadow-root chains + allocation pin stacks + optional language hooks (`val_to_ptr`,
 *     `trace`, `finalize`, `root_scan`, `budget_charge`).
 *   - Multi-vCPU stop-the-world quiesce via atomics + `__vm_wait32`/`__vm_notify`, with a
 *     zero-contention single-threaded fast path.
 */
#include "temen_gc.h"

/* TEMEN guest builtins (lowered by `temen-llvm` to manifest imports or core IR ops). */
extern long __vm_map(long off, long len, int prot);
extern long __vm_map_any(long len, long align, int prot);
extern long __vm_unmap(long off, long len);
extern long __vm_page_size(void);
extern int  __vm_wait32(void *addr, int expected, long timeout_ns);
extern int  __vm_notify(void *addr, int count);
extern long __vm_vcpu_tls_get(void);

#define TEMEN_EEXIST         (-17L)
#define TEMEN_PROT_RW        3
#define TEMEN_VA_MAX_SKIPS   65536u
#define TEMEN_GC_GRANULE     16u
#define TEMEN_GC_SEG_BYTES   (256u * 1024u)  /* 256 KiB standard segment (4 × 64 KiB pages) */
#define TEMEN_GC_MAX_SEGS    4096u           /* up to 1 GiB of segments */
#define TEMEN_GC_SMALL_MAX   2048u           /* 1..128 exact 16-byte classes */
#define TEMEN_GC_MED_MAX     65536u          /* 129..133 power-of-two classes (4K..64K) */
#define TEMEN_GC_NCLASS      133u            /* 128 small + 5 medium size classes */
#define TEMEN_GC_MAX_WORKERS 64
#define TEMEN_GC_PIN_CAP     256u
#define TEMEN_GC_MARK_CAP    4096u           /* overflow triggers heap rescan (never drops gray) */
#define TEMEN_GC_BACKSCAN    8192u           /* max granules to backscan for interior pointers (128 KiB) */
#define TEMEN_TAG_MASK56     0x00ffffffffffffffULL

/* 16-byte object cell header (payload starts at `obj + 1`, 16-byte aligned). */
typedef struct TemenGcObj {
  uint32_t size;      /* total cell size in bytes (header + payload), granule-aligned */
  uint16_t tag;       /* 0 = free, 1..65535 = live language tag */
  uint8_t  flags;     /* TEMEN_GC_FLAG_* */
  uint8_t  _rsv;
  uint64_t user_meta;
} TemenGcObj;

/* Free-list link stored inside payload of a free cell (always >= 16 bytes after header? No:
 * minimum live cell is sizeof(TemenGcObj) + 16 = 32 bytes so payload is always >= 16 bytes). */
typedef struct TemenGcFreeLink {
  struct TemenGcObj *next;
} TemenGcFreeLink;

/* Per-segment header stored at offset 0 of each `__vm_map`-ed segment.
 * Layout inside a standard segment:
 *   [0 .. sizeof(TemenGcSeg))         header
 *   [bitmap_off .. data_off)          granule start bitmap (1 bit per 16 B of data region)
 *   [data_off .. seg_size)            granule-aligned object cells */
typedef struct TemenGcSeg {
  size_t   base;          /* segment start address (== (size_t)(uintptr_t)this) */
  size_t   size;          /* total mapped bytes (page-aligned) */
  uint32_t bitmap_off;    /* byte offset of start bitmap from `base` */
  uint32_t bitmap_bytes;  /* byte length of start bitmap */
  uint32_t data_off;      /* byte offset of first object cell (16-byte aligned) */
  uint32_t bump;          /* byte offset of next bump cell relative to `base` */
  uint32_t limit;         /* byte offset of end of usable data (`size`) */
  uint32_t live_objs;     /* count of live objects (updated during sweep) */
  uint8_t  is_large;      /* 1 = dedicated single-object large segment */
  uint8_t  _pad[3];
} TemenGcSeg;

/* ---- Global per-domain private state (relocated via GOT; zero data exports) ---- */
static volatile int gc_alloc_lock = 0;
static volatile int gc_stw_lock = 0;
static volatile int gc_epoch = 0;
static volatile int gc_done = 0;
static volatile int gc_collector = -1;
static volatile int gc_stopped = 0;
static volatile int gc_worker_active[TEMEN_GC_MAX_WORKERS];
static volatile int gc_worker_parked[TEMEN_GC_MAX_WORKERS];
static volatile int gc_active_count = 0;

static size_t gc_page_sz = 0;
static int    gc_va_explicit = 0;
static size_t gc_va_base = 0;
static size_t gc_va_cursor = 0;
static size_t gc_va_limit = 0; /* 0 = unbounded (bounded only by host Budget.mem) */
static int    gc_inited = 0;

static TemenGcSeg *gc_segs[TEMEN_GC_MAX_SEGS];
static uint32_t    gc_seg_count = 0;
static size_t      gc_mapped_total = 0;

static TemenGcObj *gc_freelist[TEMEN_GC_NCLASS + 1];
static size_t      gc_bytes_since_gc = 0;
static size_t      gc_next_gc_threshold = 256u * 1024u;

/* Shadow-root chains and allocation pin stacks (per-vCPU). */
static TemenGcRootFrame *gc_root_head[TEMEN_GC_MAX_WORKERS];
static uintptr_t         gc_pins[TEMEN_GC_MAX_WORKERS][TEMEN_GC_PIN_CAP];
static uint32_t          gc_pin_sp[TEMEN_GC_MAX_WORKERS];
static uint32_t          gc_pin_depth[TEMEN_GC_MAX_WORKERS];

/* Language hooks. */
static TemenGcHooks gc_hooks;

/* Explicit mark stack (used only while world is stopped). */
typedef struct {
  TemenGcSeg *seg;
  TemenGcObj *obj;
} MarkItem;
static MarkItem gc_mark_stack[TEMEN_GC_MARK_CAP];
static uint32_t gc_mark_sp = 0;
static int      gc_mark_overflow = 0;

/* ---- Small utilities ---- */
#ifdef TEMEN_GC_SINGLE_THREADED
static void gc_spin_lock(volatile int *lk) { (void)lk; }
static void gc_spin_unlock(volatile int *lk) { (void)lk; }
static int gc_self_worker(void) { return 0; }
#else
static void gc_spin_lock(volatile int *lk) {
  while (__sync_lock_test_and_set(lk, 1) != 0) {
    while (*lk != 0) {}
  }
}

static void gc_spin_unlock(volatile int *lk) {
  __sync_lock_release(lk);
}

static int gc_self_worker(void) {
  long id = __vm_vcpu_tls_get();
  if (id < 0 || id >= TEMEN_GC_MAX_WORKERS) return 0;
  return (int)id;
}
#endif

static size_t gc_page_size(void) {
  size_t p = gc_page_sz;
  if (p == 0) {
    long raw = __vm_page_size();
    if (raw < 4096 || (raw & (raw - 1)) != 0) raw = 4096;
    p = (size_t)raw;
    gc_page_sz = p;
  }
  return p;
}

static size_t gc_align_up(size_t x, size_t align) {
  size_t mask = align - 1;
  if (x > ~(size_t)0 - mask) return 0;
  return (x + mask) & ~mask;
}

static uint32_t gc_round_cell(uint32_t payload_bytes) {
  /* Minimum payload of 16 bytes guarantees free-list link fits and payload stays 16-byte aligned. */
  uint32_t p = payload_bytes < TEMEN_GC_GRANULE ? TEMEN_GC_GRANULE : payload_bytes;
  uint32_t tot = (uint32_t)sizeof(TemenGcObj) + p;
  tot = (tot + TEMEN_GC_GRANULE - 1u) & ~(TEMEN_GC_GRANULE - 1u);
  if (tot > TEMEN_GC_SMALL_MAX && tot <= TEMEN_GC_MED_MAX) {
    uint32_t b = 4096u;
    while (b < tot) b <<= 1;
    return b;
  }
  return tot;
}

/* Map a rounded cell size to its free-list class (1..TEMEN_GC_NCLASS), or 0 for dedicated large. */
static uint32_t gc_size_class(uint32_t cell) {
  if (cell == 0) return 0;
  if (cell <= TEMEN_GC_SMALL_MAX) return cell / TEMEN_GC_GRANULE;
  if (cell <= 4096u) return 129u;
  if (cell <= 8192u) return 130u;
  if (cell <= 16384u) return 131u;
  if (cell <= 32768u) return 132u;
  if (cell <= 65536u) return 133u;
  return 0;
}

static void gc_zero_mem(void *dst, size_t n) {
  uint8_t *p = (uint8_t *)dst;
  for (size_t i = 0; i < n; i++) p[i] = 0;
}

static void gc_zeroize_secret(TemenGcObj *o) {
  volatile uint8_t *p = (volatile uint8_t *)(o + 1);
  uint32_t n = o->size - (uint32_t)sizeof(TemenGcObj);
  for (uint32_t i = 0; i < n; i++) p[i] = 0;
}

/* ---- Segment start-bitmap helpers ---- */
static inline uint8_t *seg_bitmap(TemenGcSeg *seg) {
  return (uint8_t *)seg + seg->bitmap_off;
}

static inline void seg_bit_set(TemenGcSeg *seg, uint32_t obj_off) {
  uint32_t g = (obj_off - seg->data_off) / TEMEN_GC_GRANULE;
  seg_bitmap(seg)[g >> 3] |= (uint8_t)(1u << (g & 7u));
}

static inline int seg_bit_test(TemenGcSeg *seg, uint32_t obj_off) {
  uint32_t g = (obj_off - seg->data_off) / TEMEN_GC_GRANULE;
  return (seg_bitmap(seg)[g >> 3] >> (g & 7u)) & 1;
}

static inline void seg_bit_clear(TemenGcSeg *seg, uint32_t obj_off) {
  uint32_t g = (obj_off - seg->data_off) / TEMEN_GC_GRANULE;
  seg_bitmap(seg)[g >> 3] &= (uint8_t)~(1u << (g & 7u));
}

/* ---- Initialization & AddressSpace segment mapping (#3447) ---- */
static int gc_ensure_inited_locked(void) {
  if (gc_inited) return 1;
  gc_va_explicit = 0;
  gc_inited = 1;
#ifndef TEMEN_GC_SINGLE_THREADED
  if (!gc_worker_active[0]) {
    gc_worker_active[0] = 1;
    __sync_fetch_and_add(&gc_active_count, 1);
  }
#endif
  return 1;
}

int temen_gc_init(size_t base, size_t limit) {
  gc_spin_lock(&gc_alloc_lock);
  if (gc_inited) {
    gc_spin_unlock(&gc_alloc_lock);
    return -1;
  }
  if (base == 0 && limit == 0) {
    gc_va_explicit = 0;
    gc_va_base = 0;
    gc_va_cursor = 0;
    gc_va_limit = 0;
  } else {
    size_t page = gc_page_size();
    size_t aligned_base = gc_align_up(base, page);
    size_t aligned_limit = limit == 0 ? 0 : (limit & ~(page - 1u));
    if (aligned_base == 0 || (limit != 0 && aligned_limit <= aligned_base)) {
      gc_spin_unlock(&gc_alloc_lock);
      return -1;
    }
    gc_va_explicit = 1;
    gc_va_base = aligned_base;
    gc_va_cursor = aligned_base;
    gc_va_limit = aligned_limit;
  }
  gc_inited = 1;
#ifndef TEMEN_GC_SINGLE_THREADED
  if (!gc_worker_active[0]) {
    gc_worker_active[0] = 1;
    __sync_fetch_and_add(&gc_active_count, 1);
  }
#endif
  gc_spin_unlock(&gc_alloc_lock);
  return 0;
}

void temen_gc_set_hooks(const TemenGcHooks *hooks) {
  gc_spin_lock(&gc_alloc_lock);
  if (hooks) {
    gc_hooks = *hooks;
  } else {
    gc_zero_mem(&gc_hooks, sizeof(gc_hooks));
  }
  gc_spin_unlock(&gc_alloc_lock);
}

/* Map `bytes` (page-aligned, `align`-aligned power of two) via kernel-brokered `__vm_map_any`
 * (#3447), or probe inside `[gc_va_base, gc_va_limit)` when `temen_gc_init` pinned an explicit
 * sub-range. */
static void *gc_map_pages_locked(size_t bytes, size_t align) {
  size_t page = gc_page_size();
  size_t len = gc_align_up(bytes, page);
  if (len == 0) return 0;
  if (align < page) align = page;
  if (!gc_va_explicit) {
    long rc = __vm_map_any((long)len, (long)align, TEMEN_PROT_RW);
    if (rc < 0) return 0;
    gc_mapped_total += len;
    return (void *)(uintptr_t)rc;
  }
  size_t cursor = gc_va_cursor;
  for (uint32_t skips = 0; skips < TEMEN_VA_MAX_SKIPS; skips++) {
    if (cursor > ~(size_t)0 - len) return 0;
    if (gc_va_limit != 0 && cursor + len > gc_va_limit) return 0;
    long rc = __vm_map((long)cursor, (long)len, TEMEN_PROT_RW);
    if (rc >= 0) {
      gc_va_cursor = cursor + len;
      gc_mapped_total += len;
      return (void *)(uintptr_t)cursor;
    }
    if (rc == TEMEN_EEXIST) {
      cursor += page;
      continue;
    }
    return 0; /* ENOMEM / Budget.mem exhausted / invalid */
  }
  return 0;
}

static void gc_insert_seg_locked(TemenGcSeg *seg) {
  /* Keep `gc_segs[]` sorted by `base` so binary search finds any segment in O(log S). */
  uint32_t pos = gc_seg_count;
  while (pos > 0 && gc_segs[pos - 1]->base > seg->base) {
    gc_segs[pos] = gc_segs[pos - 1];
    pos--;
  }
  gc_segs[pos] = seg;
  gc_seg_count++;
}

static TemenGcSeg *gc_new_segment_locked(uint32_t min_cell_bytes, int is_large) {
  if (gc_seg_count >= TEMEN_GC_MAX_SEGS) return 0;
  size_t page = gc_page_size();
  size_t seg_bytes;
  size_t seg_align = page;
  uint32_t bitmap_off = (uint32_t)gc_align_up(sizeof(TemenGcSeg), TEMEN_GC_GRANULE);
  uint32_t bitmap_bytes;
  uint32_t data_off;
  if (is_large) {
    bitmap_bytes = 16u; /* single object at granule 0 */
    data_off = bitmap_off + bitmap_bytes;
    seg_bytes = gc_align_up((size_t)data_off + (size_t)min_cell_bytes, page);
  } else {
    seg_bytes = gc_align_up(TEMEN_GC_SEG_BYTES, page);
    if (gc_va_explicit && gc_va_limit != 0 && gc_va_limit > gc_va_base) {
      size_t max_span = (gc_va_limit - gc_va_base) & ~(page - 1u);
      if (max_span >= page && seg_bytes > max_span) seg_bytes = max_span;
    }
    uint32_t max_granules = (uint32_t)(seg_bytes / TEMEN_GC_GRANULE);
    bitmap_bytes = (uint32_t)gc_align_up((size_t)(max_granules + 7u) / 8u, TEMEN_GC_GRANULE);
    data_off = bitmap_off + bitmap_bytes;
    if ((size_t)data_off + (size_t)min_cell_bytes > seg_bytes) {
      seg_bytes = gc_align_up((size_t)data_off + (size_t)min_cell_bytes, page);
    }
    /* Standard 256 KiB power-of-two segments request `align = seg_bytes` from `map_any` (#3447)
     * so every standard segment base is naturally `TEMEN_GC_SEG_BYTES`-aligned while smaller
     * allocators (`libtemen_alloc`) backfill any alignment gaps via `map_any` first-fit reuse. */
    if (!gc_va_explicit && (seg_bytes & (seg_bytes - 1u)) == 0) {
      seg_align = seg_bytes;
    }
  }
  void *mem = gc_map_pages_locked(seg_bytes, seg_align);
  if (!mem) return 0;
  TemenGcSeg *seg = (TemenGcSeg *)mem;
  seg->base = (size_t)(uintptr_t)mem;
  seg->size = seg_bytes;
  seg->bitmap_off = bitmap_off;
  seg->bitmap_bytes = bitmap_bytes;
  seg->data_off = data_off;
  seg->bump = data_off;
  seg->limit = (uint32_t)seg_bytes;
  seg->live_objs = 0;
  seg->is_large = (uint8_t)(is_large ? 1 : 0);
  gc_zero_mem(seg_bitmap(seg), bitmap_bytes);
  gc_insert_seg_locked(seg);
  return seg;
}

static void gc_unmap_seg_locked(uint32_t idx) {
  TemenGcSeg *seg = gc_segs[idx];
  size_t base = seg->base;
  size_t size = seg->size;
  for (uint32_t i = idx + 1; i < gc_seg_count; i++) gc_segs[i - 1] = gc_segs[i];
  gc_seg_count--;
  if (gc_mapped_total >= size) gc_mapped_total -= size;
  else gc_mapped_total = 0;
  (void)__vm_unmap((long)base, (long)size);
  if (gc_va_explicit && base < gc_va_cursor) gc_va_cursor = base;
}

/* Binary search for the segment whose `[base + data_off, base + limit)` contains `addr`. */
static TemenGcSeg *gc_find_seg(uintptr_t addr) {
  uint32_t lo = 0, hi = gc_seg_count;
  while (lo < hi) {
    uint32_t mid = lo + ((hi - lo) >> 1);
    TemenGcSeg *s = gc_segs[mid];
    if (addr < s->base) {
      hi = mid;
    } else if (addr >= s->base + s->size) {
      lo = mid + 1;
    } else {
      return (addr >= s->base + s->data_off && addr < s->base + s->bump) ? s : 0;
    }
  }
  return 0;
}

/* Resolve an exact or interior address to its enclosing live `TemenGcObj`, or NULL. */
static TemenGcObj *gc_resolve_obj(uintptr_t addr, TemenGcSeg **seg_out) {
  TemenGcSeg *seg = gc_find_seg(addr);
  if (!seg) return 0;
  if (seg->is_large) {
    TemenGcObj *o = (TemenGcObj *)((uint8_t *)seg + seg->data_off);
    if (o->tag == 0) return 0;
    if (addr >= seg->base + seg->data_off && addr < seg->base + seg->data_off + o->size) {
      if (seg_out) *seg_out = seg;
      return o;
    }
    return 0;
  }
  uint32_t rel = (uint32_t)(addr - seg->base);
  uint32_t g = (rel - seg->data_off) / TEMEN_GC_GRANULE;
  uint32_t limit = g > TEMEN_GC_BACKSCAN ? g - TEMEN_GC_BACKSCAN : 0;
  while (g > limit && !seg_bit_test(seg, seg->data_off + g * TEMEN_GC_GRANULE)) g--;
  uint32_t soff = seg->data_off + g * TEMEN_GC_GRANULE;
  if (!seg_bit_test(seg, soff)) return 0;
  TemenGcObj *o = (TemenGcObj *)((uint8_t *)seg + soff);
  if (o->tag == 0 || rel >= soff + o->size) return 0;
  if (seg_out) *seg_out = seg;
  return o;
}

/* ---- Marking ---- */
static void gc_mark_obj(TemenGcSeg *seg, TemenGcObj *o) {
  if (!o || o->tag == 0 || (o->flags & TEMEN_GC_FLAG_MARK)) return;
  o->flags |= TEMEN_GC_FLAG_MARK;
  if (o->flags & TEMEN_GC_FLAG_LEAF) return;
  if (gc_mark_sp < TEMEN_GC_MARK_CAP) {
    gc_mark_stack[gc_mark_sp++] = (MarkItem){seg, o};
  } else {
    gc_mark_overflow = 1;
  }
}

void temen_gc_mark_ptr(void *ptr) {
  if (!ptr) return;
  TemenGcSeg *seg = 0;
  TemenGcObj *o = gc_resolve_obj((uintptr_t)ptr, &seg);
  if (o) gc_mark_obj(seg, o);
}

void temen_gc_mark_word(uint64_t word) {
  if (word == 0) return;
  if (gc_hooks.val_to_ptr) {
    void *p = gc_hooks.val_to_ptr(word);
    if (p) temen_gc_mark_ptr(p);
    return;
  }
  /* Language-agnostic default: check raw pointer and Invariant-11 top-byte-masked pointer. */
  temen_gc_mark_ptr((void *)(uintptr_t)word);
  uint64_t masked = word & TEMEN_TAG_MASK56;
  if (masked != word && masked != 0) temen_gc_mark_ptr((void *)(uintptr_t)masked);
}

void temen_gc_mark_root_chain(TemenGcRootFrame *head) {
  for (TemenGcRootFrame *f = head; f; f = f->prev) {
    uint64_t *slots = (uint64_t *)(f + 1);
    uint64_t n = f->count;
    for (uint64_t i = 0; i < n; i++) temen_gc_mark_word(slots[i]);
  }
}

static void gc_trace_obj(TemenGcObj *o) {
  if (o->flags & TEMEN_GC_FLAG_LEAF) return;
  uint32_t payload_bytes = o->size - (uint32_t)sizeof(TemenGcObj);
  void *payload = (void *)(o + 1);
  if (gc_hooks.trace) {
    gc_hooks.trace(payload, o->tag, payload_bytes);
    return;
  }
  /* Conservative 8-byte word scan over payload. */
  uint64_t *words = (uint64_t *)payload;
  uint32_t nwords = payload_bytes / 8u;
  for (uint32_t i = 0; i < nwords; i++) temen_gc_mark_word(words[i]);
}

static void gc_mark_drain(void) {
  while (gc_mark_sp > 0) {
    MarkItem it = gc_mark_stack[--gc_mark_sp];
    gc_trace_obj(it.obj);
  }
  while (gc_mark_overflow) {
    gc_mark_overflow = 0;
    for (uint32_t si = 0; si < gc_seg_count; si++) {
      TemenGcSeg *seg = gc_segs[si];
      if (seg->is_large) {
        TemenGcObj *o = (TemenGcObj *)((uint8_t *)seg + seg->data_off);
        if (o->tag != 0 && (o->flags & TEMEN_GC_FLAG_MARK)) {
          gc_trace_obj(o);
          while (gc_mark_sp > 0) gc_trace_obj(gc_mark_stack[--gc_mark_sp].obj);
        }
        continue;
      }
      uint8_t *bm = seg_bitmap(seg);
      for (uint32_t byte = 0; byte < seg->bitmap_bytes; byte++) {
        uint8_t bits = bm[byte];
        if (!bits) continue;
        for (uint32_t b = 0; b < 8; b++) {
          if (!(bits & (1u << b))) continue;
          uint32_t off = seg->data_off + (byte * 8u + b) * TEMEN_GC_GRANULE;
          if (off >= seg->bump) break;
          TemenGcObj *o = (TemenGcObj *)((uint8_t *)seg + off);
          if (o->tag != 0 && (o->flags & TEMEN_GC_FLAG_MARK)) {
            gc_trace_obj(o);
            while (gc_mark_sp > 0) gc_trace_obj(gc_mark_stack[--gc_mark_sp].obj);
          }
        }
      }
    }
  }
}

/* ---- Stop-the-world mark-sweep ---- */
static long gc_collect_stw_locked(void) {
  /* 1. Clear mark bits on all live objects (preserving SECRET and LEAF flags). */
  for (uint32_t si = 0; si < gc_seg_count; si++) {
    TemenGcSeg *seg = gc_segs[si];
    if (seg->is_large) {
      TemenGcObj *o = (TemenGcObj *)((uint8_t *)seg + seg->data_off);
      o->flags &= (uint8_t)~TEMEN_GC_FLAG_MARK;
      continue;
    }
    uint8_t *bm = seg_bitmap(seg);
    for (uint32_t byte = 0; byte < seg->bitmap_bytes; byte++) {
      uint8_t bits = bm[byte];
      if (!bits) continue;
      for (uint32_t b = 0; b < 8; b++) {
        if (!(bits & (1u << b))) continue;
        uint32_t off = seg->data_off + (byte * 8u + b) * TEMEN_GC_GRANULE;
        if (off >= seg->bump) break;
        TemenGcObj *o = (TemenGcObj *)((uint8_t *)seg + off);
        o->flags &= (uint8_t)~TEMEN_GC_FLAG_MARK;
      }
    }
  }

  /* 2. Mark roots: every worker's shadow-root chain + pin stack + optional language root_scan. */
  gc_mark_sp = 0;
  gc_mark_overflow = 0;
  for (int w = 0; w < TEMEN_GC_MAX_WORKERS; w++) {
    temen_gc_mark_root_chain(gc_root_head[w]);
    for (uint32_t i = 0; i < gc_pin_sp[w]; i++) temen_gc_mark_ptr((void *)gc_pins[w][i]);
  }
  if (gc_hooks.root_scan) gc_hooks.root_scan();

  /* 3. Trace transitively. */
  gc_mark_drain();

  /* 4. Sweep & rebuild size-class free lists; unmap dead large segments and empty non-primary
   *    standard segments immediately so freed pages refund `Budget.mem`. */
  for (uint32_t c = 0; c <= TEMEN_GC_NCLASS; c++) gc_freelist[c] = 0;

  long swept = 0;
  long unmapped = 0;
  size_t live_bytes = 0;
  uint32_t kept_std_segs = 0;

  for (uint32_t si = 0; si < gc_seg_count; ) {
    TemenGcSeg *seg = gc_segs[si];
    if (seg->is_large) {
      TemenGcObj *o = (TemenGcObj *)((uint8_t *)seg + seg->data_off);
      if (o->tag != 0 && !(o->flags & TEMEN_GC_FLAG_MARK)) {
        if (gc_hooks.finalize) gc_hooks.finalize(o + 1, o->tag, o->size - (uint32_t)sizeof(TemenGcObj));
        if (o->flags & TEMEN_GC_FLAG_SECRET) gc_zeroize_secret(o);
        o->tag = 0;
        swept++;
        unmapped++;
        gc_unmap_seg_locked(si);
        continue;
      }
      if (o->tag != 0) {
        seg->live_objs = 1;
        live_bytes += o->size;
      }
      si++;
      continue;
    }

    uint32_t seg_live = 0;
    uint8_t *bm = seg_bitmap(seg);
    for (uint32_t byte = 0; byte < seg->bitmap_bytes; byte++) {
      uint8_t bits = bm[byte];
      if (!bits) continue;
      for (uint32_t b = 0; b < 8; b++) {
        if (!(bits & (1u << b))) continue;
        uint32_t off = seg->data_off + (byte * 8u + b) * TEMEN_GC_GRANULE;
        if (off >= seg->bump) break;
        TemenGcObj *o = (TemenGcObj *)((uint8_t *)seg + off);
        if (o->tag == 0) continue;
        if (!(o->flags & TEMEN_GC_FLAG_MARK)) {
          if (gc_hooks.finalize) gc_hooks.finalize(o + 1, o->tag, o->size - (uint32_t)sizeof(TemenGcObj));
          if (o->flags & TEMEN_GC_FLAG_SECRET) gc_zeroize_secret(o);
          o->tag = 0;
          o->flags = 0;
          swept++;
        } else {
          seg_live++;
          live_bytes += o->size;
        }
      }
    }
    seg->live_objs = seg_live;

    if (seg_live == 0) {
      if (kept_std_segs > 0) {
        /* Unmap empty secondary standard segment back to `Budget.mem`. */
        unmapped++;
        gc_unmap_seg_locked(si);
        continue;
      }
      /* Keep one warm segment reset to empty bump so next small allocation is instant. */
      seg->bump = seg->data_off;
      gc_zero_mem(bm, seg->bitmap_bytes);
      kept_std_segs++;
      si++;
      continue;
    }

    /* Rebuild free lists for free cells inside this surviving segment. */
    kept_std_segs++;
    for (uint32_t byte = 0; byte < seg->bitmap_bytes; byte++) {
      uint8_t bits = bm[byte];
      if (!bits) continue;
      for (uint32_t b = 0; b < 8; b++) {
        if (!(bits & (1u << b))) continue;
        uint32_t off = seg->data_off + (byte * 8u + b) * TEMEN_GC_GRANULE;
        if (off >= seg->bump) break;
        TemenGcObj *o = (TemenGcObj *)((uint8_t *)seg + off);
        if (o->tag != 0) continue;
        uint32_t cls = gc_size_class(o->size);
        if (cls > 0 && cls <= TEMEN_GC_NCLASS) {
          ((TemenGcFreeLink *)(o + 1))->next = gc_freelist[cls];
          gc_freelist[cls] = o;
        }
      }
    }
    si++;
  }

  gc_bytes_since_gc = 0;
  size_t min_thresh = TEMEN_GC_SEG_BYTES;
  if (gc_va_limit != 0 && gc_va_limit > gc_va_base && (gc_va_limit - gc_va_base) < min_thresh) {
    min_thresh = (gc_va_limit - gc_va_base) / 2u;
    if (min_thresh < 4096u) min_thresh = 4096u;
  }
  size_t next_thresh = live_bytes * 2u;
  if (next_thresh < min_thresh) next_thresh = min_thresh;
  gc_next_gc_threshold = next_thresh;
  return swept + unmapped;
}

/* ---- Multi-vCPU STW quiesce ---- */
#ifdef TEMEN_GC_SINGLE_THREADED
void temen_gc_worker_register(void) {}
void temen_gc_worker_unregister(void) {}
void temen_gc_park_if_requested(void) {}
void temen_gc_safepoint(void) {}

long temen_gc_collect(void) {
  gc_stopped = 1;
  long reclaimed = gc_collect_stw_locked();
  gc_stopped = 0;
  return reclaimed;
}
#else
void temen_gc_worker_register(void) {
  int w = gc_self_worker();
  if (!__sync_lock_test_and_set(&gc_worker_active[w], 1)) {
    __sync_fetch_and_add(&gc_active_count, 1);
  }
}

void temen_gc_worker_unregister(void) {
  int w = gc_self_worker();
  if (__sync_val_compare_and_swap(&gc_worker_active[w], 1, 0) == 1) {
    __sync_fetch_and_sub(&gc_active_count, 1);
    int e = __sync_fetch_and_add(&gc_epoch, 0);
    __sync_lock_test_and_set(&gc_worker_parked[w], e);
    (void)__vm_notify((void *)(uintptr_t)&gc_worker_parked[w], TEMEN_GC_MAX_WORKERS);
  }
}

void temen_gc_park_if_requested(void) {
  int e = __sync_fetch_and_add(&gc_epoch, 0);
  int d = __sync_fetch_and_add(&gc_done, 0);
  if (e == d) return;
  int w = gc_self_worker();
  if (__sync_fetch_and_add(&gc_collector, 0) == w) return;
  __sync_lock_test_and_set(&gc_worker_parked[w], e);
  (void)__vm_notify((void *)(uintptr_t)&gc_worker_parked[w], 1);
  for (;;) {
    int cur_done = __sync_fetch_and_add(&gc_done, 0);
    if (cur_done >= e) break;
    (void)__vm_wait32((void *)(uintptr_t)&gc_done, cur_done, -1);
  }
}

void temen_gc_safepoint(void) {
  if (__sync_fetch_and_add(&gc_epoch, 0) != __sync_fetch_and_add(&gc_done, 0)) {
    temen_gc_park_if_requested();
  }
}

long temen_gc_collect(void) {
  int w = gc_self_worker();
  if (__sync_val_compare_and_swap(&gc_stw_lock, 0, 1) != 0) {
    temen_gc_park_if_requested();
    return -1;
  }
  __sync_lock_test_and_set(&gc_collector, w);
  int e = __sync_add_and_fetch(&gc_epoch, 1);

  /* Quiesce other registered workers (instant no-op when single-threaded). */
  if (__sync_fetch_and_add(&gc_active_count, 0) > 1) {
    for (int i = 0; i < TEMEN_GC_MAX_WORKERS; i++) {
      if (i == w) continue;
      for (;;) {
        if (!__sync_fetch_and_add(&gc_worker_active[i], 0)) break;
        int pe = __sync_fetch_and_add(&gc_worker_parked[i], 0);
        if (pe >= e) break;
        (void)__vm_wait32((void *)(uintptr_t)&gc_worker_parked[i], pe, -1);
      }
    }
  }

  gc_spin_lock(&gc_alloc_lock);
  __sync_lock_test_and_set(&gc_stopped, 1);
  long reclaimed = gc_collect_stw_locked();
  __sync_lock_test_and_set(&gc_stopped, 0);
  gc_spin_unlock(&gc_alloc_lock);

  __sync_lock_test_and_set(&gc_collector, -1);
  __sync_lock_test_and_set(&gc_done, e);
  (void)__vm_notify((void *)(uintptr_t)&gc_done, TEMEN_GC_MAX_WORKERS);
  __sync_lock_release(&gc_stw_lock);
  return reclaimed;
}
#endif

int temen_gc_trim(void) {
  gc_spin_lock(&gc_alloc_lock);
  int unmapped = 0;
  for (uint32_t si = 0; si < gc_seg_count; ) {
    TemenGcSeg *seg = gc_segs[si];
    if (!seg->is_large && seg->live_objs == 0 && seg->bump == seg->data_off) {
      gc_unmap_seg_locked(si);
      unmapped++;
      continue;
    }
    si++;
  }
  gc_spin_unlock(&gc_alloc_lock);
  return unmapped;
}

/* ---- Allocation fast & slow paths ---- */
static TemenGcObj *gc_try_alloc_locked(uint32_t cell) {
  uint32_t cls = gc_size_class(cell);
  if (cls > 0 && cls <= TEMEN_GC_NCLASS) {
    /* 1. Try size-class free list. */
    TemenGcObj *f = gc_freelist[cls];
    if (f) {
      gc_freelist[cls] = ((TemenGcFreeLink *)(f + 1))->next;
      return f;
    }
    /* 2. Try bump-allocating in any existing standard segment with room. */
    for (uint32_t i = gc_seg_count; i > 0; i--) {
      TemenGcSeg *seg = gc_segs[i - 1];
      if (seg->is_large) continue;
      if (seg->bump + cell <= seg->limit) {
        uint32_t off = seg->bump;
        seg->bump += cell;
        seg_bit_set(seg, off);
        return (TemenGcObj *)((uint8_t *)seg + off);
      }
    }
    /* 3. Map a fresh standard segment. */
    TemenGcSeg *seg = gc_new_segment_locked(cell, 0);
    if (!seg) return 0;
    uint32_t off = seg->bump;
    seg->bump += cell;
    seg_bit_set(seg, off);
    return (TemenGcObj *)((uint8_t *)seg + off);
  }
  /* Large object (> 64 KiB): dedicated page-aligned segment (unmaps on sweep). */
  TemenGcSeg *seg = gc_new_segment_locked(cell, 1);
  if (!seg) return 0;
  uint32_t off = seg->bump;
  seg->bump += cell;
  seg_bit_set(seg, off);
  return (TemenGcObj *)((uint8_t *)seg + off);
}

void *temen_gc_alloc(uint32_t payload_bytes, uint16_t tag, uint32_t flags) {
  if (payload_bytes > 0x7fffffffu) return 0;
  if (tag == 0) tag = 1;
  uint32_t cell = gc_round_cell(payload_bytes);
  if (cell < sizeof(TemenGcObj) + TEMEN_GC_GRANULE) return 0;

  if (gc_hooks.budget_charge && !gc_hooks.budget_charge(cell)) return 0;

  int no_gc = (flags & TEMEN_GC_FLAG_NO_GC) != 0;
  if (!no_gc) temen_gc_safepoint();

  /* Trigger automatic GC when allocations cross the adaptive threshold (only if something
   * has been allocated since the last collection so a single large alloc right after GC
   * proceeds without looping). */
  if (gc_bytes_since_gc > 0 && gc_bytes_since_gc + cell > gc_next_gc_threshold && gc_seg_count > 0) {
    if (no_gc) return 0;
    (void)temen_gc_collect();
  }

  gc_spin_lock(&gc_alloc_lock);
  if (!gc_ensure_inited_locked()) {
    gc_spin_unlock(&gc_alloc_lock);
    return 0;
  }
  TemenGcObj *o = gc_try_alloc_locked(cell);
  if (!o) {
    gc_spin_unlock(&gc_alloc_lock);
    if (no_gc) return 0;
    /* Out of room (Budget.mem or explicit arena limit): collect and retry once. */
    (void)temen_gc_collect();
    gc_spin_lock(&gc_alloc_lock);
    o = gc_try_alloc_locked(cell);
    if (!o) {
      gc_spin_unlock(&gc_alloc_lock);
      return 0;
    }
  }

  o->size = cell;
  o->tag = tag;
  o->flags = (uint8_t)(flags & (TEMEN_GC_FLAG_SECRET | TEMEN_GC_FLAG_LEAF));
  o->_rsv = 0;
  o->user_meta = 0;
  void *payload = (void *)(o + 1);
  gc_zero_mem(payload, cell - (uint32_t)sizeof(TemenGcObj));
  gc_bytes_since_gc += cell;

  int w = gc_self_worker();
  if (gc_pin_depth[w] > 0 && gc_pin_sp[w] < TEMEN_GC_PIN_CAP) {
    gc_pins[w][gc_pin_sp[w]++] = (uintptr_t)payload;
  }
  gc_spin_unlock(&gc_alloc_lock);
  return payload;
}

/* ---- Shadow roots, pins, metadata & telemetry ---- */
void temen_gc_root_enter(TemenGcRootFrame *frame) {
  int w = gc_self_worker();
  frame->prev = gc_root_head[w];
  frame->count = 0;
  gc_root_head[w] = frame;
}

void temen_gc_root_leave(TemenGcRootFrame *frame) {
  int w = gc_self_worker();
  gc_root_head[w] = frame->prev;
}

TemenGcRootFrame *temen_gc_root_swap(TemenGcRootFrame *next) {
  int w = gc_self_worker();
  TemenGcRootFrame *prev = gc_root_head[w];
  gc_root_head[w] = next;
  return prev;
}

uint32_t temen_gc_pin_enter(void) {
  int w = gc_self_worker();
  gc_pin_depth[w]++;
  return gc_pin_sp[w];
}

void temen_gc_pin_leave(uint32_t saved_sp) {
  int w = gc_self_worker();
  gc_pin_sp[w] = saved_sp;
  if (gc_pin_depth[w] > 0) gc_pin_depth[w]--;
}

void temen_gc_pin_reset(void) {
  int w = gc_self_worker();
  gc_pin_depth[w] = 0;
  gc_pin_sp[w] = 0;
}

void temen_gc_mark_secret(void *ptr) {
  if (!ptr) return;
  int lock = !gc_stopped;
  if (lock) gc_spin_lock(&gc_alloc_lock);
  TemenGcObj *o = gc_resolve_obj((uintptr_t)ptr, 0);
  if (o) o->flags |= TEMEN_GC_FLAG_SECRET;
  if (lock) gc_spin_unlock(&gc_alloc_lock);
}

uint16_t temen_gc_obj_tag(void *ptr) {
  if (!ptr) return 0;
  int lock = !gc_stopped;
  if (lock) gc_spin_lock(&gc_alloc_lock);
  TemenGcObj *o = gc_resolve_obj((uintptr_t)ptr, 0);
  uint16_t t = o ? o->tag : 0;
  if (lock) gc_spin_unlock(&gc_alloc_lock);
  return t;
}

uint32_t temen_gc_obj_size(void *ptr) {
  if (!ptr) return 0;
  int lock = !gc_stopped;
  if (lock) gc_spin_lock(&gc_alloc_lock);
  TemenGcObj *o = gc_resolve_obj((uintptr_t)ptr, 0);
  uint32_t sz = o ? (o->size - (uint32_t)sizeof(TemenGcObj)) : 0;
  if (lock) gc_spin_unlock(&gc_alloc_lock);
  return sz;
}

long temen_gc_live_count(void) {
  gc_spin_lock(&gc_alloc_lock);
  long count = 0;
  for (uint32_t si = 0; si < gc_seg_count; si++) {
    TemenGcSeg *seg = gc_segs[si];
    if (seg->is_large) {
      TemenGcObj *o = (TemenGcObj *)((uint8_t *)seg + seg->data_off);
      if (o->tag != 0) count++;
      continue;
    }
    uint8_t *bm = seg_bitmap(seg);
    for (uint32_t byte = 0; byte < seg->bitmap_bytes; byte++) {
      uint8_t bits = bm[byte];
      if (!bits) continue;
      for (uint32_t b = 0; b < 8; b++) {
        if (!(bits & (1u << b))) continue;
        uint32_t off = seg->data_off + (byte * 8u + b) * TEMEN_GC_GRANULE;
        if (off >= seg->bump) break;
        TemenGcObj *o = (TemenGcObj *)((uint8_t *)seg + off);
        if (o->tag != 0) count++;
      }
    }
  }
  gc_spin_unlock(&gc_alloc_lock);
  return count;
}

size_t temen_gc_live_bytes(void) {
  gc_spin_lock(&gc_alloc_lock);
  size_t total = 0;
  for (uint32_t si = 0; si < gc_seg_count; si++) {
    TemenGcSeg *seg = gc_segs[si];
    if (seg->is_large) {
      TemenGcObj *o = (TemenGcObj *)((uint8_t *)seg + seg->data_off);
      if (o->tag != 0) total += o->size;
      continue;
    }
    uint8_t *bm = seg_bitmap(seg);
    for (uint32_t byte = 0; byte < seg->bitmap_bytes; byte++) {
      uint8_t bits = bm[byte];
      if (!bits) continue;
      for (uint32_t b = 0; b < 8; b++) {
        if (!(bits & (1u << b))) continue;
        uint32_t off = seg->data_off + (byte * 8u + b) * TEMEN_GC_GRANULE;
        if (off >= seg->bump) break;
        TemenGcObj *o = (TemenGcObj *)((uint8_t *)seg + off);
        if (o->tag != 0) total += o->size;
      }
    }
  }
  gc_spin_unlock(&gc_alloc_lock);
  return total;
}

size_t temen_gc_mapped_bytes(void) {
  gc_spin_lock(&gc_alloc_lock);
  size_t m = gc_mapped_total;
  gc_spin_unlock(&gc_alloc_lock);
  return m;
}
