/* temen_gc.h — Public ABI for `libtemen_gc`, the standard Stage 4 PIC non-moving GC library
 * over TEMEN's `AddressSpace` capability (theSherwood/temen#3427).
 *
 * Companion to `libtemen_alloc` (#3271): runs entirely in guest space as a compile-once PIC
 * library (`shares_code`), keeping the host TCB unchanged (INVARIANTS #1) and `libtemen_alloc`
 * minimal for non-GC languages.
 *
 * Imports (only): `vm_map`, `vm_unmap`, `vm_page_size` (`AddressSpace` ops 0, 1, 3).
 * Data exports: none (all collector state is per-domain private static data via the GOT).
 */
#ifndef TEMEN_GC_H
#define TEMEN_GC_H

#include <stddef.h>
#include <stdint.h>

/* Object header & allocation flags. */
#define TEMEN_GC_FLAG_MARK   0x01u /* Internal GC reachability mark bit. */
#define TEMEN_GC_FLAG_SECRET 0x02u /* Volatile-zero payload bytes on sweep/unmap. */
#define TEMEN_GC_FLAG_LEAF   0x04u /* Pointer-free blob: mark object, never trace payload. */
#define TEMEN_GC_FLAG_NO_GC  0x08u /* Alloc-only flag: never auto-collect; return NULL when GC is due. */

/* In-window shadow-root frame (16-byte header + `count` 8-byte slots immediately following).
 * Matches JACL's `JaclRootFrame` layout so guests can share one shadow-stack convention. */
typedef struct TemenGcRootFrame {
  struct TemenGcRootFrame *prev;
  uint64_t                 count;
} TemenGcRootFrame;

/* Optional language-provided hooks installed via `temen_gc_set_hooks`. Any NULL callback falls
 * back to its language-agnostic default:
 *   - `val_to_ptr == NULL`: check raw `word` and Invariant-11 top-byte-masked `word & ((1<<56)-1)`
 *   - `trace == NULL`: conservative 8-byte word scan over non-LEAF payloads
 *   - `finalize == NULL`: no per-object sweep callback
 *   - `root_scan == NULL`: only shadow-root chains + pin stacks are scanned
 *   - `budget_charge == NULL`: bounded only by explicit `limit` and host `Budget.mem` */
typedef struct TemenGcHooks {
  void *(*val_to_ptr)(uint64_t word);
  void  (*trace)(void *payload, uint16_t tag, uint32_t payload_bytes);
  void  (*finalize)(void *payload, uint16_t tag, uint32_t payload_bytes);
  void  (*root_scan)(void);
  int   (*budget_charge)(uint32_t cell_bytes);
} TemenGcHooks;

/* Optional explicit arena bounds (`[base, limit)`, or unbounded above `base` when `limit == 0`).
 * Must be called before the first allocation; returns 0 on success, -1 if already initialized or
 * invalid. If omitted, the collector lazily starts at the GOT-resolved `__heap_base` and grows
 * via `__vm_map` (skipping `-EEXIST`). */
int temen_gc_init(size_t base, size_t limit);

/* Install or replace language callbacks (passing NULL resets all hooks to defaults). */
void temen_gc_set_hooks(const TemenGcHooks *hooks);

/* Allocate a zeroed, 16-byte-aligned payload of at least `payload_bytes` with language `tag`
 * (1..65535; 0 is normalized to 1) and `flags` (`TEMEN_GC_FLAG_LEAF` / `TEMEN_GC_FLAG_SECRET` /
 * `TEMEN_GC_FLAG_NO_GC`). Triggers GC and/or segment growth if needed (unless `TEMEN_GC_FLAG_NO_GC`
 * is set, for runtimes that drive STW quiesce externally over M:N fibers); returns NULL on OOM,
 * `budget_charge` refusal, or deferred GC under `TEMEN_GC_FLAG_NO_GC`. */
void *temen_gc_alloc(uint32_t payload_bytes, uint16_t tag, uint32_t flags);

/* Stop-the-world non-moving mark-sweep collection. Returns cells swept + segments unmapped,
 * or -1 if another worker was already collecting (caller yielded as a mutator). */
long temen_gc_collect(void);

/* Unmap any empty segments back to `Budget.mem` via `__vm_unmap`. Returns segments unmapped. */
int temen_gc_trim(void);

/* Telemetry queries. */
long   temen_gc_live_count(void);
size_t temen_gc_live_bytes(void);
size_t temen_gc_mapped_bytes(void);

/* Object metadata queries (accepts exact or interior pointer; returns 0 if not a live GC object). */
uint16_t temen_gc_obj_tag(void *ptr);
uint32_t temen_gc_obj_size(void *ptr);

/* Mark the enclosing GC object as secret (volatile-zeroed on sweep/unmap). */
void temen_gc_mark_secret(void *ptr);

/* Shadow-root stack & allocation pin stack (per-vCPU). */
void              temen_gc_root_enter(TemenGcRootFrame *frame);
void              temen_gc_root_leave(TemenGcRootFrame *frame);
TemenGcRootFrame *temen_gc_root_swap(TemenGcRootFrame *next);
uint32_t          temen_gc_pin_enter(void);
void              temen_gc_pin_leave(uint32_t saved_sp);
void              temen_gc_pin_reset(void);

/* Marking helpers callable from language `root_scan` and `trace` hooks during STW. */
void temen_gc_mark_ptr(void *ptr);
void temen_gc_mark_word(uint64_t word);
void temen_gc_mark_root_chain(TemenGcRootFrame *head);

/* Multi-vCPU STW quiesce coordination (single-threaded fast path when <= 1 worker registered). */
void temen_gc_worker_register(void);
void temen_gc_worker_unregister(void);
void temen_gc_safepoint(void);
void temen_gc_park_if_requested(void);

#endif /* TEMEN_GC_H */
