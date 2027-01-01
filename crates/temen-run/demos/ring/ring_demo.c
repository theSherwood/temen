/* The **magic ring buffer** through the SharedRegion capability (MMAP_CAPABILITY.md §4e — the
 * two-window-offsets case of multi-mapping). The primitive: map ONE region of `CAP` bytes at TWO
 * adjacent window offsets `[base, base+CAP)` and `[base+CAP, base+2*CAP)`, both aliasing the same
 * physical pages. Then a byte written at `base+CAP+k` is the same byte as `base+k`, so a read or
 * write of a span that runs off the end of the ring **continues seamlessly at the start** — a single
 * `memcpy` handles the wrap with no split and no branch. This is exactly what `SharedRegion`'s
 * multi-offset aliasing was built for; here a guest reaches it through the granted fs capability's
 * zero-copy bridge (`FS_MAP_REGION` mints the region, `__vm_region_call` maps it — twice).
 *
 * Two builds from one file:
 *   - guest (`-DTEMEN_GUEST`): the region is minted over a file by the `host_fs_mmap` capability and
 *     double-mapped via `SharedRegion.map`;
 *   - native oracle: a `memfd` double-mapped with raw `mmap(MAP_SHARED|MAP_FIXED)` — the classic
 *     magic-ring-buffer setup.
 * Same driver, same operations → byte-identical stdout: the capability primitive matches the OS one.
 */

#ifndef TEMEN_GUEST
#define _GNU_SOURCE
#include <sys/mman.h>
#include <unistd.h>
#endif

extern int printf(const char *, ...);
extern void *memcpy(void *, const void *, unsigned long);
extern void *memset(void *, int, unsigned long);
extern void *malloc(unsigned long);

/* The ring capacity is **one region-map page, queried at runtime** (`SharedRegion` op 3), not a
 * hardcoded 4 KiB: the map granularity is the host page (16 KiB on Apple Silicon, 64 KiB on Windows),
 * and the runtime rejects a `SharedRegion.map` whose window offset isn't a multiple of it — a fixed
 * 4 KiB `SharedRegion.map` `EINVAL`s on any coarser-page host (#737 family). The demo's output is
 * capacity-independent (a read-back always returns exactly what was written, wrapping or not), so the
 * guest's queried page and the native oracle's `sysconf` page need not agree. */
#define RING_MAX_PAGE 65536 /* provisional region size: ≥ any host map granularity, sliced to `cap` */
#define NMSG 200

#ifdef TEMEN_GUEST
/* ---- guest: a file-backed region, double-mapped through the fs capability -------------------- */
extern int __vm_cap_resolve(const char *name, long len);
extern long __vm_region_len(int r);
extern long __vm_region_map_any(int r, long off, long len, int prot, int repeat);
extern long __vm_region_call(int h, int op, long a, long b, long c, long d);

const char __temen_iface__fs[] =
    "fs { open: (i64, i64, i64) -> (i64); map_region: (i64, i64, i64) -> (i64) }";
extern long __temen_op__fs__open(long path_off, long path_len, long flags);
extern long __temen_op__fs__map_region(long fd, long file_off, long len);

enum { SR_MAP = 0, SR_PAGE_SIZE = 3 };
enum { CAP_O_READ = 1, CAP_O_WRITE = 2, CAP_O_CREATE = 16 };
enum { CAP_PROT_READ = 1, CAP_PROT_WRITE = 2 };

static long cstrlen(const char *s) {
  long n = 0;
  while (s[n]) n++;
  return n;
}

/* Mint the region, ask it for the host's map granularity (`SR_PAGE_SIZE`, op 3), and alias one such
 * page over two adjacent window offsets. Reports the capacity actually used via `*cap_out`. */
static char *ring_setup(unsigned *cap_out) {
  int msg = __vm_cap_resolve("fs.msg", 6);
  if (msg < 0) return 0;
  long msg_cap = __vm_region_len(msg);
  long msg_base = msg_cap > 0 ? __vm_region_map_any(msg, 0, msg_cap, 3, 1) : -1;
  if (msg_base < 0) return 0;
  const char *path = "ring.dat";
  long plen = cstrlen(path);
  memcpy((void *)msg_base, path, (unsigned long)plen);
  int fd = (int)__temen_op__fs__open(0, plen, CAP_O_READ | CAP_O_WRITE | CAP_O_CREATE);
  if (fd < 0) return 0;
  /* Mint at the provisional max page (the region only needs to be ≥ the granularity we then map). */
  long region = __temen_op__fs__map_region(fd, 0, RING_MAX_PAGE);
  if (region < 0) return 0;
  long g = __vm_region_call((int)region, SR_PAGE_SIZE, 0, 0, 0, 0);
  if (g <= 0 || g > RING_MAX_PAGE) return 0;
  unsigned cap = (unsigned)g;
  /* over-allocate by `cap` (a page) so we can round the base up to a page boundary. */
  char *raw = (char *)malloc((unsigned long)cap * 3);
  if (!raw) return 0;
  unsigned long a = ((unsigned long)raw + cap - 1) & ~((unsigned long)cap - 1);
  char *base = (char *)a;
  long prot = CAP_PROT_READ | CAP_PROT_WRITE;
  if (__vm_region_call((int)region, SR_MAP, (long)base, 0, cap, prot) != 0) return 0;
  if (__vm_region_call((int)region, SR_MAP, (long)(base + cap), 0, cap, prot) != 0) return 0;
  *cap_out = cap;
  return base;
}
#else
/* ---- native oracle: a memfd double-mapped with raw mmap ------------------------------------- */
static char *ring_setup(unsigned *cap_out) {
  long pg = sysconf(_SC_PAGESIZE); /* one host page — the OS mmap granularity, mirroring the guest */
  if (pg <= 0) return 0;
  unsigned cap = (unsigned)pg;
  int fd = memfd_create("ring", 0);
  if (fd < 0) return 0;
  if (ftruncate(fd, cap) != 0) return 0;
  /* reserve 2*cap, then replace each half with a shared view of the same fd at offset 0. */
  char *base = mmap(0, (unsigned long)cap * 2, PROT_NONE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
  if (base == MAP_FAILED) return 0;
  if (mmap(base, cap, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0) == MAP_FAILED) return 0;
  if (mmap(base + cap, cap, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, fd, 0) == MAP_FAILED)
    return 0;
  *cap_out = cap;
  return base;
}
#endif

int main(void) {
  unsigned cap = 0;
  char *base = ring_setup(&cap);
  if (!base) {
    printf("ring setup failed\n");
    return 1;
  }

  /* 1. Cross-boundary contiguous access: push then pop `NMSG` variable-length messages, each a
   *    SINGLE memcpy at `pos % cap`. Whenever `pos % cap + len > cap` the copy runs off the end of
   *    the ring and continues at the start — correct only because the second mapping aliases the
   *    first. A wrong alias would corrupt the read-back and the checksum. */
  unsigned wpos = 0, rpos = 0;
  unsigned long long sum = 0;
  for (int i = 0; i < NMSG; i++) {
    int len = 20 + (i * 37) % 200; /* 20..219 bytes; total ≫ a 4/16 KiB page so it wraps */
    char msg[256];
    for (int j = 0; j < len; j++) msg[j] = (char)('A' + ((i * 7 + j * 3) % 26));
    memcpy(base + (wpos % cap), msg, (unsigned long)len);
    wpos += len;
    char out[256];
    memcpy(out, base + (rpos % cap), (unsigned long)len);
    rpos += len;
    for (int j = 0; j < len; j++) {
      if (out[j] != msg[j]) {
        printf("MISMATCH i=%d j=%d\n", i, j);
        return 1;
      }
      sum = sum * 131 + (unsigned char)out[j];
    }
  }
  printf("ring: %d messages, %u bytes, checksum %llu\n", NMSG, wpos, sum);

  /* 2. Explicit alias witness: a 12-byte write straddling the end reads back contiguously through
   *    the second mapping, and its 7-byte overflow is physically visible at the very start. */
  memset(base, 0, cap);
  const char *sentinel = "WRAPWRAPWRAP";
  int slen = 12, at = (int)cap - 5;
  memcpy(base + at, sentinel, (unsigned long)slen);
  char rb[16];
  memcpy(rb, base + at, (unsigned long)slen);
  rb[slen] = 0;
  char head[8];
  /* Read the aliased head through `volatile`: the C abstract machine can't see that `base[0..7)` is
   * the same physical memory as `base[cap..cap+7)`, so an optimizer (clang ≥21) would otherwise forward
   * the `memset` zeros here and never load what the straddling write left at offset 0. */
  for (int j = 0; j < 7; j++) head[j] = ((volatile char *)base)[j];
  head[7] = 0;
  printf("wrap-read: %s\n", rb);   /* "WRAPWRAPWRAP" — the full straddling span, contiguous */
  printf("wrap-alias: %s\n", head); /* "RAPWRAP" — the overflow, aliased to offset 0 */
  return 0;
}
