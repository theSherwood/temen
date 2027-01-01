/* fs-capability reactor demo (Doom slice 4): read a file through the `fs` capability at init, then
 * present its bytes as a framebuffer every frame. This is the last waist Doom needs — the WAD read
 * path. doomgeneric reads its IWAD through stock C file I/O at `doomgeneric_Create`; here we exercise
 * the same open/seek/read shape directly against the `fs` cap so the reactor's fs plumbing is proven
 * on its own, without the whole Doom module.
 *
 *   f = __vm_cap_resolve("fs", 2);
 *   fd = __vm_host_call(f, 0, nameptr, namelen, flags, 0);   // open  → fd | -2 (ENOENT)
 *   n  = __vm_host_call(f, 1, fd, bufptr, len, 0);           // read  → bytes read
 *   p  = __vm_host_call(f, 3, fd, whence, off, 0);           // seek  → new pos (whence 0=SET,1=CUR,2=END)
 *
 * `_start → main` resolves the caps and reads "data.bin" once (open, seek to END for the size, seek
 * back, read) — the reactor keeps this guest instance alive, so the bytes stashed here persist for
 * every `tick`. Each `tick` renders the file bytes as a 16×16 grayscale image (pixel i's R=G=B is
 * byte i, or 0 past the end) and presents it through `display`. The frame is a pure function of the
 * served file, so a fixed blob yields a deterministic frame — the differential anchor
 * (browser/tests/reactor_fs.rs). */
extern int __vm_cap_resolve(const char *name, long len);
extern long __vm_host_call(int h, int op, long a, long b, long c, long d);
extern long __vm_region_len(int r);
extern long __vm_region_map_any(int r, long off, long len, int prot, int repeat);

const char __temen_iface__fs[] =
    "fs { open: (i64, i64, i64) -> (i64); read: (i64, i64, i64) -> (i64); "
    "seek: (i64, i64, i64) -> (i64); close: (i64) -> (i64) }";
extern long __temen_op__fs__open(long path_off, long path_len, long flags);
extern long __temen_op__fs__read(long fd, long buf_off, long len);
extern long __temen_op__fs__seek(long fd, long whence, long off);
extern long __temen_op__fs__close(long fd);

#define W 16
#define H 16
#define CAP (W * H) /* at most one byte per pixel */

static unsigned char fb[W * H * 4];
static unsigned char data[CAP];
static int disp; /* resolved display handle (stashed once, in _start → main) */
static int len;  /* bytes actually read from "data.bin" */

int main(void) {
  disp = __vm_cap_resolve("display", 7);
  int msg = __vm_cap_resolve("fs.msg", 6);
  len = 0;
  if (msg >= 0) {
    long cap = __vm_region_len(msg);
    long base = cap > 0 ? __vm_region_map_any(msg, 0, cap, 3, 1) : -1;
    if (base >= 0) {
      unsigned char *m = (unsigned char *)base;
      static const char name[] = "data.bin";
      for (int i = 0; i < 8; i++) m[i] = (unsigned char)name[i];
      long fd = __temen_op__fs__open(0, 8, 1); /* O_READ */
      if (fd >= 0) {
        long size = __temen_op__fs__seek(fd, 2, 0); /* seek END → file size */
        __temen_op__fs__seek(fd, 0, 0);             /* seek back to start   */
        if (size > CAP) size = CAP;
        if (size > cap) size = cap;
        long n = __temen_op__fs__read(fd, 0, size); /* read into fs.msg */
        if (n > 0) {
          for (long i = 0; i < n; i++) data[i] = m[i];
          len = (int)n;
        }
        __temen_op__fs__close(fd);
      }
    }
  }
  return 0;
}

/* One frame: render the file bytes as a grayscale image and present it. */
int tick(void) {
  for (int i = 0; i < W * H; i++) {
    unsigned char v = i < len ? data[i] : 0;
    unsigned char *p = &fb[i * 4];
    p[0] = v;   /* R */
    p[1] = v;   /* G */
    p[2] = v;   /* B */
    p[3] = 255; /* A */
  }
  if (disp >= 0)
    __vm_host_call(disp, 0, (long)fb, W, H, 0);
  return 0; /* keep going */
}
