/* mandelbrot.c — the WebGPU **compute → image → PNG** demo (LLVM.md WebGPU demo 3): a WGSL compute
 * shader renders a Mandelbrot set into an RGBA buffer, the guest reads it back, self-validates it,
 * and writes the raw pixels out through the granted `fs` capability (the host test encodes the PNG).
 * Exercises the `webgpu` capability's command streams (temen-gpu, #2665) and the `fs` cap
 * **together**, on the bare powerbox.
 *
 * Self-validation without a fragile hardcoded hash: the imaginary-axis mapping is exactly symmetric
 * (`y0(py) = -y0(H-1-py)`), and the Mandelbrot set is symmetric about the real axis, so row `py` must
 * equal row `H-1-py` **bit-for-bit** — a structural invariant robust to any float implementation.
 * Plus a sanity pair: the origin is in the set (max iterations), a far corner escapes fast.
 *
 * `#include`d into a driver under `-DTEMEN_GUEST`. */

#include <stdio.h>

#ifdef TEMEN_GUEST
#include "temen_gpu.h"

/* Minimal Universal B `fs` cap file write (`#3568`). */
extern long __vm_region_len(int r);
extern long __vm_region_map_any(int r, long off, long len, int prot, int repeat);
const char __temen_iface__fs[] =
    "fs { open: (i64, i64, i64) -> (i64); write: (i64, i64, i64) -> (i64); close: (i64) -> (i64) }";
extern long __temen_op__fs__open(long path_off, long path_len, long flags);
extern long __temen_op__fs__write(long fd, long buf_off, long len);
extern long __temen_op__fs__close(long fd);
enum { FS_O_WRITE = 2, FS_O_TRUNC = 8, FS_O_CREATE = 16 };
static long strlen_c(const char *s) {
  long n = 0;
  while (s[n]) n++;
  return n;
}
static int fs_write_file(const char *name, const void *buf, long len) {
  int r = __vm_cap_resolve("fs.msg", 6);
  if (r < 0) return -1;
  long cap = __vm_region_len(r);
  long base = cap > 0 ? __vm_region_map_any(r, 0, cap, 3, 1) : -1;
  if (base < 0) return -1;
  char *m = (char *)base;
  long plen = strlen_c(name);
  if (plen > cap) return -1;
  for (long i = 0; i < plen; i++) m[i] = name[i];
  long fd = __temen_op__fs__open(0, plen, FS_O_WRITE | FS_O_CREATE | FS_O_TRUNC);
  if (fd < 0) return -1;
  const char *src = (const char *)buf;
  long put = 0;
  while (put < len) {
    long chunk = len - put;
    if (chunk > cap) chunk = cap;
    for (long i = 0; i < chunk; i++) m[i] = src[put + i];
    long w = __temen_op__fs__write(fd, 0, chunk);
    if (w <= 0) break;
    put += w;
  }
  __temen_op__fs__close(fd);
  return put == len ? 0 : -1;
}
#endif

#define W 320
#define H 240

static unsigned img[W * H];

static unsigned fnv(const unsigned *a, int n) {
  unsigned h = 2166136261u;
  for (int i = 0; i < n; i++) h = (h ^ a[i]) * 16777619u;
  return h;
}

/* The WGSL is a compile-time constant; W/H are baked in as `const`s. Escape iterations map to an
 * RGBA `u32` (little-endian 0xAABBGGRR). The imaginary mapping is symmetric around 0 so the image is
 * mirror-symmetric top/bottom (the self-check relies on this). */
static const char shader[] =
    "@group(0) @binding(0) var<storage, read_write> img: array<u32>;\n"
    "const W: u32 = 320u;\n"
    "const H: u32 = 240u;\n"
    "@compute @workgroup_size(64)\n"
    "fn main(@builtin(global_invocation_id) gid: vec3<u32>) {\n"
    "  let idx = gid.x;\n"
    "  if (idx >= W * H) { return; }\n"
    "  let px = idx % W;\n"
    "  let py = idx / W;\n"
    "  let x0 = (f32(px) + 0.5) / f32(W) * 3.5 - 2.5;\n"
    /* center-relative so mirrored rows are exact IEEE negatives: y0(H-1-py) == -y0(py) bit-for-bit,
       and the Mandelbrot conjugate symmetry then makes the two rows identical (the self-check). */
    "  let y0 = (f32(py) - 119.5) * 0.01;\n"
    "  var x = 0.0;\n"
    "  var y = 0.0;\n"
    "  var it = 0u;\n"
    "  let maxit = 255u;\n"
    "  loop {\n"
    "    if (it >= maxit) { break; }\n"
    "    let xt = x * x - y * y + x0;\n"
    "    y = 2.0 * x * y + y0;\n"
    "    x = xt;\n"
    "    if (x * x + y * y > 4.0) { break; }\n"
    "    it = it + 1u;\n"
    "  }\n"
    "  let c = it;\n"
    "  let r = c;\n"
    "  let g = (c * 3u) & 255u;\n"
    "  let b = 255u - c;\n"
    "  img[idx] = (255u << 24u) | (b << 16u) | (g << 8u) | r;\n"
    "}\n";

static unsigned char stream[8 << 10];
static char why[256];

int main(void) {
  enum { BUF = 1, MOD, PIPE, LAYOUT, GROUP };
  gpu_stream s;
  gpu_stream_init(&s, stream, sizeof stream);
  gpu_create_buffer(&s, BUF, W * H * 4, GPU_BUFFER_STORAGE | GPU_BUFFER_COPY_SRC);
  gpu_create_shader_module(&s, MOD, shader);
  gpu_create_compute_pipeline(&s, PIPE, MOD, "main");
  gpu_bind_group_layout_of(&s, LAYOUT, PIPE, 0);
  gpu_bind_entry e[] = {{0, GPU_BIND_BUFFER, BUF, 0, 0}};
  gpu_create_bind_group(&s, GROUP, LAYOUT, 1, e);
  gpu_begin_compute_pass(&s);
  gpu_set_pipeline(&s, PIPE);
  gpu_set_bind_group(&s, 0, GROUP);
  gpu_dispatch(&s, (W * H + 63) / 64, 1, 1);
  gpu_end_pass(&s);
  gpu_readback(&s, BUF, 0, W * H * 4);
  long r = gpu_submit(&s);
  long n = r == 0 ? gpu_read_wait(BUF, img, W * H * 4) : r;
  if (gpu_error(why, sizeof why) > 0) printf("webgpu error: %s\n", why);

  int ok = (r == 0 && n == W * H * 4);
  /* structural self-check: exact top/bottom mirror symmetry (float-implementation independent) */
  int symmetric = 1;
  for (int py = 0; py < H / 2 && symmetric; py++) {
    for (int px = 0; px < W; px++) {
      if (img[py * W + px] != img[(H - 1 - py) * W + px]) { symmetric = 0; break; }
    }
  }
  /* sanity: the origin (x0≈0,y0≈0) is deep in the set (max iterations → r channel 255); a corner
   * escapes fast (low iteration → r channel small). */
  unsigned center = img[(H / 2) * W + (int)((2.5 / 3.5) * W)]; /* complex 0+0i */
  unsigned corner = img[0];
  int center_in = (center & 0xff) >= 250;   /* r ≈ maxit */
  int corner_out = (corner & 0xff) <= 8;    /* r small */
  ok = ok && symmetric && center_in && corner_out;

  printf("mandelbrot %dx%d: %s (symmetric=%d center_in=%d corner_out=%d) digest=%08x\n",
         W, H, ok ? "OK" : "FAIL", symmetric, center_in, corner_out, fnv(img, W * H));

#ifdef TEMEN_GUEST
  int wrote = fs_write_file("mandel.rgba", img, W * H * 4);
  printf("wrote mandel.rgba: %s\n", wrote == 0 ? "OK" : "FAIL");
  ok = ok && (wrote == 0);
#endif

  printf("webgpu mandelbrot: %s\n", ok ? "ALL OK" : "FAIL");
  return ok ? 0 : 1;
}
