//! `#3568` / `#2962` (Universal B) — **interposition invisibility end to end for `fs`.**
//!
//! One clang-built C client binary imports the grouped `"fs"` interface (`open`, `read`, `write`,
//! `seek`, `close`, `remove`, `stat`, `opendir`, `readdir`, `closedir` bound by op name) and maps
//! the companion `"fs.msg"` `SharedRegion` dynamically via `__vm_region_len` + `__vm_region_map_any`.
//! It exercises create/write/close, `stat`, reopen/seek/read/EOF, read-only write refusal,
//! `opendir`/`readdir`/`closedir`, `remove`, path-confinement refusals (`..` and absolute paths),
//! and an out-of-bounds message-region offset (`-EFAULT`).
//!
//! That **exact same compiled `Module`** runs unchanged under:
//! 1. **Real `host_fs(root)`** re-granted by a passthrough parent to the child,
//! 2. **`mem_fs()`** re-granted by the same passthrough parent to the child,
//! 3. **A clang-built guest VFS servicer** that mints its own `"fs.msg"` `SharedRegion`, serves
//!    `"fs"` via `TEMEN_SERVE_GRANT(fs)` (copying every path out of shared memory **once** before
//!    validation, per `#3568`'s copy-once rule), and answers every op in its `__vm_svc_wait` loop,
//! 4. **Direct root execution** against `host_fs` and `mem_fs` via `Imports::provide("fs", ...)`,
//! 5. **Custom-sized `"fs.msg"`** via `HostCap::with_msg_size(128 * 1024)` proving the client
//!    discovers and uses the negotiated message-region length via `__vm_region_len`.
//!
//! Every case runs across `Backend::Bytecode`, `Backend::Jit`, and `Parallel`.

#![cfg(target_os = "linux")]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use temen_run::fs::{host_fs, mem_fs};
use temen_run::{Backend, HostCap, Imports, Outcome, RunConfig, Value};

const SUCCESS_CODE: i32 = 0x1337;

const CLIENT_FS_IFACE: &str = "\
fs { \
open: (i64, i64, i64) -> (i64); \
read: (i64, i64, i64) -> (i64); \
write: (i64, i64, i64) -> (i64); \
seek: (i64, i64, i64) -> (i64); \
close: (i64) -> (i64); \
remove: (i64, i64) -> (i64); \
stat: (i64, i64, i64, i64) -> (i64); \
opendir: (i64, i64, i64) -> (i64); \
readdir: (i64, i64, i64) -> (i64); \
closedir: (i64) -> (i64) \
}";

const C_PRELUDE: &str = r#"
#define TEMEN_INTERFACE(name, ops) const char __temen_iface__##name[] = ops
#define TEMEN_OP(iface, op) __temen_op__##iface##__##op
#define TEMEN_SERVE_GRANT(name) __vm_serve_grant(__temen_iface__##name)
long __vm_svc_wait(void);
int __vm_serve_grant(const char *descriptor);
int __vm_cap_resolve(const char *name, long len);
long __vm_instantiate_rec(int inst, long rec);
long __vm_join(int inst, long child, long *status);
long __vm_region_create(long len);
long __vm_region_map(int r, long win_off, long region_off, long len, int prot);
long __vm_region_map_any(int r, long region_off, long len, int prot, int repeat);
long __vm_region_len(int r);
"#;

/// The ONE client binary: speaks Universal B grouped `"fs"` + `"fs.msg"`.
fn c_client() -> String {
    format!(
        r#"{C_PRELUDE}
TEMEN_INTERFACE(fs, "{CLIENT_FS_IFACE}");
long TEMEN_OP(fs, open)(long path_off, long path_len, long flags);
long TEMEN_OP(fs, read)(long fd, long buf_off, long len);
long TEMEN_OP(fs, write)(long fd, long buf_off, long len);
long TEMEN_OP(fs, seek)(long fd, long whence, long off);
long TEMEN_OP(fs, close)(long fd);
long TEMEN_OP(fs, remove)(long path_off, long path_len);
long TEMEN_OP(fs, stat)(long path_off, long path_len, long stat_off, long stat_cap);
long TEMEN_OP(fs, opendir)(long path_off, long path_len, long flags);
long TEMEN_OP(fs, readdir)(long dh, long name_off, long name_cap);
long TEMEN_OP(fs, closedir)(long dh);

enum {{ O_READ = 1, O_WRITE = 2, O_TRUNC = 8, O_CREATE = 16 }};

static char *map_msg_region(long *out_len) {{
  int h = __vm_cap_resolve("fs.msg", 6);
  if (h < 0) return (char *)0;
  long len = __vm_region_len(h);
  if (len <= 0) return (char *)0;
  long base = __vm_region_map_any(h, 0, len, 3, 1);
  if (base < 0) return (char *)0;
  *out_len = len;
  return (char *)base;
}}

static void put(char *m, long off, const char *s, long n) {{
  for (long i = 0; i < n; i++) m[off + i] = s[i];
}}

static long ld_i64(const unsigned char *p) {{
  long v = 0;
  for (int i = 0; i < 8; i++) v |= (long)p[i] << (8 * i);
  return v;
}}

int main(void) {{
  long msg_len = 0;
  char *msg = map_msg_region(&msg_len);
  if (!msg) return -1;

  /* 1. Create + write "hello.txt" */
  put(msg, 0, "hello.txt", 9);
  long fd = TEMEN_OP(fs, open)(0, 9, O_WRITE | O_CREATE | O_TRUNC);
  if (fd < 0) return -10;
  put(msg, 64, "hello universal b", 17);
  if (TEMEN_OP(fs, write)(fd, 64, 17) != 17) return -11;
  if (TEMEN_OP(fs, close)(fd) != 0) return -12;

  /* 2. stat("hello.txt") reports size == 17 */
  put(msg, 0, "hello.txt", 9);
  if (TEMEN_OP(fs, stat)(0, 9, 64, 72) != 0) return -20;
  if (ld_i64((const unsigned char *)(msg + 64 + 8)) != 17) return -21;

  /* 3. Reopen read-only: seek(6), read "universal b", EOF, read-only write refused */
  put(msg, 0, "hello.txt", 9);
  fd = TEMEN_OP(fs, open)(0, 9, O_READ);
  if (fd < 0) return -30;
  if (TEMEN_OP(fs, seek)(fd, 0, 6) != 6) return -31;
  long n = TEMEN_OP(fs, read)(fd, 128, 32);
  if (n != 11) return -32;
  const char *expect = "universal b";
  for (int i = 0; i < 11; i++) {{
    if (msg[128 + i] != expect[i]) return -33;
  }}
  if (TEMEN_OP(fs, read)(fd, 128, 32) != 0) return -34;
  if (TEMEN_OP(fs, write)(fd, 128, 1) >= 0) return -35;
  if (TEMEN_OP(fs, close)(fd) != 0) return -36;

  /* 4. opendir(".") + readdir finds "hello.txt" */
  put(msg, 0, ".", 1);
  long dh = TEMEN_OP(fs, opendir)(0, 1, 0);
  if (dh < 0) return -40;
  int found = 0;
  for (;;) {{
    long en = TEMEN_OP(fs, readdir)(dh, 64, 128);
    if (en < 0) return -41;
    if (en == 0) break;
    if (en == 9) {{
      int eq = 1;
      for (int i = 0; i < 9; i++) {{
        if (msg[64 + i] != "hello.txt"[i]) eq = 0;
      }}
      if (eq) found = 1;
    }}
  }}
  if (TEMEN_OP(fs, closedir)(dh) != 0) return -42;
  if (!found) return -43;

  /* 5. remove("hello.txt") deletes it */
  put(msg, 0, "hello.txt", 9);
  if (TEMEN_OP(fs, remove)(0, 9) != 0) return -50;
  if (TEMEN_OP(fs, open)(0, 9, O_READ) >= 0) return -51;

  /* 6. Path confinement: ".." and absolute paths are refused */
  put(msg, 0, "../escape", 9);
  if (TEMEN_OP(fs, open)(0, 9, O_READ) >= 0) return -60;
  put(msg, 0, "/etc/passwd", 11);
  if (TEMEN_OP(fs, open)(0, 11, O_READ) >= 0) return -61;

  /* 7. Out-of-bounds message-region offset -> -EFAULT (-14) */
  if (TEMEN_OP(fs, open)(msg_len, 4, O_READ) != -14) return -70;

  return {SUCCESS_CODE};
}}
"#
    )
}

/// Passthrough parent: resolves host-granted `"fs"` and re-grants it to `c_client`
/// (Instantiator.spawn automatically mints an isolated `"fs.msg"` for the child).
fn c_passthrough_parent() -> String {
    format!(
        r#"{C_PRELUDE}
static unsigned rec[16] __attribute__((aligned(8)));
static unsigned grants[4];

int main(void) {{
  int inst = __vm_cap_resolve("vm", 2);
  int budget = __vm_cap_resolve("budget", 6);
  int child = __vm_cap_resolve("child", 5);
  int fs = __vm_cap_resolve("fs", 2);
  if (inst < 0 || budget < 0 || child < 0 || fs < 0) return -1;

  grants[0] = (unsigned)(long)"fs";
  grants[1] = 2;
  grants[2] = (unsigned)fs;
  grants[3] = 0;

  unsigned words[16] = {{
    0, ~0u, (unsigned)child, (unsigned)budget, (unsigned)(long)grants, 0, 1, 0,
    0, 0, 0, 0, ~0u, 0, 0, 0
  }};
  for (int i = 0; i < 16; i++) rec[i] = words[i];
  long h = __vm_instantiate_rec(inst, (long)rec);
  if (h < 0) return (int)h;
  long st = 0;
  long r = __vm_join(inst, h, &st);
  if (st != 0) return (int)(-1000 - st);
  return (int)r;
}}
"#
    )
}

/// Guest VFS servicer parent: mints its own 64 KiB `"fs.msg"` `SharedRegion`, serves `"fs"`
/// via `TEMEN_SERVE_GRANT(fs)`, copies every path out of shared memory **once** before validating,
/// and serves an in-memory directory + file store to the exact same `c_client` binary.
fn c_guest_vfs_servicer_parent() -> String {
    format!(
        r#"{C_PRELUDE}
TEMEN_INTERFACE(fs, "{CLIENT_FS_IFACE}");

static char region_buf[1 << 17];
static volatile char *msg_base;

struct vfile {{
  int used;
  char name[64];
  long name_len;
  char data[256];
  long len;
}};
struct vfd {{
  int open;
  int fidx;
  long pos;
  int readable;
  int writable;
}};
struct vdir {{
  int open;
  int cursor;
}};

static struct vfile files[8];
static struct vfd fds[8];
static struct vdir dirs[4];
static char path_copy[128];

static int copy_and_check_path(long off, long len) {{
  if (off < 0 || len <= 0) return -22; /* -EINVAL */
  if (off + len > 65536) return -14;   /* -EFAULT */
  if (len >= (long)sizeof(path_copy)) return -36; /* -ENAMETOOLONG */
  /* Copy-once rule (#3568): snapshot path into private memory before validating. */
  for (long i = 0; i < len; i++) path_copy[i] = msg_base[off + i];
  if (path_copy[0] == '/') return -13; /* -EACCES */
  for (long i = 0; i < len; i++) {{
    if (path_copy[i] == 0) return -22;
    if (path_copy[i] == '.' && i + 1 < len && path_copy[i + 1] == '.') return -13;
  }}
  return 0;
}}

static int eq_name(const char *a, long al, const char *b, long bl) {{
  if (al != bl) return 0;
  for (long i = 0; i < al; i++) if (a[i] != b[i]) return 0;
  return 1;
}}

static int find_file(const char *p, long pl) {{
  for (int i = 0; i < 8; i++) {{
    if (files[i].used && eq_name(files[i].name, files[i].name_len, p, pl)) return i;
  }}
  return -1;
}}

long TEMEN_OP(fs, open)(long path_off, long path_len, long flags) {{
  int err = copy_and_check_path(path_off, path_len);
  if (err < 0) return err;
  int fi = find_file(path_copy, path_len);
  if (fi < 0) {{
    if (!(flags & 16)) return -2; /* -ENOENT */
    for (int i = 0; i < 8; i++) {{
      if (!files[i].used) {{
        files[i].used = 1;
        files[i].name_len = path_len;
        for (long k = 0; k < path_len; k++) files[i].name[k] = path_copy[k];
        files[i].len = 0;
        fi = i;
        break;
      }}
    }}
    if (fi < 0) return -28;
  }} else if (flags & 8) {{
    files[fi].len = 0;
  }}
  for (int i = 0; i < 8; i++) {{
    if (!fds[i].open) {{
      fds[i].open = 1;
      fds[i].fidx = fi;
      fds[i].pos = 0;
      fds[i].readable = (flags & 1) != 0;
      fds[i].writable = (flags & 2) != 0;
      return i + 3;
    }}
  }}
  return -24;
}}

long TEMEN_OP(fs, read)(long fd, long buf_off, long len) {{
  long idx = fd - 3;
  if (idx < 0 || idx >= 8 || !fds[idx].open || !fds[idx].readable) return -9;
  if (buf_off < 0 || len < 0) return -22;
  if (buf_off + len > 65536) return -14;
  struct vfile *f = &files[fds[idx].fidx];
  long rem = f->len - fds[idx].pos;
  if (rem <= 0) return 0;
  long n = rem < len ? rem : len;
  for (long i = 0; i < n; i++) msg_base[buf_off + i] = f->data[fds[idx].pos + i];
  fds[idx].pos += n;
  return n;
}}

long TEMEN_OP(fs, write)(long fd, long buf_off, long len) {{
  long idx = fd - 3;
  if (idx < 0 || idx >= 8 || !fds[idx].open || !fds[idx].writable) return -9;
  if (buf_off < 0 || len < 0) return -22;
  if (buf_off + len > 65536) return -14;
  struct vfile *f = &files[fds[idx].fidx];
  if (fds[idx].pos + len > (long)sizeof(f->data)) return -28;
  for (long i = 0; i < len; i++) f->data[fds[idx].pos + i] = msg_base[buf_off + i];
  fds[idx].pos += len;
  if (fds[idx].pos > f->len) f->len = fds[idx].pos;
  return len;
}}

long TEMEN_OP(fs, seek)(long fd, long whence, long off) {{
  long idx = fd - 3;
  if (idx < 0 || idx >= 8 || !fds[idx].open) return -9;
  struct vfile *f = &files[fds[idx].fidx];
  long base = whence == 0 ? 0 : (whence == 1 ? fds[idx].pos : f->len);
  long next = base + off;
  if (next < 0) return -22;
  fds[idx].pos = next;
  return next;
}}

long TEMEN_OP(fs, close)(long fd) {{
  long idx = fd - 3;
  if (idx < 0 || idx >= 8 || !fds[idx].open) return -9;
  fds[idx].open = 0;
  return 0;
}}

long TEMEN_OP(fs, remove)(long path_off, long path_len) {{
  int err = copy_and_check_path(path_off, path_len);
  if (err < 0) return err;
  int fi = find_file(path_copy, path_len);
  if (fi < 0) return -2;
  files[fi].used = 0;
  return 0;
}}

long TEMEN_OP(fs, stat)(long path_off, long path_len, long stat_off, long stat_cap) {{
  int err = copy_and_check_path(path_off, path_len);
  if (err < 0) return err;
  if (stat_off < 0 || stat_cap < 72 || stat_off + stat_cap > 65536) return -14;
  int fi = find_file(path_copy, path_len);
  if (fi < 0) return -2;
  for (int i = 0; i < 72; i++) msg_base[stat_off + i] = 0;
  long sz = files[fi].len;
  for (int i = 0; i < 8; i++) msg_base[stat_off + 8 + i] = (char)((sz >> (8 * i)) & 0xff);
  return 0;
}}

long TEMEN_OP(fs, opendir)(long path_off, long path_len, long flags) {{
  (void)flags;
  int err = copy_and_check_path(path_off, path_len);
  if (err < 0) return err;
  for (int i = 0; i < 4; i++) {{
    if (!dirs[i].open) {{
      dirs[i].open = 1;
      dirs[i].cursor = 0;
      return i;
    }}
  }}
  return -24;
}}

long TEMEN_OP(fs, readdir)(long dh, long name_off, long name_cap) {{
  if (dh < 0 || dh >= 4 || !dirs[dh].open) return -9;
  if (name_off < 0 || name_cap < 0 || name_off + name_cap > 65536) return -14;
  while (dirs[dh].cursor < 8) {{
    int fi = dirs[dh].cursor++;
    if (files[fi].used) {{
      long n = files[fi].name_len;
      if (n > name_cap) return -22;
      for (long i = 0; i < n; i++) msg_base[name_off + i] = files[fi].name[i];
      return n;
    }}
  }}
  return 0;
}}

long TEMEN_OP(fs, closedir)(long dh) {{
  if (dh < 0 || dh >= 4 || !dirs[dh].open) return -9;
  dirs[dh].open = 0;
  return 0;
}}

static unsigned rec[16] __attribute__((aligned(8)));
static unsigned grants[8];

int main(void) {{
  int inst = __vm_cap_resolve("vm", 2);
  int budget = __vm_cap_resolve("budget", 6);
  int child = __vm_cap_resolve("child", 5);
  int msg = (int)__vm_region_create(65536);
  if (inst < 0 || budget < 0 || child < 0 || msg < 0) return -1;

  long base = ((long)region_buf + 65535L) & ~65535L;
  if (__vm_region_map(msg, base, 0, 65536, 3) < 0) return -2;
  msg_base = (volatile char *)base;

  grants[0] = (unsigned)(long)"fs";
  grants[1] = 2;
  grants[2] = (unsigned)TEMEN_SERVE_GRANT(fs);
  grants[3] = 0;

  grants[4] = (unsigned)(long)"fs.msg";
  grants[5] = 6;
  grants[6] = (unsigned)msg;
  grants[7] = 0;

  unsigned words[16] = {{
    0, ~0u, (unsigned)child, (unsigned)budget, (unsigned)(long)grants, 0, 2, 0,
    0, 0, 0, 0, ~0u, 0, 0, 0
  }};
  for (int i = 0; i < 16; i++) rec[i] = words[i];
  long h = __vm_instantiate_rec(inst, (long)rec);
  if (h < 0) return (int)h;

  while (__vm_svc_wait() > 0) {{}}

  long st = 0;
  long r = __vm_join(inst, h, &st);
  if (st != 0) return (int)(-1000 - st);
  return (int)r;
}}
"#
    )
}

fn work_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("fs_region_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).expect("work dir");
    d
}

fn clang_ll(dir: &Path, name: &str, src: &str) -> Option<PathBuf> {
    let c = dir.join(format!("{name}.c"));
    let ll = dir.join(format!("{name}.ll"));
    std::fs::write(&c, src).expect("write C source");
    let ok = Command::new("clang")
        .args(["-O2", "-emit-llvm", "-S"])
        .arg(&c)
        .arg("-o")
        .arg(&ll)
        .status()
        .is_ok_and(|s| s.success());
    ok.then_some(ll)
}

fn translate(ll: &Path, child_entry: bool) -> temen_ir::Module {
    let opts = temen_llvm::TranslateOptions {
        child_entry,
        ..Default::default()
    };
    let t = temen_llvm::translate_ll_path_with_options(ll, opts).expect("translate");
    temen_verify::verify_module(&t.module).expect("verify");
    t.module
}

const DRIVERS: [Option<Backend>; 3] = [Some(Backend::Bytecode), Some(Backend::Jit), None];

fn run_parent(
    parent: &temen_ir::Module,
    child: &Arc<temen_ir::Module>,
    extra: &[(&str, HostCap)],
    backend: Option<Backend>,
) -> Result<i32, String> {
    let inst = temen_run::instantiate(parent.clone()).map_err(|e| e.to_string())?;
    let mut caps: Vec<(&str, HostCap)> = vec![
        ("vm", HostCap::instantiator()),
        ("budget", HostCap::detached_budget(64 << 20)),
        ("child", HostCap::module(Arc::clone(child))),
    ];
    caps.extend(extra.iter().cloned());
    let cfg = RunConfig::default();
    let r = match backend {
        Some(b) => inst.run_with_caps(b, &cfg, &caps),
        None => inst.run_with_caps_parallel(&cfg, &caps),
    }
    .map_err(|e| e.to_string())?;
    match r.outcome {
        Outcome::Returned(v) => match v[..] {
            [Value::I32(x)] => Ok(x),
            _ => Err(format!("result {v:?}")),
        },
        o => Err(format!("outcome {o:?}, notes {:?}", r.notes)),
    }
}

#[test]
fn one_clang_client_runs_unchanged_against_host_fs_mem_fs_and_guest_vfs_servicer() {
    let dir = work_dir("interpose");
    let Some(client_ll) = clang_ll(&dir, "client", &c_client()) else {
        return; // clang unavailable
    };
    let pass_ll = clang_ll(&dir, "pass", &c_passthrough_parent()).expect("clang pass");
    let serve_ll = clang_ll(&dir, "serve", &c_guest_vfs_servicer_parent()).expect("clang serve");

    let client_child = Arc::new(translate(&client_ll, true));
    let pass_parent = translate(&pass_ll, false);
    let serve_parent = translate(&serve_ll, false);

    assert!(
        client_child
            .imports
            .iter()
            .any(|i| i.name == "fs" && matches!(i.shape, temen_ir::ImportShape::Interface(_))),
        "client imports `fs` as a single grouped interface slot"
    );
    assert_eq!(serve_parent.impl_exports.len(), 1);
    assert_eq!(serve_parent.impl_exports[0].name, "fs");

    // 1. Real `host_fs` re-granted through passthrough parent -> child.
    for (idx, drv) in DRIVERS.into_iter().enumerate() {
        let root = dir.join(format!("host_root_{idx}"));
        std::fs::create_dir_all(&root).expect("host root");
        let got = run_parent(
            &pass_parent,
            &client_child,
            &[("fs", host_fs(root.clone()))],
            drv,
        );
        assert_eq!(
            got,
            Ok(SUCCESS_CODE),
            "host_fs re-granted to child on {drv:?}"
        );
    }

    // 2. `mem_fs` re-granted through passthrough parent -> child.
    for drv in DRIVERS {
        let got = run_parent(&pass_parent, &client_child, &[("fs", mem_fs())], drv);
        assert_eq!(
            got,
            Ok(SUCCESS_CODE),
            "mem_fs re-granted to child on {drv:?}"
        );
    }

    // 3. Guest VFS servicer serving the exact same `client_child` binary unchanged.
    for drv in DRIVERS {
        let got = run_parent(&serve_parent, &client_child, &[], drv);
        assert_eq!(got, Ok(SUCCESS_CODE), "guest VFS servicer on {drv:?}");
    }

    // 4. Direct root execution against `host_fs`, `mem_fs`, and custom-sized `fs.msg` (128 KiB).
    let client_root = translate(&client_ll, false);
    for (label, cap_fn) in [
        ("mem_fs", Box::new(mem_fs) as Box<dyn Fn() -> HostCap>),
        (
            "mem_fs_128k",
            Box::new(|| mem_fs().with_msg_size(128 * 1024)),
        ),
        (
            "host_fs",
            Box::new(|| {
                let r = dir.join("root_host");
                let _ = std::fs::remove_dir_all(&r);
                std::fs::create_dir_all(&r).expect("root_host");
                host_fs(r)
            }),
        ),
    ] {
        for backend in [Backend::Bytecode, Backend::Jit] {
            let inst = temen_run::instantiate_with_imports(
                client_root.clone(),
                Imports::new().provide("fs", cap_fn()),
            )
            .expect("instantiate root");
            let out = inst
                .run(backend, &RunConfig::default())
                .unwrap_or_else(|e| panic!("{label} on {backend:?}: {e}"));
            assert_eq!(
                out.outcome,
                Outcome::Returned(vec![Value::I32(SUCCESS_CODE)]),
                "{label} on {backend:?}"
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}
