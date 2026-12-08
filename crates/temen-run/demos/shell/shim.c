
#include <temen.h> /* the `__vm_*` builtins and `struct vm_spawn_rec` */

/* Discover the handle of interface `want` from the domain's own capability table
   (cap.self reflection — the discovery tier IMPORTS.md keeps). */
static int __capof(int want) {
  int n = __vm_cap_count();
  int i = 0;
  while (i < n) {
    int t = 0;
    int h = __vm_cap_at(i, &t);
    if (want == 0x10000000 ? t >= 0x10000000 : t == want) return h;
    i = i + 1;
  }
  return -1;
}
static int __h_px = -1;
static int __px(void) { if (__h_px < 0) __h_px = __capof(0x10000000); return __h_px; }
static int __h_inst = -1;
static int __inst(void) { if (__h_inst < 0) __h_inst = __capof(6); return __h_inst; } /* Instantiator = 6 */
static int __h_budget = -1;
static int __budget(void) { if (__h_budget < 0) __h_budget = __capof(10); return __h_budget; } /* Budget = 10 */

long __px_write(int cap, long fd, long buf, long len);
long __px_read(int cap, long fd, long buf, long len);
long __px_open(int cap, long path, long len, long flags);
long __px_close(int cap, long fd);
long __px_unlink(int cap, long path, long len);
long __px_getcwd(int cap, long buf, long size);
long __px_chdir(int cap, long path, long len);
long __px_getenv(int cap, long name, long len);
long __px_setenv(int cap, long name, long nlen, long val, long vlen, long overwrite);
void __px_exit(int cap, int code);
long __px_opendir(int cap, long path, long len);
long __px_readdir(int cap, long dir, long namebuf, long namecap);
long __px_closedir(int cap, long dir);
long __px_argc(int cap);
long __px_argv(int cap, long i, long buf, long cap2);
/* Personality `exec` surface (STAGE1.md §5): PATH lookup + the forwardable stdout handle. The spawn
   itself is the shell's own `Instantiator` call.cap — `__spawn_rec` (op 0, a detached spawn record) /
   `join_status` (op 1, below) — dispatched on the reflection-discovered `Instantiator` handle
   (`__inst()`), like every import here; each child's window is paid from the reflection-discovered
   `Budget`. */
long __px_exec_lookup(int cap, long name, long len);
long __px_exec_win(int cap, long module);
long __px_exec_stdout(int cap);
long __px_exec_stdin(int cap, long buf, long len);
long __spawn_rec(int inst, long rec);
/* chibicc's builtin for the join (op 1): it answers two results, which no linked import can (#2066). */
long __vm_instantiate_join(int inst, long child, long *status);
/* A command's exit status from its join: what its `main` returned, `n` for an `exit(n)`, or 128 for
   any other trap — the crash status the POSIX build's `waitpid` reaps (FORK.md §8.6). The command's
   end is never the shell's own. Only the spawn build joins (`TEMEN_SHELL_SPAWN`, defined in
   shell_main.c), and only it may call the `Instantiator`: a module that does needs a runtime of its
   own, so the JIT cannot share its code and compiles the POSIX `/bin/sh` again for every process
   (#2442). */
#if !defined(TEMEN_SHELL_SEQUENTIAL) && !defined(TEMEN_SHELL_POSIX)
static long join_status(long child) {
  long st;
  long r = __vm_instantiate_join(__inst(), child, &st);
  if (st == 0) return r;
  if ((st & 0xffffffff) == 7) return (st >> 32) & 0xff; /* `trap_code::EXIT`, the status in the high half */
  return 128;
}
#endif
/* Ring pipelines (STAGE1.md item 6): mint a shareable region (`AddressSpace` op 4) and alias it into
   this window (`SharedRegion` ops 0/1/3), dispatched on the reflection-discovered handles below. */
long __as_region(int cap, long len);
long __rg_map(int cap, long win_off, long region_off, long len, long prot);
long __rg_unmap(int cap, long win_off, long len);
long __rg_granule(int cap);
static int __h_as = -1;
static int __as(void) { if (__h_as < 0) __h_as = __capof(3); return __h_as; }   /* AddressSpace = 3 */

static long slen(char *s) { long n = 0; while (s[n]) n = n + 1; return n; }

/* #972 tag protocol (the shape of `posix_utils/util.c`): an op that lands on a core pipe end returns
   PX_TAG_BASE - handle (<= -(1<<20)), and the transfer belongs on that handle, where an empty pipe
   with writers parks and one with none is EOF. Real errnos stay > -4096 and pass through. A shell
   whose stdout is the pipe a program's `startProcess` made writes there (#2371). */
long __vm_read(int h, void *buf, long len);
long __vm_write(int h, void *buf, long len);
long __vm_close(int h);
static long __tag_handle(long r) { return r <= -1048576 ? -(r + 1048576) : -1; }
long write(long fd, void *buf, long n) {
  long r = __px_write(__px(), fd, (long)buf, n);
  long h = __tag_handle(r);
  return h < 0 ? r : __vm_write((int)h, buf, n);
}
long read(long fd, void *buf, long n) {
  long r = __px_read(__px(), fd, (long)buf, n);
  long h = __tag_handle(r);
  return h < 0 ? r : __vm_read((int)h, buf, n);
}
long open(char *path, long flags) { return __px_open(__px(), (long)path, slen(path), flags); }
long close(long fd) {
  long r = __px_close(__px(), fd);
  long h = __tag_handle(r);
  if (h < 0) return r;
  __vm_close((int)h);
  return 0;
}
long unlink(char *path) { return __px_unlink(__px(), (long)path, slen(path)); }
char *getcwd(char *buf, long size) { return __px_getcwd(__px(), (long)buf, size) > 0 ? buf : 0; }
long chdir(char *path) { return __px_chdir(__px(), (long)path, slen(path)); }
char *getenv(char *name) { return (char *)__px_getenv(__px(), (long)name, slen(name)); }
long setenv_(char *name, char *val) { return __px_setenv(__px(), (long)name, slen(name), (long)val, slen(val), 1); }
void exit(int code) { __px_exit(__px(), code); }
/* A DIR is just the personality's stream handle (a long); readdir writes the next name. */
long opendir(char *path) { return __px_opendir(__px(), (long)path, slen(path)); }
long readdir(long dir, char *namebuf, long cap) { return __px_readdir(__px(), dir, (long)namebuf, cap); }
long closedir(long dir) { return __px_closedir(__px(), dir); }
/* The host-side argument vector (personality extension): sh reads its own argv here. */
int argc_(void) { return (int)__px_argc(__px()); }
long getarg(int i, char *buf, long cap) { return __px_argv(__px(), i, (long)buf, cap); }
#ifdef TEMEN_SHELL_POSIX
/* The POSIX process model (#1662): under a POSIX personality a command is a *process*, created the
   way any POSIX program creates one — so it inherits this process's fds, cwd and environment and
   nothing has to be granted. `envp = 0` carries the environment across the exec unchanged. */
long __px_fork(int cap, long a);
long __px_execve(int cap, long path, long argv, long envp);
long __px_waitpid(int cap, long pid, long status, long opts);
long __px_dup2(int cap, long oldfd, long newfd);
long fork(void) { return __px_fork(__px(), 0); }
long execve(char *path, char **argv) { return __px_execve(__px(), (long)path, (long)argv, 0); }
long waitpid(long pid, int *status) { return __px_waitpid(__px(), pid, (long)status, 0); }
long dup2(long oldfd, long newfd) { return __px_dup2(__px(), oldfd, newfd); }
#endif
