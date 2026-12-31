//! #2961 — **a compiled guest serves an interface its compiled child calls by name.** A parent built
//! by clang (and by rustc) serves `exec`; its child, built the same way, imports `exec` and calls
//! each op through the slot. The wiring is the substrate's own: the parent's ops are an impl-export,
//! the spawn grants it as a live offer its serve loop answers (`GRANT_SERVE_LIVE_TAG | export`), the
//! child's import binds to that grant by name, and each call is a `call.import` the parent's
//! `__vm_svc_wait` loop serves until the child is gone, before it joins.
//!
//! A handle crosses both ways. `take` answers the parent's own `SharedRegion` in a result (beside an
//! integer: a two-result op), and the child maps it and writes a byte into it. `give` takes the
//! child's handle back in an argument; the parent maps what it received and reads the byte, so the
//! handle named the same region in all three tables. A correct run returns `join * 10 + served`
//! with the child's `42 * 10000 + 7 * 1000 + 'C'` and three calls served: 4_270_673, on the
//! tree-walker, the bytecode engine, the Cranelift JIT, and the bytecode engine's parallel driver.

#![cfg(target_os = "linux")]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use temen_run::{Backend, HostCap, Outcome, RunConfig, Value};

/// What the parent answers on every driver.
const ANSWER: i32 = (42 * 10_000 + 7 * 1000 + b'C' as i32) * 10 + 3;

/// The interface's ops, as both sides declare them.
const OPS: &str = "run: (i64, i64) -> (i64); take: (i64) -> (i64, cap); give: (cap) -> (i64)";

/// The descriptor naming the interface `name`.
fn descriptor(name: &str) -> String {
    format!("{name} {{ {OPS} }}")
}

/// The source surface (#2961), as a C header would carry it.
const C_HEADER: &str = r#"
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
long __vm_region_unmap(int r, long win_off, long len);
long __vm_region_page_size(int r);
struct took { long v; int h; };
/* A page-aligned window range a region maps over (the region's page is at most 64 KiB). */
static char pages[2][1 << 17];
static long page_of(int i, long g) { return ((long)pages[i] + g - 1) & ~(g - 1); }
"#;

fn c_parent() -> String {
    format!(
        r#"{C_HEADER}
TEMEN_INTERFACE(exec, "{desc}");
static int region;

long TEMEN_OP(exec, run)(long a, long b) {{ return a + b; }}

struct took TEMEN_OP(exec, take)(long x) {{
  struct took t = {{ x + 1, region }};
  return t;
}}

long TEMEN_OP(exec, give)(int h) {{
  long g = __vm_region_page_size(h);
  long at = page_of(1, g);
  if (g <= 0 || __vm_region_map(h, at, 0, g, 3) < 0) return -1;
  long c = *(volatile char *)at;
  __vm_region_unmap(h, at, g);
  return c;
}}

/* The op-17 spawn record (`temen_ir::SpawnRec`, u32 words) and one grant record. */
static unsigned rec[16] __attribute__((aligned(8)));
static unsigned grant[4];

int main(void) {{
  int inst = __vm_cap_resolve("vm", 2);
  int budget = __vm_cap_resolve("budget", 6);
  int child = __vm_cap_resolve("child", 5);
  region = (int)__vm_region_create(1 << 16);
  if (inst < 0 || budget < 0 || child < 0 || region < 0) return -1;
  grant[0] = (unsigned)(long)"exec";
  grant[1] = 4;
  grant[2] = (unsigned)TEMEN_SERVE_GRANT(exec);
  grant[3] = 0;
  unsigned words[16] = {{0, ~0u, (unsigned)child, (unsigned)budget, (unsigned)(long)grant, 0, 1, 0,
                        0, 0, 0, 0, ~0u, 0, 0, 0}};
  for (int i = 0; i < 16; i++) rec[i] = words[i];
  long h = __vm_instantiate_rec(inst, (long)rec);
  if (h < 0) return (int)h;
  long served = 0, n;
  while ((n = __vm_svc_wait()) > 0) served += n;
  long st = 0;
  long r = __vm_join(inst, h, &st);
  if (st != 0) return (int)(-1000 - st);
  return (int)(r * 10 + served);
}}
"#,
        desc = descriptor("exec")
    )
}

fn c_child() -> String {
    format!(
        r#"{C_HEADER}
TEMEN_INTERFACE(exec, "{desc}");
long TEMEN_OP(exec, run)(long a, long b);
struct took TEMEN_OP(exec, take)(long x);
long TEMEN_OP(exec, give)(int h);

int main(void) {{
  long r = TEMEN_OP(exec, run)(40, 2);
  struct took t = TEMEN_OP(exec, take)(6);
  long g = __vm_region_page_size(t.h);
  long at = page_of(0, g);
  if (g <= 0 || __vm_region_map(t.h, at, 0, g, 3) < 0) return -2;
  *(volatile char *)at = 'C';
  long c = TEMEN_OP(exec, give)(t.h);
  return (int)(r * 10000 + t.v * 1000 + c);
}}
"#,
        desc = descriptor("exec")
    )
}

/// The Rust guests' shared prelude: `no_std`, the descriptor under the tag `exec`, naming the
/// interface `exec.host` (a dotted name, which only the descriptor carries), and the builtins both
/// sides call.
fn rust_prelude() -> String {
    let desc = descriptor(RUST_NAME);
    format!(
        r##"#![no_std]
#![allow(internal_features, non_upper_case_globals, static_mut_refs)]
#[panic_handler]
fn ph(_: &core::panic::PanicInfo) -> ! {{ loop {{}} }}
#[no_mangle]
pub extern "C" fn rust_eh_personality() {{}}

#[no_mangle]
pub static __temen_iface__exec: [u8; {n}] = *b"{desc}";

#[repr(C)]
pub struct Took {{ v: i64, h: i32 }}

extern "C" {{
    fn __vm_svc_wait() -> i64;
    fn __vm_serve_grant(descriptor: *const u8) -> i32;
    fn __vm_cap_resolve(name: *const u8, len: i64) -> i32;
    fn __vm_join(inst: i32, child: i64, status: *mut i64) -> i64;
    fn __vm_region_create(len: i64) -> i64;
    fn __vm_region_map(r: i32, win_off: i64, region_off: i64, len: i64, prot: i32) -> i64;
    fn __vm_region_unmap(r: i32, win_off: i64, len: i64) -> i64;
    fn __vm_region_page_size(r: i32) -> i64;
}}

#[repr(C, align(65536))]
struct Pages([[u8; 1 << 16]; 2]);
static mut PAGES: Pages = Pages([[0; 1 << 16]; 2]);
unsafe fn page(i: usize) -> i64 {{ core::ptr::addr_of_mut!(PAGES.0[i]) as i64 }}
"##,
        n = desc.len()
    )
}

const RUST_PARENT: &str = r##"
static mut REGION: i32 = -1;

#[export_name = "__temen_op__exec__run"]
pub extern "C" fn run(a: i64, b: i64) -> i64 { a + b }

#[export_name = "__temen_op__exec__take"]
pub extern "C" fn take(x: i64) -> Took { Took { v: x + 1, h: unsafe { REGION } } }

#[export_name = "__temen_op__exec__give"]
pub extern "C" fn give(h: i32) -> i64 {
    unsafe {
        let g = __vm_region_page_size(h);
        let at = page(1);
        if g <= 0 || __vm_region_map(h, at, 0, g, 3) < 0 {
            return -1;
        }
        let c = core::ptr::read_volatile(at as *const u8) as i64;
        __vm_region_unmap(h, at, g);
        c
    }
}

#[no_mangle]
pub extern "C" fn main() -> i32 {
    unsafe {
        let inst = __vm_cap_resolve(b"vm".as_ptr(), 2);
        let budget = __vm_cap_resolve(b"budget".as_ptr(), 6);
        let child = __vm_cap_resolve(b"child".as_ptr(), 5);
        REGION = __vm_region_create(1 << 16) as i32;
        if inst < 0 || budget < 0 || child < 0 || REGION < 0 {
            return -1;
        }
        let exec = __vm_serve_grant(__temen_iface__exec.as_ptr());
        let h = vm_spawn(inst, budget, child, &[(b"exec.host", exec)], &[]);
        if h < 0 {
            return h as i32;
        }
        let mut served = 0;
        loop {
            let n = __vm_svc_wait();
            if n <= 0 {
                break;
            }
            served += n;
        }
        let mut st = 0i64;
        let r = __vm_join(inst, h, &mut st);
        if st != 0 {
            return (-1000 - st) as i32;
        }
        (r * 10 + served) as i32
    }
}
"##;

const RUST_CHILD: &str = r##"
extern "C" {
    #[link_name = "__temen_op__exec__run"]
    fn exec_run(a: i64, b: i64) -> i64;
    #[link_name = "__temen_op__exec__take"]
    fn exec_take(x: i64) -> Took;
    #[link_name = "__temen_op__exec__give"]
    fn exec_give(h: i32) -> i64;
}

#[no_mangle]
pub extern "C" fn main() -> i32 {
    unsafe {
        let r = exec_run(40, 2);
        let t = exec_take(6);
        let g = __vm_region_page_size(t.h);
        let at = page(0);
        if g <= 0 || __vm_region_map(t.h, at, 0, g, 3) < 0 {
            return -2;
        }
        core::ptr::write_volatile(at as *mut u8, b'C');
        let c = exec_give(t.h);
        (r * 10000 + t.v * 1000 + c) as i32
    }
}
"##;

/// The shared guest-side spawn (`support/guest_vm_spawn.rs`).
const VM_SPAWN: &str = include_str!("support/guest_vm_spawn.rs");

/// `rustc -O --emit=llvm-ir` a `no_std` cdylib to textual `.ll`; `None` if rustc is unavailable.
fn rustc_ll(dir: &Path, name: &str, src: &str) -> Option<PathBuf> {
    let rs = dir.join(format!("{name}.rs"));
    let ll = dir.join(format!("{name}.ll"));
    std::fs::write(&rs, src).expect("write Rust source");
    let ok = Command::new("rustc")
        .args([
            "--edition",
            "2021",
            "-O",
            "-Cpanic=abort",
            "--emit=llvm-ir",
            "--crate-type=cdylib",
        ])
        .arg(&rs)
        .arg("-o")
        .arg(&ll)
        .status()
        .is_ok_and(|s| s.success());
    ok.then_some(ll)
}

fn work_dir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("serve_iface_{tag}_{}", std::process::id()));
    std::fs::create_dir_all(&d).expect("work dir");
    d
}

/// `clang -O2` a C source to textual `.ll`; `None` if clang is unavailable.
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

/// Run `parent` with `child` granted as `"child"`, on `backend` (`None`: the parallel driver).
fn run(
    parent: &temen_ir::Module,
    child: &Arc<temen_ir::Module>,
    backend: Option<Backend>,
) -> Result<i32, String> {
    let inst = temen_run::instantiate(parent.clone()).map_err(|e| e.to_string())?;
    let child = Arc::clone(child);
    let caps = [
        ("vm", HostCap::instantiator()),
        ("budget", HostCap::detached_budget(64 << 20)),
        ("child", HostCap::module(child)),
    ];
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

const DRIVERS: [Option<Backend>; 3] = [Some(Backend::Bytecode), Some(Backend::Jit), None];

/// The Rust lane's interface name.
const RUST_NAME: &str = "exec.host";

fn check(name: &str, parent: temen_ir::Module, child: temen_ir::Module) {
    // The parent serves `exec` and imports nothing by it; the child imports it whole.
    assert_eq!(
        parent.impl_exports.len(),
        1,
        "the parent serves one interface"
    );
    assert_eq!(parent.impl_exports[0].name, name);
    assert!(
        child
            .imports
            .iter()
            .any(|i| i.name == name && matches!(i.shape, temen_ir::ImportShape::Interface(_))),
        "the child imports `exec` as one grouped slot"
    );
    let child = Arc::new(child);
    for b in DRIVERS {
        assert_eq!(run(&parent, &child, b), Ok(ANSWER), "{b:?}");
    }
}

#[test]
fn a_clang_parent_serves_its_clang_childs_calls() {
    let dir = work_dir("c");
    let (Some(p), Some(c)) = (
        clang_ll(&dir, "parent", &c_parent()),
        clang_ll(&dir, "child", &c_child()),
    ) else {
        eprintln!("note: skipping (clang unavailable)");
        return;
    };
    check("exec", translate(&p, false), translate(&c, true));
}

#[test]
fn a_rustc_parent_serves_its_rustc_childs_calls() {
    let dir = work_dir("rust");
    let prelude = rust_prelude();
    let (Some(p), Some(c)) = (
        rustc_ll(&dir, "parent", &format!("{prelude}{RUST_PARENT}{VM_SPAWN}")),
        rustc_ll(&dir, "child", &format!("{prelude}{RUST_CHILD}")),
    ) else {
        eprintln!("note: skipping (rustc unavailable)");
        return;
    };
    check(RUST_NAME, translate(&p, false), translate(&c, true));
}

/// What the translator refuses, each with the reason in its error: a descriptor's ops half defined,
/// an op symbol no descriptor names, an op whose source signature is not its interface's, a grant
/// of an interface the module does not serve, and a served op that can park.
#[test]
fn the_translator_refuses_what_it_cannot_serve_or_import() {
    const DESC: &str = "calc { add: (i64, i64) -> (i64); neg: (i64) -> (i64) }";
    let desc = format!(
        "@__temen_iface__calc = constant [{} x i8] c\"{DESC}\\00\"",
        DESC.len() + 1
    );
    let refused =
        |body: &str, why: &str| match temen_llvm::translate_ll_str(&format!("{desc}\n{body}")) {
            Err(temen_llvm::Error::Unsupported(e)) => {
                assert!(e.contains(why), "refused for another reason: {e}")
            }
            other => panic!("expected a refusal naming `{why}`, got {other:?}"),
        };
    let main = "define i32 @main() {\n  ret i32 0\n}\n";
    refused(
        &format!(
            "define i64 @__temen_op__calc__add(i64 %a, i64 %b) {{\n  %s = add i64 %a, %b\n  ret i64 %s\n}}\n\
             declare i64 @__temen_op__calc__neg(i64)\n{main}"
        ),
        "1 of its 2 ops are defined here",
    );
    refused(
        &format!("declare i64 @__temen_op__calc__mul(i64, i64)\n{main}"),
        "names no op of any interface descriptor",
    );
    refused(
        &format!("declare i32 @__temen_op__calc__neg(i32)\n{main}"),
        "its interface says",
    );
    refused(
        "declare i32 @__vm_serve_grant(ptr)\n\
         define i32 @main() {\n  %g = call i32 @__vm_serve_grant(ptr @__temen_iface__calc)\n  ret i32 %g\n}\n",
        "is not an interface this module serves",
    );
    // #2964: a served op that can park is accepted and gets the 5-block lock-free pool trampoline,
    // while a non-parking served module keeps the 1-block single-stack trampoline.
    let parking = temen_llvm::translate_ll_str(&format!(
        "{desc}\n\
         declare i64 @__vm_join(i32, i64, ptr)\n\
         define i64 @__temen_op__calc__add(i64 %a, i64 %b) {{\n  %st = alloca i64\n  \
         %j = call i64 @__vm_join(i32 0, i64 %a, ptr %st)\n  ret i64 %j\n}}\n\
         define i64 @__temen_op__calc__neg(i64 %a) {{\n  %n = sub i64 0, %a\n  ret i64 %n\n}}\n{main}"
    ))
    .expect("parking served op must translate (#2964)");
    temen_verify::verify_module(&parking.module).expect("verify parking serve trampoline");
    let park_tramp = parking.module.impl_exports[0].ops[0] as usize;
    assert_eq!(
        parking.module.funcs[park_tramp].blocks.len(),
        5,
        "parking server should emit 5-block lock-free pool trampoline"
    );

    let non_parking = temen_llvm::translate_ll_str(&format!(
        "{desc}\n\
         define i64 @__temen_op__calc__add(i64 %a, i64 %b) {{\n  %s = add i64 %a, %b\n  ret i64 %s\n}}\n\
         define i64 @__temen_op__calc__neg(i64 %a) {{\n  %n = sub i64 0, %a\n  ret i64 %n\n}}\n{main}"
    ))
    .expect("non-parking served op must translate");
    temen_verify::verify_module(&non_parking.module).expect("verify single serve trampoline");
    let single_tramp = non_parking.module.impl_exports[0].ops[0] as usize;
    assert_eq!(
        non_parking.module.funcs[single_tramp].blocks.len(),
        1,
        "non-parking server should keep 1-block single-stack trampoline"
    );
}

/// #3270 + #3273: verify `__vm_cap_label`, `__vm_cap_list`, `__vm_svc_notify`, and
/// `__vm_child_offer` lower cleanly from clang C and execute identically across all drivers.
#[test]
fn clang_svc_notify_child_offer_and_reflection_builtins() {
    let dir = work_dir("notify_reflect");
    let parent_c = format!(
        r#"{C_HEADER}
int __vm_cap_label(int handle, char *buf, long cap);
int __vm_cap_list(void *buf, long cap);
int __vm_svc_notify(int post_handle);
long __vm_svc_poll(void);
long __vm_child_offer(int inst, long child, long export_idx);
long __vm_region_call(int handle, int op, long a, long b, long c, long d);
long __vm_kill(int inst, long child);

TEMEN_INTERFACE(exec, "{desc}");
long TEMEN_OP(exec, run)(long a, long b) {{ return a + b; }}
struct took TEMEN_OP(exec, take)(long x) {{ struct took t = {{ x, -1 }}; return t; }}
long TEMEN_OP(exec, give)(int h) {{ (void)h; return 0; }}

static unsigned rec[16] __attribute__((aligned(8)));
static unsigned grant[4];
static char label_buf[32];
static char list_buf[256];

int main(void) {{
  int inst = __vm_cap_resolve("vm", 2);
  int budget = __vm_cap_resolve("budget", 6);
  int child = __vm_cap_resolve("child", 5);
  if (inst < 0 || budget < 0 || child < 0) return -1;

  /* 1. #3273: __vm_cap_label("vm") and __vm_cap_list() */
  int lab_len = __vm_cap_label(inst, label_buf, sizeof(label_buf));
  if (lab_len != 2 || label_buf[0] != 'v' || label_buf[1] != 'm') return -2;
  int list_len = __vm_cap_list(list_buf, sizeof(list_buf));
  if (list_len <= 0) return -3;

  /* 2. #3270: SharedRegion + Post + __vm_svc_notify */
  int reg = (int)__vm_region_create(1 << 16);
  if (reg < 0) return -4;
  long g = __vm_region_page_size(reg);
  long at = page_of(0, g);
  if (__vm_region_map(reg, at, 0, g, 3) < 0) return -5;
  int post = (int)__vm_region_call(reg, 5, 0, 16, 0, 0);
  if (post < 0) return -6;
  if (__vm_svc_notify(post) != 0) return -7;

  /* 3. Spawn child exporting `calc` and importing `exec`; obtain child's export via __vm_child_offer */
  grant[0] = (unsigned)(long)"exec";
  grant[1] = 4;
  grant[2] = (unsigned)TEMEN_SERVE_GRANT(exec);
  grant[3] = 0;
  unsigned words[16] = {{0, ~0u, (unsigned)child, (unsigned)budget, (unsigned)(long)grant, 0, 1, 0,
                        0, 0, 0, 0, ~0u, 0, 0, 0}};
  for (int i = 0; i < 16; i++) rec[i] = words[i];
  long ch = __vm_instantiate_rec(inst, (long)rec);
  if (ch < 0) return -8;
  long ch_off = __vm_child_offer(inst, ch, 0);
  if (ch_off < 0) return -9;

  /* Wait for child's call to stamp the Post badge (0x10) and serve it via __vm_svc_wait */
  long served = 0, n;
  while ((n = __vm_svc_wait()) > 0) served += n;
  unsigned long long bits = *(volatile unsigned long long *)at;
  if ((bits & 16ULL) == 0) return -10;
  if (__vm_svc_notify(-1) != 0) return -11;

  long st = 0;
  long r = __vm_join(inst, ch, &st);
  if (st != 0) return -12;
  return (int)(r * 10 + served);
}}
"#,
        desc = descriptor("exec"),
    );

    let child_c = format!(
        r#"{C_HEADER}
TEMEN_INTERFACE(exec, "{desc}");
long TEMEN_OP(exec, run)(long a, long b);
struct took TEMEN_OP(exec, take)(long x);
long TEMEN_OP(exec, give)(int h);

TEMEN_INTERFACE(calc, "calc {{ inc: (i64) -> (i64) }}");
long TEMEN_OP(calc, inc)(long x) {{ return x + 1; }}

int main(void) {{
  long a = TEMEN_OP(exec, run)(20, 22);
  struct took t = TEMEN_OP(exec, take)(9);
  if (t.v != 9 || t.h != -1) return -20;
  return (int)a;
}}
"#,
        desc = descriptor("exec"),
    );

    let (Some(p), Some(c)) = (
        clang_ll(&dir, "parent", &parent_c),
        clang_ll(&dir, "child", &child_c),
    ) else {
        eprintln!("note: skipping (clang unavailable)");
        return;
    };
    let parent = translate(&p, false);
    let child = Arc::new(translate(&c, true));
    for b in DRIVERS {
        assert_eq!(run(&parent, &child, b), Ok(42 * 10 + 2), "{b:?}");
    }
}

/// Run `parent` with two child modules (`child1`, `child2`) granted as `"child1"` / `"child2"`,
/// returning `(exit_i32, stdout_utf8)`.
fn run_two_children(
    parent: &temen_ir::Module,
    child1: &Arc<temen_ir::Module>,
    child2: &Arc<temen_ir::Module>,
    backend: Option<Backend>,
) -> Result<(i32, String), String> {
    let inst = temen_run::instantiate(parent.clone()).map_err(|e| e.to_string())?;
    let caps = [
        ("vm", HostCap::instantiator()),
        ("budget", HostCap::detached_budget(64 << 20)),
        ("child1", HostCap::module(Arc::clone(child1))),
        ("child2", HostCap::module(Arc::clone(child2))),
    ];
    let cfg = RunConfig::default();
    let r = match backend {
        Some(b) => inst.run_with_caps(b, &cfg, &caps),
        None => inst.run_with_caps_parallel(&cfg, &caps),
    }
    .map_err(|e| e.to_string())?;
    let stdout = String::from_utf8_lossy(&r.stdout).into_owned();
    match r.outcome {
        Outcome::Returned(v) => match v[..] {
            [Value::I32(x)] => Ok((x, stdout)),
            _ => Err(format!("result {v:?}")),
        },
        o => Err(format!("outcome {o:?}, notes {:?}", r.notes)),
    }
}

/// Expected checksum of `wait(100)` (`sum_{i=0..64} (100 + i * 7)`) + `gate (77)` + `open(77)` (`77`):
/// `64 * 100 + 7 * (63 * 64 / 2) = 6400 + 14112 = 20512`; `wait` returns `20512 + 77 = 20589`;
/// `open` returns `sum_{i=0..64}(1000 + i * 3) + 77 = 64000 + 6048 + 77 = 70125`.
const PARK_WAIT_ANS: i32 = 20_589;
const PARK_OPEN_ANS: i32 = 70_125;

/// #2964 / #2961: a clang-built parent serves ops that allocate (`malloc`), do I/O (`printf`),
/// and park on a futex while holding 64 volatile stack locals. Two children invoke `wait` and
/// `open` concurrently so both handlers occupy distinct slots from the 64-slot atomic pool at once;
/// neither corrupts the other's locals across Bytecode, Cranelift JIT, and Bytecode Parallel.
#[test]
fn a_clang_parent_serves_concurrent_parking_handlers() {
    let dir = work_dir("park_c");
    const JOBS_DESC: &str =
        "jobs { log: (i64) -> (i64); wait: (i64) -> (i64); open: (i64) -> (i64) }";

    let parent_c = format!(
        r#"{C_HEADER}
int __vm_wait32(const void *addr, int expected, long timeout_ns);
int __vm_notify(const void *addr, int count);
void *malloc(unsigned long n);
void free(void *p);
int printf(const char *fmt, ...);

TEMEN_INTERFACE(jobs, "{JOBS_DESC}");

static int waiting = 0;
static int gate = 0;

long TEMEN_OP(jobs, log)(long x) {{
  long *p = (long *)malloc(sizeof(long) * 4);
  if (!p) return -1;
  p[0] = x;
  printf("log %ld\n", p[0]);
  long out = p[0] + 1;
  free(p);
  return out;
}}

long TEMEN_OP(jobs, wait)(long tag) {{
  volatile long locals[64];
  for (int i = 0; i < 64; i++) locals[i] = tag + (long)i * 7L;
  __atomic_store_n(&waiting, 1, __ATOMIC_RELEASE);
  __vm_notify(&waiting, 1);
  while (__atomic_load_n(&gate, __ATOMIC_ACQUIRE) == 0) {{
    __vm_wait32(&gate, 0, -1);
  }}
  long sum = (long)__atomic_load_n(&gate, __ATOMIC_ACQUIRE);
  for (int i = 0; i < 64; i++) sum += locals[i];
  return sum;
}}

long TEMEN_OP(jobs, open)(long v) {{
  volatile long scratch[64];
  for (int i = 0; i < 64; i++) scratch[i] = 1000L + (long)i * 3L;
  while (__atomic_load_n(&waiting, __ATOMIC_ACQUIRE) == 0) {{
    __vm_wait32(&waiting, 0, -1);
  }}
  __atomic_store_n(&gate, (int)v, __ATOMIC_RELEASE);
  __vm_notify(&gate, 1);
  long sum = v;
  for (int i = 0; i < 64; i++) sum += scratch[i];
  return sum;
}}

static unsigned rec1[16] __attribute__((aligned(8)));
static unsigned rec2[16] __attribute__((aligned(8)));
static unsigned grant1[4];
static unsigned grant2[4];

int main(void) {{
  int inst = __vm_cap_resolve("vm", 2);
  int budget = __vm_cap_resolve("budget", 6);
  int c1 = __vm_cap_resolve("child1", 6);
  int c2 = __vm_cap_resolve("child2", 6);
  if (inst < 0 || budget < 0 || c1 < 0 || c2 < 0) return -1;

  int jobs_grant = TEMEN_SERVE_GRANT(jobs);
  grant1[0] = (unsigned)(long)"jobs";
  grant1[1] = 4;
  grant1[2] = (unsigned)jobs_grant;
  grant1[3] = 0;
  grant2[0] = (unsigned)(long)"jobs";
  grant2[1] = 4;
  grant2[2] = (unsigned)jobs_grant;
  grant2[3] = 0;

  unsigned w1[16] = {{0, ~0u, (unsigned)c1, (unsigned)budget, (unsigned)(long)grant1, 0, 1, 0,
                      0, 0, 0, 0, ~0u, 0, 0, 0}};
  unsigned w2[16] = {{0, ~0u, (unsigned)c2, (unsigned)budget, (unsigned)(long)grant2, 0, 1, 0,
                      0, 0, 0, 0, ~0u, 0, 0, 0}};
  for (int i = 0; i < 16; i++) {{ rec1[i] = w1[i]; rec2[i] = w2[i]; }}

  long h1 = __vm_instantiate_rec(inst, (long)rec1);
  long h2 = __vm_instantiate_rec(inst, (long)rec2);
  if (h1 < 0 || h2 < 0) return -2;

  long served = 0, n;
  while ((n = __vm_svc_wait()) > 0) served += n;

  long st1 = 0, st2 = 0;
  long r1 = __vm_join(inst, h1, &st1);
  long r2 = __vm_join(inst, h2, &st2);
  if (st1 != 0 || st2 != 0) return -3;
  return (int)(r1 * 100000L + r2 + served);
}}
"#
    );

    let child1_c = format!(
        r#"{C_HEADER}
TEMEN_INTERFACE(jobs, "{JOBS_DESC}");
long TEMEN_OP(jobs, log)(long x);
long TEMEN_OP(jobs, wait)(long tag);
long TEMEN_OP(jobs, open)(long v);

int main(void) {{
  if (TEMEN_OP(jobs, log)(21) != 22) return -10;
  return (int)TEMEN_OP(jobs, wait)(100);
}}
"#
    );

    let child2_c = format!(
        r#"{C_HEADER}
TEMEN_INTERFACE(jobs, "{JOBS_DESC}");
long TEMEN_OP(jobs, log)(long x);
long TEMEN_OP(jobs, wait)(long tag);
long TEMEN_OP(jobs, open)(long v);

int main(void) {{
  return (int)TEMEN_OP(jobs, open)(77);
}}
"#
    );

    let (Some(p), Some(c1), Some(c2)) = (
        clang_ll(&dir, "parent", &parent_c),
        clang_ll(&dir, "child1", &child1_c),
        clang_ll(&dir, "child2", &child2_c),
    ) else {
        eprintln!("note: skipping (clang unavailable)");
        return;
    };

    let parent = translate(&p, false);
    let child1 = Arc::new(translate(&c1, true));
    let child2 = Arc::new(translate(&c2, true));
    let expected_code = PARK_WAIT_ANS * 100_000 + PARK_OPEN_ANS + 3;
    for b in DRIVERS {
        let (code, stdout) = run_two_children(&parent, &child1, &child2, b)
            .unwrap_or_else(|e| panic!("clang parking server failed on {b:?}: {e}"));
        assert_eq!(code, expected_code, "{b:?}");
        assert_eq!(stdout, "log 21\n", "{b:?}");
    }
}

/// #2964 / #2961: a rustc-built `no_std` parent serves concurrent parking handlers (`wait` and
/// `open`) over a dotted interface (`jobs.svc`) without corrupting either handler's 64 volatile
/// stack locals, across Bytecode, Cranelift JIT, and Bytecode Parallel.
#[test]
fn a_rustc_parent_serves_concurrent_parking_handlers() {
    let dir = work_dir("park_rust");
    const DESC: &str = "jobs.svc { wait: (i64) -> (i64); open: (i64) -> (i64) }";
    let prelude = format!(
        r##"#![no_std]
#![allow(internal_features, non_upper_case_globals, static_mut_refs)]
#[panic_handler]
fn ph(_: &core::panic::PanicInfo) -> ! {{ loop {{}} }}
#[no_mangle]
pub extern "C" fn rust_eh_personality() {{}}

#[no_mangle]
pub static __temen_iface__jobs: [u8; {n}] = *b"{DESC}";

extern "C" {{
    fn __vm_svc_wait() -> i64;
    fn __vm_serve_grant(descriptor: *const u8) -> i32;
    fn __vm_cap_resolve(name: *const u8, len: i64) -> i32;
    fn __vm_join(inst: i32, child: i64, status: *mut i64) -> i64;
    fn __vm_wait32(addr: *const core::sync::atomic::AtomicI32, expected: i32, timeout_ns: i64) -> i32;
    fn __vm_notify(addr: *const core::sync::atomic::AtomicI32, count: i32) -> i32;
}}
"##,
        n = DESC.len(),
    );

    let parent_rs = format!(
        r##"{prelude}
use core::sync::atomic::{{AtomicI32, Ordering}};

static WAITING: AtomicI32 = AtomicI32::new(0);
static GATE: AtomicI32 = AtomicI32::new(0);

#[export_name = "__temen_op__jobs__wait"]
pub extern "C" fn jobs_wait(tag: i64) -> i64 {{
    let mut locals = [0i64; 64];
    for i in 0..64 {{
        unsafe {{ core::ptr::write_volatile(&mut locals[i], tag + (i as i64) * 7) }};
    }}
    WAITING.store(1, Ordering::Release);
    unsafe {{ __vm_notify(&WAITING, 1) }};
    while GATE.load(Ordering::Acquire) == 0 {{
        unsafe {{ __vm_wait32(&GATE, 0, -1) }};
    }}
    let mut sum = GATE.load(Ordering::Acquire) as i64;
    for i in 0..64 {{
        sum += unsafe {{ core::ptr::read_volatile(&locals[i]) }};
    }}
    sum
}}

#[export_name = "__temen_op__jobs__open"]
pub extern "C" fn jobs_open(v: i64) -> i64 {{
    let mut scratch = [0i64; 64];
    for i in 0..64 {{
        unsafe {{ core::ptr::write_volatile(&mut scratch[i], 1000 + (i as i64) * 3) }};
    }}
    while WAITING.load(Ordering::Acquire) == 0 {{
        unsafe {{ __vm_wait32(&WAITING, 0, -1) }};
    }}
    GATE.store(v as i32, Ordering::Release);
    unsafe {{ __vm_notify(&GATE, 1) }};
    let mut sum = v;
    for i in 0..64 {{
        sum += unsafe {{ core::ptr::read_volatile(&scratch[i]) }};
    }}
    sum
}}

#[no_mangle]
pub extern "C" fn main() -> i32 {{
    unsafe {{
        let inst = __vm_cap_resolve(b"vm".as_ptr(), 2);
        let budget = __vm_cap_resolve(b"budget".as_ptr(), 6);
        let c1 = __vm_cap_resolve(b"child1".as_ptr(), 6);
        let c2 = __vm_cap_resolve(b"child2".as_ptr(), 6);
        if inst < 0 || budget < 0 || c1 < 0 || c2 < 0 {{
            return -1;
        }}
        let g = __vm_serve_grant(__temen_iface__jobs.as_ptr());
        let h1 = vm_spawn(inst, budget, c1, &[(b"jobs.svc", g)], &[]);
        let h2 = vm_spawn(inst, budget, c2, &[(b"jobs.svc", g)], &[]);
        if h1 < 0 || h2 < 0 {{
            return -2;
        }}
        let mut served = 0;
        loop {{
            let n = __vm_svc_wait();
            if n <= 0 {{
                break;
            }}
            served += n;
        }}
        let (mut st1, mut st2) = (0i64, 0i64);
        let r1 = __vm_join(inst, h1, &mut st1);
        let r2 = __vm_join(inst, h2, &mut st2);
        if st1 != 0 || st2 != 0 {{
            return -3;
        }}
        (r1 * 100_000 + r2 + served) as i32
    }}
}}
{VM_SPAWN}"##
    );

    let child1_rs = format!(
        r##"{prelude}
extern "C" {{
    #[link_name = "__temen_op__jobs__wait"]
    fn jobs_wait(tag: i64) -> i64;
}}
#[no_mangle]
pub extern "C" fn main() -> i32 {{
    unsafe {{ jobs_wait(100) as i32 }}
}}
"##
    );

    let child2_rs = format!(
        r##"{prelude}
extern "C" {{
    #[link_name = "__temen_op__jobs__open"]
    fn jobs_open(v: i64) -> i64;
}}
#[no_mangle]
pub extern "C" fn main() -> i32 {{
    unsafe {{ jobs_open(77) as i32 }}
}}
"##
    );

    let (Some(p), Some(c1), Some(c2)) = (
        rustc_ll(&dir, "parent", &parent_rs),
        rustc_ll(&dir, "child1", &child1_rs),
        rustc_ll(&dir, "child2", &child2_rs),
    ) else {
        eprintln!("note: skipping (rustc unavailable)");
        return;
    };

    let parent = translate(&p, false);
    let child1 = Arc::new(translate(&c1, true));
    let child2 = Arc::new(translate(&c2, true));
    let expected_code = PARK_WAIT_ANS * 100_000 + PARK_OPEN_ANS + 2;
    for b in DRIVERS {
        let (code, _) = run_two_children(&parent, &child1, &child2, b)
            .unwrap_or_else(|e| panic!("rustc parking server failed on {b:?}: {e}"));
        assert_eq!(code, expected_code, "{b:?}");
    }
}
