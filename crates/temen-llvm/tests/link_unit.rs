//! **#1746 — LLVM-translated link units.** `TranslateOptions::link_unit` translates a library the
//! linker can place anywhere among other units: its globals are addressed relative to its own data
//! (`data.self`, `data.ptr`), a call to a function it does not define is a `call.sym` import, a global
//! it only declares is a `data.sym`, and only external-linkage names are exported.
//!
//! Before, a translated unit baked every global to a fixed window address, so it ran correctly only
//! as the first unit of a link, and a call to an undefined function failed translation: two
//! LLVM-translated units could not link each other at all. Here two of them do, in either order, on
//! the interpreter and the JIT (`run_diff`). No clang: the units are inline textual LLVM IR, so this
//! runs in every job.

use temen_interp::Value;
use temen_ir::LinkUnit;

/// The library: a counter it increments on every `lib_add`, a table holding a pointer to that
/// counter, to `lib_add` itself and to a `static` helper of its own.
const LIB: &str = r#"
@lib_counter = global i64 0
@lib_table = global [3 x ptr] [ptr @lib_counter, ptr @lib_add, ptr @helper]

define i64 @lib_add(i64 %a, i64 %b) {
entry:
  %c = load i64, ptr @lib_counter
  %c1 = add i64 %c, 1
  store i64 %c1, ptr @lib_counter
  %r = add i64 %a, %b
  ret i64 %r
}

define internal i64 @helper(i64 %x) {
entry:
  %r = add i64 %x, 1000
  ret i64 %r
}

define i64 @lib_helped(i64 %x) {
entry:
  %r = call i64 @helper(i64 %x)
  ret i64 %r
}
"#;

/// The program side: calls into the library, reads its counter directly and through a pointer stored
/// in its own data, calls through the library's function-pointer table, and has a `static` `helper`
/// of the same name as the library's, which it calls through a table of its own.
const APP: &str = r#"
@lib_counter = external global i64
@lib_table = external global [3 x ptr]
@app_state = global i64 5
@app_counter_ptr = global ptr @lib_counter
@app_ops = global [1 x ptr] [ptr @helper]

declare i64 @lib_add(i64, i64)
declare i64 @lib_helped(i64)

define internal i64 @helper(i64 %x) {
entry:
  %r = mul i64 %x, 3
  ret i64 %r
}

define i64 @run() {
entry:
  %a = call i64 @lib_add(i64 2, i64 3)
  %b = call i64 @lib_add(i64 %a, i64 10)
  %c = load i64, ptr @lib_counter
  %p = load ptr, ptr @app_counter_ptr
  %c2 = load i64, ptr %p
  %fslot = getelementptr [3 x ptr], ptr @lib_table, i64 0, i64 1
  %f = load ptr, ptr %fslot
  %d = call i64 %f(i64 100, i64 1)
  %cslot = getelementptr [3 x ptr], ptr @lib_table, i64 0, i64 0
  %cp = load ptr, ptr %cslot
  %c3 = load i64, ptr %cp
  %h = call i64 @helper(i64 7)
  %hl = call i64 @lib_helped(i64 4)
  %gslot = getelementptr [3 x ptr], ptr @lib_table, i64 0, i64 2
  %g = load ptr, ptr %gslot
  %e = call i64 %g(i64 5)
  %af = load ptr, ptr @app_ops
  %ae = call i64 %af(i64 11)
  %s = load i64, ptr @app_state
  %t1 = mul i64 %c, 100
  %t2 = mul i64 %c2, 1000
  %t3 = mul i64 %c3, 10000
  %t4 = mul i64 %h, 100000
  %t5 = mul i64 %s, 10000000
  %t6 = mul i64 %d, 100000000
  %t7 = mul i64 %e, 100000000000
  %t8 = mul i64 %ae, 1000000000000000
  %u1 = add i64 %b, %t1
  %u2 = add i64 %u1, %t2
  %u3 = add i64 %u2, %t3
  %u4 = add i64 %u3, %t4
  %u5 = add i64 %u4, %t5
  %u6 = add i64 %u5, %t6
  %u7 = add i64 %u6, %hl
  %u8 = add i64 %u7, %t7
  %u9 = add i64 %u8, %t8
  ret i64 %u9
}
"#;

/// `run`'s value: `b = 15`; the counter is 2 after two `lib_add`s, read directly (`c`) and through the
/// app's pointer (`c2`); 3 after the call through the table (`c3`, which reads it through the
/// library's own pointer); `d = 101`; the app's own `helper(7) = 21`; `lib_helped(4)` reaches the
/// library's `helper` (1004), and so does its table (`e = 1005`); `app_state = 5`; and the app's
/// table reaches its own `helper` (`ae = 33`).
const EXPECT: i64 = 15
    + 2 * 100
    + 2 * 1000
    + 3 * 10000
    + 21 * 100000
    + 5 * 10000000
    + 101 * 100000000
    + 1004
    + 1005 * 100000000000
    + 33 * 1000000000000000;

fn link_unit(src: &str) -> temen_ir::Module {
    let opts = temen_llvm::TranslateOptions {
        link_unit: true,
        ..Default::default()
    };
    temen_llvm::translate_ll_str_with_options(src, opts)
        .expect("translate link unit")
        .module
}

fn unit(module: temen_ir::Module) -> LinkUnit {
    LinkUnit {
        exports: module
            .exports
            .iter()
            .map(|e| (e.name.clone(), e.func))
            .collect(),
        data_exports: module.data_exports.clone(),
        module,
    }
}

/// Link `units`, enter at `entry`, and run it on the interpreter and the JIT (which must agree).
fn link_and_run(units: Vec<LinkUnit>, entry: &str) -> temen_run::Outcome {
    let linked = temen_ir::link_with_manifest(&units).expect("link");
    let idx = linked.resolve_export(entry).expect("entry export");
    let program = temen_ir::synth_manifest_start(linked, idx, false).expect("powerbox wrap");
    temen_run::instantiate(program)
        .expect("instantiate")
        .run_diff(&temen_run::RunConfig::default())
        .expect("run (interp == JIT)")
        .outcome
}

/// The #1746 regression: two LLVM-translated units link each other, in either order, so each unit
/// runs both at data base 0 and relocated above the other.
#[test]
fn two_translated_units_link_in_either_order() {
    for order in [[LIB, APP], [APP, LIB]] {
        let units = order.iter().map(|src| unit(link_unit(src))).collect();
        assert_eq!(
            link_and_run(units, "run"),
            temen_run::Outcome::Returned(vec![Value::I64(EXPECT)]),
            "first unit: {}",
            if order[0] == LIB { "library" } else { "app" }
        );
    }
}

/// A link unit exports its external-linkage functions and globals; a C `static` (and a private
/// string literal) stays inside the unit, so two units with a same-named `static` link.
#[test]
fn a_link_unit_exports_only_external_names() {
    let lib = link_unit(LIB);
    let funcs: Vec<&str> = lib.exports.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(funcs, ["lib_add", "lib_helped"]);
    let data: Vec<&str> = lib.data_exports.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(data, ["lib_counter", "lib_table"]);

    // The table's slots are link-form: a pointer to the unit's own counter, then the indices in the
    // unit of `lib_add` and of the `static` `helper` (#2194), which the linker shifts with the unit's
    // functions.
    assert_eq!(lib.data_ptrs.len(), 1);
    assert!(matches!(
        lib.data_ptrs[0].target,
        temen_ir::DataPtrTarget::SelfOff(_)
    ));
    assert!(lib.data_funcrefs.is_empty(), "{:?}", lib.data_funcrefs);
    let targets = temen_ir::data_funcref_targets(&lib);
    assert_eq!(targets.len(), 2, "{targets:?}");
    assert_eq!(targets[0], lib.resolve_export("lib_add"));
    assert!(
        targets[1].is_some_and(|f| !lib.exports.iter().any(|e| e.func == f)),
        "the static helper: {targets:?}"
    );

    // The app imports what it calls and reads, rather than failing on it.
    let app = link_unit(APP);
    let imports: Vec<&str> = app.imports.iter().map(|i| i.name.as_str()).collect();
    assert_eq!(imports, ["lib_add", "lib_helped"]);
    assert!(app.data_ptrs.iter().any(|p| matches!(
        &p.target,
        temen_ir::DataPtrTarget::Sym { name, .. } if name == "lib_counter"
    )));
}

/// Without the option, the same library keeps today's whole-module form: every defined function
/// exported, no data symbols, and its addresses baked (no link forms left for a linker to fill in).
/// The function pointers its table holds are recorded as funcref slots, as in any module whose data
/// holds a function index (#1830, #2790).
#[test]
fn without_the_option_a_unit_is_unchanged() {
    let lib = temen_llvm::translate_ll_str_with_options(LIB, Default::default())
        .expect("translate")
        .module;
    temen_verify::verify_module(&lib).expect("a whole module verifies");
    let funcs: Vec<&str> = lib.exports.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(funcs, ["lib_add", "helper", "lib_helped"]);
    assert!(
        lib.data_exports.is_empty() && lib.data_ptrs.is_empty() && lib.data_funcrefs.is_empty()
    );
    // `@lib_table`'s second and third entries are function indices; its first is a data address.
    let word = |at: u64| {
        let d = lib
            .data
            .iter()
            .find(|d| d.offset <= at && at + 4 <= d.offset + d.bytes.len() as u64)
            .expect("a slot lies in the data image");
        let i = (at - d.offset) as usize;
        u32::from_le_bytes(d.bytes[i..i + 4].try_into().unwrap())
    };
    let named: Vec<u32> = lib.data_funcref_slots.iter().map(|&at| word(at)).collect();
    let index = |name: &str| lib.resolve_export(name).expect("exported");
    assert_eq!(named, [index("lib_add"), index("helper")]);
}

/// A link unit reaches the powerbox like any unit: its `vm_page_size` import is bound when the
/// linked program is instantiated.
#[test]
fn a_link_unit_keeps_its_capability_imports() {
    const PAGES: &str = r#"
declare i64 @__vm_page_size()

define i64 @page_size() {
entry:
  %p = call i64 @__vm_page_size()
  ret i64 %p
}
"#;
    let outcome = link_and_run(vec![unit(link_unit(PAGES))], "page_size");
    let temen_run::Outcome::Returned(vals) = outcome else {
        panic!("page_size exited: {outcome:?}");
    };
    assert!(
        matches!(vals.as_slice(), [Value::I64(p)] if *p > 0),
        "the host page size: {vals:?}"
    );
}

/// Each refusal is a clean translate-time error, never a unit that runs misplaced.
#[test]
fn a_link_unit_refuses_what_it_cannot_relocate() {
    let refusal = |src: &str| match temen_llvm::translate_ll_str_with_options(
        src,
        temen_llvm::TranslateOptions {
            link_unit: true,
            ..Default::default()
        },
    ) {
        Ok(_) => panic!("translated:\n{src}"),
        Err(e) => format!("{e:?}"),
    };

    // An offset from a function's address in static data: a funcref slot holds an index.
    let e = refusal(
        r#"
@table = global [1 x ptr] [ptr getelementptr (i8, ptr @f, i64 1)]
define i64 @f() {
entry:
  ret i64 1
}
"#,
    );
    assert!(e.contains("arithmetic on the address of `@f`"), "{e}");

    // A program: a link unit is a library.
    let e = refusal(
        r#"
define i32 @main() {
entry:
  ret i32 0
}
"#,
    );
    assert!(e.contains("`main`"), "{e}");

    // An offset from the address of a function another unit defines: the linker resolves a name to
    // an index, nothing more.
    let e = refusal(
        r#"
declare i64 @elsewhere()
@table = global [1 x ptr] [ptr getelementptr (i8, ptr @elsewhere, i64 1)]
"#,
    );
    assert!(
        e.contains("arithmetic on the address of `@elsewhere`"),
        "{e}"
    );
}

/// A library with a function another unit takes the address of, and one that calls through a
/// pointer it is handed.
const APPLY_LIB: &str = r#"
define i64 @lib_add(i64 %a, i64 %b) {
entry:
  %r = add i64 %a, %b
  ret i64 %r
}

define i64 @lib_apply(ptr %f, i64 %a, i64 %b) {
entry:
  %r = call i64 %f(i64 %a, i64 %b)
  ret i64 %r
}
"#;

/// A unit that takes `@lib_add`'s address, which it does not define, in code (an argument to
/// `@lib_apply`) and in data (`@ops`), and calls through both.
const TAKER: &str = r#"
@ops = global [1 x ptr] [ptr @lib_add]

declare i64 @lib_add(i64, i64)
declare i64 @lib_apply(ptr, i64, i64)

define i64 @take() {
entry:
  %a = call i64 @lib_apply(ptr @lib_add, i64 40, i64 2)
  %f = load ptr, ptr @ops
  %b = call i64 %f(i64 1, i64 2)
  %s = mul i64 %a, 100
  %r = add i64 %s, %b
  ret i64 %r
}
"#;

/// **Another unit's function as a value** (#2203): code takes its address with `ref.sym`, data
/// holds it as a named `data.funcref`, and the linker resolves both as it resolves a call, in either
/// link order.
#[test]
fn a_link_unit_takes_the_address_of_another_units_function() {
    let taker = link_unit(TAKER);
    let in_code = taker.funcs.iter().any(|f| {
        f.iter_insts()
            .any(|i| matches!(*i, temen_ir::Inst::RefSym { name } if f.sym(name) == b"lib_add"))
    });
    assert!(in_code, "the argument is a `ref.sym`");
    assert_eq!(
        taker.data_funcrefs.len(),
        1,
        "the initializer is a named funcref"
    );
    assert_eq!(taker.data_funcrefs[0].name, "lib_add");
    for taker_first in [true, false] {
        let (taker, lib) = (unit(taker.clone()), unit(link_unit(APPLY_LIB)));
        let units = if taker_first {
            vec![taker, lib]
        } else {
            vec![lib, taker]
        };
        assert_eq!(
            link_and_run(units, "take"),
            temen_run::Outcome::Returned(vec![Value::I64(4203)]),
            "taker first: {taker_first}"
        );
    }
}

/// #2827 — identical-code folding must not change a unit's interface. rustc's
/// `-Zmerge-functions=aliases` turns `@service_disarm`, whose body matches `@home_disarm`'s, into an
/// alias of it, and `@chained` aliases that alias. Every external alias stays exported, at its
/// aliasee's index; a local one does not, as a local function does not.
const FOLDED_LIB: &str = r#"
define i64 @home_disarm(i64 %h) {
entry:
  %r = add i64 %h, 7
  ret i64 %r
}

@service_disarm = unnamed_addr alias i64 (i64), ptr @home_disarm
@chained = alias i64 (i64), ptr @service_disarm
@private_alias = internal alias i64 (i64), ptr @home_disarm
"#;

/// A program that reaches the library only through its folded names.
const FOLDED_APP: &str = r#"
declare i64 @service_disarm(i64)
declare i64 @chained(i64)

define i64 @run() {
entry:
  %a = call i64 @service_disarm(i64 1)
  %b = call i64 @chained(i64 10)
  %r = mul i64 %a, %b
  ret i64 %r
}
"#;

#[test]
fn a_link_unit_exports_a_function_folded_into_an_alias() {
    let lib = link_unit(FOLDED_LIB);
    let exports: Vec<(&str, u32)> = lib
        .exports
        .iter()
        .map(|e| (e.name.as_str(), e.func))
        .collect();
    let at = lib
        .resolve_export("home_disarm")
        .expect("the aliasee is exported");
    assert_eq!(
        exports,
        [("home_disarm", at), ("service_disarm", at), ("chained", at)],
        "every external alias at its aliasee's index, and no local one"
    );
    temen_verify::verify_module(&lib).expect("two names for one function verify");
    // A program that calls the folded names links against the unit, and reaches the one body.
    let units = vec![unit(lib), unit(link_unit(FOLDED_APP))];
    assert_eq!(
        link_and_run(units, "run"),
        temen_run::Outcome::Returned(vec![Value::I64(8 * 17)])
    );
}

/// `#3181`: `--link-unit` accepts an empty (or null-only) `@llvm.global_ctors` global, while
/// still refusing a link unit with an actual non-null static constructor.
#[test]
fn empty_global_ctors_link_unit_accepted_3181() {
    let empty_zero = r#"
@llvm.global_ctors = appending global [0 x { i32, ptr, ptr }] zeroinitializer

define i64 @add_one(i64 %x) {
entry:
  %r = add i64 %x, 1
  ret i64 %r
}
"#;
    let m = link_unit(empty_zero);
    temen_verify::verify_module(&m).expect("empty global_ctors link unit verifies");
    assert!(m.resolve_export("add_one").is_some());

    let null_slot = r#"
@llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr null, ptr null }]

define i64 @add_two(i64 %x) {
entry:
  %r = add i64 %x, 2
  ret i64 %r
}
"#;
    let m2 = link_unit(null_slot);
    temen_verify::verify_module(&m2).expect("null-only global_ctors link unit verifies");
    assert!(m2.resolve_export("add_two").is_some());

    let real_ctor = r#"
@llvm.global_ctors = appending global [1 x { i32, ptr, ptr }] [{ i32, ptr, ptr } { i32 65535, ptr @init, ptr null }]

define void @init() {
entry:
  ret void
}
"#;
    let err = temen_llvm::translate_ll_str_with_options(
        real_ctor,
        temen_llvm::TranslateOptions {
            link_unit: true,
            ..Default::default()
        },
    )
    .expect_err("non-empty global_ctors link unit must still be refused");
    assert!(
        format!("{err:?}").contains("static constructors"),
        "unexpected error: {err:?}"
    );
}

/// `#2882`: when a module calls both `localeconv()` and `__errno_location()`, the synthesized
/// helper indices and bodies must agree (previously the two were pushed in opposite order, so
/// `localeconv()` trapped and `__errno_location()` returned the locale struct pointer).
#[test]
fn errno_and_localeconv_helpers_do_not_swap_2882() {
    let ll = r#"
declare ptr @localeconv()
declare ptr @__errno_location()

define i64 @lc_decimal_point() {
entry:
  %p = call ptr @localeconv()
  %dp = load ptr, ptr %p
  %ch = load i8, ptr %dp
  %r = zext i8 %ch to i64
  ret i64 %r
}

define i64 @call_errno() {
entry:
  %p = call ptr @__errno_location()
  %i = ptrtoint ptr %p to i64
  ret i64 %i
}
"#;
    let t = temen_llvm::translate_ll_str(ll).expect("translate #2882 repro");
    temen_verify::verify_module(&t.module).expect("verify #2882 repro");

    let lc_idx = t
        .module
        .resolve_export("lc_decimal_point")
        .expect("lc_decimal_point export");
    let errno_idx = t
        .module
        .resolve_export("call_errno")
        .expect("call_errno export");

    let mut fuel = 100_000;
    let lc_out = temen_interp::run(
        &t.module,
        lc_idx,
        &[temen_ir::Value::I64(t.entry_sp as i64)],
        &mut fuel,
    )
    .expect("localeconv() must succeed, not call errno trap stub");
    assert_eq!(
        lc_out,
        vec![temen_ir::Value::I64(b'.' as i64)],
        "localeconv()->decimal_point[0] must be '.'"
    );

    let mut fuel2 = 100_000;
    let err_out = temen_interp::run(
        &t.module,
        errno_idx,
        &[temen_ir::Value::I64(t.entry_sp as i64)],
        &mut fuel2,
    );
    assert_eq!(
        err_out,
        Err(temen_interp::Trap::Unreachable),
        "__errno_location() must hit its trap stub, not localeconv"
    );
}

/// `#2308`: a whole-module library (no `main`) given its entry by `synth_manifest_start` or
/// `synth_manifest_child_start` shifts every function index up by 1 when inserting `_start` at 0.
/// Both static function pointers in constant data (Rust `dyn Trait` vtables / C fn-ptr tables) and
/// `ptrtoint (ptr @f to i64)` constant expressions in code must shift alongside `call`/`ref.func`.
#[test]
fn whole_module_static_funcref_and_ptrtoint_shift_under_synth_manifest_start_2308() {
    let ll = r#"
%vtable_ty = type { ptr, ptr }
@VTABLE = constant %vtable_ty { ptr @other_sig, ptr @target_fn }

define i32 @other_sig(i32 %a, i32 %b, i32 %c) {
entry:
  %s = add i32 %a, %b
  %r = add i32 %s, %c
  ret i32 %r
}

define i64 @target_fn(i64 %x) {
entry:
  %r = add i64 %x, 100
  ret i64 %r
}

define i64 @entry_lib() {
entry:
  ; 1. Indirect call through static constant vtable (Rust dyn fmt::Write shape).
  %slot1 = getelementptr %vtable_ty, ptr @VTABLE, i64 0, i32 1
  %fp_data = load ptr, ptr %slot1
  %a = call i64 %fp_data(i64 20)

  ; 2. Function address materialized via constant-expression ptrtoint -> inttoptr -> indirect call.
  %fn_int = add i64 ptrtoint (ptr @target_fn to i64), 0
  %fp_code = inttoptr i64 %fn_int to ptr
  %b = call i64 %fp_code(i64 5)

  %sum = add i64 %a, %b
  ret i64 %sum
}
"#;
    let t = temen_llvm::translate_ll_str(ll).expect("translate #2308 library");
    temen_verify::verify_module(&t.module).expect("verify translated library");
    assert_eq!(
        t.module.data_funcref_slots.len(),
        2,
        "whole-module library must record both static funcref slots"
    );
    let entry_idx = t
        .module
        .resolve_export("entry_lib")
        .expect("entry_lib export");

    // 1. synth_manifest_start inserts `_start` at index 0, shifting every func index by +1.
    let m_root = temen_ir::synth_manifest_start(t.module.clone(), entry_idx, false)
        .expect("synth_manifest_start");
    temen_verify::verify_module(&m_root).expect("verify synth_manifest_start output");
    for engine in [temen_run::Backend::Bytecode, temen_run::Backend::Jit] {
        let out = temen_run::instantiate(m_root.clone())
            .and_then(|i| i.run(engine, &temen_run::RunConfig::default()))
            .unwrap_or_else(|e| panic!("{engine:?} synth_manifest_start: {e}"));
        assert_eq!(
            out.outcome,
            temen_run::Outcome::Returned(vec![Value::I64(225)]),
            "{engine:?}: vtable call (120) + ptrtoint call (105) must equal 225"
        );
    }

    // 2. synth_manifest_child_start shifts the same way for §14 child images (entry takes 1 i64 starter).
    let m_child = temen_ir::synth_manifest_child_start(t.module, entry_idx, false)
        .expect("synth_manifest_child_start");
    temen_verify::verify_module(&m_child).expect("verify synth_manifest_child_start output");
    let mut child_fuel = 100_000;
    assert_eq!(
        temen_interp::run(&m_child, 0, &[Value::I64(0)], &mut child_fuel),
        Ok(vec![Value::I64(225)]),
        "OpOracle: child-start vtable + ptrtoint calls must equal 225"
    );
    let bc_child = temen_runtime::compile_bytecode(&m_child).expect("compile child bytecode");
    let out_bc = temen_runtime::run(bc_child, 0, &[0], temen_runtime::RunConfig::default());
    assert_eq!(
        out_bc.exit,
        temen_kernel::ContextExit::Returned(vec![225]),
        "Bytecode: child-start vtable + ptrtoint calls must equal 225"
    );
    let out_clif =
        temen_runtime::run_cranelift(&m_child, 0, &[0], temen_runtime::RunConfig::default())
            .expect("run child cranelift");
    assert_eq!(
        out_clif.exit,
        temen_kernel::ContextExit::Returned(vec![225]),
        "Cranelift: child-start vtable + ptrtoint calls must equal 225"
    );
}
