//! Cross-module linking tests (NIM.md W2 — the linker). A real program is many modules; nimony emits
//! one Leng file per module and references a proc `P.` *defined* in module `stem` from *other*
//! modules as `P.<stem>`. `temen_leng::link_units` translates each module's procs, exports them under
//! those global names, and resolves every unit's cross-module calls (named imports) against the
//! exports via `temen_ir::link` — one merged, import-free temen module. Both engines, §9 parity.

use temen_interp::Value;
use temen_leng::LengModule;

/// Run func `idx` of a linked module on both engines; assert agreement; return the i64 result.
fn run(m: &temen_ir::Module, idx: u32, args: &[i64]) -> i64 {
    temen_verify::verify_module(m).unwrap_or_else(|e| panic!("verify: {e:?}"));
    let ivals: Vec<Value> = args.iter().map(|&n| Value::I64(n)).collect();
    let mut fuel = u64::MAX;
    let interp = temen_interp::run(m, idx, &ivals, &mut fuel).expect("interp");
    let n = match interp.as_slice() {
        [Value::I64(n)] => *n,
        o => panic!("expected i64, got {o:?}"),
    };
    let jit = match temen_jit::compile_and_run(m, idx, args).expect("jit") {
        temen_jit::JitOutcome::Returned(v) => v,
        o => panic!("jit: {o:?}"),
    };
    assert_eq!(jit.as_slice(), &[n], "§9 interp/JIT parity");
    n
}

/// Like [`run`], but pre-seed an i64 at `off` in the window first (both engines, parity).
fn run_with_seed(m: &temen_ir::Module, idx: u32, args: &[i64], off: usize, val: i64) -> i64 {
    temen_verify::verify_module(m).unwrap_or_else(|e| panic!("verify: {e:?}"));
    // #1094: the NULL guard is unconditional, so seeds must clear `[0, POWERBOX_NULL_GUARD)`.
    let mut seed = vec![0u8; 20480];
    seed[off..off + 8].copy_from_slice(&val.to_le_bytes());
    let ivals: Vec<Value> = args.iter().map(|&n| Value::I64(n)).collect();
    let mut fuel = u64::MAX;
    let (ir, _) = temen_interp::run_capture(m, idx, &ivals, &mut fuel, &seed);
    let n = match ir.expect("interp").as_slice() {
        [Value::I64(n)] => *n,
        o => panic!("expected i64, got {o:?}"),
    };
    let (jout, _) = temen_jit::compile_and_run_capture(m, idx, args, &seed).expect("jit");
    let jit = match jout {
        temen_jit::JitOutcome::Returned(v) => v,
        o => panic!("jit: {o:?}"),
    };
    assert_eq!(jit.as_slice(), &[n], "§9 interp/JIT parity");
    n
}

/// Real nimony: `moda` imports `pkg/modb` and calls `helper`. `hexer` emits `moda`'s call as
/// `helper.0.<modb-stem>`; `modb` defines `helper.0.` locally. Linking the two translated modules
/// resolves the cross-module call to compiled Nim, and `useit(5) = helper(5) + 1 = 16`.
#[test]
fn real_two_module_program() {
    const MODA: &str = include_str!("fixtures/real_moda.leng.nif");
    const MODB: &str = include_str!("fixtures/real_modb.leng.nif");
    // modb's file stem — the suffix moda's cross-module call to `helper` carries.
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "modywjwgs",
            src: MODA,
            names: &["useit.0."],
        },
        LengModule {
            stem: "modwru7vt1",
            src: MODB,
            names: &["helper.0."],
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    // useit is module A's first proc → func 0.
    assert_eq!(run(&linked, 0, &[5]), 16);
    assert_eq!(run(&linked, 0, &[10]), 31);
}

/// A transitive chain A → B → C across three (hand-written) modules: `top` calls `mid.<B>`, `mid`
/// calls `leaf.<C>`. The linker composes them into one module; `top(n) = leaf(n)*2 + 10 + 1`.
#[test]
fn transitive_three_module_chain() {
    let mod_a = "\
(stmts
 (proc :top.0. (params (param :n.0 . (i +64))) (i +64) .
  (stmts .
   (ret (add (i +64) (call mid.0.modb n.0) 1)))))";
    let mod_b = "\
(stmts
 (proc :mid.0. (params (param :n.0 . (i +64))) (i +64) .
  (stmts .
   (ret (add (i +64) (call leaf.0.modc n.0) 10)))))";
    let mod_c = "\
(stmts
 (proc :leaf.0. (params (param :n.0 . (i +64))) (i +64) .
  (stmts .
   (ret (mul (i +64) n.0 2)))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "moda",
            src: mod_a,
            names: &["top.0."],
        },
        LengModule {
            stem: "modb",
            src: mod_b,
            names: &["mid.0."],
        },
        LengModule {
            stem: "modc",
            src: mod_c,
            names: &["leaf.0."],
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    // top(n) = (leaf(n)*... ) : leaf(n)=2n; mid=2n+10; top=2n+11.
    assert_eq!(run(&linked, 0, &[4]), 19, "2*4 + 10 + 1");
    assert_eq!(run(&linked, 0, &[0]), 11);
}

#[test]
fn per_module_globals_relocate_without_aliasing() {
    // Each module has its own non-zero global; linking must place them in disjoint window regions so
    // each proc reads its *own*. In link-unit mode globals are addressed via `data.self`, which the
    // linker relocates — an absolute-offset unit would silently alias (both at offset 16 → one wins).
    let mod_a = "\
(stmts
 (gvar :g.0. . (i +64) 5)
 (proc :readG.0. . (i +64) . (stmts . (ret g.0.))))";
    let mod_b = "\
(stmts
 (gvar :h.0. . (i +64) 7)
 (proc :readH.0. . (i +64) . (stmts . (ret h.0.))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "moda",
            src: mod_a,
            names: &["readG.0."],
        },
        LengModule {
            stem: "modb",
            src: mod_b,
            names: &["readH.0."],
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    assert_eq!(run(&linked, 0, &[]), 5, "module A reads its own g");
    assert_eq!(
        run(&linked, 1, &[]),
        7,
        "module B reads its own h (not A's g)"
    );
}

#[test]
fn cross_module_global_read_write() {
    // Module `w`'s proc reads and writes a `gvar` `g` *defined in module `s`*. The reference is a
    // `data.sym` the linker binds to `s`'s exported global — write-then-read-back through that
    // symbol must reach `s`'s storage, so `rw(v) = v`.
    let mod_s = "\
(stmts
 (gvar :g.0. . (i +64) 0))";
    let mod_w = "\
(stmts
 (proc :rw.0. (params (param :v.0 . (i +64))) (i +64) .
  (stmts .
   (asgn g.0.mods v.0)
   (ret g.0.mods))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "modw",
            src: mod_w,
            names: &["rw.0."],
        },
        LengModule {
            stem: "mods",
            src: mod_s,
            names: &[], // data-only unit: it just defines (and exports) `g`
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    assert_eq!(run(&linked, 0, &[42]), 42, "write then read the external g");
    assert_eq!(run(&linked, 0, &[-5]), -5);
}

/// A **cross-module scalar-int `const`** reference. Module `w` reads a `const` `REPL` defined in
/// module `c` (`REPL.0.<c-stem>`, the shape `fastRuneAt`'s template expansion plants a reference to
/// `unicode`'s private `replRune` in every consumer — the editdistance std-sweep gap, #760). A scalar
/// `const` is inlined at use and never exported as data, so before the linker pooled consts this
/// reference fell through to an unresolved `data.sym` and failed the link. Pooled, the reference
/// inlines the same value the defining unit does: `useit() = REPL + 1 = 65534`.
#[test]
fn cross_module_scalar_const_inlines() {
    let mod_c = "\
(stmts
 (const :REPL.0. . (i +32) (suf 65533 \"i32\"))
 (proc :own.0. . (i +64) . (stmts . (ret REPL.0.))))";
    let mod_w = "\
(stmts
 (proc :useit.0. . (i +64) .
  (stmts .
   (ret (add (i +64) REPL.0.modc 1)))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "modw",
            src: mod_w,
            names: &["useit.0."],
        },
        LengModule {
            stem: "modc",
            src: mod_c,
            names: &["own.0."],
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    // `useit` is module w's only proc → func 0; the defining unit's own `own` inlines it too.
    assert_eq!(
        run(&linked, 0, &[]),
        65534,
        "cross-module const REPL(65533) + 1"
    );
    assert_eq!(
        run(&linked, 1, &[]),
        65533,
        "defining unit inlines its own const"
    );
}

/// Real nimony: `moda`'s `bump` reads and writes `store.counter` across the module boundary — hexer
/// emits the reference as `counter.0.<store-stem>`. `store` defines `counter.0.` and exports it as a
/// data symbol; the linker binds `moda`'s `data.sym` to it. `bump()` increments 0 → 1.
#[test]
fn real_cross_module_global() {
    const MODA: &str = include_str!("fixtures/real_gref_moda.leng.nif");
    const STORE: &str = include_str!("fixtures/real_gref_store.leng.nif");
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "modywjwgs",
            src: MODA,
            names: &["bump.0."],
        },
        LengModule {
            stem: "sto0vp1px",
            src: STORE,
            names: &[],
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    assert_eq!(run(&linked, 0, &[]), 1, "bump(): counter 0 -> 1");
}

#[test]
fn cross_module_value_type_resolves() {
    // Module `u` declares a local of type `Pair.0.modp` — *defined in module `p`*. Unlike proc/data
    // symbols (resolved at link time), an aggregate type's layout is needed at *translate* time
    // (field offsets are baked into loads/stores), so `link_units` pools every unit's type defs
    // under their stem-suffixed global names before translating any. mk(v) = p.x + p.y = v + 7.
    let mod_p = "\
(stmts
 (type :Pair.0. . (object . (fld :x.0 . (i +64)) (fld :y.0 . (i +64)))))";
    let mod_u = "\
(stmts
 (proc :mk.0. (params (param :v.0 . (i +64))) (i +64) .
  (stmts .
   (var :p.0 . Pair.0.modp (oconstr Pair.0.modp (kv x.0 v.0) (kv y.0 7)))
   (ret (add (i +64) (dot p.0 x.0 0) (dot p.0 y.0 0))))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "modu",
            src: mod_u,
            names: &["mk.0."],
        },
        LengModule {
            stem: "modp",
            src: mod_p,
            names: &[], // type-only unit: it just defines `Pair`
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    // mk is frame-needing (aggregate local): ($sp, v) -> i64.
    assert_eq!(run(&linked, 0, &[20480, 35]), 42, "p.x + p.y = 35 + 7");
    // Compiled *standalone*, the same unit fail-closes — the external layout exists only across
    // the link. No silent scalar-guess for a value of an unknown aggregate type.
    assert!(
        temen_leng::compile_object(&LengModule {
            stem: "modu",
            src: mod_u,
            names: &["mk.0."],
        })
        .is_err(),
        "standalone object with an external value type must fail closed"
    );
}

#[test]
fn cross_module_pointer_field_pointee_resolves() {
    // A field typed `ptr Inner`, where `Inner` is defined in the *same* unit as the record. The pooled
    // export must stem-suffix the **pointee** name too (`Ptr(Agg("Inner.0.<stem>"))`), not just
    // top-level aggregate fields — else the importing unit can't resolve `Inner` and a `dot` through
    // the loaded pointer fail-closes with `dot on a non-object`. This is exactly what an RTTI vtable
    // walk needs — `obj.vt : ptr Rtti`, then `.mt` on the `Rtti` behind it — the shape `std/json`'s
    // method dispatch hits (#760). `readThrough` chases `Rec.p → Inner.val`.
    let mod_defs = "\
(stmts
 (type :Inner.0. . (object . (fld :val.0 . (i +64))))
 (type :Rec.0. . (object . (fld :p.0 . (ptr Inner.0.)))))";
    let mod_use = "\
(stmts
 (proc :readThrough.0. (params (param :r.0 . (ptr Rec.0.moddefs))) (i +64) .
  (stmts .
   (ret (dot (deref (dot (deref r.0) p.0 0)) val.0 0)))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "moduse",
            src: mod_use,
            names: &["readThrough.0."],
        },
        LengModule {
            stem: "moddefs",
            src: mod_defs,
            names: &[], // type-only unit: defines `Inner` and `Rec`
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    temen_verify::verify_module(&linked).unwrap();
    // Rec at 16896 with p → Inner at 16640; Inner.val = 42. readThrough(&Rec) chases both pointers.
    // (Both addresses are raised +16384 above the unconditional NULL guard, #1094.)
    let mut seed = vec![0u8; 20480];
    seed[16896..16904].copy_from_slice(&16640i64.to_le_bytes()); // Rec.p = &Inner
    seed[16640..16648].copy_from_slice(&42i64.to_le_bytes()); // Inner.val
    let mut fuel = u64::MAX;
    let (ir, _) = temen_interp::run_capture(&linked, 0, &[Value::I64(16896)], &mut fuel, &seed);
    assert_eq!(ir.expect("interp").as_slice(), &[Value::I64(42)]);
    let (jout, _) = temen_jit::compile_and_run_capture(&linked, 0, &[16896], &seed).expect("jit");
    match jout {
        temen_jit::JitOutcome::Returned(v) => assert_eq!(v, vec![42], "§9 parity"),
        o => panic!("jit: {o:?}"),
    }
}

#[test]
fn cross_module_inheritance_inlines_base() {
    // `Circle = object of Shape`, and `Shape` (itself `object of RootObj`) is defined in *another*
    // unit. A derived object inlines its base's fields at the front (after the RTTI vtable header),
    // so `Circle` must carry `Shape`'s `area` — even though `Shape` is cross-module. Type layouts are
    // baked at translate time, and a single per-module export can't see a sibling's base, so the
    // derived unit used to export a lossy layout with only the synthetic vtable slot; the linker now
    // pools types to a fixpoint (each round re-exports with the prior pool visible), fully inlining a
    // cross-module inheritance chain of any depth. This is the shape `std/json` hits — `JsonParser =
    // object of BaseLexer`, base in a sibling module (#859). mk(v) builds a Circle {vt@0, area@8,
    // r@16} and sums the inherited base field and its own: area + r = (v) + 7.
    let mod_base = "\
(stmts
 (type :Shape.0. . (object RootObj.0.sysv (fld :area.0 . (i +64)))))";
    let mod_derived = "\
(stmts
 (type :Circle.0. . (object Shape.0.modbase (fld :r.0 . (i +64))))
 (proc :mk.0. (params (param :v.0 . (i +64))) (i +64) .
  (stmts .
   (var :c.0 . Circle.0. (oconstr Circle.0. (kv area.0 v.0) (kv r.0 7)))
   (ret (add (i +64) (dot c.0 area.0 1) (dot c.0 r.0 0))))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "modderived",
            src: mod_derived,
            names: &["mk.0."],
        },
        LengModule {
            stem: "modbase",
            src: mod_base,
            names: &[], // type-only unit: it just defines the base `Shape`
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    // mk is frame-needing (aggregate local): ($sp, v) -> i64.
    assert_eq!(
        run(&linked, 0, &[20480, 35]),
        42,
        "inherited area(35) + own r(7)"
    );
}

#[test]
fn nested_cross_module_types_resolve() {
    // `Outer.0.modp` embeds `Inner.0.` *by value*. The pooled export rewrites the field's type
    // name to its suffixed form (`Inner.0.modp`), so the importing unit resolves the nested layout
    // too: get(v) = pre + in.b = 9 + v.
    let mod_p = "\
(stmts
 (type :Inner.0. . (object . (fld :a.0 . (i +64)) (fld :b.0 . (i +64))))
 (type :Outer.0. . (object . (fld :pre.0 . (i +64)) (fld :in.0 . Inner.0.))))";
    let mod_u = "\
(stmts
 (proc :get.0. (params (param :v.0 . (i +64))) (i +64) .
  (stmts .
   (var :o.0 . Outer.0.modp .)
   (asgn (dot (dot o.0 in.0 0) b.0 0) v.0)
   (asgn (dot o.0 pre.0 0) 9)
   (ret (add (i +64) (dot o.0 pre.0 0) (dot (dot o.0 in.0 0) b.0 0))))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "modu",
            src: mod_u,
            names: &["get.0."],
        },
        LengModule {
            stem: "modp",
            src: mod_p,
            names: &[],
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    assert_eq!(
        run(&linked, 0, &[20480, 33]),
        42,
        "9 + 33 through the nested field"
    );
}

/// **#1593 — the type-pooling fixpoint has to run until the *offsets* stop moving.** A three-unit
/// nesting chain `Outer -> Middle -> Inner`, each link in a different unit, is the shortest shape
/// that catches a fixpoint which stops one round early.
///
/// Each round resolves one more level: round 1 lays `Inner` correctly and sizes `Middle`'s and
/// `Outer`'s cross-module aggregate fields as the 8-byte scalar placeholder; round 2 fixes `Middle`
/// but still uses round 1's `Middle` inside `Outer`. The old convergence signal was the **summed
/// field count**, which round 2 leaves unchanged — no field is added, only a size corrected — so the
/// loop stopped there and froze an `Outer` whose `m` field still claimed 8 bytes while `Middle`
/// really needs 24. `y` then landed *inside* `m`, and writing one scribbled over the other.
///
/// With the stale table `Outer` is 24 bytes with `y` at +16, while `Middle` really needs 24 — so `y`
/// lands exactly on `m.x`. The proc writes `m.i.b`, then `m.x`, then `y`, and returns `m.x` plus
/// `m.i.b`'s displacement from what it was set to: either overlap shows up, and a correct layout
/// returns the value passed in. This is what nifler2's `Parser { lex: Lexer; tok: Token; dest:
/// TokenBuf }` hit (#763) — three cross-module aggregate fields, all overlapping.
#[test]
fn three_deep_cross_module_nesting_lays_fields_out_disjointly() {
    let mod_c = "\
(stmts
 (type :Inner.0. . (object . (fld :a.0 . (i +64)) (fld :b.0 . (i +64)))))";
    let mod_b = "\
(stmts
 (type :Middle.0. . (object . (fld :i.0 . Inner.0.modc) (fld :x.0 . (i +64)))))";
    let mod_a = "\
(stmts
 (type :Outer.0. . (object . (fld :m.0 . Middle.0.modb) (fld :y.0 . (i +64)))))";
    let mod_u = "\
(stmts
 (proc :get.0. (params (param :v.0 . (i +64))) (i +64) .
  (stmts .
   (var :o.0 . Outer.0.moda .)
   (asgn (dot (dot (dot o.0 m.0 0) i.0 0) b.0 0) 11)
   (asgn (dot (dot o.0 m.0 0) x.0 0) v.0)
   (asgn (dot o.0 y.0 0) 7)
   (ret (add (i +64) (dot (dot o.0 m.0 0) x.0 0)
             (sub (i +64) (dot (dot (dot o.0 m.0 0) i.0 0) b.0 0) 11))))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "modu",
            src: mod_u,
            names: &["get.0."],
        },
        LengModule {
            stem: "moda",
            src: mod_a,
            names: &[],
        },
        LengModule {
            stem: "modb",
            src: mod_b,
            names: &[],
        },
        LengModule {
            stem: "modc",
            src: mod_c,
            names: &[],
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    assert_eq!(
        run(&linked, 0, &[20480, 33]),
        33,
        "no field may overlap another — 7 here means the pooled `Outer` froze with `m` \
         sized from the round before `Middle` settled"
    );
}

#[test]
fn cross_module_sret_call_with_oconstr_arg() {
    // Regression (#760): an aggregate **rvalue** — an `(oconstr …)` literal — passed to a
    // cross-module **aggregate-returning** call. `caller` does `r = id((oconstr Pair 5 7))`; because
    // `r` is an aggregate, the call flows through the sret-import path (`call_import_sret`), whose
    // argument is the oconstr. That path handled aggregate *lvalues* (a var, by address) but not
    // aggregate *rvalues* — the oconstr fell through to `expr` and failed closed ("expression
    // `oconstr`"). It now constructs the literal into a temp and passes it by address, like every
    // other aggregate arg (matching the non-sret `call_import`). This was the dominant gap when
    // sweeping real nimony output — a `string` literal argument to a returning call (`concat`, `&`,
    // `$`, `write`) hits it on nearly every program.
    let mod_p = "\
(stmts
 (type :Pair.0. . (object . (fld :x.0 . (i +64)) (fld :y.0 . (i +64))))
 (proc :id.0. (params (param :p.0 . Pair.0.)) Pair.0. .
  (stmts . (ret p.0))))";
    let mod_u = "\
(stmts
 (proc :caller.0. (params) (i +64) .
  (stmts .
   (var :r.0 . Pair.0.modp (call id.0.modp (oconstr Pair.0.modp (kv x.0 5) (kv y.0 7))))
   (ret (add (i +64) (dot r.0 x.0 0) (dot r.0 y.0 0))))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "modu",
            src: mod_u,
            names: &["caller.0."],
        },
        LengModule {
            stem: "modp",
            src: mod_p,
            names: &["id.0."],
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    // caller() = id((5,7)).x + .y = 12, on both engines (`run` asserts §9 parity).
    assert_eq!(run(&linked, 0, &[20480]), 12, "id((5,7)).x + .y");
}

#[test]
fn cross_module_aggregate_global_materializes() {
    // A **module-level aggregate global** whose constructor type is defined in a *sibling* module
    // (`var g = Pair(x: 9, y: 7)` where `Pair` lives in module `p`) — exactly nimony's `var s =
    // "…"`, where `string` is defined in `system`. The linker's funcref/frame **pre-scans**
    // (`export_globals`/`proc_frame_nodes`) run `collect_globals` on a fresh,
    // import-less translator just to enumerate funcref/thread-var globals; with no pooled sibling
    // types they can't fold this `oconstr` and previously **fail-closed there**, aborting the whole
    // link for *every* program with a module-level cross-module aggregate `var`. The pre-scans now
    // run `scan_lenient` and reserve a placeholder; the real translation pass (sibling types pooled)
    // materializes the true bytes — proven by reading `g.x` back as 9 (not a zeroed placeholder).
    let mod_p = "\
(stmts
 (type :Pair.0. . (object . (fld :x.0 . (i +64)) (fld :y.0 . (i +64)))))";
    let mod_u = "\
(stmts
 (gvar :g.0. . Pair.0.modp (oconstr Pair.0.modp (kv x.0 9) (kv y.0 7)))
 (proc :readG.0. . (i +64) . (stmts . (ret (dot g.0. x.0 0)))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "modu",
            src: mod_u,
            names: &["readG.0."],
        },
        LengModule {
            stem: "modp",
            src: mod_p,
            names: &[],
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    assert_eq!(
        run(&linked, 0, &[]),
        9,
        "cross-module aggregate global g.x materialized = 9"
    );
}

#[test]
fn cross_module_sret_call_in_argument_position() {
    // A **cross-module aggregate-returning call in argument position** — `readv(mk(n))`, where `mk`
    // (module b) returns `Obj` by sret. The callee's sret-ness is not visible from module a's call
    // site (an import's signature is derived from the args), so `call()` routed it to `call_import`
    // as a scalar call — missing the hidden `$sret` pointer — and the linked result failed to verify
    // (the arity mismatch this fixes). The linker now pools sret-ness (`export_sret_procs`), so a
    // caller materializes a result temp and passes it as `$sret`. go(5) = readv(mk(5)) = 5.
    let mod_b = "\
(stmts
 (type :Obj.0. . (object . (fld :v.0 . (i +64))))
 (proc :mk.0. (params (param :n.0 . (i +64))) Obj.0. .
  (stmts . (ret (oconstr Obj.0. (kv v.0 n.0))))))";
    let mod_a = "\
(stmts
 (proc :readv.0. (params (param :o.0 . Obj.0.modb)) (i +64) .
  (stmts . (ret (dot o.0 v.0 0))))
 (proc :go.0. (params (param :n.0 . (i +64))) (i +64) .
  (stmts . (ret (call readv.0. (call mk.0.modb n.0))))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "moda",
            src: mod_a,
            names: &["readv.0.", "go.0."],
        },
        LengModule {
            stem: "modb",
            src: mod_b,
            names: &["mk.0."],
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    // go is func 1 (readv=0, go=1); it is frame-needing (holds mk's result temp): ($sp, n).
    assert_eq!(run(&linked, 1, &[20480, 5]), 5, "readv(mk(5)).v = 5");
    assert_eq!(run(&linked, 1, &[20480, 42]), 42);
}

#[test]
fn cross_module_sret_and_frame_needing_call() {
    // The real func-91 shape: a cross-module callee that is **both sret and frame-needing** — `mk`
    // returns `Obj` by sret *and* holds an aggregate local (a frame). Its signature is
    // `($sp, $sret, n)`; `call_import_sret` must prepend `$sp` *before* the sret pointer (slot order
    // `[$sp] [$sret] [params]`), not just pass `($sret, n)`. Without it the linked call is one arg
    // short (the mismatch that blocked the real `$`(int)→string in the syncio init). go(9) = 9.
    let mod_b = "\
(stmts
 (type :Obj.0. . (object . (fld :v.0 . (i +64))))
 (proc :mk.0. (params (param :n.0 . (i +64))) Obj.0. .
  (stmts .
   (var :tmp.0 . Obj.0. (oconstr Obj.0. (kv v.0 n.0)))
   (ret tmp.0))))";
    let mod_a = "\
(stmts
 (proc :readv.0. (params (param :o.0 . Obj.0.modb)) (i +64) .
  (stmts . (ret (dot o.0 v.0 0))))
 (proc :go.0. (params (param :n.0 . (i +64))) (i +64) .
  (stmts . (ret (call readv.0. (call mk.0.modb n.0))))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "moda",
            src: mod_a,
            names: &["readv.0.", "go.0."],
        },
        LengModule {
            stem: "modb",
            src: mod_b,
            names: &["mk.0."],
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    assert_eq!(
        run(&linked, 1, &[20480, 9]),
        9,
        "readv(mk(9)).v = 9 (mk is sret + framed)"
    );
}

#[test]
fn cross_module_sret_call_discarded() {
    // A **cross-module aggregate-returning call in statement position** — `mk(n)` on its own, result
    // discarded (the func-15/func-91 shape from the real syncio init). It materializes a throwaway
    // result temp; the link verifies and runs without trapping. `go` then returns a plain value so
    // the run has something to check.
    let mod_b = "\
(stmts
 (type :Obj.0. . (object . (fld :v.0 . (i +64))))
 (proc :mk.0. (params (param :n.0 . (i +64))) Obj.0. .
  (stmts . (ret (oconstr Obj.0. (kv v.0 n.0))))))";
    let mod_a = "\
(stmts
 (proc :go.0. (params (param :n.0 . (i +64))) (i +64) .
  (stmts .
   (call mk.0.modb n.0)
   (ret n.0))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "moda",
            src: mod_a,
            names: &["go.0."],
        },
        LengModule {
            stem: "modb",
            src: mod_b,
            names: &["mk.0."],
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    assert_eq!(run(&linked, 0, &[20480, 7]), 7, "discarded mk, returns n");
}

#[test]
fn manifest_link_retains_unresolved_syscall_leaves() {
    // The W3 I/O seam (NIM.md §W3): a raw-syscall leaf (`write`/`read`/`_exit`, spelled by its nim
    // symbol) that **no unit provides** is *retained* as a manifest import for the host to bind at
    // instantiation (the POSIX personality / a host proc), instead of fail-closing the link. Here
    // `caller` calls an undefined `sysWrite.0.`; `link_whole_with_runtime_manifest` keeps it, while
    // the fail-closed `link_whole_units` rejects the very same program.
    const PROG: &str =
        "(stmts (proc :caller.0. . (i +64) . (stmts . (ret (call sysWrite.0. 1 2 3)))))";
    let unit = || temen_leng::WholeModule {
        stem: "prog",
        src: PROG,
    };
    let m = temen_leng::link_whole_with_runtime_manifest(&[unit()], vec![])
        .unwrap_or_else(|e| panic!("manifest link: {e}"));
    assert!(
        m.imports.iter().any(|i| i.name == "sysWrite.0."),
        "sysWrite retained as a manifest import: {:?}",
        m.imports.iter().map(|i| &i.name).collect::<Vec<_>>()
    );
    assert!(
        temen_leng::link_whole_units(&[unit()]).is_err(),
        "the fail-closed link must still reject an unresolved syscall leaf"
    );
}

/// Real nimony `greet(): string = "hello"` — the SSO literal — linked against a stand-in system
/// unit carrying the real `string` def under the real system stem. `string.0.sysvq0asl` resolves
/// from the *linked unit's* type def: no hand-supplied prelude (contrast `strings.rs`, which feeds
/// the same fixture through `translate_proc_with_types`). The ARC hooks `=wasMoved`/`=destroy`
/// bind to no-op stubs (an SSO literal owns no heap). greet writes its result through sret —
/// bytes = the packed literal, more = nil — identically on both engines.
#[test]
fn real_string_type_resolves_across_link() {
    const REAL: &str = include_str!("fixtures/real_string.leng.nif");
    let system_stub = "\
(stmts
 (type :string.0. . (object . (fld :bytes.0 . (u 64)) (fld :more.0 . (ptr (i +64)))))
 (proc :=wasMoved.2. (params (param :p.0 . (ptr (i +64)))) . . (stmts . (ret .)))
 (proc :=destroy.2. (params (param :s.0 . (ptr string.0.))) . . (stmts . (ret .))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "strmodx",
            src: REAL,
            names: &["greet.0."],
        },
        LengModule {
            stem: "sysvq0asl",
            src: system_stub,
            names: &["=wasMoved.2.", "=destroy.2."],
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    temen_verify::verify_module(&linked).unwrap_or_else(|e| panic!("verify: {e:?}"));
    // greet (func 0) is frame-needing and aggregate-returning: ($sp, $sret) -> ().
    // Both the frame $sp and the $sret buffer are raised +16384 above the NULL guard (#1094).
    let (sp, sret) = (17408i64, 16896usize);
    let seed = vec![0u8; 20480];
    let ivals = vec![Value::I64(sp), Value::I64(sret as i64)];
    let mut fuel = u64::MAX;
    let (ir, imem) = temen_interp::run_capture(&linked, 0, &ivals, &mut fuel, &seed);
    ir.expect("interp greet");
    let (_jout, jmem) = temen_jit::compile_and_run_capture(&linked, 0, &[sp, sret as i64], &seed)
        .expect("jit greet");
    let n = imem.len().min(jmem.len());
    assert_eq!(imem[..n], jmem[..n], "§9 interp/JIT window parity");
    let bytes = u64::from_le_bytes(imem[sret..sret + 8].try_into().unwrap());
    let more = u64::from_le_bytes(imem[sret + 8..sret + 16].try_into().unwrap());
    assert_eq!(bytes, 122511465736197, "the packed \"hello\" SSO word");
    assert_eq!(more, 0, "short string: `more` is nil");
}

#[test]
fn unresolved_cross_module_call_is_fail_closed() {
    // `top` calls `missing.0.modx`, which no linked unit exports → a clean link error.
    let mod_a = "\
(stmts
 (proc :top.0. . (i +64) . (stmts . (ret (call missing.0.modx)))))";
    match temen_leng::link_units(&[LengModule {
        stem: "moda",
        src: mod_a,
        names: &["top.0."],
    }]) {
        Err(temen_leng::LengError::Malformed(_)) => {}
        other => panic!("expected a fail-closed link error, got {other:?}"),
    }
}

#[test]
fn unresolved_cross_module_global_is_fail_closed() {
    // A `data.sym` for a global no unit exports → a clean link error, never a wrong address.
    let mod_w = "\
(stmts
 (proc :rd.0. . (i +64) . (stmts . (ret missing.0.nowhere))))";
    match temen_leng::link_units(&[LengModule {
        stem: "modw",
        src: mod_w,
        names: &["rd.0."],
    }]) {
        Err(temen_leng::LengError::Malformed(_)) => {}
        other => panic!("expected a fail-closed link error, got {other:?}"),
    }
}

/// A cross-module call **through a funcref global** — the funcref counterpart of
/// `cross_module_global_read_write`. Module `s` defines a `proctype` gvar `hook`, a handler `dbl`,
/// and a setter that stores `ref.func dbl` into `hook`; module `w` calls `hook.<s>(x)`. A funcref
/// gvar is a *data* symbol, not a proc, so the call must lower to a `data.sym` load + `call.dyn`
/// (using the pooled proctype signature), not a proc import. `drive` sets the hook, then dispatches
/// through it: `drive(x) = dbl(x) = 2x`.
#[test]
fn cross_module_funcref_global_call() {
    let mod_s = "\
(stmts
 (type :IntFn.0. . (proctype . (params (param :x.0 . (i +64))) (i +64) (pragmas (nimcall))))
 (gvar :hook.0. . IntFn.0.)
 (proc :dbl.0. (params (param :x.0 . (i +64))) (i +64) .
  (stmts . (ret (mul (i +64) x.0 2))))
 (proc :sethook.0. (params) . .
  (stmts . (asgn hook.0. dbl.0.))))";
    let mod_w = "\
(stmts
 (proc :drive.0. (params (param :x.0 . (i +64))) (i +64) .
  (stmts .
   (call sethook.0.mods)
   (ret (call hook.0.mods x.0)))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "modw",
            src: mod_w,
            names: &["drive.0."],
        },
        LengModule {
            stem: "mods",
            src: mod_s,
            names: &["sethook.0.", "dbl.0."],
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    // drive = module w's first proc → func 0. It makes an indirect call (through `hook`), so under
    // the funcref ABI it is frame-needing: a leading `$sp` (18432) precedes the visible arg.
    assert_eq!(
        run(&linked, 0, &[18432, 21]),
        42,
        "drive sets hook=dbl, calls hook(21)"
    );
    assert_eq!(run(&linked, 0, &[18432, -5]), -10);
}

/// A cross-module call to a **frame-needing proc**. Module `s`'s `count` takes `(addr i)` of a local,
/// so its emitted signature carries a leading `$sp`; module `w`'s `drive` calls `count.<s>(n)`. The
/// caller must hand down that `$sp` — but `call_import` derives an import's signature from the *args*
/// and can't see the hidden frame param, so the linker runs a **whole-program frame fixpoint**: it
/// pools every unit's own frame-needing procs and propagates transitively across module boundaries.
/// `count` is frame-needing on its own; `drive` becomes frame-needing because it calls `count`, so it
/// too gains an `$sp` (to have one to pass down). `drive(n) = count(n) = n`.
#[test]
fn cross_module_frame_needing_call() {
    let mod_s = "\
(stmts
 (proc :incp.0. (params (param :p.0 . (ptr (i +64)))) (void) .
  (stmts . (asgn (deref p.0) (add (i +64) (deref p.0) 1))))
 (proc :count.0. (params (param :n.0 . (i +64))) (i +64) .
  (stmts .
   (var :i.0 . (i +64) 0)
   (while (lt i.0 n.0) (stmts . (call incp.0. (addr i.0))))
   (ret i.0))))";
    let mod_w = "\
(stmts
 (proc :drive.0. (params (param :n.0 . (i +64))) (i +64) .
  (stmts . (ret (call count.0.mods n.0)))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "modw",
            src: mod_w,
            names: &["drive.0."],
        },
        LengModule {
            stem: "mods",
            src: mod_s,
            names: &["count.0.", "incp.0."],
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    // drive (func 0) is frame-needing via the fixpoint → its signature gained a leading `$sp`.
    assert_eq!(
        (linked.funcs[0].params.len(), linked.funcs[0].results.len()),
        (2, 1),
        "drive should be lowered as (sp, n) -> (i64)"
    );
    // Pass a window offset as drive's own frame `$sp`; it hands a fresh sub-frame to count.
    let sp = 24576;
    for n in [0, 1, 5, 50] {
        assert_eq!(
            run(&linked, 0, &[sp, n]),
            n,
            "drive({n}) = count({n}) = {n}"
        );
    }
}

/// A funcref global with a **static proc initializer** — `var hook = dbl` — materialized by the
/// linker. Module `s` declares `hook: IntFn` initialized to `dbl` and never assigns it at runtime;
/// module `w`'s `drive` calls through `hook`. A funcref gvar's initial value is a *function index*
/// the linker only knows once it assigns func bases, so `temen-leng` emits a `data.funcref` relocation
/// (the funcref twin of `data.ptr`) that `link` resolves into the gvar's data slot — the value
/// `ref.func dbl` would yield. Unlike `cross_module_funcref_global_call` (which stores the funcref at
/// runtime), nothing here writes `hook`, so `drive(n) = dbl(n) = 2n` proves the initializer was
/// materialized statically. This is what lets a real stdlib program's `oomHandler`/`gExitFlush`
/// funcref gvars work without the system `ini` (which never writes them).
#[test]
fn funcref_global_static_initializer() {
    let mod_s = "\
(stmts
 (type :IntFn.0. . (proctype . (params (param :x.0 . (i +64))) (i +64) (pragmas (nimcall))))
 (gvar :hook.0. . IntFn.0. dbl.0.)
 (proc :dbl.0. (params (param :x.0 . (i +64))) (i +64) .
  (stmts . (ret (mul (i +64) x.0 2)))))";
    let mod_w = "\
(stmts
 (proc :drive.0. (params (param :n.0 . (i +64))) (i +64) .
  (stmts . (ret (call hook.0.mods n.0)))))";
    let linked = temen_leng::link_units(&[
        LengModule {
            stem: "modw",
            src: mod_w,
            names: &["drive.0."],
        },
        LengModule {
            stem: "mods",
            src: mod_s,
            names: &["dbl.0."],
        },
    ])
    .unwrap_or_else(|e| panic!("link: {e}"));
    // No setter runs — `hook` holds `dbl`'s index purely from the materialized initializer.
    // `drive` makes an indirect call → frame-needing under the funcref ABI: leading `$sp` (18432).
    assert_eq!(
        run(&linked, 0, &[18432, 21]),
        42,
        "drive calls the materialized hook = dbl"
    );
    assert_eq!(run(&linked, 0, &[18432, -5]), -10);
}

#[test]
fn a_siblings_proc_taken_as_a_funcref() {
    // #760: unit `b` stores unit `a`'s proc into a dispatch record and calls through it. nimony
    // builds exactly this — `cps.nim` puts `coro_transform`'s `transformCoroutineDecl` into a
    // `trCoroutine` field — and it was the second construct standing between hexer and the pure
    // no-C path, as `Unresolved("transformCoroutineDecl.0.cor8uhndx")`.
    //
    // Two things have to be true at once. The *using* unit needs a value for a proc it has no func
    // index for (`Inst::RefFunc` takes an index immediate), and the *defining* unit has to give
    // that proc the funcref ABI's leading `$sp` — which it can only know from the whole-program
    // pool, since the use is in a sibling. Get either half wrong and this fails closed: an
    // unresolved symbol, or a call-arity mismatch at verify.
    let a = temen_leng::WholeModule {
        stem: "moda",
        src: "\
(stmts
 (proc :dbl.0. (params (param :x.0 . (i +64))) (i +64) .
  (stmts . (ret (mul (i +64) x.0 2)))))",
    };
    let b = temen_leng::WholeModule {
        stem: "modb",
        src: "\
(stmts
 (type :IntFn.0. . (proctype . (params (param :x.0 . (i +64))) (i +64) (pragmas (nimcall))))
 (type :Box.0. . (object . (fld :fn.0 . IntFn.0.) (fld :v.0 . (i +64))))
 (proc :useit.0. (params (param :bx.0 . (ptr Box.0.))) (i +64) .
  (stmts .
   (asgn (dot (deref bx.0) fn.0 0) dbl.0.moda)
   (ret (call (dot (deref bx.0) fn.0 0) (dot (deref bx.0) v.0 0))))))",
    };
    let m = temen_leng::link_whole_units(&[a, b]).unwrap_or_else(|e| panic!("link: {e}"));
    // Box at 16512: `fn`@0 is overwritten by the store, `v`@8 seeded to 21. The func index is
    // whichever slot the merge gave `useit`; find it by name rather than assuming an order.
    let idx = m
        .exports
        .iter()
        .find(|e| e.name == "useit.0.modb")
        .unwrap_or_else(|| {
            panic!(
                "useit exported: {:?}",
                m.exports.iter().map(|e| &e.name).collect::<Vec<_>>()
            )
        })
        .func;
    let bx = 16512usize;
    assert_eq!(
        run_with_seed(&m, idx, &[18432, bx as i64], bx + 8, 21),
        42,
        "dbl(21) called through a funcref to a sibling unit's proc"
    );
    // The sibling's proc is named in code (`ref.sym`, #2210), so no data holds a function index:
    // `b` has no hidden slot for the linker to write `dbl`'s index into.
    assert!(
        m.data_funcref_slots.is_empty(),
        "a function index in data: {:?}",
        m.data_funcref_slots
    );
}

#[test]
fn a_siblings_proc_bound_to_a_local() {
    // nimony 6ca46f17's hexer and driver: `sort(xs, cmpNames)` binds the comparator to a local,
    // `(var :cmp . T cmpNames.0.<sym>)`, whose type `T` is a proctype a *third* unit instantiated
    // (nimony keeps one instance of a generic proc type). The local's type is unknown here, so the
    // initializer is lowered as a plain value, and a sibling's proc name there must still be its
    // funcref, not a `data.sym` no unit exports (`Unresolved("cmpNames.0.symkyk35i1")`).
    let a = temen_leng::WholeModule {
        stem: "moda",
        src: "\
(stmts
 (proc :dbl.0. (params (param :x.0 . (i +64))) (i +64) .
  (stmts . (ret (mul (i +64) x.0 2)))))",
    };
    let b = temen_leng::WholeModule {
        stem: "modb",
        src: "\
(stmts
 (proc :useit.0. (params (param :v.0 . (i +64))) (i +64) .
  (stmts .
   (var :f.0 . IntFn.0.modc dbl.0.moda)
   (ret (call (cast (proctype . (params (param :x.0 . (i +64))) (i +64) (pragmas (nimcall))) f.0) v.0)))))",
    };
    let m = temen_leng::link_whole_units(&[a, b]).unwrap_or_else(|e| panic!("link: {e}"));
    let idx = m
        .exports
        .iter()
        .find(|e| e.name == "useit.0.modb")
        .expect("useit exported")
        .func;
    assert_eq!(
        run(&m, idx, &[18432, 21]),
        42,
        "dbl(21) called through a local bound to a sibling unit's proc"
    );
}

/// The func index the merge gave `name`.
fn func_named(m: &temen_ir::Module, name: &str) -> u32 {
    m.exports
        .iter()
        .find(|e| e.name == name)
        .unwrap_or_else(|| {
            panic!(
                "{name} exported: {:?}",
                m.exports.iter().map(|e| &e.name).collect::<Vec<_>>()
            )
        })
        .func
}

/// A unit defining `dbl(x) = 2x`, for the sibling-funcref tests below.
const DBL_UNIT: temen_leng::WholeModule = temen_leng::WholeModule {
    stem: "moda",
    src: "\
(stmts
 (proc :dbl.0. (params (param :x.0 . (i +64))) (i +64) .
  (stmts . (ret (mul (i +64) x.0 2)))))",
};

#[test]
fn a_const_vtable_names_a_siblings_proc() {
    // A closure iterator's coroutine has a vtable `const` whose `mt` table holds its own `=destroy`
    // and `system`'s `cancel`: a proc this unit defines beside a sibling's. leng recognized only the
    // first as a funcref, so the whole const fell back to a zeroed placeholder, and destroying the
    // iterator called through a null slot (an `IndirectCallType` trap).
    let b = temen_leng::WholeModule {
        stem: "modb",
        src: "\
(stmts
 (type :IntFn.0. . (proctype . (params (param :x.0 . (i +64))) (i +64) (pragmas (nimcall))))
 (type :Vtbl.0. . (object . (fld :n.0 . (i +64)) (fld :mt.0 . (flexarray (ptr (void))))))
 (const :vt.0. . Vtbl.0.
  (oconstr Vtbl.0. (kv n.0 2)
   (kv mt.0 (aconstr (flexarray (ptr (void))) (cast (ptr (void)) inc.0.) (cast (ptr (void)) dbl.0.moda)))))
 (proc :inc.0. (params (param :x.0 . (i +64))) (i +64) .
  (stmts . (ret (add (i +64) x.0 1))))
 (proc :useit.0. (params (param :i.0 . (i +64)) (param :v.0 . (i +64))) (i +64) .
  (stmts . (ret (call (cast IntFn.0. (pat (dot vt.0. mt.0 0) i.0)) v.0)))))",
    };
    let m = temen_leng::link_whole_units(&[DBL_UNIT, b]).unwrap_or_else(|e| panic!("link: {e}"));
    let useit = func_named(&m, "useit.0.modb");
    // `useit` makes an indirect call → frame-needing under the funcref ABI: leading `$sp` (18432).
    assert_eq!(
        run(&m, useit, &[18432, 0, 41]),
        42,
        "mt[0] is this unit's inc"
    );
    assert_eq!(
        run(&m, useit, &[18432, 1, 21]),
        42,
        "mt[1] is the sibling's dbl"
    );
}

#[test]
fn a_funcref_global_initialized_with_a_siblings_proc() {
    // `var hook: IntFn = dbl` with `dbl` in another unit. The relocation names `dbl` by its global
    // name, `dbl.0.moda`; suffixing that with this unit's stem as well left it unresolvable.
    let b = temen_leng::WholeModule {
        stem: "modb",
        src: "\
(stmts
 (type :IntFn.0. . (proctype . (params (param :x.0 . (i +64))) (i +64) (pragmas (nimcall))))
 (gvar :hook.0. . IntFn.0. dbl.0.moda)
 (proc :drive.0. (params (param :n.0 . (i +64))) (i +64) .
  (stmts . (ret (call hook.0. n.0)))))",
    };
    let m = temen_leng::link_whole_units(&[DBL_UNIT, b]).unwrap_or_else(|e| panic!("link: {e}"));
    let drive = func_named(&m, "drive.0.modb");
    assert_eq!(run(&m, drive, &[18432, 21]), 42);
}

#[test]
fn a_global_initialized_with_a_siblings_globals_address() {
    // `let q = addr p` with `p` in another unit: `q`'s slot is relocated to `p` at link, so a write
    // through `q` lands in the sibling's global.
    let a = temen_leng::WholeModule {
        stem: "moda",
        src: "\
(stmts
 (gvar :p.0. . (i +64) 40)
 (proc :getp.0. . (i +64) .
  (stmts . (ret p.0.))))",
    };
    let b = temen_leng::WholeModule {
        stem: "modb",
        src: "\
(stmts
 (gvar :q.0. . (ptr (i +64)) (addr p.0.moda))
 (proc :bump.0. . (i +64) .
  (stmts .
   (asgn (deref q.0.) (add (i +64) (deref q.0.) 2))
   (ret (call getp.0.moda)))))",
    };
    let m = temen_leng::link_whole_units(&[a, b]).unwrap_or_else(|e| panic!("link: {e}"));
    assert_eq!(run(&m, func_named(&m, "bump.0.modb"), &[]), 42);
}

#[test]
fn a_global_initialized_from_a_siblings_const_array_and_seq_2826() {
    // #2826 cross-module: Unit A defines a `const` array and a `const` seq (with an internal
    // relocation pointing to A's backing array); Unit B initializes module-level `gvar`s from A's
    // consts by name, mutates its own array copy, and verifies A's const is unaffected.
    let a = temen_leng::WholeModule {
        stem: "moda",
        src: "\
(stmts
 (type :Arr2.0. . (array (i +64) 2))
 (type :SeqInt.0. . (object . (fld :len.0 . (i +64)) (fld :data.0 . (ptr (i +64)))))
 (const :tbl.0. . Arr2.0. (aconstr Arr2.0. 95 7))
 (const :seq.0. . SeqInt.0.
  (oconstr SeqInt.0. (kv len.0 2) (kv data.0 (cast (ptr (i +64)) (addr tbl.0.)))))
 (proc :getA0.0. . (i +64) .
  (stmts . (ret (at tbl.0. 0)))))",
    };
    let b = temen_leng::WholeModule {
        stem: "modb",
        src: "\
(stmts
 (gvar :garr.0. . Arr2.0.moda tbl.0.moda)
 (gvar :gseq.0. . SeqInt.0.moda seq.0.moda)
 (proc :check.0. . (i +64) .
  (stmts .
   (asgn (at garr.0. 0) 100)
   (var :p.0 . (ptr (i +64)) (dot gseq.0. data.0 0))
   (ret (add (i +64)
    (add (i +64) (at garr.0. 0) (at garr.0. 1))
    (add (i +64) (call getA0.0.moda) (pat p.0 1)))))))",
    };
    let m = temen_leng::link_whole_units(&[a, b]).unwrap_or_else(|e| panic!("link: {e}"));
    // garr[0]=100, garr[1]=7, A's tbl[0]=95, gseq.data[1]=7 -> 209.
    assert_eq!(run(&m, func_named(&m, "check.0.modb"), &[]), 209);
}
