//! `temen-leng` — a **Leng-NIF → TEMEN-IR** translator (NIM.md Phase 2).
//!
//! Leng is nimony's C-like midlevel IR (`doc/leng-spec.md`): the seam its C/C++/LLVM/arkham
//! backends already consume, sitting just after hexer's lowering (ARC, exceptions, monomorph).
//! This is the **fourth Temen frontend**, alongside the chibicc C fork, `temen-wasm`, and `temen-llvm`.
//! Like them it is an untrusted producer (DESIGN.md §2a): the verifier re-checks every module it
//! emits, so a bug here is a clean error, never an escape.
//!
//! ## This crate ships **inside a sandbox guest**
//!
//! `temen-leng` is compiled into guests that run *on Temen*, over the LLVM on-ramp: `temen-link`
//! (`demos/temen_link`, the linker the self-hosted lane builds every run) and the translator asset
//! `temen-leng.temen` (`demos/leng_selfhost`). That on-ramp provides a deliberately tiny C bottom
//! edge — `read`/`write`/`mem*`/`malloc`/`free` and the `__vm_*` ops — and each builder's extern audit
//! **fails the build** on any other extern in the link closure. So this crate must not reach for
//! anything that pulls in libc: no `std::env` (a `getenv`), no `eprintln!`/`println!` (thread-local
//! stdio drags in `pthread_key_*`, `abort`, `__errno_location`). A `TEMEN_LENG_DUMP_LAYOUT` diagnostic
//! knob added here during #1593 tripped exactly that audit — the guest is not a place where an
//! environment exists to read.
//!
//! Diagnostics belong in the **callers** (`temen-run`, the tests), which are ordinary host binaries.
//!
//! ## Scope — a walking skeleton
//!
//! The frontend now lowers integers/floats, arithmetic, locals and direct/indirect calls, control
//! flow (`if`/`while`/`case`, `break`/`continue`, and the low-level `jmp`/`lab` jump family), memory
//! (`ptr`/`aptr`/`deref`/`addr` + window frames), aggregates (`object`/`array` with constructors,
//! copy, and sret return), enum/distinct/opaque named types (integer scalars), globals, and — falling
//! straight out of those — nimony's **exception ABI** (a `.raises` proc returns an `(ErrorCode,
//! result)` tuple by sret; `try`/`except` is an error-code check plus a `jmp` to a handler label).
//! `seq`/`string` are `{len, data*}` objects: their value layout and element access lower here, and
//! their stdlib operations (`add`/`[]`/`len`/`toOpenArray`) lower to **imports** — valid IR that runs
//! once those imports are bound to a real seq runtime (the W3 runtime edge). A module compiles to a
//! binary **`.temeno` link object** ([`compile_object`], exports in-band) that composes with other
//! producers' objects through the shared `temen_ir::link` — [`link_units`] does exactly that across
//! several nimony modules (NIM.md W2). `object of RootObj` **inheritance** lowers too: a derived object inlines its
//! base's layout after a leading vtable header, and the vtable pointer is stored but opaque (dynamic
//! dispatch fail-closes). What remains
//! outside the subset — `union`, `emit`, dynamic method dispatch, value-object exception payloads
//! (an object punned into the error tuple's scalar slot) — is a fail-closed [`LengError::Unsupported`],
//! never a silent mistranslation (the `temen-wasm`/`temen-llvm` `unsup(...)` discipline). (The
//! `jtrue`/`mflag`/`vflag` cfvar jump forms never reach us — hexer's `xelim` lowers them away before
//! the final IR.) Growing the frontend means adding grammar arms below, not rearchitecting.
//!
//! Like chibicc's `codegen_ir.c`, it emits **Temen text** and hands it to [`temen_text::parse_module`];
//! [`translate`] returns the parsed (but not-yet-verified) [`Module`].
//!
//! ```
//! let leng = "(stmts (proc :main.0 . (i +64) . (stmts . (ret (add (i +64) 3 (mul (i +64) 4 2))))))";
//! let m = temen_leng::translate(leng).unwrap();      // one func: () -> (i64) returning 11
//! assert_eq!(m.funcs.len(), 1);
//! ```

use temen_ir::{Export, Module, ValType};

mod dethash;
mod nif;
mod translate;

pub use nif::{nif_text, parse as parse_nif, Node};

/// A translation failure. `Unsupported` is the fail-closed catch-all for any Leng construct the
/// skeleton does not yet lower — the frontend never emits IR it cannot stand behind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LengError {
    /// The NIF text did not parse (unbalanced parens, unterminated string, …).
    Parse(String),
    /// A well-formed Leng construct the skeleton does not lower yet. Extend the translator.
    Unsupported(String),
    /// The Leng module violates the grammar the translator expects (e.g. a `proc` without a body
    /// where one is required, an arithmetic node with the wrong child count).
    Malformed(String),
}

impl std::fmt::Display for LengError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LengError::Parse(m) => write!(f, "leng parse error: {m}"),
            LengError::Unsupported(m) => write!(f, "leng: unsupported construct: {m}"),
            LengError::Malformed(m) => write!(f, "leng: malformed: {m}"),
        }
    }
}
impl std::error::Error for LengError {}

/// The translator's text parsed into a [`Module`], its dead block parameters pruned. The translator
/// threads every local through every block ("locals as block parameters"), so most of those
/// parameters are dead where they sit — 90% across nimony's own programs — and every engine would pay
/// for them: the interpreters copy them on each branch, and the JIT's register allocator went
/// superlinear on one lexer (#1831). [`temen_ir::prune_block_params`] drops them.
fn module_of(text: &str) -> Result<Module, LengError> {
    let mut m = temen_text::parse_module(text).map_err(|e| {
        LengError::Malformed(format!(
            "emitted IR failed to parse: {e:?}\n--- IR ---\n{text}"
        ))
    })?;
    temen_ir::prune_block_params(&mut m);
    // A constant an integer op reads is the op's immediate (#2585).
    m.fold_immediates();
    Ok(m)
}

/// Translate a Leng-NIF module to **Temen text**. The seam a caller can inspect/debug (the emitted
/// IR is human-readable and rides `temen_text::parse_module`).
pub fn translate_to_text(src: &str) -> Result<String, LengError> {
    let root = nif::parse(src).map_err(LengError::Parse)?;
    translate::Translator::new().module(&root)
}

/// Translate a Leng-NIF module to an TEMEN-IR [`Module`]. The module is **not** verified here —
/// callers run `temen_verify::verify_module` (the frontend is untrusted; DESIGN.md §2a).
pub fn translate(src: &str) -> Result<Module, LengError> {
    let text = translate_to_text(src)?;
    module_of(&text)
}

/// Translate a **single named proc** out of a full Leng module to Temen text — the "go deep" entry
/// for real nimony output, where the enclosing module still carries constructs the skeleton does
/// not lower (`gvar`/`type`/`if`/pointers). The named proc becomes func 0; any call it makes to a
/// proc *other than itself* fail-closes (only the target is emitted). `name` is the mangled Leng
/// symbol, e.g. `addTwo.0.`.
pub fn translate_proc_to_text(src: &str, name: &str) -> Result<String, LengError> {
    let root = nif::parse(src).map_err(LengError::Parse)?;
    translate::Translator::new().one_proc(&root, name)
}

/// Merge a fragment of external **type declarations** into a module before translation. `types` is
/// a `(stmts (type …)*)` fragment (e.g. the `string`/`LongString` defs from the compiled `system`
/// module, named with the global names the module references, like `string.0.sysvq0asl`); its type
/// defs are prepended so `collect_types` registers their layouts. This is the manual precursor to
/// automatic cross-module type resolution (NIM.md W2, Path A) — a module can't lower a value of an
/// external aggregate type (a string literal's `string`) without that type's layout.
fn merge_type_prelude(types: &str, src: &str) -> Result<Node, LengError> {
    let pre = nif::parse(types).map_err(LengError::Parse)?;
    let root = nif::parse(src).map_err(LengError::Parse)?;
    let mut merged = vec![Node::Atom("stmts".into())];
    for r in [pre, root] {
        if let Node::List(items) = r {
            merged.extend(items.into_iter().skip(1)); // drop the leading `stmts` atom
        }
    }
    Ok(Node::List(merged))
}

/// As [`translate_proc`], but with a fragment of external **type declarations** ([`merge_type_prelude`])
/// available — so a proc that constructs/returns a value of a type another module defines (a `string`
/// literal) can lower it. Returns the parsed (unverified) [`Module`].
pub fn translate_proc_with_types(src: &str, name: &str, types: &str) -> Result<Module, LengError> {
    let root = merge_type_prelude(types, src)?;
    let text = translate::Translator::new().one_proc(&root, name)?;
    module_of(&text)
}

/// As [`translate_proc_to_text`], returning the parsed (unverified) [`Module`].
pub fn translate_proc(src: &str, name: &str) -> Result<Module, LengError> {
    let text = translate_proc_to_text(src, name)?;
    module_of(&text)
}

/// Translate a **named subset** of a module's procs together — the multi-proc generalization of
/// [`translate_proc`], so a real caller→callee pair (e.g. an sret `mk` and its `mkSum` caller) lifts
/// out of a module whose other top-levels the skeleton can't lower yet. Procs are func-indexed in
/// `names` order. Returns the parsed (unverified) [`Module`].
pub fn translate_procs(src: &str, names: &[&str]) -> Result<Module, LengError> {
    let root = nif::parse(src).map_err(LengError::Parse)?;
    let text = translate::Translator::new().some_procs(&root, names)?;
    module_of(&text)
}

/// One nimony module in a multi-module link (NIM.md W2 — the linker). `src` is the module's `hexer`
/// Leng; `stem` is the file id that qualifies its symbols globally — a proc `P.` defined here is
/// referenced from *other* modules as `P.<stem>` (nimony's cross-module mangling); `names` are the
/// local proc names to translate out of it. This is the **selective** ("go deep") shape: it lifts a
/// caller→callee pair out of a module whose *other* top-levels the skeleton can't lower yet. To
/// compile a module in full — every proc, its `ini`/C-`main` scaffolding and all — use
/// [`WholeModule`]/[`link_whole_units`] (NIM.md W2, Path A).
pub struct LengModule<'a> {
    pub stem: &'a str,
    pub src: &'a str,
    pub names: &'a [&'a str],
}

/// One nimony module linked **in full** (NIM.md W2, Path A) — every proc it defines, together with
/// the module scaffolding nimony emits (`ini` module-initializer, C `main`, exportc gvars). This is
/// what a real compiled module (e.g. the `system` module) is: it contributes *all* its procs, and
/// each is exported under its global (stem-suffixed) name so other modules' cross-module calls
/// resolve. The whole-module counterpart of [`LengModule`], with no proc selection to make.
pub struct WholeModule<'a> {
    pub stem: &'a str,
    pub src: &'a str,
}

/// How much of a module to translate into its link object: a named subset, or the whole thing.
#[derive(Clone, Copy)]
enum Select<'a> {
    Names(&'a [&'a str]),
    Whole,
}

/// A unit of a link, parsed: a link parses each unit's NIF once, and every pass over the units reads
/// that tree (#2366).
struct Parsed<'a> {
    stem: &'a str,
    root: Node,
    sel: Select<'a>,
}

/// Parse each `(stem, src, sel)` ([`Parsed`]).
fn parse_units<'a>(
    units: impl IntoIterator<Item = (&'a str, &'a str, Select<'a>)>,
) -> Result<Vec<Parsed<'a>>, LengError> {
    units
        .into_iter()
        .map(|(stem, src, sel)| {
            let root = nif::parse(src).map_err(LengError::Parse)?;
            Ok(Parsed { stem, root, sel })
        })
        .collect()
}

/// Parse whole modules ([`parse_units`]).
fn parse_whole<'a>(units: &[WholeModule<'a>]) -> Result<Vec<Parsed<'a>>, LengError> {
    parse_units(units.iter().map(|u| (u.stem, u.src, Select::Whole)))
}

/// Translate one nimony module as a **relocatable link unit** and stamp its in-band export table.
/// Link-unit mode: globals via `data.self` (so `link` relocates each unit's data into a disjoint
/// window region — an absolute-offset unit would silently alias), and each proc exported under its
/// **global** (stem-suffixed) name, the form nimony's cross-module calls reference (`callee.<stem>`).
/// `sel` is the named subset or the whole module; `ext_types` are external aggregate layouts
/// (sibling units' pooled type defs) available while translating — see [`link_units`].
// The pooled cross-module inputs (types, funcrefs, frame procs, sret procs, TLS) are each a distinct
// list the linker threads in; grouping them into a struct would obscure more than it clarifies here.
#[allow(clippy::too_many_arguments)]
fn translate_object_module(
    stem: &str,
    root: &Node,
    sel: Select,
    ext_types: &translate::TypePool,
    ext_globals: &[(String, translate::TyDesc)],
    ext_frame_procs: &[String],
    ext_sret: &[(String, translate::TyDesc)],
    ext_proc_params: &[translate::ProcParamSig],
    ext_consts: &[(String, i64)],
    ext_const_aggs: &[(String, translate::ConstAggBlob)],
    c_global_defs: &[String],
    c_global_aliases: &[(String, String)],
    thread_locals: Option<&[(String, translate::TyDesc)]>,
    pooled_funcrefs: &crate::dethash::HashSet<String>,
) -> Result<Module, LengError> {
    let mut t = translate::Translator::new_for_link();
    t.import_types(ext_types);
    t.import_globals(ext_globals);
    t.import_proc_frames(ext_frame_procs);
    t.import_sret_procs(ext_sret);
    t.import_proc_params(ext_proc_params);
    t.import_consts(ext_consts);
    t.import_const_aggs(ext_const_aggs);
    t.import_c_global_defs(c_global_defs);
    t.import_c_global_aliases(c_global_aliases);
    // A program that can start a thread: `tvar`s are thread-locals, and these are the program's.
    if let Some(ext) = thread_locals {
        t.import_thread_locals(ext);
    }
    // Whole module → translate every proc, exporting the exact local names the translator emitted
    // in func order; a named subset → exactly those, in list order.
    // The whole-program funcref pool, adopted before any body is emitted: a proc *this* unit
    // defines must carry the funcref ABI's leading `$sp` when **any** unit funcrefs it, and only the
    // pool can say so. `module_with_names` runs `compute_funcref_targets` (the locally-visible uses)
    // first, so this widens that set rather than replacing it.
    t.import_funcref_targets(root, stem, pooled_funcrefs);
    let (text, export_names) = match sel {
        Select::Whole => t.module_with_names(root)?,
        Select::Names(names) => {
            let text = t.some_procs(root, names)?;
            (text, names.iter().map(|s| s.to_string()).collect())
        }
    };
    let mut module = module_of(&text)?;
    // Procs export in-band under their global (stem-suffixed) names; this unit's `gvar`s export as
    // cross-module data symbols so another unit's `data.sym` can bind to them.
    module.exports = export_names
        .iter()
        .enumerate()
        .map(|(i, local)| Export {
            name: format!("{local}{stem}"),
            func: i as u32,
        })
        .collect();
    module.data_exports = t.global_exports(stem);
    // Funcref gvars with a static proc initializer (`var oomHandler = continueAfterOutOfMem`) ride a
    // `data.funcref` reloc the linker resolves to the merged funcidx — the value the gvar holds.
    module.data_funcrefs = t.funcref_relocs(stem);
    // Also expose `exportc` symbols under their C names (the conventional entry points — the C
    // `main`, `cmdCount`, …), so a host / `temen-run --link` can bind to them by name (Path A).
    let (ec_procs, ec_data) = t.exportc_exports(root)?;
    module.exports.extend(ec_procs);
    module.data_exports.extend(ec_data);
    Ok(module)
}

/// Compile one nimony module to a binary **`.temeno` link object** (NIM.md W2, the object dialect) —
/// the narrow-waist artifact any linker consumer (`temen-run --link`, another frontend's build, a
/// cache) can take, the counterpart of `temen-llvm-translate -o out.temeno`. It's a relocatable link
/// unit: globals via `data.self`, cross-module callees as named imports, and its procs exported
/// **in-band** under their global names. Untrusted like any frontend output — the bytes pass the
/// hardened `decode_unit` firewall on the way back in, and the linked result is re-verified.
///
/// Compiled **standalone**, without sibling units: a value of an aggregate type *another* module
/// defines (a `string` literal's `string.0.<stem>`) fail-closes here, because its layout is needed
/// at translate time. [`link_units`] pools the linked units' type defs so those resolve.
pub fn compile_object(unit: &LengModule) -> Result<Vec<u8>, LengError> {
    let root = nif::parse(unit.src).map_err(LengError::Parse)?;
    Ok(temen_encode::encode_unit(&translate_object_module(
        unit.stem,
        &root,
        Select::Names(unit.names),
        &translate::TypePool::default(),
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        None,
        // A standalone object has no siblings, so no cross-unit funcref can exist to pool.
        &crate::dethash::HashSet::default(),
    )?))
}

/// Compile a nimony module **in full** to a binary `.temeno` link object (NIM.md W2, Path A) — every
/// proc plus its scaffolding, each exported under its global name. The whole-module counterpart of
/// [`compile_object`]; the same untrusted-producer discipline (the bytes re-enter through the
/// hardened `decode_unit` firewall, and the linked result is re-verified).
pub fn compile_whole_object(unit: &WholeModule) -> Result<Vec<u8>, LengError> {
    let root = nif::parse(unit.src).map_err(LengError::Parse)?;
    Ok(temen_encode::encode_unit(&translate_object_module(
        unit.stem,
        &root,
        Select::Whole,
        &translate::TypePool::default(),
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        None,
        // A standalone object has no siblings, so no cross-unit funcref can exist to pool.
        &crate::dethash::HashSet::default(),
    )?))
}

/// The shared link engine (NIM.md W2), *through the `.temeno` narrow waist*: each `(stem, src, sel)` is
/// compiled to a binary object, decoded back through the hardened `decode_unit` firewall, paired into
/// a [`temen_ir::LinkUnit`] from its in-band export tables (the same conversion `temen-run --link` does),
/// and statically linked into one temen-ir [`Module`]. Units keep the given order, so the first
/// module's first proc is func 0 (a natural entry). Not verified here (untrusted frontend — the
/// caller runs `temen_verify::verify_module` on the result).
///
/// **Cross-module type resolution**: proc and data symbols resolve at *link* time, but an aggregate
/// **type**'s layout is needed at *translate* time (field offsets are baked into loads/stores). So
/// before translating any unit, every unit's `(type …)` defs are pooled under their stem-suffixed
/// global names ([`translate::Translator::export_types_pooled`]) and made available to all — a module
/// constructing a `string.0.sysvq0asl` gets the system module's layout automatically, with no
/// hand-supplied prelude.
fn link_selected(units: &[Parsed]) -> Result<Module, LengError> {
    link_selected_with_extra(units, Vec::new(), false, false)
}

/// Build the **powerbox `_start` link unit** (function 0): a paramless entry that reads the
/// post-link data-stack base (`data.top`, which the linker resolves to `powerbox_entry_sp` and
/// reserves stack above), marshals the §3e args buffer into C `argv[]`/`envp[]` arrays, and
/// tail-calls the C-shaped `main($sp, argc, argv, envp)`, returning its `cint`. `main` is a
/// cross-unit symbol resolved at link (`call.import "main"` → a direct `call` once merged).
/// Injecting the entry **as a unit** (linked first, so it is function 0) — rather than
/// [`temen_ir::synth_manifest_start`]-prepending it after the link — is what keeps the program's
/// `data.funcref` initializers valid: the linker numbers `_start` first and bakes every funcref at
/// its final merged index in one pass, so nothing needs a post-hoc +1 shift (which the discarded
/// relocation metadata could no longer drive).
///
/// **argv (#763).** The entry used to pass `argc = 0` and point `argv`/`envp` at the fixed empty
/// vectors, so *no* nim program on this route could read its own command line: nimony's
/// `std/cmdline` reads the `cmdCount`/`cmdLine` globals that the generated `main` parks its
/// parameters in, so `paramCount()` came back `-1` and `paramStr(i)` came back `""` however the host
/// was invoked. Real tools are argv-driven — `nifler2 parse in.nim out.nif` does nothing without
/// one — so the entry now parses the buffer the host seeds at [`temen_ir::module_args_base`]
/// (`{argc:u32, envc:u32}` then the packed NUL-terminated strings, [`temen_ir::write_args_blob`]):
/// it walks the strings, writes a `char*` per entry (pointing *into* the buffer — no copy) plus the
/// required NULL terminator at the data-stack base, parks `envp[]` just above `argv[]`, and gives
/// `main` a frame 16-byte-aligned above both. This mirrors `temen-llvm`'s `synth_start_argv` and
/// chibicc's `needs_argv` entry — the C `char**` convention lives only in a frontend's `_start`; the
/// powerbox ABI itself delivers the neutral byte blob.
///
/// There is no second, no-args entry: a run that seeds nothing leaves the buffer zeroed, which reads
/// back as `argc = envc = 0` and produces one-entry NULL-terminated vectors — exactly the old
/// [`temen_ir::POWERBOX_EMPTY_ARGV`] behaviour, and the reason a null `argv`/`envp` must never be
/// passed (#1422: nim's `getEnvVarsC` dereferences `envp` before it can discover it is empty).
///
/// The guest heap bump-pointer words ([`temen_ir::POWERBOX_HEAP_BRK`]/[`POWERBOX_HEAP_TOP`]) are
/// **not** seeded here — this unit is built before the merged window size is known, and the heap
/// ceiling *is* that window top. [`seed_powerbox_heap`] bakes both words into the linked module's
/// data image (post-link, where the window is known); see it for the #1051/#1054/#1060 rationale.
fn synth_start_unit(entry: &str, seed_heap_runtime: bool) -> Result<temen_ir::LinkUnit, LengError> {
    let args = temen_ir::module_args_base();
    let strs = args + 8; // past `{argc:u32, envc:u32}`: the first packed string
                         // In a Stage 4 PIC link unit (#3294), the merged window size and final `data.top` are only
                         // known once `link_libraries` lays out all dynamically linked libraries, so `_start` seeds the
                         // scratch-page heap words from `data.top + POWERBOX_STACK_RESERVE` and `data.sym "__heap_base"`
                         // before entering `main` instead of baking them statically in `seed_powerbox_heap`.
    let heap_seed = if seed_heap_runtime {
        let heap_brk = temen_ir::POWERBOX_NULL_GUARD + temen_ir::POWERBOX_HEAP_BRK;
        let heap_top = temen_ir::POWERBOX_NULL_GUARD + temen_ir::POWERBOX_HEAP_TOP;
        let stack_reserve = temen_ir::POWERBOX_STACK_RESERVE;
        format!(
            "  v8 = i64.const {heap_brk}\n\
               v9 = data.top\n\
               v10 = i64.const {stack_reserve}\n\
               v11 = i64.add v9 v10\n\
               i64.store v8 v11\n\
               v12 = i64.const {heap_top}\n\
               v13 = data.sym \"{}\" 0\n\
               i64.store v12 v13\n",
            temen_ir::HEAP_BASE_SYM
        )
    } else {
        String::new()
    };
    // `argv[]` is built at the data-stack base (`data.top`) and `envp[]` directly above it; `main`'s
    // frame starts 16-byte-aligned above *both*, so its upward-growing frame never overwrites them.
    // The arrays cost `(argc + envc + 2) * 8` bytes out of the [`temen_ir::POWERBOX_STACK_RESERVE`]
    // the linker reserves above the entry SP — the same place chibicc's entry puts them.
    let text = format!(
        "import 0 \"{entry}\" (i64, i32, i64, i64) -> (i32)\n\
         func () -> (i32) {{\n\
         block 0 () {{\n\
         \x20 v0 = i64.const {args}\n\
         \x20 v1 = i32.load v0\n\
         \x20 v2 = i64.extend_i32_u v1\n\
         \x20 v3 = i64.const {envc_off}\n\
         \x20 v4 = i32.load v3\n\
         \x20 v5 = i64.extend_i32_u v4\n\
         \x20 v6 = i64.const 0\n\
         \x20 v7 = i64.const {strs}\n\
         {heap_seed}\
         \x20 br 1(v2, v5, v6, v7)\n\
         \x20 }}\n\
         block 1 (v0: i64, v1: i64, v2: i64, v3: i64) {{\n\
         \x20 v4 = i64.lt_u v2 v0\n\
         \x20 br_if v4 2(v0, v1, v2, v3) 5(v0, v1, v3)\n\
         \x20 }}\n\
         block 2 (v0: i64, v1: i64, v2: i64, v3: i64) {{\n\
         \x20 v4 = data.top\n\
         \x20 v5 = i64.const 8\n\
         \x20 v6 = i64.mul v2 v5\n\
         \x20 v7 = i64.add v4 v6\n\
         \x20 i64.store v7 v3\n\
         \x20 br 3(v0, v1, v2, v3)\n\
         \x20 }}\n\
         block 3 (v0: i64, v1: i64, v2: i64, v3: i64) {{\n\
         \x20 v4 = i32.load8_u v3\n\
         \x20 v5 = i64.const 1\n\
         \x20 v6 = i64.add v3 v5\n\
         \x20 v7 = i32.eqz v4\n\
         \x20 br_if v7 4(v0, v1, v2, v6) 3(v0, v1, v2, v6)\n\
         \x20 }}\n\
         block 4 (v0: i64, v1: i64, v2: i64, v3: i64) {{\n\
         \x20 v4 = i64.const 1\n\
         \x20 v5 = i64.add v2 v4\n\
         \x20 br 1(v0, v1, v5, v3)\n\
         \x20 }}\n\
         block 5 (v0: i64, v1: i64, v2: i64) {{\n\
         \x20 v3 = data.top\n\
         \x20 v4 = i64.const 8\n\
         \x20 v5 = i64.mul v0 v4\n\
         \x20 v6 = i64.add v3 v5\n\
         \x20 v7 = i64.const 0\n\
         \x20 i64.store v6 v7\n\
         \x20 v8 = i64.const 1\n\
         \x20 v9 = i64.add v0 v8\n\
         \x20 v10 = i64.mul v9 v4\n\
         \x20 v11 = i64.add v3 v10\n\
         \x20 v12 = i64.const 0\n\
         \x20 br 6(v1, v12, v2, v11)\n\
         \x20 }}\n\
         block 6 (v0: i64, v1: i64, v2: i64, v3: i64) {{\n\
         \x20 v4 = i64.lt_u v1 v0\n\
         \x20 br_if v4 7(v0, v1, v2, v3) 10(v0, v3)\n\
         \x20 }}\n\
         block 7 (v0: i64, v1: i64, v2: i64, v3: i64) {{\n\
         \x20 v4 = i64.const 8\n\
         \x20 v5 = i64.mul v1 v4\n\
         \x20 v6 = i64.add v3 v5\n\
         \x20 i64.store v6 v2\n\
         \x20 br 8(v0, v1, v2, v3)\n\
         \x20 }}\n\
         block 8 (v0: i64, v1: i64, v2: i64, v3: i64) {{\n\
         \x20 v4 = i32.load8_u v2\n\
         \x20 v5 = i64.const 1\n\
         \x20 v6 = i64.add v2 v5\n\
         \x20 v7 = i32.eqz v4\n\
         \x20 br_if v7 9(v0, v1, v6, v3) 8(v0, v1, v6, v3)\n\
         \x20 }}\n\
         block 9 (v0: i64, v1: i64, v2: i64, v3: i64) {{\n\
         \x20 v4 = i64.const 1\n\
         \x20 v5 = i64.add v1 v4\n\
         \x20 br 6(v0, v5, v2, v3)\n\
         \x20 }}\n\
         block 10 (v0: i64, v1: i64) {{\n\
         \x20 v2 = i64.const 8\n\
         \x20 v3 = i64.mul v0 v2\n\
         \x20 v4 = i64.add v1 v3\n\
         \x20 v5 = i64.const 0\n\
         \x20 i64.store v4 v5\n\
         \x20 v6 = i64.const 1\n\
         \x20 v7 = i64.add v0 v6\n\
         \x20 v8 = i64.mul v7 v2\n\
         \x20 v9 = i64.add v1 v8\n\
         \x20 v10 = i64.const 15\n\
         \x20 v11 = i64.add v9 v10\n\
         \x20 v12 = i64.const -16\n\
         \x20 v13 = i64.and v11 v12\n\
         \x20 v14 = i64.const {args}\n\
         \x20 v15 = i32.load v14\n\
         \x20 v16 = data.top\n\
         \x20 v17 = call.import 0 (v13, v15, v16, v1)\n\
         \x20 return v17\n\
         \x20 }}\n\
         }}\n",
        envc_off = args + 4,
    );
    let module = temen_text::parse_module(&text)
        .map_err(|e| LengError::Malformed(format!("synth `_start` unit: {e:?}")))?;
    Ok(temen_ir::LinkUnit {
        module,
        // #964/#1094 guarded layout: `[0, POWERBOX_NULL_GUARD)` is kept empty and a host seeds it
        // `Unmapped` unconditionally (the one canonical layout), so a NULL deref traps. Leng bases its
        // globals + scratch one guard up (`translate::globals_base`, `seed_powerbox_heap`) to keep that
        // region clear. The `__null_guard` marker export is retired (#1094) — the guard no longer needs
        // an opt-in signal.
        exports: vec![("_start".to_string(), 0)],
        ..Default::default()
    })
}

/// [`link_selected`] with pre-built **runtime** link units appended (e.g. the W3 bottom-edge shim
/// binding `mmap`/`memcpy`/atomics). The nimony units pool their aggregate types and compile as
/// usual; the extra units link in as-is, so their exports resolve the nimony modules' unbound
/// bottom-edge imports. This is how a real program links: the compiled stdlib plus a host runtime.
///
/// When `synth_start` is set, a powerbox `_start` unit ([`synth_start_unit`]) is linked **first**,
/// so the merged module is a runnable powerbox entry (function 0 = `_start`, calling `main`).
///
/// A program that can start a thread ([`starts_threads`]) gets its `tvar`s as thread-locals (#1715,
/// NIM.md §3d); in any other, a `tvar` has one instance, and is a plain global.
fn link_selected_with_extra(
    units: &[Parsed],
    extra: Vec<temen_ir::LinkUnit>,
    manifest: bool,
    synth_start: bool,
) -> Result<Module, LengError> {
    link_lowered(
        &lower_selected(units, synth_start, false, &[])?,
        &extra,
        manifest,
        synth_start,
    )
}

/// **Lower** units for a link: translate each one's Leng to an object, against the pools the whole
/// set shares (below), and pair each with its export tables as a [`temen_ir::LinkUnit`], after the
/// powerbox `_start` ([`synth_start_unit`]) when `synth_start` is set. [`link_lowered`] links the
/// result.
///
/// The lowering is all but the whole cost of a link, and nothing linked beside the units changes
/// it but the C libraries in `libs` ([`link_nim`]), whose functions take the on-ramp's ABI at both
/// ends of a call. So a link that binds the same units twice lowers them once (#1790): the nim
/// link's first pass, which only discovers the system calls the compute shim leaves
/// ([`nim_compute_exports`]), and its real link share one lowering.
fn lower_selected(
    units: &[Parsed],
    synth_start: bool,
    seed_heap_runtime: bool,
    libs: &[Module],
) -> Result<Vec<temen_ir::LinkUnit>, LengError> {
    // Cross-module aggregate type layouts. Unlike the other pools, an object type can *inherit* a
    // base defined in another unit (`JsonParser = object of BaseLexer`, `BaseLexer` in a sibling
    // module), and a field can *be* an object another unit defines — and both are resolved at
    // translate time, so a single per-module pass exports a lossy layout: missing every inherited
    // field when the base is cross-module, and sizing every cross-module aggregate *field* as the
    // scalar placeholder `scan_lenient` falls back to. Pool to a **fixpoint** instead: each round
    // re-exports with the prior round's pool visible, so a chain of any depth resolves.
    //
    // **The signal is the whole table, not the field count** (#1593). Inlining a base adds fields, so
    // a field-count comparison sees it; a round that only corrects a *size* does not change the count
    // at all. `Parser { lex: Lexer; tok: Token; dest: TokenBuf }` stopped one round early with its
    // three aggregate fields still sized as 8-byte placeholders: `lex` at +0 and `tok` at +60 when
    // `Lexer` is 76 bytes, so the fields **overlapped** and writing one clobbered the next. Every unit
    // agreed on that layout — it is not a cross-unit disagreement — which is why nothing downstream
    // could see it, and why nifler2 parsed into a `Parser` whose fields scribbled over each other.
    // Comparing the tables directly costs one extra round and cannot miss a change of either kind.
    let mut pooled = translate::TypePool::default();
    let mut converged = false;
    // Each round resolves one more level of nesting/inheritance, so the bound is the depth of the
    // deepest chain — at most one link per unit, plus a round to observe the fixed point.
    for _ in 0..=units.len() + 1 {
        let mut next = crate::dethash::HashMap::default();
        for u in units {
            next.extend(translate::Translator::export_types_pooled(
                &u.root, u.stem, &pooled,
            )?);
        }
        if next == *pooled {
            converged = true;
            break;
        }
        pooled = translate::TypePool::new(next);
    }
    // Fail closed rather than compile against a layout table still in motion: every offset in the
    // program is read off this, and a stale one is silent memory corruption, not a link error.
    if !converged {
        return Err(LengError::Unsupported(format!(
            "cross-module type layouts did not converge in {} rounds — a layout that is still \
             changing would place fields at offsets the defining unit disagrees with",
            units.len() + 2
        )));
    }
    // Pooled **globals' descriptors** across all units (stem-suffixed name → descriptor): the type
    // of every foreign symbol but a signed `i64`. See `Translator::ext_globals`.
    let mut pooled_globals: Vec<(String, translate::TyDesc)> = Vec::new();
    // Frame-graph nodes across all units: (global_name, own_needs_frame, global_callees).
    let mut frame_nodes: Vec<(String, bool, Vec<String>)> = Vec::new();
    // Whether the program can start a thread, and if it can, every unit's thread-locals (stem-suffixed
    // name → descriptor), which a sibling reaches through `data.sym tls`.
    let threads = units
        .iter()
        .map(|u| starts_threads(&u.root))
        .collect::<Result<Vec<_>, _>>()?
        .contains(&true);
    let mut pooled_tls: Vec<(String, translate::TyDesc)> = Vec::new();
    // Pooled **sret procs** across all units (stem-suffixed name → returned aggregate). A caller of
    // an aggregate-returning proc materializes a result temp and passes it as `$sret` — and a proc
    // that does so becomes frame-needing — so the sret set must be known **before** the frame
    // fixpoint (`proc_frame_nodes`) runs, hence a first pass over the units to build it.
    let mut pooled_sret: Vec<(String, translate::TyDesc)> = Vec::new();
    // Pooled **proc param types and return type** across all units (stem-suffixed name → declared
    // param ValTypes + return ValType): a cross-module call coerces each scalar arg to the callee's
    // real param type and its result from the callee's real return type, so a narrow value reaches a
    // wider param widened (#1400) and a narrow return lands widened (#1404) — the arg/return-width
    // twin of `pooled_sret`. Without it the import signature is call-site-derived and a width mismatch
    // fails verification post-link.
    let mut pooled_proc_params: Vec<translate::ProcParamSig> = Vec::new();
    // Pooled **scalar-int consts** across all units (stem-suffixed name → value): a scalar `const` is
    // inlined at use and never exported as data, so a cross-module reference to one (`replRune.0.<uni>`,
    // which `fastRuneAt`'s template expansion plants in every consumer) has no data symbol to bind.
    // Pooling lets the referencing unit inline the same value the defining unit does.
    let mut pooled_consts: Vec<(String, i64)> = Vec::new();
    // Pooled **C names of `exportc` globals** across all units: an `importc` gvar declaring one of
    // these is the *same object* the exporting unit defines (`cmdCount`/`cmdLine`/`nimEnviron`, which
    // the program's generated `main` writes and `std/cmdline`/`std/envvars` read), so the declaring
    // unit binds it by C name instead of giving it private, never-written storage (#763). A C name no
    // unit defines is absent here and keeps the local-global lowering — this can only link objects
    // that were already meant to be one, never fail a link that worked.
    let mut pooled_c_global_defs: Vec<String> = Vec::new();
    for Parsed { stem, root, .. } in units {
        let (globals, tls) = translate::Translator::export_globals(root, stem, &pooled, threads)?;
        pooled_globals.extend(globals);
        pooled_tls.extend(tls);
        pooled_sret.extend(translate::Translator::export_sret_procs(
            root, stem, &pooled,
        )?);
        pooled_proc_params.extend(translate::Translator::export_proc_params(
            root, stem, &pooled,
        )?);
        pooled_consts.extend(translate::Translator::export_consts(root, stem)?);
        pooled_c_global_defs.extend(translate::Translator::export_c_global_names(root));
    }
    // Seed `pooled_proc_params` with linked C library exports (`libs`, #2768): `export_proc_params`
    // skips `importc` declarations (so libc/compute-shim leaves keep call-site typing), which meant
    // a Nim proc returning a C library function's `int32` result left `call_import` declaring the
    // import as `i64` (failing verification with `TypeMismatch` against the `i32`-returning C body).
    // Every `libs` export takes a leading `$sp: I64` (seeded into `pooled_frame_procs` below); strip
    // that leading `$sp` so `ext_proc_params` holds the source-level params and `ext_proc_rets` holds
    // the C function's real return type.
    if !libs.is_empty() {
        let mut seen_lib_sigs: crate::dethash::HashSet<String> = pooled_proc_params
            .iter()
            .map(|(n, _, _)| n.clone())
            .collect();
        for Parsed { stem, root, .. } in units {
            for (sym, c) in translate::Translator::importc_procs(root)? {
                let Some(func) = libs.iter().find_map(|l| {
                    l.exports
                        .iter()
                        .find(|e| e.name == c)
                        .and_then(|e| l.funcs.get(e.func as usize))
                }) else {
                    continue;
                };
                let params = func
                    .params
                    .strip_prefix(&[temen_ir::ValType::I64])
                    .unwrap_or(&func.params)
                    .to_vec();
                let ret = func.results.first().copied();
                for key in [format!("{sym}{stem}"), sym] {
                    if seen_lib_sigs.insert(key.clone()) {
                        pooled_proc_params.push((key, params.clone(), ret));
                    }
                }
            }
        }
    }
    // The C-name alias pool, built **after** `pooled_c_global_defs` is complete: a unit that diverts
    // an `importc` declaration to its C name stops exporting that declaration's nim name, so every
    // other unit needs the same redirection for its own references. Second pass for the same reason
    // the frame fixpoint has one — the input must be whole before it is consumed.
    let mut pooled_c_global_aliases: Vec<(String, String)> = Vec::new();
    for Parsed { stem, root, .. } in units {
        pooled_c_global_aliases.extend(translate::Translator::export_c_global_aliases(
            root,
            stem,
            &pooled_c_global_defs,
        ));
    }
    // Pooled **aggregate consts** across all units (stem-suffixed name → bytes + globalized relocs,
    // `#2826`): built after `pooled_proc_params` so vtable/funcref elements classify cleanly.
    let mut pooled_const_aggs: Vec<(String, translate::ConstAggBlob)> = Vec::new();
    for Parsed { stem, root, .. } in units {
        pooled_const_aggs.extend(translate::Translator::export_const_aggs(
            root,
            stem,
            &pooled,
            &pooled_proc_params,
        )?);
    }
    // **Funcref-target pool**, built after `pooled_proc_params` because that table is what tells a
    // unit whether an atom in value position names a sibling's proc. Whole-program by necessity: the
    // funcref ABI gives a target a leading `$sp`, and the unit that *defines* a proc cannot see that
    // a *sibling* takes its address — `funcref_targets`' own doc has said "pooled across the link"
    // since it was written, but nothing pooled it. Feeds both the frame pre-scan below and the real
    // translation, which must agree on every proc's arity.
    let mut pooled_funcrefs: crate::dethash::HashSet<String> = crate::dethash::HashSet::default();
    for Parsed { stem, root, .. } in units {
        pooled_funcrefs.extend(translate::Translator::export_funcref_uses(
            root,
            stem,
            &pooled_proc_params,
        )?);
    }
    // **A proc C calls takes the on-ramp's ABI**, the data-stack pointer first (#2294). C calls a
    // function by name, handing it the top of its own frame as `$sp`. That is the funcref ABI, so an
    // `exportc` proc whose C name a unit linked beside the program imports joins the pool, framed
    // whatever its body needs. Two kinds of unit import one: a C library in `libs` (unir's C ABI calls
    // its heap, `unir_host_alloc`, this way), and the powerbox `_start`, which calls `main`. A `main`
    // that needed no frame used to take no `$sp`, and only the inliner's splice of it into `_start`
    // hid the extra argument from the verifier (#2719).
    let start = synth_start
        .then(|| synth_start_unit("main", seed_heap_runtime))
        .transpose()?;
    let callers: Vec<&Module> = libs.iter().chain(start.iter().map(|s| &s.module)).collect();
    for Parsed { stem, root, .. } in units {
        for (sym, c) in translate::Translator::exportc_procs(root)? {
            if callers
                .iter()
                .any(|m| m.imports.iter().any(|i| i.name == c))
            {
                pooled_funcrefs.insert(format!("{sym}{stem}"));
            }
        }
    }
    // Frame fixpoint input — computed now that every unit's sret-ness is pooled, so a proc that calls
    // an sret proc is correctly seen as frame-needing (its result temp lives in its own frame).
    for Parsed { stem, root, .. } in units {
        frame_nodes.extend(translate::Translator::proc_frame_nodes(
            root,
            stem,
            &pooled,
            &pooled_sret,
            &pooled_proc_params,
            &pooled_funcrefs,
        )?);
    }
    // Whole-program frame fixpoint: a proc needs a frame if it does itself, or if it calls one that
    // does — transitively, across module boundaries (`program → seq → alloc → alloc.0.`). Each unit
    // then translates knowing the *final* frame-need of every callee, so a cross-module call to a
    // frame-needing proc passes `$sp` and never mismatches the resolved signature.
    let mut pooled_frame_procs: crate::dethash::HashSet<String> = frame_nodes
        .iter()
        .filter(|(_, own, _)| *own)
        .map(|(name, _, _)| name.clone())
        .collect();
    // **Guest-libc leaves are frame-needing** ([`LIBC_SERVED`]): every chibicc-compiled function takes
    // a leading `$sp`, so a nim call site must pass one. Seeding the leaf symbols here makes
    // `call_import` prepend `sp + frame_size` (its `ext_frame_procs` check is on the *bare* import
    // name) and, through the fixpoint below, makes every caller frame-needing so it owns an `$sp` to
    // hand down. A callee edge is recorded in its **globalized** form (`proc_frame_nodes` suffixes a
    // trailing-`.` name with the importer's stem), so seed both spellings. A leaf one of `libs`
    // serves ([`library_unit`]) is a C function too, and is seeded the same way.
    for Parsed { stem, root, .. } in units {
        for (sym, c) in translate::Translator::importc_procs(root)? {
            if libc_serves(&c) || libs.iter().any(|l| l.exports.iter().any(|e| e.name == c)) {
                pooled_frame_procs.insert(format!("{sym}{stem}"));
                pooled_frame_procs.insert(sym);
            }
        }
    }
    loop {
        let mut added = false;
        for (name, _, callees) in &frame_nodes {
            if !pooled_frame_procs.contains(name)
                && callees.iter().any(|c| pooled_frame_procs.contains(c))
            {
                pooled_frame_procs.insert(name.clone());
                added = true;
            }
        }
        if !added {
            break;
        }
    }
    let pooled_frame_procs: Vec<String> = pooled_frame_procs.into_iter().collect();
    let objects: Vec<Vec<u8>> = units
        .iter()
        .map(|u| {
            Ok(temen_encode::encode_unit(&translate_object_module(
                u.stem,
                &u.root,
                u.sel,
                &pooled,
                &pooled_globals,
                &pooled_frame_procs,
                &pooled_sret,
                &pooled_proc_params,
                &pooled_consts,
                &pooled_const_aggs,
                &pooled_c_global_defs,
                &pooled_c_global_aliases,
                threads.then_some(pooled_tls.as_slice()),
                &pooled_funcrefs,
            )?))
        })
        .collect::<Result<_, LengError>>()?;
    let mut link_units = Vec::with_capacity(objects.len() + 1);
    // The powerbox `_start` links **first** so it is function 0 (the manifest entry shape), and so
    // the linker's single-pass funcref baking numbers the program's `data.funcref` initializers
    // above it — no fragile post-link index shift. See [`synth_start_unit`].
    link_units.extend(start);
    for bytes in &objects {
        let module = temen_encode::decode_unit(bytes)
            .map_err(|e| LengError::Malformed(format!("decode `.temeno` object: {e:?}")))?;
        let exports = module
            .exports
            .iter()
            .map(|e| (e.name.clone(), e.func))
            .collect();
        let data_exports = module.data_exports.clone();
        link_units.push(temen_ir::LinkUnit {
            module,
            exports,
            data_exports,
        });
    }
    Ok(link_units)
}

/// Link units [`lower_selected`] lowered, with `extra` after them: pre-built runtime units whose
/// exports resolve the lowered units' unbound imports. Both are borrowed, so one lowering serves
/// any number of links.
///
/// `synth_start` must be what the units were lowered with: a powerbox program, whose shadow arena
/// and heap words are placed once the merged window is known.
fn link_lowered(
    lowered: &[temen_ir::LinkUnit],
    extra: &[temen_ir::LinkUnit],
    manifest: bool,
    synth_start: bool,
) -> Result<Module, LengError> {
    let link_units: Vec<temen_ir::LinkUnitRef> = lowered
        .iter()
        .chain(extra)
        .map(temen_ir::LinkUnitRef::from)
        .collect();
    // `manifest`: retain any import **no unit exports** (the raw-syscall leaves — `write`/`read`/
    // `_exit`, spelled by their nim symbol) in the merged manifest instead of failing the link, so
    // the host binds them at instantiation (NIM.md W3: "raw syscalls → unresolved named imports the
    // POSIX personality resolves at load"). The fail-closed `link` is the default (a whole-program
    // link whose every leaf resolves to the pure-IR runtime shim).
    let linked = if manifest {
        temen_ir::link_with_manifest_ref(&link_units)
    } else {
        temen_ir::link_ref(&link_units)
    };
    let mut linked = linked.map_err(|e| LengError::Malformed(format!("link failed: {e:?}")))?;
    // A synth-`_start` module is a powerbox program: seed its heap bump-pointer words now that the
    // merged window is known ([`seed_powerbox_heap`]).
    if synth_start {
        seed_powerbox_heap(&mut linked);
    }
    Ok(linked)
}

/// Seed the guest **heap bump-pointer words** into a linked powerbox module's data image:
/// [`temen_ir::POWERBOX_HEAP_BRK`] ← the heap base (just above the data stack), and
/// [`temen_ir::POWERBOX_HEAP_TOP`] ← the mapped-window top (`1 << size_log2`), the heap ceiling.
///
/// **Why (#1051 / #1054 / #1060).** The nim compute-shim `mmap` ([`POWERBOX_COMPUTE_SHIM`]) serves
/// the allocator by handing out `[brk, brk+len)` and advancing `POWERBOX_HEAP_BRK`. If that word is
/// left 0 the arena starts at address 0 and overlaps the placed static data — a heap allocation can
/// reuse a program's `LongString` const and `add`/realloc scribbles it (the #1051 corruption, whose
/// order-sensitivity was #1054). Seeding the base to `data.top + POWERBOX_STACK_RESERVE` puts the
/// heap above **all** placed data for any link order. Seeding the ceiling to the real window top
/// makes the heap use the whole mapped window first; past it the shim `mmap` grows the heap through
/// its runtime's hook ([`HEAP_GROW`], committing the reserved tail under a host), and fails closed
/// where it cannot (#1060) — the confinement mask already prevents an out-of-window access from
/// escaping, so a bump past the committed top is never a self-corrupting wrap, only a growth or a
/// clean allocation failure. The window itself holds the data and the data stack ([`temen_ir::link`])
/// and no heap floor: the heap starts in what its power-of-two size leaves above them and grows
/// from there (#2346).
///
/// Baked as a 16-byte writable data segment (not `_start` stores) because it must run **before**
/// `main`, and because [`synth_start_unit`] is built before the window size is known. The two words
/// live in the guard's **scratch page** at `guard + POWERBOX_HEAP_BRK`/`TOP` (#1091): the #964 NULL
/// guard reserves `[0, POWERBOX_NULL_GUARD)` empty, so the pre-guard offsets 32/40 would be seeded
/// `Unmapped` and the compute-shim's `mmap` would fault reading them. The compute shim reads/advances
/// them at the same shifted offsets, and the DAP heap view already keys off `scratch + POWERBOX_HEAP_BRK`
/// (`scratch == module_null_guard`). No unit's globals cover this page (they base at
/// `guard + POWERBOX_STACK_PAGE`, one page above — see `translate::globals_base`).
fn seed_powerbox_heap(m: &mut Module) {
    let Some(mem) = m.memory else { return };
    let win = 1u64 << mem.size_log2;
    let brk = temen_ir::powerbox_entry_sp(m) + temen_ir::POWERBOX_STACK_RESERVE;
    // `POWERBOX_HEAP_TOP` sits 8 bytes above `POWERBOX_HEAP_BRK`; write both in one contiguous segment.
    debug_assert_eq!(temen_ir::POWERBOX_HEAP_TOP, temen_ir::POWERBOX_HEAP_BRK + 8);
    let mut bytes = brk.to_le_bytes().to_vec();
    bytes.extend_from_slice(&win.to_le_bytes());
    m.data.push(temen_ir::Data {
        offset: temen_ir::POWERBOX_NULL_GUARD + temen_ir::POWERBOX_HEAP_BRK,
        bytes,
        readonly: false,
    });
}

/// **Link several nimony modules into one temen-ir [`Module`]** (NIM.md W2), each contributing a
/// selected subset of its procs ([`LengModule`]). See [`link_selected`] for the mechanism. Use
/// [`link_whole_units`] to link modules *in full* (Path A).
pub fn link_units(units: &[LengModule]) -> Result<Module, LengError> {
    link_selected(&parse_units(
        units
            .iter()
            .map(|u| (u.stem, u.src, Select::Names(u.names))),
    )?)
}

/// **Link several nimony modules in full** into one temen-ir [`Module`] (NIM.md W2, Path A): every
/// module contributes *all* its procs and scaffolding ([`WholeModule`]) — the shape a real program
/// links, where each `.temeno` is a whole compiled module (the analog of `lld` over object files).
/// See [`link_selected`] for the mechanism.
pub fn link_whole_units(units: &[WholeModule]) -> Result<Module, LengError> {
    link_selected(&parse_whole(units)?)
}

/// Link whole nimony modules **together with a host runtime** (NIM.md W3): the program and the
/// compiled `system` module link as in [`link_whole_units`], and `runtime` supplies pre-built link
/// units whose exports bind the stdlib's bottom-edge C imports (`mmap`, `memcpy`, the atomics, …).
/// This is the full shape of a running program — real stdlib over a host runtime — as one linked
/// [`Module`] (still unverified; the caller runs `temen_verify::verify_module`).
pub fn link_whole_with_runtime(
    units: &[WholeModule],
    runtime: Vec<temen_ir::LinkUnit>,
) -> Result<Module, LengError> {
    link_selected_with_extra(&parse_whole(units)?, runtime, false, false)
}

/// [`link_whole_with_runtime`], but **retaining the raw-syscall leaves** (`write`/`read`/`_exit`,
/// spelled by their nim symbol) as manifest imports the host binds at instantiation (NIM.md W3, the
/// POSIX-personality seam) — instead of fail-closing on them. The compute bottom edge (`memcpy`,
/// atomics, …) still resolves against `runtime`; only the imports **no unit exports** survive, so a
/// program that does real I/O links (the `write`/`read`/`_exit` a pure-IR shim can't provide) and
/// runs once its host grants those slots. Feed the result to a powerbox runner (`run_powerbox`) or
/// bind each retained slot to a host proc; re-verify like any linked output.
pub fn link_whole_with_runtime_manifest(
    units: &[WholeModule],
    runtime: Vec<temen_ir::LinkUnit>,
) -> Result<Module, LengError> {
    link_selected_with_extra(&parse_whole(units)?, runtime, true, false)
}

/// [`link_whole_with_runtime_manifest`] **plus a synthesized powerbox `_start`** (function 0): the
/// merged module is a runnable **powerbox entry** — `_start` reads the post-link data-stack base and
/// calls the program's C `main($sp, argc, argv, envp)` (with empty argv), returning its `cint`. The
/// raw-syscall leaves are still retained as manifest imports the host binds at instantiation. This is
/// the full Path-B I/O shape: hand the result to `run_powerbox`-style caps or bind each retained slot
/// to a host proc and run function 0 with no args — no hand-provided `$sp`. Re-verify like any linked
/// output. See [`synth_start_unit`] for why the entry is injected as a first link unit rather than
/// prepended after the fact.
pub fn link_whole_powerbox_manifest(
    units: &[WholeModule],
    runtime: Vec<temen_ir::LinkUnit>,
) -> Result<Module, LengError> {
    link_lowered(
        &lower_program(&parse_whole(units)?, &[])?,
        &runtime,
        true,
        true,
    )
}

/// A nim program's whole units, lowered for its link ([`lower_selected`]) beside the C libraries
/// `libs` after a powerbox `_start`: what [`link_whole_powerbox_manifest`] links, and what both of
/// the nim link's passes share.
fn lower_program(units: &[Parsed], libs: &[Module]) -> Result<Vec<temen_ir::LinkUnit>, LengError> {
    lower_selected(units, true, false, libs)
}

/// The **pure-compute C bottom edge** as TEMEN-text funcs — nimony's `memcpy`/`memcmp`/`memset`,
/// the `atomic*` family, `bswap64`/`ctz64`/`clz64`, and the page allocator `mmap`/`munmap` (below)
/// — plus stubbed `exit`/`getpid`/`kill`/`cWriteErr`/`dl*`. Linked into a nim program so those
/// leaves resolve to compiled code; only the true syscalls are left for the host.
///
/// **The page allocator.** `mmap` hands out whole pages, zeroed as an anonymous mapping is, and
/// `munmap` takes them back (#2178):
/// - `munmap` adds the pages to a **free list** in the shim's own data (its second word), kept
///   in address order with neighbouring runs merged. Each free run holds its link and its length in
///   its first two words.
/// - `mmap` takes the first run long enough, zeroed: a longer run gives up its last pages, so its
///   header stays put. With no such run it bumps the powerbox heap-brk word.
/// - `munmap` refuses (`-1`, `errno` `EINVAL`) an unaligned address, a zero length, pages past the
///   heap and pages already free, so a bad call cannot corrupt the list. An address below the heap is
///   the caller's.
///
/// nim's own allocator never unmaps, so what comes back is the mappings `memfiles` makes to read a
/// file ([`POSIX_MMAP_ADAPTER`]): before, every file read added its size to the heap for good.
///
/// **One lock** (#1884). `mmap` and `munmap` hold a spin lock, the shim's third data word, around
/// the allocator itself (funcs 89 and 90), so vCPUs sharing a heap are never handed the same pages;
/// the heap grows inside it. A waiting vCPU spins, which ends on every engine, since the holder runs
/// on and nothing parks inside the lock: the tree-walker runs a vCPU on a pool thread until it
/// parks, the JIT gives each vCPU an OS thread, and the bytecode engine preempts a spinning task
/// after its quantum.
///
/// **Atomics** (#2202). The `atomic*` and `builtin*` leaves are the IR's atomics, so a ring in a
/// region that a peer on another core writes sees nim's operations whole and in order:
/// - Each is sequentially consistent, whatever order nim asks for. That is never weaker than asked,
///   and the IR's atomics carry no other order. A fence is `atomic.fence`.
/// - The IR's atomics are 32- and 64-bit, and `testAndSet`/`clear` work on C's one-byte `bool`. They
///   `or` and `and` the byte's bits in the aligned word that holds it, which leaves its neighbours as
///   they were.
/// - Like C's, an atomic traps on a misaligned address. Objects are laid out as C lays them out
///   (#2201), so a field is aligned.
///
/// A request that would bump the `mmap` past [`temen_ir::POWERBOX_HEAP_TOP`] asks
/// [`HEAP_GROW_HOOK`] for more heap first — the shim's one import, which the runtime a program links
/// with supplies: [`HEAP_GROW`] under a host, [`SHIM_HEAP_FIXED`] in a module that has none.
const POWERBOX_COMPUTE_SHIM: &str = include_str!("powerbox_compute_shim.temt.txt");

/// The compute shim's heap hook: `(top, new) -> top' | -1` — make the committed heap reach `new`
/// from its current `top`, answering the new top, or `-1` when it cannot grow (the shim's `mmap`
/// then fails closed, `MAP_FAILED`).
const HEAP_GROW_HOOK: &str = "__temen_heap_grow";

/// The compute shim's own [`HEAP_GROW_HOOK`]: the heap never grows past the window's mapped top.
/// It serves a **self-contained** link ([`nim_compute_shim_unit`]), a module run with no host to
/// grow it — so it imports nothing.
const SHIM_HEAP_FIXED: u32 = 88;

/// The window a link on [`SHIM_HEAP_FIXED`] declares. With no host to grow it, its heap is what the
/// window holds above the data stack: 16 MiB, the window every nim link had before the linker
/// stopped reserving heap (#2346). The shim itself declares only the page its words need.
const FIXED_HEAP_WINDOW: temen_ir::Memory = temen_ir::Memory { size_log2: 24 };

/// [`HEAP_GROW_HOOK`] under a host: allocate a fresh page-aligned RW span via the kernel VA broker
/// (`vm_map_any`), rounded up to `vm_page_size`, returning its window offset or `-1` on error
/// (`#3466`, matching `libtemen_alloc` / `temen_dlmalloc` `#3447`). Using `vm_map_any` instead of
/// fixed-offset `vm_map(top, ...)` guarantees Nim's heap never collides with `SharedRegion::map_any`
/// or sibling allocators mapped above the initial window. `vm_map_any` and `vm_page_size` are core
/// memory ops every host binds to the program's own window, at root and in spawned/exec'd images.
const HEAP_GROW: &str = "\
import 0 \"vm_map_any\" (i64, i64, i32) -> (i64)
import 1 \"vm_page_size\" () -> (i64)

func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = call.import 1 ()
  v3 = i64.const 1
  v4 = i64.sub v2 v3
  v5 = i64.add v1 v4
  v6 = i64.const 0
  v7 = i64.sub v6 v2
  v8 = i64.and v5 v7
  v9 = i64.lt_u v5 v1
  v10 = i64.eqz v8
  v11 = i32.or v9 v10
  br_if v11 1() 2(v8, v2)
  }
block 1 () {
  v0 = i64.const -1
  return v0
  }
block 2 (v0: i64, v1: i64) {
  v2 = i32.const 3
  v3 = call.import 0 (v0, v1, v2)
  v4 = i64.const 0
  v5 = i64.lt_s v3 v4
  br_if v5 1() 3(v3)
  }
block 3 (v0: i64) {
  return v0
  }
}";

/// [`HEAP_GROW`] as a link unit exporting [`HEAP_GROW_HOOK`].
fn heap_grow_unit() -> Result<temen_ir::LinkUnit, LengError> {
    Ok(temen_ir::LinkUnit {
        module: temen_text::parse_module(HEAP_GROW)
            .map_err(|e| LengError::Malformed(format!("heap grow parse: {e:?}")))?,
        exports: vec![(HEAP_GROW_HOOK.to_string(), 0)],
        ..Default::default()
    })
}

/// The compute-shim func index serving each pure-compute leaf (longest-prefix match — so
/// `atomicCompareExchangeN` isn't shadowed by a shorter atomic). The func order is
/// [`POWERBOX_COMPUTE_SHIM`]'s.
/// A pure-compute leaf binding: the symbol's **name prefix**, the signature it must match, and the
/// [`POWERBOX_COMPUTE_SHIM`] func index serving it.
///
/// Most leaves are a unique C symbol, so [`ANY`] matches them on name alone (longest prefix wins —
/// `atomicCompareExchangeN` isn't shadowed by a shorter atomic). The generic `builtin*` atomics
/// (#1499) instead pin an exact signature, because one name covers several monomorphized widths.
type ComputeLeaf = (&'static str, Option<ComputeSig>, u32);

/// `(params, results)` a signature-qualified leaf must match exactly.
type ComputeSig = (&'static [ValType], &'static [ValType]);

/// Match on the name alone — the signature is not consulted.
const ANY: Option<ComputeSig> = None;

const I32: ValType = ValType::I32;
const I64: ValType = ValType::I64;
const F32: ValType = ValType::F32;
const F64: ValType = ValType::F64;

/// Pin a leaf to one exact signature (const-fn so the table stays a `const`).
const fn sig(params: &'static [ValType], results: &'static [ValType]) -> Option<ComputeSig> {
    Some((params, results))
}

const COMPUTE_LEAVES: &[ComputeLeaf] = &[
    ("cExitSys", ANY, 0),
    ("cGetpid", ANY, 1),
    ("cKill", ANY, 2),
    ("c_memcpy", ANY, 3),
    ("c_memcmp", ANY, 4),
    ("c_memset", ANY, 5),
    ("mmap", ANY, 6),
    ("atomicLoadN", ANY, 7),
    ("atomicStoreN", ANY, 8),
    ("atomicCompareExchangeN", ANY, 9),
    ("atomicExchangeN", ANY, 10),
    ("atomicAddFetch", ANY, 11),
    ("atomicSubFetch", ANY, 12),
    ("bswap64", ANY, 13),
    ("ctz64", ANY, 14),
    ("clz64", ANY, 15),
    ("cWriteErr", ANY, 16),
    ("dlopen", ANY, 17),
    ("dlclose", ANY, 18),
    ("dlsym", ANY, 19),
    // **POSIX leaves nim's `std/posix` declares** (pulled in by `std/times`/`std/monotimes`). A
    // sandboxed program is granted no ambient filesystem, process table, or clock, so these are
    // fail-closed stubs rather than real syscalls: `open`/`getdents64`/`wait4`/`execve` report
    // failure, `close` succeeds harmlessly, and `clock_gettime` writes a **zero timespec** and
    // succeeds — a deterministic epoch, so a `times` program runs and reads a well-defined time
    // instead of being handed ambient authority (#1422). Granting a real clock is a capability
    // decision for the host, not a default of the nim bottom edge.
    ("open", ANY, 20),
    ("close", ANY, 21),
    ("getdents64", ANY, 22),
    ("wait4", ANY, 23),
    // #1609 — `execve` is still a fail-closed stub on the **capability** edge (a guest with no
    // process table has nothing to become), but the POSIX edge takes it ([`POSIX_SERVED_LEAVES`]),
    // so it survives as a retained import bound to `temen_posix`'s `OP_EXECVE`. nimony's `std/os`
    // inlines the fork/execve/waitpid trio instead of routing through one interceptable `system()`,
    // so this leaf is the whole bottom edge of a no-C nim program's "run that command" — stubbed, a
    // self-hosting nimsem cannot spawn nifler at all.
    ("execve", ANY, 24),
    ("clock_gettime", ANY, 25),
    // **The rest of the posix bottom edge** `std/os`/`paths`/`dirs`/`envvars`/`strtabs`/`appdirs`/
    // `memfiles`/`osproc`/`terminal` declare (#1422). Same posture as the six above and
    // for the same reason: a playground guest is granted no ambient filesystem, environment or process
    // table, so every one of these is a **fail-closed stub** — the metadata and
    // mutation calls report failure, and `getcwd`/`c_getenv` report "absent" (a null pointer, i.e. an
    // empty environment and no current directory). `nanosleep` (row 47) is real.
    //
    // The point is *linkability*, not emulation: a program that only uses the pure half of these
    // modules — `paths`/`pathnorm` string manipulation, a `strtabs` table, `os`'s path helpers — now
    // links and runs, where before the whole module failed to link and nothing in it was reachable.
    // A program that genuinely touches the filesystem gets nim's ordinary error path (an `OSError`,
    // an empty result) instead of a link failure. Serving any of these for real is a capability the
    // host grants, not a default of the nim bottom edge.
    ("stat", ANY, 26),
    ("lstat", ANY, 27),
    ("fstat", ANY, 28),
    ("mkdir", ANY, 29),
    ("rmdir", ANY, 30),
    ("unlink", ANY, 31),
    ("chdir", ANY, 32),
    ("getcwd", ANY, 33),
    ("readlink", ANY, 34),
    ("ftruncate", ANY, 35),
    // `munmap` is real, not a stub: it hands pages back to the shim's `mmap` (#2178), which is all
    // it needs, since the pages are the guest's own.
    ("munmap", ANY, 36),
    ("c_rename", ANY, 37),
    ("c_getenv", ANY, 38),
    ("c_setenv", ANY, 39),
    ("c_unsetenv", ANY, 40),
    ("fork", ANY, 41),
    ("exitnow", ANY, 42),
    ("pipe", ANY, 43),
    ("dup2", ANY, 44),
    ("setpgid", ANY, 45),
    ("kill", ANY, 46),
    // **`nanosleep` sleeps** (#1930, #2224): an `atomic.wait` on the first word of the caller's
    // `timespec`, for the requested duration. That is the IR's one timed park, so each engine sleeps on
    // its own clock: the threaded ones in real time, the cooperative scheduler on its logical clock,
    // which moves with the work its other tasks do and jumps ahead when none can run. A process that
    // polls a child (nifmake's `waitForAnyJob`) and a pool's idle worker (`std/threadpool`) sleep
    // between polls rather than spin. Only a `notify` on the caller's own `timespec` could end the wait
    // early, and no program issues one. A negative `tv_sec`, or a `tv_nsec` outside `[0, 10^9)`, is
    // `-EINVAL`; the wait saturates at `i64::MAX` nanoseconds; `rem` is never written.
    ("nanosleep", ANY, 47),
    // **Pinned, not `ANY`** (#1499): nim declares `sysconf(a1: cint): int`, so the shim must take
    // `i32` — row 48 took `i64`, and an `ANY` row binds by name whatever the shape, so the call
    // linked and the module then failed to verify with `TypeMismatch { expected: I64, found: I32 }`
    // deep inside `std/cpuinfo` (`sysconf(_SC_NPROCESSORS_ONLN)`, which is what `std/threadpool`
    // sizes itself from). Pinning makes the next such drift an unbound leaf named at link instead.
    // It answers `_SC_NPROCESSORS_CONF` and `_SC_NPROCESSORS_ONLN` (83, 84) with `self.parallelism`:
    // the workers the domain's driver has, bounded by its lane cap. Any other name is -1.
    ("sysconf", sig(&[I32], &[I64]), 48),
    ("nativeIoctl", ANY, 49),
    // **Threads** (#2202): `std/rawthreads`' pthreads, served for real.
    // - `pthread_create` maps one region from the shim's `mmap`: a start record, the thread's block
    //   (a copy of the program's thread-local image, #1715) and a data stack. The stack is 1 MiB, the
    //   main thread's reserve, unless `pthread_attr_setstacksize` put another size in nim's attr blob.
    //   It `thread.spawn`s an entry that installs the block (`vcpu.tls.set`), calls the start routine
    //   through `call.dyn`, and unmaps the region when the routine returns.
    // - `pthread_join` is `thread.join`, and the `pthread_t` is the thread handle. A spent handle
    //   (one already joined) answers `ESRCH`, as chibicc's `<pthread.h>` does (#2667).
    // - A program that declares `pthread_create` links its `tvar`s as thread-locals
    //   ([`starts_threads`]).
    // - `syscall` serves `SYS_futex` (202, nimony's amd64 number), which `std/locks`' mutex and
    //   condition variable wait on: `FUTEX_WAIT` is `i32.atomic.wait` and `FUTEX_WAKE` is
    //   `atomic.notify`. Any other number fails with `ENOSYS`.
    // - CPU affinity stays a no-op (rows 55–57).
    // **Pinned** (#1499): these rows read their arguments, so a shape that drifts is an unbound leaf.
    ("pthread_attr_init", sig(&[I64], &[I32]), 50),
    ("pthread_attr_setstacksize", sig(&[I64, I64], &[I32]), 51),
    ("pthread_attr_destroy", sig(&[I64], &[I32]), 52),
    ("pthread_create", sig(&[I64, I64, I32, I64], &[I32]), 53),
    ("pthread_join", sig(&[I64, I64], &[I32]), 54),
    ("cpusetZero", ANY, 55),
    ("cpusetIncl", ANY, 56),
    ("setAffinity", ANY, 57),
    ("syscall", sig(&[I64, I64], &[I64]), 58),
    // **The rest of `std/atomics`' builtin family** (#1443). The other six atomics were already here
    // under nim's `atomic*` spelling; these four are what `std/atomics` itself calls, and they were
    // the only thing left once the `cpuRelax` `{.emit.}` stopped failing the link. Each is the IR's
    // atomic, as its neighbours are (#2202, [`POWERBOX_COMPUTE_SHIM`]).
    //
    // `testAndSet`/`clear` operate on C's `bool` flag object, one byte. The IR has no byte-wide
    // atomic, so they `or` and `and` its bits in the aligned word that holds it.
    ("builtinTestAndSet", ANY, 59),
    ("builtinClear", ANY, 60),
    ("builtinThreadFence", ANY, 61),
    ("builtinSignalFence", ANY, 62), // **The generic `builtin*` atomics** (#1499). Unlike every row above, these are matched on
    // `(name, signature)`: `std/atomics` declares them `[T: SomeInteger]`, so nimony monomorphizes
    // one `importc` instance per width with an opaque instance hash (`builtinLoadN.0.I99n2w21.`)
    // and the name alone cannot say which width an instance is. Binding by name is not merely
    // imprecise, it is wrong — it silently gives an `i32` atomic the `i64` shim, which is how the
    // probe recorded in #1499 produced `TypeMismatch { expected: I64, found: I32 }`.
    //
    // Only the two widths nimony actually instantiates are here. A `[T]` at `i8`/`i16` would ride
    // `i32` slots and present this same `i32` signature, so the machine type cannot distinguish it
    // and the `i32` shim's 4-byte access would over-read a 1-byte cell — but nimony does not
    // instantiate those (the byte-wide atomics are `testAndSet`/`clear`, which are non-generic and
    // served at rows 59/60). An instance whose signature matches no row
    // here stays **unbound** and fails the link loudly, which is the point: a missing width is a
    // visible gap, never a silent wrong-width bind.
    //
    // The 64-bit `load`/`store`/`cmpxchg`/`exchange` reuse the `atomic*` funcs above — same
    // operation, same signature, so a second copy would be a second thing to keep in step. The
    // `fetch_*` pair cannot: `__atomic_fetch_add` returns the value **before** the add, while
    // nim's `atomicAddFetch` (row 11) returns the value after, so rows 69/70 are their own funcs.
    ("builtinLoadN", sig(&[I64, I32], &[I32]), 63),
    ("builtinLoadN", sig(&[I64, I32], &[I64]), 7),
    ("builtinStoreN", sig(&[I64, I32, I32], &[]), 64),
    ("builtinStoreN", sig(&[I64, I64, I32], &[]), 8),
    (
        "builtinCompareExchangeN",
        sig(&[I64, I64, I32, I32, I32, I32], &[I32]),
        65,
    ),
    (
        "builtinCompareExchangeN",
        sig(&[I64, I64, I64, I32, I32, I32], &[I32]),
        9,
    ),
    ("builtinExchangeN", sig(&[I64, I32, I32], &[I32]), 66),
    ("builtinExchangeN", sig(&[I64, I64, I32], &[I64]), 10),
    ("builtinFetchAdd", sig(&[I64, I32, I32], &[I32]), 67),
    ("builtinFetchSub", sig(&[I64, I32, I32], &[I32]), 68),
    ("builtinFetchAdd", sig(&[I64, I64, I32], &[I64]), 69),
    ("builtinFetchSub", sig(&[I64, I64, I32], &[I64]), 70),
    // **The epoll trio** `std/threadpool` and `std/parfor` declare, and the last thing keeping those
    // two modules from linking (#1443's residue: the `{.emit.}` half was fixed, this half was not).
    // Same fail-closed posture as the posix rows above, and for the same reason — a sandboxed guest
    // is granted no ambient I/O multiplexer.
    //
    // **All three report failure, including `epoll_wait`.** The tempting alternative is to have it
    // return 0, "no events ready", which reads like a harmless-success row (`close`).
    // It is not the same: 0 claims a *successful poll of an epoll set*, and there is no set — the
    // `epoll_create1` that would have made one returned -1. A poller that answers "nothing ready"
    // forever is precisely the silent-wrong-answer shape this table exists to avoid; -1 says the
    // facility is absent, which is true.
    //
    // A program that only *imports* these modules now links, which is the point.
    ("epoll_create1", ANY, 71),
    ("epoll_ctl", ANY, 72),
    ("epoll_wait", ANY, 73),
    // **`std/ioring`'s posix/socket edge.** Same fail-closed posture again: a guest is granted no
    // sockets and no host descriptors. Every use sits inside an explicit proc (`initIoRing`,
    // `listenTcp`, `submitRead`), never at module scope, so importing the module is safe and a
    // program that actually opens a socket gets -1 from `socket` before it reaches anything else.
    //
    // `posixClose` and `sched_yield` succeed instead: closing a descriptor that was never opened is
    // harmlessly done, and a yield is advisory — the same reasoning as `close` (row 21).
    ("posixRead", ANY, 74),
    ("posixWrite", ANY, 75),
    ("posixClose", ANY, 76),
    ("sched_yield", ANY, 77),
    ("fcntl", ANY, 78),
    ("socket", ANY, 79),
    ("setsockopt", ANY, 80),
    ("bindAddr", ANY, 81),
    ("listen", ANY, 82),
    ("accept", ANY, 83),
    // **`htons` is not a syscall and is not stubbed.** It is a pure 16-bit byte swap, and it is the
    // one name in this block that a guest can legitimately compute for itself. Handing it a -1 (or a
    // 0) would be exactly the silent-wrong-answer this table is careful about everywhere else: the
    // call would succeed and quietly produce a wrong port number. Row 84 does the swap.
    ("htons", ANY, 84),
    // **`errnoLocation` returns a real, writable word** (row 85, the first word of the shim's own
    // data), not 0. `std/posix` reaches libc's `errno` through the address-returning accessor
    // (`__errno_location`, `__error` on Darwin) and both *reads and writes* through it —
    // `readdir` must zero errno at end-of-directory or a consumer misreads a stale value as a
    // failure. A 0 here would not be a stub, it would be a store to the #1094 NULL guard: a trap,
    // from a program that merely cleared errno. One word for the whole guest is the right shape —
    // §3d is a single vCPU, which is exactly the condition under which a process-wide errno is
    // well-defined.
    ("errnoLocation", ANY, 85),
    // `posix_fallocate`'s bottom half (row 86), stubbed to `-1` like the adapter's other file-op
    // syscalls: this powerbox has no filesystem to preallocate on. Reached by *linking* `std/posix`
    // (`std/times`, `std/strtabs` and `std/paths` all pull it in transitively), not by calling it.
    ("fallocateImpl", ANY, 86),
    // **`cpuRelax`'s intrinsic form** (row 87, a bare `() -> ()` no-op). v0.4.0 spelled this as an
    // `{.emit.}` of raw C, which `EMIT_NOPS` already swallowed; v0.6.2 makes it a real intrinsic
    // declaration with a name to bind. Same single-vCPU posture as its `builtinThreadFence`
    // neighbours (§3d): a spin-wait hint has nothing to yield to when there is one vCPU.
    ("builtinCpuRelax", ANY, 87),
    // `nimony/src/lib/vfs.nim`'s `proc osProcessId(): int32 {.importc: "getpid".}` — the pid that
    // names a temp file (`target & ".tmp." & $osProcessId() & …`). Same shim as `cGetpid` (row 1) and
    // the same posture: one process in the sandbox, so a constant pid is the honest answer, and the
    // only thing that reads it is a filename's uniqueness against *other processes*. **Pinned**, not
    // `ANY` (#1499) — the row and the shim are both `() -> i32`, and `sysconf` is the standing
    // reminder of what an `ANY` row does when those drift apart.
    ("osProcessId", sig(&[], &[I32]), 1),
    // `std/posix`'s `pspawn(req) -> pid | -errno`, Temen's spawn: a program built for Temen
    // (`-d:temen`) starts every process with it (`osproc`, `os.execShellCmd`). The personality
    // serves it ([`POSIX_SERVED_LEAVES`]). This powerbox has no process table, so here it fails
    // closed on `pipe`'s stub (row 43), the same `(ptr) -> -1`. **Pinned** (#1499).
    ("pspawn", sig(&[I64], &[I32]), 43),
    // Two more fail-closed file and process stubs, both **pinned** (#1499). `std/posix`'s
    // `chmod(path, mode) -> cint` has `mkdir`'s shape and posture (row 29: no filesystem to change).
    // `std/cpuinfo` sizes a pool from `sched_getaffinity(pid, size, mask) -> cint` first. -1 here
    // (row 83's stub, the same shape) makes it count nothing and fall back to `sysconf`
    // (row 48), as it did before it asked for the affinity mask.
    ("chmod", sig(&[I64, I32], &[I32]), 29),
    ("schedGetaffinity", sig(&[I32, I64, I64], &[I32]), 83),
    // `std/posix`'s `link(old, new) -> cint` and `symlink(target, path) -> cint`, which upstream
    // nimony's `std/os` reaches (#2567). Both have `c_rename`'s shape and posture (row 37: two paths,
    // no filesystem to change), and the memfs has no links, as `readlink` (row 34) assumes. **Pinned**
    // (#1499).
    ("link", sig(&[I64, I64], &[I32]), 37),
    ("symlink", sig(&[I64, I64], &[I32]), 37),
    // `std/times`' `localtimeR(t, res) -> pointer` (`localtime_r`) and `tzsetImpl()` (`tzset`), which
    // upstream nimony's time zones reach. The sandbox has no tz database: `localtime_r` answers NULL
    // (`getcwd`'s `(ptr, ptr) -> 0`, row 33), which `std/times` reads as a platform that cannot
    // answer and degrades local time to UTC, and `tzset` has nothing to load (row 87). **Pinned**
    // (#1499).
    ("localtimeR", sig(&[I64, I64], &[I64]), 33),
    ("tzsetImpl", sig(&[], &[]), 87),
    // `std/system/countbits_impl`'s GCC/Clang popcount builtins (`__builtin_popcount`,
    // `__builtin_popcountll`), lowered to the IR's `i32.popcnt` / `i64.popcnt` (#3184).
    // Longest prefix matches `builtin_popcountll` before `builtin_popcount`. **Pinned** (#1499).
    ("builtin_popcount", sig(&[I32], &[I32]), 92),
    ("builtin_popcountll", sig(&[I64], &[I32]), 93),
    // `std/system/osalloc`'s advisory page release (`madvise(addr, len, MADV_DONTNEED)`): this
    // powerbox cannot unmap/zero sub-ranges via madvise, so fail closed (-1, row 39) so
    // `osReleasePages` honestly reports 0 bytes released rather than assuming pages were zeroed.
    // **Pinned** (#1499).
    ("madvise", sig(&[I64, I64, I32], &[I32]), 39),
    // `std/posix`'s `rename`/`read`/`write` leaves (upstream 0.6.5 moved them out of `std/os`'s
    // `c_rename` and `std/ioring`'s `posixRead`/`posixWrite`). Dotted prefixes avoid shadowing
    // `readlink`. On `Edge::Posix`, `read.`/`write.` forward to `__px_read`/`__px_write` and
    // `rename.` routes through `POSIX_OPEN_ADAPTER` func 3. **Pinned** (#1499).
    ("rename.", sig(&[I64, I64], &[I32]), 37),
    ("read.", sig(&[I32, I64, I64], &[I64]), 74),
    ("write.", sig(&[I32, I64, I64], &[I64]), 75),
    // `std/posix`'s `pipe2(fds, flags) -> cint` (used by `std/osproc` on Linux): fail-closed (-1,
    // row 29) on `Edge::Caps`; `Edge::Posix` withholds it via `POSIX_SERVED_LEAVES`'s `"pipe"`
    // prefix and routes it through `EdgeBody::Pipe` (`CAP_SELF_PIPE` + `pipe_adopt`). **Pinned** (#1499).
    ("pipe2", sig(&[I64, I32], &[I32]), 29),
    // `std/bitops` `bswapIns` (`uint16`/`uint32`/`uint64` overloads 0/1/2) and `std/endians`
    // `bswap16`/`bswap32`: `Bswap` intrinsics lowered to exact shift/mask swaps (rows 84, 94, 13).
    // **Pinned** (#1499).
    ("bswap16", sig(&[I32], &[I32]), 84),
    ("bswap32", sig(&[I32], &[I32]), 94),
    ("bswapIns.0.", sig(&[I32], &[I32]), 84),
    ("bswapIns.1.", sig(&[I32], &[I32]), 94),
    ("bswapIns.2.", sig(&[I64], &[I64]), 13),
    // `std/math`'s hardware `Sqrt`/`Floor`/`Ceil`/`Trunc` intrinsics, lowered to Temen IR's native
    // `f32`/`f64` unary float ops (rows 95..=102). Signature-pinned so `f32` and `f64` overloads
    // each bind to their own width. **Pinned** (#1499).
    ("sqrt.", sig(&[F32], &[F32]), 95),
    ("sqrt.", sig(&[F64], &[F64]), 96),
    ("floor.", sig(&[F32], &[F32]), 97),
    ("floor.", sig(&[F64], &[F64]), 98),
    ("ceil.", sig(&[F32], &[F32]), 99),
    ("ceil.", sig(&[F64], &[F64]), 100),
    ("trunc.", sig(&[F32], &[F32]), 101),
    ("trunc.", sig(&[F64], &[F64]), 102),
];

/// Temen VM builtins matched by **exact `importc` C name and exact signature**, rather than by
/// Nim proc symbol prefix — so any Nim module can bind them under whatever idiomatic Nim name it
/// chooses (e.g. `proc fiberNew(fn: FiberProc; stack: pointer): int64 {.importc: "__vm_fiber_new".}`)
/// and still share the C/LLVM `__vm_*` naming convention (Invariant #15).
///
/// Func order is [`POWERBOX_COMPUTE_SHIM`]'s. When a program never imports a fiber primitive,
/// [`compute_shim_unit`] stubs funcs 103..=108 out so `Function::uses_fibers()` stays `false` and
/// leaf/browser builds pay zero cost.
///
/// - `__vm_fiber_new(fn, stack) -> handle`: `fn` is a Nim `{.nimcall.}` proc value (`TyDesc::FnPtr`
///   = `i32` funcref index), whose funcref ABI already prepends the leading `$sp` (`(i64, i64) ->
///   i64`), matching `cont.new` directly; `stack` is the base pointer of the fiber's guest data
///   stack (`sp + frame_size` grows upward).
/// - `__vm_fiber_resume` / `__vm_fiber_resume_block`: `(handle, arg, status_out) -> val`, writing
///   `cont.resume`'s `i32` status (`0` = suspended, `1` = returned, `3` = `FIBER_PARKED`,
///   `-EBADF` = spent) through `status_out` and returning the yielded/returned `i64`.
/// - `__vm_fiber_suspend(val) -> next_arg`: suspends the current fiber back to its resumer.
/// - `__vm_fiber_notify(post) -> 0 | -errno` / `__vm_fiber_ready_pop() -> handle | -1`:
///   `self_op::FIBER_NOTIFY` (17) and `self_op::FIBER_READY_POP` (18) for event-driven wakeups.
const VM_BUILTIN_LEAVES: &[(&str, ComputeSig, u32)] = &[
    ("__vm_fiber_new", (&[I32, I64], &[I64]), 103),
    ("__vm_fiber_resume", (&[I64, I64, I64], &[I64]), 104),
    ("__vm_fiber_resume_block", (&[I64, I64, I64], &[I64]), 105),
    ("__vm_fiber_suspend", (&[I64], &[I64]), 106),
    ("__vm_fiber_notify", (&[I32], &[I32]), 107),
    ("__vm_fiber_ready_pop", (&[], &[I64]), 108),
];

/// The shim func serving a Temen VM builtin whose `importc` C name is `c_name`, if its signature
/// matches `want` exactly. Fail-closed (`None`) on any signature mismatch.
fn vm_builtin_leaf_index(c_name: &str, want: Option<(&[ValType], &[ValType])>) -> Option<u32> {
    let (gp, gr) = want?;
    VM_BUILTIN_LEAVES
        .iter()
        .find(|(name, (wp, wr), _)| *name == c_name && *wp == gp && *wr == gr)
        .map(|(_, _, idx)| *idx)
}

/// The C symbols the **prebuilt guest libc** ([`nim_libc_units`]) serves for a nim program — the
/// bottom-edge leaves whose real implementation is far too large to hand-write as Temen text the way
/// [`POWERBOX_COMPUTE_SHIM`] does: C's `snprintf` (nim's `formatBiggestFloat` needs `%#.*g`/`%#.*e`/
/// `%#.*f` with correct rounding), `strtod`, and the libm transcendentals. They come from the same
/// guest-C libc the chibicc playground card uses, compiled once into a linkable unit.
///
/// Matched on the leaf's **`importc` C name**, not its nim symbol: nim's `float32`/`float64`
/// overloads share one name (`sin`) and differ only by their `importc` (`sinf` / `sin`).
///
/// **ABI note.** Every chibicc-compiled function takes a leading **`$sp`** (its frame pointer), so a
/// nim call site must pass one. [`link_selected_with_extra`] therefore seeds these leaves into the
/// whole-program frame set, which makes `call_import` prepend `sp + frame_size` exactly as it does
/// for a frame-needing nim proc — and makes every *caller* frame-needing through the same fixpoint,
/// so it has an `$sp` to hand down. C varargs are already clang-wasm-style (one pointer to a slot
/// buffer), which is precisely how leng marshals a `{.varargs.}` import, so `snprintf` binds with no
/// shim. This table is the single authority: it decides both what is frame-marked and what is bound,
/// so the two can never disagree (a name the libc turns out not to export is simply left unbound).
const LIBC_SERVED: &[&str] = &[
    "snprintf",
    "strtod",
    // **libm.** This list must match what `browser/playground-include/__pg_math_impl.h` actually
    // defines — a name missing here is not a compile error, it is a leaf left unbound at link, and the
    // program traps at *run* with nothing to say. That is how `$sqrt(4.0)` shipped broken: the first
    // version of this table held only the trigonometric family, because the test written alongside it
    // happened to call only those. Anything added to the guest libc belongs here in the same commit.
    //
    // Powers, roots, logs, rounding — the half of `std/math` a program actually reaches for.
    "sqrt",
    "exp",
    "pow",
    "log",
    "log10",
    "log2",
    "cbrt",
    "hypot",
    "fmod",
    "floor",
    "ceil",
    "round",
    "trunc",
    "fabs",
    "fmax",
    "fmin",
    "copysign",
    "frexp",
    "ldexp",
    "modf",
    // Trigonometric and hyperbolic, float64.
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    // The float32 (`…f`) overloads nim declares alongside each of the above.
    "sqrtf",
    "expf",
    "powf",
    "logf",
    "log10f",
    "log2f",
    "cbrtf",
    "hypotf",
    "fmodf",
    "floorf",
    "ceilf",
    "roundf",
    "truncf",
    "fabsf",
    "copysignf",
    "atan2f",
    "sinf",
    "cosf",
    "tanf",
    "asinf",
    "acosf",
    "atanf",
    "sinhf",
    "coshf",
    "tanhf",
    "asinhf",
    "acoshf",
    "atanhf",
];

/// True if the prebuilt guest libc serves the bottom-edge leaf whose `importc` C name is `c_name`.
fn libc_serves(c_name: &str) -> bool {
    LIBC_SERVED.contains(&c_name)
}

/// **Every** `importc` leaf a set of nim units declares, as `(import symbol, C name)` — the one walk
/// the C libraries ([`library_unit`]) and the POSIX edge ([`posix_runtime`]) read, so the two can
/// never disagree about what a leaf is called.
///
/// Each leaf is yielded under **both spellings the linker may see**: the bare leng symbol
/// (`c_snprintf.0.`, how a module calls a leaf it declares itself) and the stem-suffixed global
/// (`sin.2.mat7cnfv21`, how a *sibling* module calls a leaf `std/math` declares). A cross-module call
/// resolves the callee to its global name, so binding only the bare form would leave every libm leaf
/// an unbound manifest import.
fn importc_leaves_of(units: &[Parsed]) -> Result<Vec<(String, String)>, LengError> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut push = |name: String, c: &str| {
        if !out.iter().any(|(s, _)| *s == name) {
            out.push((name, c.to_string()));
        }
    };
    for u in units {
        for (sym, c) in translate::Translator::importc_procs(&u.root)? {
            push(format!("{sym}{}", u.stem), &c);
            push(sym, &c);
        }
    }
    out.sort();
    Ok(out)
}

/// Stubs for the guest libc's **file layer and heap**. The prebuilt libc is one translation unit, so
/// linking it for `snprintf`/`strtod` also pulls in its file layer (`fopen`, …): dead for a nim
/// program, which has its own I/O, but its imports would still have to be bound at instantiation or
/// the run refuses to start. They resolve here to fail-closed stubs instead: `fs` interface ops fail
/// (`-1`), and the heap (`malloc`/`realloc`, for its streams and `strdup`) returns NULL. Nothing in
/// [`LIBC_SERVED`] allocates, and the heap is the playground's heap unit (#2172), which a nim program
/// does not link, since its own allocator owns the window's heap. A nim program never reaches these;
/// if one ever did, it would see a clean failure, never a silent wrong answer. Func order is fixed:
/// see [`LIBC_CAP_STUB_NAMES`].
///
/// The libc's **streams and exit** are not stubbed. `stream_write`, `stream_read`, `stderr` and
/// `exit` are the program's own fd 1, fd 0, fd 2 and exit status, which every [`Edge`] serves. On the
/// capability edge they are the four capabilities [`CAPS_EDGE`] imports, so the two units ask the host
/// for one set; on the POSIX edge the generated edge forwards them to the personality
/// ([`posix_edge_unit`]). A stub exported under one of those names would capture the edge's own import
/// at link, as one did the heap hook's `vm_map` (#763): it answered success and committed nothing, so
/// a program linked with the libc grew its heap onto pages that were never there. The core's memory
/// ops (`vm_map`, `vm_page_size`) are never stubbed, for the same reason.
const LIBC_CAP_STUBS: &str = "\
func (i64, i64) -> (i64) { block 0 (v0: i64, v1: i64) { v2 = i64.const 0 return v2 } }
func (i64, i64, i64) -> (i64) { block 0 (v0: i64, v1: i64, v2: i64) { v3 = i64.const 0 return v3 } }";

/// The libc imports [`LIBC_CAP_STUBS`] serves, in its func order.
///
/// **Keyed by the guest libc's actual import names, so it moves when the libc renames one.** A name
/// here that the libc no longer imports is not an error: the export simply goes unused, the libc's
/// real import stays unbound, and it surfaces in the *program's* capability manifest.
/// `libc_cap_edge_is_fully_served` pins the libc's imports to these and the four the edges serve,
/// because the nim end-to-end tests that would catch a drift need the real nimony toolchain and skip
/// without one.
const LIBC_CAP_STUB_NAMES: &[&str] = &["malloc", "realloc"];

/// Fail-closed stub for a grouped `(…) -> (i64)` interface import on the prebuilt guest libc unit
/// (specifically `"fs"`, which `pg_libc`'s unused file layer imports under Universal B `#3568`):
/// replaces every `CallImport` targeting `name` — and every `SHARED_REGION` `CapCall` used solely
/// by `pg_libc`'s unused `fs.msg`/`fs.map_region` layer — with `ConstI64(-1)` and drops the import
/// so Nim programs linking `pg_libc` for `snprintf`/`strtod` do not pull `"fs"` into their manifest
/// or dead `SharedRegion` ops into leaf-emitted images.
fn stub_iface_import(module: &mut Module, name: &str) {
    let Some(pos) = module
        .imports
        .iter()
        .position(|im| im.name == name && matches!(im.shape, temen_ir::ImportShape::Interface(_)))
    else {
        return;
    };
    let idx = pos as u32;
    module.imports.remove(pos);
    for func in &mut module.funcs {
        let cap_calls = &func.cap_calls;
        for inst in &mut func.insts {
            match inst {
                temen_ir::Inst::CallImport { import, .. } if *import == idx => {
                    *inst = temen_ir::Inst::ConstI64(-1);
                }
                temen_ir::Inst::CapCall { idx: cidx, .. }
                    if cap_calls
                        .get(*cidx as usize)
                        .is_some_and(|c| c.type_id == temen_ir::cap_id::SHARED_REGION) =>
                {
                    *inst = temen_ir::Inst::ConstI64(-1);
                }
                temen_ir::Inst::CallImport { import, .. }
                | temen_ir::Inst::CallSym { import, .. }
                | temen_ir::Inst::ImportAttach { import, .. }
                    if *import > idx =>
                {
                    *import -= 1;
                }
                _ => {}
            }
        }
    }
}

/// Build the **prebuilt guest-libc link units** for a nim program: the libc itself (its functions
/// exported under the *nim* leaf symbols that import them, so the linker resolves them directly) plus
/// [`LIBC_CAP_STUBS`]. `libc` is an encoded `.temeno` — the committed unit `genlibc` builds by
/// compiling the playground C headers with the committed `chibicc.temen`. A leaf the libc turns out
/// not to export is skipped: it stays an unbound manifest import rather than failing the link.
pub fn nim_libc_units(
    libc: &[u8],
    units: &[WholeModule],
) -> Result<Vec<temen_ir::LinkUnit>, LengError> {
    libc_units(libc, &parse_whole(units)?)
}

/// [`nim_libc_units`] for parsed units.
fn libc_units(libc: &[u8], units: &[Parsed]) -> Result<Vec<temen_ir::LinkUnit>, LengError> {
    let mut libc_mod = decode_library(libc)?;
    stub_iface_import(&mut libc_mod, "fs");
    let libc_unit = library_unit(libc_mod, &importc_leaves_of(units)?, libc_serves);
    let stubs = temen_text::parse_module(LIBC_CAP_STUBS)
        .map_err(|e| LengError::Malformed(format!("libc cap stubs parse: {e:?}")))?;
    let stub_unit = temen_ir::LinkUnit {
        module: stubs,
        exports: LIBC_CAP_STUB_NAMES
            .iter()
            .enumerate()
            .map(|(i, n)| ((*n).to_string(), i as u32))
            .collect(),
        ..Default::default()
    };
    Ok(vec![libc_unit, stub_unit])
}

/// Decode a C library's encoded `.temeno` link unit (the guest libc, or one of [`link_nim`]'s
/// `libs`). The bytes are untrusted like any frontend's output: they pass the `decode_unit`
/// firewall here, and the linked program is re-verified.
fn decode_library(bytes: &[u8]) -> Result<Module, LengError> {
    temen_encode::decode_unit(bytes)
        .map_err(|e| LengError::Malformed(format!("decode C library unit: {e:?}")))
}

/// A **C library's link unit** for a nim program: `module` with each function it exports under a C
/// name `serves` admits, exported again under the nim symbols of the `importc` leaves that name it
/// (`leaves`, [`importc_leaves_of`]), which is how the program's calls reach it. A leaf whose C name
/// the library does not export is left to whatever else serves it, or stays an unbound manifest
/// import. The library's own imports are left to the link: a capability, which the program's
/// manifest asks the host for, or an `exportc` proc of the program's, which [`lower_selected`] gave
/// the on-ramp's ABI.
fn library_unit(
    module: Module,
    leaves: &[(String, String)],
    serves: impl Fn(&str) -> bool,
) -> temen_ir::LinkUnit {
    let exports = leaves
        .iter()
        .filter(|(_, c)| serves(c))
        .filter_map(|(sym, c)| {
            let e = module.exports.iter().find(|e| e.name == *c)?;
            Some((sym.clone(), e.func))
        })
        .collect();
    temen_ir::LinkUnit {
        module,
        exports,
        ..Default::default()
    }
}

/// The **capability edge** ([`Edge::Caps`]): nimony's system calls on the host's capabilities and
/// nothing else. A capability host has streams, not a file-descriptor table, so this unit gives a nim
/// program the three it starts with, and its exit:
///
/// - `sysWrite(fd, buf, len)` (func 0) writes fd 1 to `stream_write` and fd 2 to `stderr`. Any other
///   fd is `-1`: nothing on this edge opens one.
/// - `sysRead(fd, buf, len)` (func 1) reads fd 0 from `stream_read`, and any other fd is `-1`.
/// - `sysClose` (func 2) succeeds, as the compute shim's `close` does. `sysOpen` and `sysLseek`
///   (funcs 3 and 4) fail closed, so a program that opens a file gets nim's `IOError`.
/// - `_exit(code)` (func 5) ends the program through `exit`: nim's `quit`, a panic's 127, and
///   `std/posix`'s `exitnow`. On the compute shim's stub `_exit` returns, so `quit()` did not end the
///   program.
///
/// `cWriteErr`, `panics.nim`'s `write(2, …)`, goes through func 0 too, so a panic's message reaches
/// `stderr`; the compute shim's stub dropped it.
///
/// The imports are the host's capability names (`temen_ir::default_cap_resolver`). The streams are
/// spelled `stream_write`/`stream_read`: the names a layer that defines its own fd-dispatching
/// `write`/`read` reaches stdout and stdin by. The guest libc is such a layer, and its own capability
/// imports are these four names at these shapes, so the two units ask the host for one set
/// ([`LIBC_CAP_STUBS`]). Func order is fixed: [`CAPS_EDGE_LEAVES`] maps the leaves onto it.
const CAPS_EDGE: &str = "\
import 0 \"stream_write\" (i64, i64) -> (i64)
import 1 \"stream_read\" (i64, i64) -> (i64)
import 2 \"stderr\" (i64, i64) -> (i64)
import 3 \"exit\" (i32) -> ()

func (i32, i64, i64) -> (i64) {
block 0 (v0: i32, v1: i64, v2: i64) {
  v3 = i32.const 1
  v4 = i32.eq v0 v3
  br_if v4 1(v1, v2) 2(v0, v1, v2)
  }
block 1 (v0: i64, v1: i64) {
  v2 = call.import 0 (v0, v1)
  return v2
  }
block 2 (v0: i32, v1: i64, v2: i64) {
  v3 = i32.const 2
  v4 = i32.eq v0 v3
  br_if v4 3(v1, v2) 4()
  }
block 3 (v0: i64, v1: i64) {
  v2 = call.import 2 (v0, v1)
  return v2
  }
block 4 () {
  v0 = i64.const -1
  return v0
  }
}

func (i32, i64, i64) -> (i64) {
block 0 (v0: i32, v1: i64, v2: i64) {
  v3 = i32.eqz v0
  br_if v3 1(v1, v2) 2()
  }
block 1 (v0: i64, v1: i64) {
  v2 = call.import 1 (v0, v1)
  return v2
  }
block 2 () {
  v0 = i64.const -1
  return v0
  }
}

func (i32) -> (i32) { block 0 (v0: i32) { v1 = i32.const 0 return v1 } }
func (i64, i32, i64) -> (i32) { block 0 (v0: i64, v1: i32, v2: i64) { v3 = i32.const -1 return v3 } }
func (i32, i64, i32) -> (i64) { block 0 (v0: i32, v1: i64, v2: i32) { v3 = i64.const -1 return v3 } }
func (i32) -> () { block 0 (v0: i32) { call.import 3 (v0) return } }";

/// The leaves [`CAPS_EDGE`] serves, by nim name prefix, and the func serving each. The system calls
/// (`sys…`) survive pass 1 as retained imports; `cWriteErr`, `cExitSys` and `exitnow` are compute-shim
/// leaves, which [`nim_runtime`] withholds from the shim on this edge ([`Edge::takes`]).
const CAPS_EDGE_LEAVES: &[(&str, u32)] = &[
    ("sysWrite", 0),
    ("cWriteErr", 0),
    ("sysRead", 1),
    ("sysClose", 2),
    ("sysOpen", 3),
    ("sysLseek", 4),
    ("cExitSys", 5),
    ("exitnow", 5),
];

/// The [`CAPS_EDGE`] func serving the leaf `name`, or `None` for a leaf the edge leaves alone.
fn caps_edge_func(name: &str) -> Option<u32> {
    CAPS_EDGE_LEAVES
        .iter()
        .find(|(p, _)| name.starts_with(p))
        .map(|(_, f)| *f)
}

/// The **POSIX-personality open adapter**: the one place nimony's C bottom edge and `temen_posix`'s
/// op ABI disagree.
///
/// Over a full POSIX personality the nim syscall leaves bind **directly** to the personality's ops —
/// `sysWrite(fd, buf, len)`, `sysRead(fd, buf, len)`, `sysClose(fd)` and `sysLseek(fd, off, whence)`
/// are argument-for-argument what `temen_posix`'s `write`/`read`/`close`/`lseek` take, so no shim
/// stands between them. `open` is the exception: C passes a **NUL-terminated `char*`**, while every
/// `temen_posix` path op takes an explicit `(ptr, len)` pair (the sandbox never scans guest memory for
/// a terminator on the host side). Binding `sysOpen` straight to `OP_OPEN` therefore read the *flags*
/// word as the path length — `O_RDONLY` is 0, so every open saw the empty path and returned `ENOENT`.
///
/// This unit exports `sysOpen`'s nim signature, walks the string to its NUL in the guest, and forwards
/// `(ptr, len, flags)`. `open` itself stays a manifest import the host binds to the personality.
///
/// **Two entry points, same walk** (#1595). `syncio` reaches the bottom edge as `sysOpen`
/// — `(ptr, i32 flags, i64 mode) -> i32` — but `std/posix`'s own `open`, which `memfiles.open`
/// calls, is `(ptr, i32 flags, i32 mode) -> i32`. Only `sysOpen` was routed here; plain `open` stayed
/// on the compute shim's fail-closed stub (func 20, "report failure"), so `readFile` worked while
/// **memory-mapping the same file failed** — the second half of #1595, and invisible until something
/// mapped a file. Func 0 serves the `sysOpen` shape, func 1 the `open` shape; the differing `mode`
/// width is why one func cannot serve both (the link checks import shape, #1524).
///
/// Funcs 2–5 are `unlink`, `rename`, `stat` and `chdir`, here for the same reason and doing the same
/// walk. (`chdir` was bound argument-for-argument until #1668, handing the op a C string where it
/// takes `(ptr, len)` — the bug #1595 fixed for `open`, still latent one leaf over.)
/// `stat` is the one that decides whether a compiler can *start*: nimony's `fileExists` is
/// `stat(path, res) >= 0 and S_ISREG(res.st_mode)`, so on the shim's fail-closed stub no file it
/// looked for existed, and nimsem's first act on a real module was `cannot find <input>`. It
/// forwards to `statp`, the by-path op that writes the **declared** `struct stat` — not `stat`,
/// whose short `{mode, size}` a caller with its own `Stat` reads as a garbage mode.
const POSIX_OPEN_ADAPTER: &str = "\
import 0 \"__px_open\" (i64, i64, i64) -> (i64)
import 1 \"__px_unlink\" (i64, i64) -> (i64)
import 2 \"__px_rename\" (i64, i64, i64, i64) -> (i64)
import 3 \"__px_statp\" (i64, i64, i64) -> (i64)
import 4 \"__px_chdir\" (i64, i64) -> (i64)

func (i64, i32, i64) -> (i32) {
block 0 (v0: i64, v1: i32, v2: i64) { br 1(v0, v1, v0) }
block 1 (v0: i64, v1: i32, v2: i64) {
  v3 = i32.load8_u v2
  v4 = i32.eqz v3
  v5 = i64.const 1
  v6 = i64.add v2 v5
  br_if v4 2(v0, v1, v2) 1(v0, v1, v6)
  }
block 2 (v0: i64, v1: i32, v2: i64) {
  v3 = i64.sub v2 v0
  v4 = i64.extend_i32_s v1
  v5 = call.import 0 (v0, v3, v4)
  v6 = i32.wrap_i64 v5
  return v6
  }
}

func (i64, i32, i32) -> (i32) {
block 0 (v0: i64, v1: i32, v2: i32) { br 1(v0, v1, v0) }
block 1 (v0: i64, v1: i32, v2: i64) {
  v3 = i32.load8_u v2
  v4 = i32.eqz v3
  v5 = i64.const 1
  v6 = i64.add v2 v5
  br_if v4 2(v0, v1, v2) 1(v0, v1, v6)
  }
block 2 (v0: i64, v1: i32, v2: i64) {
  v3 = i64.sub v2 v0
  v4 = i64.extend_i32_s v1
  v5 = call.import 0 (v0, v3, v4)
  v6 = i32.wrap_i64 v5
  return v6
  }
}

func (i64) -> (i32) {
block 0 (v0: i64) { br 1(v0, v0) }
block 1 (v0: i64, v1: i64) {
  v2 = i32.load8_u v1
  v3 = i32.eqz v2
  v4 = i64.const 1
  v5 = i64.add v1 v4
  br_if v3 2(v0, v1) 1(v0, v5)
  }
block 2 (v0: i64, v1: i64) {
  v2 = i64.sub v1 v0
  v3 = call.import 1 (v0, v2)
  v4 = i32.wrap_i64 v3
  return v4
  }
}

func (i64, i64) -> (i32) {
block 0 (v0: i64, v1: i64) { br 1(v0, v1, v0) }
block 1 (v0: i64, v1: i64, v2: i64) {
  v3 = i32.load8_u v2
  v4 = i32.eqz v3
  v5 = i64.const 1
  v6 = i64.add v2 v5
  br_if v4 2(v0, v1, v2) 1(v0, v1, v6)
  }
block 2 (v0: i64, v1: i64, v2: i64) {
  v3 = i64.sub v2 v0
  br 3(v0, v3, v1, v1)
  }
block 3 (v0: i64, v1: i64, v2: i64, v3: i64) {
  v4 = i32.load8_u v3
  v5 = i32.eqz v4
  v6 = i64.const 1
  v7 = i64.add v3 v6
  br_if v5 4(v0, v1, v2, v3) 3(v0, v1, v2, v7)
  }
block 4 (v0: i64, v1: i64, v2: i64, v3: i64) {
  v4 = i64.sub v3 v2
  v5 = call.import 2 (v0, v1, v2, v4)
  v6 = i32.wrap_i64 v5
  return v6
  }
}

func (i64, i64) -> (i32) {
block 0 (v0: i64, v1: i64) { br 1(v0, v1, v0) }
block 1 (v0: i64, v1: i64, v2: i64) {
  v3 = i32.load8_u v2
  v4 = i32.eqz v3
  v5 = i64.const 1
  v6 = i64.add v2 v5
  br_if v4 2(v0, v1, v2) 1(v0, v1, v6)
  }
block 2 (v0: i64, v1: i64, v2: i64) {
  v3 = i64.sub v2 v0
  v4 = call.import 3 (v0, v3, v1)
  v5 = i32.wrap_i64 v4
  return v5
  }
}

func (i64) -> (i32) {
block 0 (v0: i64) { br 1(v0, v0) }
block 1 (v0: i64, v1: i64) {
  v2 = i32.load8_u v1
  v3 = i32.eqz v2
  v4 = i64.const 1
  v5 = i64.add v1 v4
  br_if v3 2(v0, v1) 1(v0, v5)
  }
block 2 (v0: i64, v1: i64) {
  v2 = i64.sub v1 v0
  v3 = call.import 4 (v0, v2)
  v4 = i32.wrap_i64 v3
  return v4
  }
}";

/// The private alias under which [`posix_runtime`] re-exports the compute shim's **anonymous**
/// `mmap` so [`POSIX_MMAP_ADAPTER`] can call it. The shim IR is unchanged — only the export list
/// gains a second name for the same func, so there is still one allocator.
const MMAP_ANON_ALIAS: &str = "__temen_mmap_anon";

/// The **POSIX-personality mmap adapter** — the second place nimony's C bottom edge and this
/// sandbox disagree, after [`POSIX_OPEN_ADAPTER`].
///
/// nim reads a file by **mapping** it: `nifreader.open` → `vfsOpenMmap` → `memfiles.open`, which is
/// `open` + `fstat` + `mmap(fd)`. The compute shim's `mmap` is the guest's **page allocator** and
/// ignores `fd` entirely, so a file-backed mapping came back as uninitialized heap. With `fstat` also
/// stubbed to 0 the result was an empty buffer, and hexer asserted in `jumpTo` on a zero-length file
/// (#1595).
///
/// This unit owns the `mmap` name on the POSIX route and **composes what already works**: it calls
/// the shim's allocator through [`MMAP_ANON_ALIAS`] for the pages, then — when `fd` is a real
/// descriptor — seeks and reads the file into them. An anonymous request (`fd == -1`, every
/// allocator call) returns the pages untouched, so the hot path is one extra forwarding call.
///
/// **It stays in the guest, like the shim.** A nested child links these same units and needs no
/// capability beyond the personality and its own window; the heap ceiling check (#1060) stays in the
/// shim. A §13 `SharedRegion` premap is the zero-copy upgrade behind this same symbol when a copy
/// stops being cheap enough.
///
/// **`munmap` gives the pages back** (#2178). They are the shim's pages and `munmap` is the shim's,
/// so `memfiles.close` returns a file's pages to the allocator and the next mapping reuses them,
/// zeroed past the file's end as a mapping's last page is. While `munmap` was a stub, every file a
/// program read added its size to the heap for good, in fresh pages that each faulted in.
///
/// **Fails closed on a short read.** A partial fill is indistinguishable downstream from a truncated
/// file, so anything other than exactly `len` bytes returns `MAP_FAILED` (-1) and nim's
/// `memfiles.open` raises — the caller sees "cannot open", never a half-filled buffer.
const POSIX_MMAP_ADAPTER: &str = "\
import 0 \"__temen_mmap_anon\" (i64, i64, i32, i32, i32, i64) -> (i64)
import 1 \"__px_read\" (i64, i64, i64) -> (i64)
import 2 \"__px_lseek\" (i64, i64, i64) -> (i64)

func (i64, i64, i32, i32, i32, i64) -> (i64) {
block 0 (v0: i64, v1: i64, v2: i32, v3: i32, v4: i32, v5: i64) {
  v6 = call.import 0 (v0, v1, v2, v3, v4, v5)
  v7 = i32.const 0
  v8 = i32.lt_s v4 v7
  br_if v8 1(v6) 2(v6, v1, v4, v5)
  }
block 1 (v0: i64) {
  return v0
  }
block 2 (v0: i64, v1: i64, v2: i32, v3: i64) {
  v4 = i64.extend_i32_s v2
  v5 = i64.const 0
  v6 = call.import 2 (v4, v3, v5)
  v7 = i64.const 0
  v8 = i64.lt_s v6 v7
  br_if v8 4() 3(v0, v1, v4)
  }
block 3 (v0: i64, v1: i64, v2: i64) {
  v3 = call.import 1 (v2, v0, v1)
  v4 = i64.eq v3 v1
  br_if v4 1(v0) 4()
  }
block 4 () {
  v0 = i64.const -1
  return v0
  }
}";

/// The compute-shim func index for a bottom-edge leaf import `name`, or `None` for a name the shim
/// doesn't serve (the true syscalls — those go to the adapter / powerbox).
/// The shim func serving a leaf, or `None` to leave it unbound.
///
/// `want` is the import's own signature. A row that pins a signature ([`ComputeLeaf`]) is eligible
/// only when it matches exactly; an [`ANY`] row ignores it. Among eligible rows the longest name
/// prefix wins, and a signature-pinned row outranks an `ANY` row of the same length so a generic
/// family can never fall back to a name-only bind.
///
/// No eligible row means **unbound** — the leaf survives to fail the link by name. That is the
/// fail-closed half of #1499: binding a generic atomic instance to a shim of the wrong width would
/// produce a module that verifies only by accident, or reads past the end of the cell it was handed.
fn compute_leaf_index(name: &str, want: Option<(&[ValType], &[ValType])>) -> Option<u32> {
    COMPUTE_LEAVES
        .iter()
        .filter(|(p, s, _)| {
            name.starts_with(p)
                && match (s, want) {
                    (None, _) => true,
                    (Some((wp, wr)), Some((gp, gr))) => *wp == gp && *wr == gr,
                    // A pinned row with no signature to check against must not bind.
                    (Some(_), None) => false,
                }
        })
        .max_by_key(|(p, s, _)| (p.len(), s.is_some()))
        .map(|(_, _, i)| *i)
}

/// Whether a unit declares the C import the compute shim starts a thread with, `pthread_create`. A
/// nim program gets a second vCPU in its window no other way, so a program none of whose units
/// declares it has one thread.
fn starts_threads(root: &nif::Node) -> Result<bool, LengError> {
    Ok(translate::Translator::importc_procs(root)?
        .iter()
        .any(|(_, c)| c == "pthread_create"))
}

/// An import's `(params, results)`, resolved through the module's type section — the `want` side of
/// [`compute_leaf_index`]. `None` when the import isn't a flat func (an interface import) or its
/// type index doesn't resolve, which leaves any signature-pinned leaf unbound.
fn import_sig<'a>(m: &'a Module, imp: &temen_ir::Import) -> Option<(&'a [ValType], &'a [ValType])> {
    let temen_ir::ImportShape::Func(t) = imp.shape else {
        return None;
    };
    match m.types.get(t as usize)? {
        temen_ir::TypeEntry::Func(f) => Some((&f.params, &f.results)),
        _ => None,
    }
}

/// The **bottom edge** of a nim program: what stands behind its system calls, below the compute shim
/// every program links. It is a parameter of the one nim link ([`link_nim`]), not a second link
/// (INVARIANTS #15). Both edges link the same compute shim, heap hook and guest libc, and differ only
/// in the units behind the system calls and in the leaves they take from the shim ([`Edge::takes`]).
#[derive(Clone, Copy)]
pub enum Edge<'a> {
    /// A **POSIX personality**'s ops, spelled and shaped as `temen_posix::cap_vtable()` publishes
    /// them: files, processes, pipes and a working directory, for a POSIX-like host. nimony's own
    /// build links here (`temen-link`).
    Posix(PersonalityVtable<'a>),
    /// The host's **capabilities** and nothing ambient, for a host with no POSIX ([`CAPS_EDGE`]):
    /// fd 0, 1 and 2 are the `stream_read`, `stream_write` and `stderr` streams, and the exit status
    /// goes to `exit`. Files, processes and the environment fail closed on the compute shim's stubs,
    /// so nim raises `IOError` or `OSError`, and the clock reads the shim's zero epoch.
    Caps,
}

impl Edge<'_> {
    /// Whether the edge serves the compute-shim leaf `name` for real, so [`nim_runtime`] withholds it
    /// from the shim, whose version of it is a stub.
    fn takes(&self, name: &str) -> bool {
        match self {
            Edge::Posix(_) => POSIX_SERVED_LEAVES.iter().any(|p| name.starts_with(p)),
            Edge::Caps => caps_edge_func(name).is_some(),
        }
    }
}

/// Link a nim program's units into one module on the bottom edge `edge`: the runtime
/// [`nim_runtime`] builds for it, plus the prebuilt guest libc's units ([`nim_libc_units`]) when
/// `libc` is given (`snprintf`, `strtod` and libm, which no hand-written shim carries; without them
/// those stay unbound manifest imports). The units are lowered once, in [`link_order`]
/// ([`lower_program`]): the runtime's discovery pass and the link itself both link that lowering,
/// which is all but the whole cost of a link (#1790). The program ships through
/// [`temen_opt::optimize_linked`] (its tiniest callees inlined, each function cleaned up without
/// folding floats, its blocks in reverse postorder). Every caller links through this, so a phase
/// built on the host and a program built in-guest by the self-hosted lane are one link.
///
/// The result is a powerbox entry (`_start` at func 0). Its manifest is the edge's (the personality's
/// ops, or the host's capabilities), plus the core's memory ops its heap grows with. Re-verify it like
/// any linked output.
///
/// `libs` are **C libraries** the program links beside the libc (#2294): encoded `.temeno` link
/// units, such as a host's C ABI that a nim library wraps. Each serves the program's `importc` procs
/// whose C names it exports ([`library_unit`]), and the other libraries' imports of those names
/// (#3178). Their functions take the on-ramp's ABI, the data-stack pointer first, in both
/// directions: a call to one passes `$sp`, and an `exportc` proc whose C name a library imports
/// takes one, as the library's callback (its heap, say). A library's other imports are the host's,
/// in the program's manifest.
///
/// `build` says how to build it ([`Build`]).
pub fn link_nim(
    units: &[WholeModule],
    edge: Edge,
    libc: Option<&[u8]>,
    libs: &[&[u8]],
    build: Build,
) -> Result<Module, LengError> {
    let units = &parse_whole(&link_order(units))?;
    let libs = libs
        .iter()
        .map(|l| decode_library(l))
        .collect::<Result<Vec<_>, _>>()?;
    // One lowering for both passes (#1790): the runtime's discovery link and this one.
    let program = lower_program(units, &libs)?;
    let mut runtime = runtime_for(units, &program, edge)?;
    if let Some(libc) = libc {
        runtime.extend(libc_units(libc, units)?);
    }
    let leaves = importc_leaves_of(units)?;
    // A library's function is exported under its C name too where another library imports that
    // name, so that libraries call each other (#3178): a JACL program calls its runtime, say, and
    // its `extern`s an application's C units. The link binds the name as it binds any import, and
    // two libraries that both export a name another imports fail it.
    let imported: Vec<Vec<String>> = libs
        .iter()
        .map(|l| l.imports.iter().map(|i| i.name.clone()).collect())
        .collect();
    runtime.extend(libs.into_iter().enumerate().map(|(k, l)| {
        let mut unit = library_unit(l, &leaves, |_| true);
        let called = unit
            .module
            .exports
            .iter()
            .filter(|e| {
                imported
                    .iter()
                    .enumerate()
                    .any(|(j, names)| j != k && names.contains(&e.name))
            })
            .map(|e| (e.name.clone(), e.func))
            .collect::<Vec<_>>();
        unit.exports.extend(called);
        unit
    }));
    let mut m = link_lowered(&program, &runtime, true, true)?;
    if !build.debug {
        m.debug_info = None;
    }
    Ok(temen_opt::optimize_linked(&m, build.opt))
}

/// Build a synthetic `CallSym` bridge unit for nim `importc` leaves served dynamically by external
/// Stage 4 PIC libraries (`pic_mods`, #3294).
///
/// `translate.rs` lowers `importc` calls to `CallImport` (host-cap form) under the nim-mangled
/// symbol name. Stage 4 PIC cross-library calls must execute `CallSym` against the shared library's
/// canonical C export name so `link_libraries` binds them through per-domain GOTs rather than the
/// capability table. Each 3-instruction stub (`i32.const 0` + `call.sym` + `return`) is bound by
/// `link_pic_unit_ref`, inlined into its callers by `temen_opt::optimize_linked`, and omitted from
/// the emitted unit's public exports.
fn pic_import_stubs_unit(
    leaves: &[(String, String)],
    pic_mods: &[Module],
    static_exports: &std::collections::BTreeSet<String>,
) -> Option<(temen_ir::LinkUnit, std::collections::BTreeSet<String>)> {
    let mut pic_sigs: std::collections::BTreeMap<&str, temen_ir::FuncType> =
        std::collections::BTreeMap::new();
    for m in pic_mods {
        for e in &m.exports {
            if let Some(f) = m.funcs.get(e.func as usize) {
                pic_sigs
                    .entry(e.name.as_str())
                    .or_insert_with(|| temen_ir::FuncType {
                        params: f.params.clone(),
                        results: f.results.clone(),
                    });
            }
        }
    }
    let mut types = Vec::new();
    let mut imports = Vec::new();
    let mut funcs = Vec::new();
    let mut exports = Vec::new();
    let mut internal_names = std::collections::BTreeSet::new();
    let mut imp_by_c: std::collections::BTreeMap<&str, u32> = std::collections::BTreeMap::new();
    let mut seen_nim: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();

    for (nim_sym, c_name) in leaves {
        if static_exports.contains(c_name.as_str()) || !seen_nim.insert(nim_sym.as_str()) {
            continue;
        }
        let Some(ft) = pic_sigs.get(c_name.as_str()) else {
            continue;
        };
        let imp_idx = if let Some(&idx) = imp_by_c.get(c_name.as_str()) {
            idx
        } else {
            let idx = imports.len() as u32;
            types.push(temen_ir::TypeEntry::Func(ft.clone()));
            imports.push(temen_ir::Import {
                name: c_name.clone(),
                shape: temen_ir::ImportShape::Func(idx),
                mode: temen_ir::ImportMode::Required,
            });
            imp_by_c.insert(c_name.as_str(), idx);
            idx
        };
        let n_params = ft.params.len() as u32;
        let dummy = n_params;
        let call_val = n_params + 1;
        let args: Vec<u32> = (0..n_params).collect();
        let ret_vals: Vec<u32> = (0..ft.results.len() as u32).map(|r| call_val + r).collect();
        let func_idx = funcs.len() as u32;
        let mut func = temen_ir::Func::new(ft.params.clone(), ft.results.clone());
        let call_inst = func.call_sym(imp_idx, dummy, &args);
        let ret_term = func.ret(&ret_vals);
        func.push_block(
            0,
            &ft.params,
            &[temen_ir::Inst::ConstI32(0), call_inst],
            ret_term,
        );
        funcs.push(func);
        exports.push((nim_sym.clone(), func_idx));
        internal_names.insert(nim_sym.clone());
    }
    if funcs.is_empty() {
        return None;
    }
    Some((
        temen_ir::LinkUnit {
            module: Module {
                funcs,
                imports,
                types,
                ..Module::default()
            },
            exports,
            ..Default::default()
        },
        internal_names,
    ))
}

/// Link a nim program's units into a **Stage 4 PIC [`temen_ir::LinkUnit`]** (`KIND_OBJECT`, #3294)
/// suitable for `compile_library_cranelift` / `compile_library_bytecode` and `link_libraries`.
///
/// `libs` are statically merged C library units (identical to [`link_nim`]). `pic_imports` are
/// external compile-once PIC library `.temeno` units (e.g. `libtemen_alloc`, `unir_cabi`) whose
/// bodies are **not** copied into the output: `lower_selected` inspects them only to give both
/// `importc` calls and `exportc` callbacks the C on-ramp `$sp` ABI, and their exported symbols
/// remain typed PIC imports bound through per-domain GOTs at `link_libraries` time.
pub fn link_nim_pic_unit(
    units: &[WholeModule],
    edge: Edge,
    libc: Option<&[u8]>,
    libs: &[&[u8]],
    pic_imports: &[&[u8]],
    build: Build,
) -> Result<temen_ir::LinkUnit, LengError> {
    let units = &parse_whole(&link_order(units))?;
    let static_mods = libs
        .iter()
        .map(|l| decode_library(l))
        .collect::<Result<Vec<_>, _>>()?;
    let pic_mods = pic_imports
        .iter()
        .map(|l| decode_library(l))
        .collect::<Result<Vec<_>, _>>()?;
    let all_mods: Vec<Module> = static_mods.iter().chain(&pic_mods).cloned().collect();

    // Lower with runtime heap seeding in `_start` so `data.top` and `__heap_base` resolve across
    // all dynamically linked libraries at `link_libraries` time.
    let program = lower_selected(units, true, true, &all_mods)?;
    let mut runtime = runtime_for(units, &program, edge)?;
    if let Some(libc) = libc {
        runtime.extend(libc_units(libc, units)?);
    }
    let leaves = importc_leaves_of(units)?;

    let pic_export_names: std::collections::BTreeSet<String> = pic_mods
        .iter()
        .flat_map(|m| m.exports.iter().map(|e| e.name.clone()))
        .collect();
    let static_export_names: std::collections::BTreeSet<String> = static_mods
        .iter()
        .flat_map(|m| m.exports.iter().map(|e| e.name.clone()))
        .collect();

    // Do not let static libc/compute stubs shadow or collide with dynamically imported PIC exports
    // (such as `libtemen_alloc`'s `malloc`/`realloc`).
    if !pic_export_names.is_empty() {
        let shadowed_nim_syms: std::collections::BTreeSet<&str> = leaves
            .iter()
            .filter(|(_, c)| {
                pic_export_names.contains(c.as_str()) && !static_export_names.contains(c.as_str())
            })
            .map(|(sym, _)| sym.as_str())
            .collect();
        for rt in &mut runtime {
            rt.exports.retain(|(name, _)| {
                !pic_export_names.contains(name.as_str())
                    && !shadowed_nim_syms.contains(name.as_str())
            });
        }
    }

    // Statically linked C libraries (`libs`), identical to `link_nim`.
    let imported: Vec<Vec<String>> = static_mods
        .iter()
        .map(|l| l.imports.iter().map(|i| i.name.clone()).collect())
        .collect();
    runtime.extend(static_mods.into_iter().enumerate().map(|(k, l)| {
        let mut unit = library_unit(l, &leaves, |_| true);
        let called = unit
            .module
            .exports
            .iter()
            .filter(|e| {
                imported
                    .iter()
                    .enumerate()
                    .any(|(j, names)| j != k && names.contains(&e.name))
            })
            .map(|e| (e.name.clone(), e.func))
            .collect::<Vec<_>>();
        unit.exports.extend(called);
        unit
    }));

    // Add CallSym bridge stubs for dynamic PIC library imports; they are stripped from the final
    // public export list after `link_pic_unit_ref` resolves the nim callers to them.
    let mut internal_stub_exports = std::collections::BTreeSet::new();
    if let Some((stubs, names)) = pic_import_stubs_unit(&leaves, &pic_mods, &static_export_names) {
        runtime.push(stubs);
        internal_stub_exports = names;
    }

    let link_units: Vec<temen_ir::LinkUnitRef> = program
        .iter()
        .chain(&runtime)
        .map(temen_ir::LinkUnitRef::from)
        .collect();
    let mut unit = temen_ir::link_pic_unit_ref(&link_units)
        .map_err(|e| LengError::Malformed(format!("pic link failed: {e:?}")))?;
    if !internal_stub_exports.is_empty() {
        unit.module
            .exports
            .retain(|e| !internal_stub_exports.contains(&e.name));
    }
    if !build.debug {
        unit.module.debug_info = None;
    }
    let optimized = temen_opt::optimize_linked(&unit.module, build.opt);
    let exports = optimized
        .exports
        .iter()
        .map(|e| (e.name.clone(), e.func))
        .collect();
    let data_exports = optimized.data_exports.clone();
    Ok(temen_ir::LinkUnit {
        module: optimized,
        exports,
        data_exports,
    })
}

/// How [`link_nim`] builds a program: what `temen-link`'s `-g` and `--opt:` ask for. The default is
/// a release build at the default level, as `temen-link` links with neither.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Build {
    /// A **debug build** keeps the units' debug info. A **release build** drops it, so no engine pays
    /// for it (#2186): nim code carries none, but the prebuilt libc carries its own, for a debugger to
    /// step into, and the Cranelift JIT captures every explicit trap's backtrace in a module that has
    /// any.
    pub debug: bool,
    /// How hard the link optimizes the program: `--opt:speed` for a program whose hot loops call
    /// small procs, at a cost in size and compile time (#2816).
    pub opt: LinkOpt,
}

pub use temen_opt::LinkOpt;

/// The order a nim program's modules link in: the `system` module first, then the rest by stem. A
/// program is a set of modules, so whichever order a caller lists them in — a build plan's, a
/// directory walk's, the host's differentialling a guest's link — the same set links to the same
/// module, byte for byte.
///
/// `system` first is #1051's belt-and-suspenders. The real fix for #1051 is the heap seed in
/// [`synth_start_unit`] — without it the guest heap arena started at 0 and overlapped placed static
/// data, so a heap allocation could reuse a program's `LongString` const and `add`/realloc would
/// scribble its length (`write` then dumps stray bytes). That corruption surfaced only for some link
/// orders (whichever placed a referenced const where an allocation landed), which looked like
/// `temen_ir::link` was order-sensitive — it is not; its address arithmetic is order-independent
/// (#1054). The `_start` entry is func 0 via the synthesized start unit, not unit position, so any
/// order is safe.
fn link_order<'a>(units: &[WholeModule<'a>]) -> Vec<WholeModule<'a>> {
    let mut ordered: Vec<WholeModule<'a>> = units
        .iter()
        .map(|u| WholeModule {
            stem: u.stem,
            src: u.src,
        })
        .collect();
    ordered.sort_by_key(|u| (!u.stem.starts_with("sysv"), u.stem));
    ordered
}

/// The **runtime** a nim program links against on `edge`: the compute shim, the edge's units and the
/// heap hook. [`link_nim`] links with it; a caller (or the #1054 order-independence test) can also link
/// whole units against it with [`link_whole_powerbox_manifest`] directly. The result does not depend
/// on the units' order, only on which leaves and system calls the program references, so one build
/// serves every permutation.
///
/// Two link passes over one lowering of the units ([`lower_program`], shared with [`link_nim`]'s own
/// link, #1790). Pass 1 links them against the compute shim alone ([`nim_compute_exports`]), so the
/// system calls survive as retained imports: their nim names (`sysWrite.0.` …) are not known until
/// link. Then the edge takes what it serves:
///
/// - The leaves [`Edge::takes`] names leave the compute shim, whose versions of them are stubs:
///   `quit` returns, a panic's message is dropped, and there is no file, process or working
///   directory.
/// - The retained system calls and the withheld leaves bind to the edge's units: [`CAPS_EDGE`] on
///   [`Edge::Caps`]; on [`Edge::Posix`], [`POSIX_OPEN_ADAPTER`], [`POSIX_MMAP_ADAPTER`] and the
///   generated POSIX edge ([`posix_edge_unit`]).
pub fn nim_runtime(
    units: &[WholeModule],
    edge: Edge,
) -> Result<Vec<temen_ir::LinkUnit>, LengError> {
    let units = &parse_whole(units)?;
    runtime_for(units, &lower_program(units, &[])?, edge)
}

/// [`nim_runtime`] over `program`, the units already lowered ([`lower_program`]), so the link that
/// follows lowers nothing again.
fn runtime_for(
    units: &[Parsed],
    program: &[temen_ir::LinkUnit],
    edge: Edge,
) -> Result<Vec<temen_ir::LinkUnit>, LengError> {
    let (mut compute_exports, m1) = nim_compute_exports(units, program)?;
    // The shapes the edge serves its withheld leaves at, captured before the shim loses them: a
    // withheld leaf is no longer a shim export, and it is not a pass-1 import either (pass 1 bound
    // it to the shim), so this is the only place its nim-side signature is still visible.
    let shim = temen_text::parse_module(POWERBOX_COMPUTE_SHIM)
        .map_err(|e| LengError::Malformed(format!("compute shim parse: {e:?}")))?;
    let withheld: Vec<(String, temen_ir::FuncType)> = compute_exports
        .iter()
        .filter(|(n, _)| edge.takes(n))
        .map(|(n, i)| {
            let f = &shim.funcs[*i as usize];
            (
                n.clone(),
                temen_ir::FuncType {
                    params: f.params.clone(),
                    results: f.results.clone(),
                },
            )
        })
        .collect();
    compute_exports.retain(|(n, _)| !edge.takes(n));
    match edge {
        Edge::Posix(personality) => {
            posix_runtime(units, compute_exports, &m1, withheld, personality)
        }
        Edge::Caps => caps_runtime(compute_exports, &m1, &withheld),
    }
}

/// [`nim_runtime`] on the capability edge: the compute shim, [`CAPS_EDGE`] serving each of
/// [`CAPS_EDGE_LEAVES`] the program has, and the heap hook. The program's imports are then the host's
/// alone: the edge's capabilities and the core's memory ops ([`HEAP_GROW`]).
fn caps_runtime(
    compute_exports: Vec<(String, u32)>,
    m1: &Module,
    withheld: &[(String, temen_ir::FuncType)],
) -> Result<Vec<temen_ir::LinkUnit>, LengError> {
    let mut exports: Vec<(String, u32)> = Vec::new();
    // A leaf can arrive both ways: retained by pass 1, then widened into the shim's set, then withheld.
    for n in m1
        .imports
        .iter()
        .map(|i| &i.name)
        .chain(withheld.iter().map(|(n, _)| n))
    {
        if let Some(f) = caps_edge_func(n) {
            if exports.iter().all(|(e, _)| e != n) {
                exports.push((n.clone(), f));
            }
        }
    }
    let edge = temen_ir::LinkUnit {
        module: temen_text::parse_module(CAPS_EDGE)
            .map_err(|e| LengError::Malformed(format!("capability edge parse: {e:?}")))?,
        exports,
        ..Default::default()
    };
    Ok(vec![
        compute_shim_unit(compute_exports)?,
        edge,
        heap_grow_unit()?,
    ])
}

/// The **compute-shim link unit alone**, exporting exactly the pure-compute leaves `units` reference,
/// on the shim's own fixed heap ([`SHIM_HEAP_FIXED`], in [`FIXED_HEAP_WINDOW`]) and with no edge: the
/// system calls stay **retained imports**, for a caller to bind by name. Same discovery, same table
/// as [`nim_runtime`]: one route through the compute bottom edge.
pub fn nim_compute_shim_unit(units: &[WholeModule]) -> Result<temen_ir::LinkUnit, LengError> {
    let units = &parse_whole(units)?;
    let mut exports = nim_compute_exports(units, &lower_program(units, &[])?)?.0;
    exports.push((HEAP_GROW_HOOK.to_string(), SHIM_HEAP_FIXED));
    let mut unit = compute_shim_unit(exports)?;
    unit.module.memory = Some(FIXED_HEAP_WINDOW);
    Ok(unit)
}

/// Bottom-edge leaves the **personality** serves for real, so [`Edge::Posix`] takes them from
/// [`POWERBOX_COMPUTE_SHIM`]'s stubs and its POSIX edge forwards each to the op of the same C name
/// ([`posix_edge_unit`]), argument for argument. A leaf that needs reconciling (a NUL-terminated
/// path where the op wants `(ptr, len)`) belongs in [`POSIX_OPEN_ADAPTER`] instead, not here.
///
/// - `getcwd` → the matching `temen_posix` op. Bound to the shim it returns NULL and nim's
///   `getCurrentDir()` raises, which is right for the capability edge and wrong where a real cwd
///   exists.
/// - `fstat` → the matching `temen_posix` op. Bound to the shim it reports **size 0**, so
///   `memfiles.open` (`open` + `fstat` + `mmap`) maps every file as empty and the program reads a
///   zero-length buffer rather than its input — #1595.
/// - `cExitSys` → the personality's `exit`, which ends the domain with `Trap::Exit` exactly as the
///   `Exit` capability does. Not the shim: its stub is `func (i32) -> () { return }` — so `quit()` *returns*
///   and the program runs on past the error path that called it. nimsem printed `command expected`
///   three times and then `command missing` where native printed it once and stopped. Every nim CLI
///   error path is built on `quit`, so on this route none of them ended the program.
/// - `cWriteErr` → the personality's `write`: `panics.nim`'s `write(2, …)`, a panic's message. The
///   shim's stub drops it, so a program that panicked said nothing about why.
/// - `fork` / `execve` / `wait4` / `exitnow` → the `temen_posix` process ops (#1609). These four
///   join **together**, because `execShellCmd` is all of them or none: nimony's `os` inlines
///   `fork` + `execve("/bin/sh", ["-c", cmd])` + `waitpid` (itself an inline wrapper over
///   `wait4`), with `exitnow(127)` on the child's failure path. Any one left on the shim's
///   fail-closed stub makes the whole sequence report failure, and *which* one is invisible from
///   the outside — the symptom is only a non-zero shell-out. `execve` and `wait4` are what
///   `OP_EXECVE`/`OP_WAIT4` exist to serve.
/// - `pipe` / `dup2` / `close` → a process's pipes (#763): `osproc.startProcess` wires a child's
///   stdio to pipes this way whenever the caller reads its output (`execCmdEx`, and so nimony's
///   compile-time evaluation). On the stubs `pipe` failed and nothing could be started. The edge
///   ([`posix_edge_unit`]) makes `pipe` a core pipe, as C's is.
/// - `pspawn` → the personality's spawn. A program built for Temen starts its processes with it
///   instead of `fork` + `execve`, so a program that never forks can run on the emitted tier.
const POSIX_SERVED_LEAVES: &[&str] = &[
    "getcwd",
    "cExitSys",
    "cWriteErr",
    "fstat",
    "execve",
    "fork",
    "wait4",
    "exitnow",
    "pipe",
    "dup2",
    "close",
    "pspawn",
    "read.",
    "write.",
];

/// [`nim_runtime`] on the **POSIX edge**: the syscalls forwarded to a real `temen_posix`
/// personality, so a program that opens and reads files (`nifler2 parse in.nim out.nif`) works,
/// through [`POSIX_OPEN_ADAPTER`] (the path ops' NUL walk), [`POSIX_MMAP_ADAPTER`], and the generated
/// POSIX edge ([`posix_edge_unit`]). `compute_exports` has already lost the leaves the edge takes,
/// which arrive as `withheld` with their shim shapes.
///
/// **The linked program imports the personality's own names** (#1668), exactly as `personality`
/// publishes them — `__px_write`, `__px_open`, … — so it binds the way a chibicc command does: by the
/// same table at root, and through the personality's vtable in an `execve`'d image. Before, the
/// manifest carried nimony's mangled leaf names, which only temen-run's root linker could match.
/// Besides those it imports only the core's memory ops its heap grows with ([`HEAP_GROW`]:
/// `vm_map`, `vm_page_size`), which every host binds to the program's own window, as it does an
/// on-ramp command's.
fn posix_runtime(
    units: &[Parsed],
    mut compute_exports: Vec<(String, u32)>,
    m1: &Module,
    withheld: Vec<(String, temen_ir::FuncType)>,
    personality: PersonalityVtable,
) -> Result<Vec<temen_ir::LinkUnit>, LengError> {
    // `sysOpen`'s nim name is only known once the program is linked (pass 1's retained imports).
    let mut opens: Vec<(String, u32)> = m1
        .imports
        .iter()
        .filter(|i| i.name.starts_with("sysOpen"))
        .map(|i| (i.name.clone(), 0))
        .collect();
    // `std/posix`'s plain `open` (what `memfiles.open` calls) is a *compute leaf* bound to the
    // shim's fail-closed stub, not a retained import — so it never reached the adapter and every
    // memory-mapped read failed while `readFile` worked (#1595). Take the name off the shim and
    // give it the adapter's second entry point, whose `mode` is `i32` rather than `sysOpen`'s `i64`.
    opens.extend(
        compute_exports
            .iter()
            .filter(|(n, _)| n.starts_with("open"))
            .map(|(n, _)| (n.clone(), 1)),
    );
    compute_exports.retain(|(n, _)| !n.starts_with("open"));
    // `unlink` and `c_rename`/`rename`, for the same reason and by the same route. nim writes a file
    // **atomically** — `vfs.writeBytes` writes a temp then renames it into place, and removes the
    // temp if anything fails — so a stubbed `rename` means every file write fails at the last step,
    // after the work is done. Both need the NUL walk: C passes terminated strings where the ops take
    // `(ptr, len)`, exactly as `open` does.
    opens.extend(
        compute_exports
            .iter()
            .filter(|(n, _)| n.starts_with("unlink"))
            .map(|(n, _)| (n.clone(), 2)),
    );
    opens.extend(
        compute_exports
            .iter()
            .filter(|(n, _)| n.starts_with("c_rename") || n.starts_with("rename."))
            .map(|(n, _)| (n.clone(), 3)),
    );
    // `stat`/`lstat` (the memfs has no symlinks, so they are the same answer). This is the leaf that
    // decides whether the *compiler* can run at all: every `fileExists` on the shim's stub said no,
    // so nimsem quit with `cannot find <input>` before doing any work. `fstat` is deliberately not
    // matched — it takes an fd, needs no walk, and the host serves it directly
    // (`POSIX_SERVED_LEAVES`).
    opens.extend(
        compute_exports
            .iter()
            .filter(|(n, _)| n.starts_with("stat") || n.starts_with("lstat"))
            .map(|(n, _)| (n.clone(), 4)),
    );
    // `chdir` (#1668): the same walk, and the same bug until now — it was bound argument-for-argument,
    // handing the op a C string where it takes `(ptr, len)`.
    opens.extend(
        m1.imports
            .iter()
            .map(|i| &i.name)
            .chain(compute_exports.iter().map(|(n, _)| n))
            .filter(|n| n.starts_with("chdir"))
            .map(|n| (n.clone(), 5)),
    );
    compute_exports.retain(|(n, _)| {
        !n.starts_with("unlink")
            && !n.starts_with("c_rename")
            && !n.starts_with("rename.")
            && !n.starts_with("stat")
            && !n.starts_with("lstat")
            && !n.starts_with("chdir")
    });
    // One entry per name: a leaf can reach this list twice — retained by pass 1, then widened into the
    // shim's set — and a link unit exporting a name twice is a duplicate symbol.
    let mut seen = std::collections::BTreeSet::new();
    opens.retain(|(n, _)| seen.insert(n.clone()));
    let open_adapter = temen_ir::LinkUnit {
        module: temen_text::parse_module(POSIX_OPEN_ADAPTER)
            .map_err(|e| LengError::Malformed(format!("posix open adapter parse: {e:?}")))?,
        exports: opens,
        ..Default::default()
    };
    // **`mmap` changes hands** (#1595). nim maps files to read them, and the shim's `mmap` is the
    // page allocator — it ignores `fd`, so a file-backed mapping is uninitialized heap. Hand
    // the name to `POSIX_MMAP_ADAPTER` and re-export the shim's func to it under a private alias,
    // so the allocator itself is still the one the shim owns.
    let mmaps: Vec<(String, u32)> = compute_exports
        .iter()
        .filter(|(n, _)| n.starts_with("mmap"))
        .map(|(n, _)| (n.clone(), 0))
        .collect();
    let mmap_adapter = if mmaps.is_empty() {
        // A program that never maps anything (it links no `mmap` leaf) needs no adapter, and
        // adding one would leave `read`/`lseek` imports nothing binds.
        None
    } else {
        let anon_idx = compute_exports
            .iter()
            .find(|(n, _)| n.starts_with("mmap"))
            .map(|(_, i)| *i)
            .expect("mmaps is non-empty");
        compute_exports.retain(|(n, _)| !n.starts_with("mmap"));
        compute_exports.push((MMAP_ANON_ALIAS.to_string(), anon_idx));
        Some(temen_ir::LinkUnit {
            module: temen_text::parse_module(POSIX_MMAP_ADAPTER)
                .map_err(|e| LengError::Malformed(format!("posix mmap adapter parse: {e:?}")))?,
            exports: mmaps,
            ..Default::default()
        })
    };
    let mut out = vec![compute_shim_unit(compute_exports)?, open_adapter];
    out.extend(mmap_adapter);
    out.push(heap_grow_unit()?);
    // #1668 — **the POSIX edge**: every leaf nothing above serves, forwarded to the personality op of
    // the same C name. The leaves the pass-1 link retained, and the ones withheld from the shim — less
    // any a unit above now exports (pass 1 *widens* the shim with leaves it finds among its own
    // retained imports, so "retained in pass 1" does not mean "unserved").
    let claimed = |n: &str| out.iter().any(|u| u.exports.iter().any(|(e, _)| e == n));
    let mut leaves: Vec<(String, temen_ir::FuncType)> = m1
        .imports
        .iter()
        .filter_map(|i| {
            let (p, r) = import_sig(m1, i)?;
            Some((
                i.name.clone(),
                temen_ir::FuncType {
                    params: p.to_vec(),
                    results: r.to_vec(),
                },
            ))
        })
        .collect();
    // A leaf can arrive both ways: retained by pass 1, then widened into the shim's set, then withheld.
    for (n, t) in withheld {
        if leaves.iter().all(|(m, _)| *m != n) {
            leaves.push((n, t));
        }
    }
    leaves.retain(|(n, _)| !claimed(n));
    let edge = posix_edge_unit(&leaves, &importc_leaves_of(units)?, personality)?;
    out.push(edge);
    check_personality_imports(&out, personality)?;
    Ok(out)
}

/// Links one or more `.temeno` units into a Stage 4 PIC §14 child unit exporting `_start`
/// (`(i64) -> (i64)`, calling `entry_sym` via `CallSym` + `DataTop`) (`#3522`).
///
/// Symbols exported by `pic_extern_bytes` (scanned in O(header) via `scan_unit`) stay as dynamic
/// `CallSym` imports; if `pic_extern_bytes` is non-empty, any remaining non-platform function
/// import not exported by `pic_extern_bytes` fails the link fail-closed.
pub fn link_pic_child_units(
    entry_sym: &str,
    unit_bytes: &[&[u8]],
    pic_extern_bytes: &[&[u8]],
    seed_heap_base: bool,
    min_memory_log2: Option<u8>,
    build: Build,
) -> Result<temen_ir::LinkUnit, LengError> {
    if unit_bytes.is_empty() {
        return Err(LengError::Malformed(
            "link_pic_child_units requires at least one input unit".into(),
        ));
    }
    let mut extern_exports = std::collections::BTreeSet::new();
    for &bytes in pic_extern_bytes {
        let scanned = temen_encode::scan_unit(bytes)
            .map_err(|e| LengError::Malformed(format!("pic-extern scan failed: {e:?}")))?;
        if let Some((exports, _)) = scanned.unit_symbol_summary() {
            extern_exports.extend(exports);
        } else {
            let m = temen_encode::decode_unit(bytes)
                .map_err(|e| LengError::Malformed(format!("pic-extern decode failed: {e:?}")))?;
            for e in &m.exports {
                extern_exports.insert(e.name.clone());
            }
            for de in &m.data_exports {
                extern_exports.insert(de.name.clone());
            }
        }
    }

    let mut units = Vec::with_capacity(unit_bytes.len());
    for &bytes in unit_bytes {
        let module = temen_encode::decode_unit(bytes)
            .map_err(|e| LengError::Malformed(format!("unit decode failed: {e:?}")))?;
        let exports = module
            .exports
            .iter()
            .map(|e| (e.name.clone(), e.func))
            .collect();
        let data_exports = module.data_exports.clone();
        units.push(temen_ir::LinkUnit {
            module,
            exports,
            data_exports,
        });
    }

    let entry_ft = units
        .iter()
        .find_map(|u| {
            u.exports
                .iter()
                .find(|(n, _)| n == entry_sym)
                .and_then(|&(_, fidx)| u.module.funcs.get(fidx as usize))
                .map(|f| temen_ir::FuncType {
                    params: f.params.clone(),
                    results: f.results.clone(),
                })
        })
        .ok_or_else(|| {
            LengError::Malformed(format!(
                "entry symbol `{entry_sym}` not exported by any input unit"
            ))
        })?;

    let start_unit =
        temen_ir::synth_pic_child_start_unit(entry_sym, &entry_ft, seed_heap_base, min_memory_log2)
            .map_err(LengError::Malformed)?;

    let mut refs = Vec::with_capacity(units.len() + 1);
    refs.push(temen_ir::LinkUnitRef::from(&start_unit));
    for u in &units {
        refs.push(temen_ir::LinkUnitRef::from(u));
    }
    let mut linked = temen_ir::link_pic_unit_ref(&refs)
        .map_err(|e| LengError::Malformed(format!("pic child link failed: {e:?}")))?;

    if !pic_extern_bytes.is_empty() {
        let unresolved: Vec<&str> = linked
            .module
            .imports
            .iter()
            .map(|imp| imp.name.as_str())
            .filter(|n| {
                !n.starts_with("vm_")
                    && !matches!(*n, "write" | "stdout" | "stdin" | "stderr" | "exit")
                    && !extern_exports.contains(*n)
            })
            .collect();
        if !unresolved.is_empty() {
            return Err(LengError::Malformed(format!(
                "unresolved imports: {}",
                unresolved.join(", ")
            )));
        }
    }

    if !build.debug {
        linked.module.debug_info = None;
    }
    if build.opt == LinkOpt::Speed {
        let optimized = temen_opt::optimize_linked(&linked.module, build.opt);
        let exports = optimized
            .exports
            .iter()
            .map(|e| (e.name.clone(), e.func))
            .collect();
        let data_exports = optimized.data_exports.clone();
        return Ok(temen_ir::LinkUnit {
            module: optimized,
            exports,
            data_exports,
        });
    }
    Ok(linked)
}

/// **`temen-link -o:<out.temen> [-g] [--opt:speed] [--edge:posix|caps] [--libc:<path>] <main.c.nif> <dep.c.nif>... [<lib.temeno>...]`**,
/// the command nimony's Temen backend plans after dead-code elimination (#1609): link a program's
/// `.c.nif` modules with [`link_nim`], against the prebuilt guest libc (`/lib/temen/libc.temeno`
/// unless `--libc:` names another; linked without one if it is absent), and write the encoded module.
/// An input ending in `.temeno` is a C library unit, one of [`link_nim`]'s `libs` (#2294): that is
/// how a `{.link.}` pragma names one, which nimony passes after the modules, as a C build does a
/// static library. The program links on the POSIX edge, over `personality`'s ops, unless
/// `--edge:caps` asks for the capability edge ([`Edge`]); nimony's own build links on POSIX. A
/// release build unless `-g` asks for a debug build, as `cc -g` does, at the default level unless
/// `--opt:speed` asks for a speed link ([`Build`]). nimony's own build does not ask for one, so its
/// tools link at the default level, for their compile time.
///
/// With **`--pic-child:<entry_sym>`** (`#3522`), links `.temeno` input units directly into a
/// Stage 4 PIC §14 child unit exporting `_start` via [`link_pic_child_units`] (accepting
/// `--pic-extern:<lib.temeno>` / `--pic-import:<lib.temeno>`, `--seed-heap-base`, and
/// `--memory:<log2>`).
///
/// It reaches files only through `read` and `write`. The in-guest `temen-link` passes the
/// personality's file ops; an embedder that serves the command natively passes its filesystem. Either
/// way it is this function, so a module linked either way is the same module.
///
/// Returns the exit status: `0`, `1` bad arguments, `2` an input unreadable, `3` the link refused,
/// `4` the output unwritable.
pub fn link_command(
    args: &[&str],
    personality: PersonalityVtable,
    read: &mut dyn FnMut(&str) -> Option<Vec<u8>>,
    write: &mut dyn FnMut(&str, &[u8]) -> bool,
) -> i32 {
    let mut out = None;
    let mut libc_path = "/lib/temen/libc.temeno";
    let mut build = Build::default();
    let mut edge = Edge::Posix(personality);
    let mut emit_link_unit = false;
    let mut pic_child_entry: Option<&str> = None;
    let mut seed_heap_base = false;
    let mut min_memory_log2: Option<u8> = None;
    let mut pic_import_paths = Vec::new();
    let mut inputs = Vec::new();
    for &a in args {
        if let Some(o) = a.strip_prefix("-o:") {
            out = Some(o);
        } else if let Some(l) = a.strip_prefix("--libc:") {
            libc_path = l;
        } else if a == "-g" {
            build.debug = true;
        } else if a == "--link-unit" {
            emit_link_unit = true;
        } else if let Some(entry) = a.strip_prefix("--pic-child:") {
            if entry.is_empty() {
                return 1;
            }
            pic_child_entry = Some(entry);
        } else if a == "--seed-heap-base" {
            seed_heap_base = true;
        } else if let Some(m) = a.strip_prefix("--memory:") {
            let Ok(log2) = m.parse::<u8>() else {
                return 1;
            };
            min_memory_log2 = Some(log2);
        } else if let Some(p) = a
            .strip_prefix("--pic-import:")
            .or_else(|| a.strip_prefix("--pic-extern:"))
            .or_else(|| a.strip_prefix("--dynamic:"))
        {
            pic_import_paths.push(p);
        } else if let Some(o) = a.strip_prefix("--opt:") {
            build.opt = match o {
                "speed" => LinkOpt::Speed,
                _ => return 1,
            };
        } else if let Some(e) = a.strip_prefix("--edge:") {
            edge = match e {
                "posix" => Edge::Posix(personality),
                "caps" => Edge::Caps,
                _ => return 1,
            };
        } else {
            inputs.push(a);
        }
    }
    if !pic_import_paths.is_empty() && !emit_link_unit && pic_child_entry.is_none() {
        return 1;
    }
    if (seed_heap_base || min_memory_log2.is_some()) && pic_child_entry.is_none() {
        return 1;
    }
    if emit_link_unit && pic_child_entry.is_some() {
        return 1;
    }
    let Some(out) = out.filter(|_| !inputs.is_empty()) else {
        return 1;
    };
    let mut srcs = Vec::new();
    let mut libs = Vec::new();
    for &p in &inputs {
        let Some(bytes) = read(p) else { return 2 };
        if p.ends_with(".temeno") {
            libs.push(bytes);
            continue;
        }
        // A module's stem is its file's name to the first dot: `nimcache/t/x/sysvq0asl.c.nif`.
        let name = p.rsplit('/').next().unwrap_or(p);
        let stem = name.split('.').next().unwrap_or(name);
        srcs.push((stem, nif_text(&bytes).into_owned()));
    }
    let mut pic_imports = Vec::with_capacity(pic_import_paths.len());
    for &p in &pic_import_paths {
        let Some(bytes) = read(p) else { return 2 };
        pic_imports.push(bytes);
    }
    let libs: Vec<&[u8]> = libs.iter().map(Vec::as_slice).collect();
    let pic_refs: Vec<&[u8]> = pic_imports.iter().map(Vec::as_slice).collect();
    if let Some(entry_sym) = pic_child_entry {
        if !srcs.is_empty() || libs.is_empty() {
            return 1;
        }
        let Ok(unit) = link_pic_child_units(
            entry_sym,
            &libs,
            &pic_refs,
            seed_heap_base,
            min_memory_log2,
            build,
        ) else {
            return 3;
        };
        if !write(out, &temen_encode::encode_unit(&unit.module)) {
            return 4;
        }
        return 0;
    }
    let units: Vec<WholeModule> = srcs
        .iter()
        .map(|(stem, src)| WholeModule { stem, src })
        .collect();
    let libc = read(libc_path);
    if emit_link_unit {
        let Ok(unit) = link_nim_pic_unit(&units, edge, libc.as_deref(), &libs, &pic_refs, build)
        else {
            return 3;
        };
        if !write(out, &temen_encode::encode_unit(&unit.module)) {
            return 4;
        }
        return 0;
    }
    let Ok(module) = link_nim(&units, edge, libc.as_deref(), &libs, build) else {
        return 3;
    };
    if !write(out, &temen_encode::encode_module(&module)) {
        return 4;
    }
    0
}

/// The personality's published op vocabulary — what `temen_posix::cap_vtable()` returns: each op's
/// import name (`__px_<op>`) and its exact signature, op number = position.
///
/// temen-leng cannot depend on the personality (it is compiled to a guest itself, and the personality
/// pulls in the engines), so the caller hands the vocabulary in as data. It is the **one** convention
/// a program's POSIX imports are spelled in (#1668): a nim program linked against it imports exactly
/// what a chibicc command does, so the same binding serves both — at root, and in an `execve`'d image
/// whose only authority is the personality it carried.
pub type PersonalityVtable<'a> = (&'a [String], &'a [temen_ir::FuncType]);

fn valtype_text(t: ValType) -> &'static str {
    match t {
        ValType::I32 => "i32",
        ValType::I64 => "i64",
        ValType::F32 => "f32",
        ValType::F64 => "f64",
        // Only integers reach a forwarder (the edge refuses anything else); this spelling only ever
        // lands in that refusal's message.
        _ => "?",
    }
}

fn functype_text(params: &[ValType], results: &[ValType]) -> String {
    let join = |ts: &[ValType]| {
        ts.iter()
            .map(|t| valtype_text(*t))
            .collect::<Vec<_>>()
            .join(", ")
    };
    format!("({}) -> ({})", join(params), join(results))
}

/// #1668 — the **POSIX edge**: a generated forwarder for each argument-for-argument syscall leaf,
/// calling the personality op of the same C name.
///
/// Nimony spells these leaves as mangled nim symbols (`sysWrite.0.`, `getcwd.0.pososrh1q1`), and until
/// now they reached the manifest that way and a host-side table matched them by name prefix — a
/// second vocabulary only temen-run's root linker knew, so an `execve`'d nim program could bind none of
/// them. The leaf's `importc` C name *is* the personality's name for it (`_exit` aside), so the edge is
/// derived rather than listed: C name → `__px_<name>` in `personality`, with the shape reconciled
/// mechanically — each `i32` argument sign-extended to the op's `i64`, the `i64` result narrowed to what
/// the leaf declares or dropped.
///
/// Only a leaf whose arity matches its op is forwarded. A mismatch means the ABIs genuinely differ — a
/// C string where the op takes `(ptr, len)` — and belongs in [`POSIX_OPEN_ADAPTER`]'s walk; it is an
/// error here, so it cannot be bound wrong in silence. Two exceptions, both named: `fork`, whose op
/// takes an unused operand the leaf does not have; and the guest libc's streams and exit
/// (`stream_write`, `stream_read`, `stderr` and `exit`, [`LIBC_CAP_STUBS`]), which are fds 1, 0 and 2
/// and the process's exit.
///
/// **Pipes are the core's** (#972, #763), as a C guest's are (`demos/bash/bash_shim.c`): `pipe`
/// mints a core pipe (the self-namespace op `CAP_SELF_PIPE`), whose read end parks while writers
/// remain and reads EOF only when they are gone, and adopts its two ends as fds (`pipe_adopt`). A
/// transfer the personality cannot make itself, on such an fd, answers a **tag**
/// (`PIPE_TAG_BASE - handle`), and `read`/`write`/`close` re-issue it on that core end (see
/// [`EdgeBody`]). The personality's own `pipe` op is an in-personality FIFO whose empty read is EOF:
/// a parent reading a child's output would see the end before the child wrote a byte.
fn posix_edge_unit(
    leaves: &[(String, temen_ir::FuncType)],
    importc: &[(String, String)],
    personality: PersonalityVtable,
) -> Result<temen_ir::LinkUnit, LengError> {
    let (px_names, px_sigs) = personality;
    let op = |c: &str| {
        let name = format!("__px_{c}");
        px_names
            .iter()
            .position(|n| *n == name)
            .map(|i| (name, &px_sigs[i]))
    };
    // (export name, leaf shape, op name, op shape, leading constant args, body)
    let mut fwds: Vec<(
        String,
        temen_ir::FuncType,
        String,
        temen_ir::FuncType,
        Vec<i64>,
        EdgeBody,
    )> = Vec::new();
    for (name, shape) in leaves {
        let Some((_, c)) = importc.iter().find(|(s, _)| s == name) else {
            continue; // not an `importc` leaf: left to whatever else serves it (or reported unbound)
        };
        let c = if c == "_exit" { "exit" } else { c.as_str() };
        let (c, body) = match c {
            "pipe" | "pipe2" => ("pipe_adopt", EdgeBody::Pipe),
            "read" => ("read", EdgeBody::Tagged(0)),
            "write" => ("write", EdgeBody::Tagged(1)),
            "close" => ("close", EdgeBody::Tagged(2)),
            c => (c, EdgeBody::Plain),
        };
        let Some((opname, opsig)) = op(c) else {
            continue; // not a personality op: left retained, as before
        };
        if body == EdgeBody::Pipe {
            // `pipe(int fds[2]) -> int` / `pipe2(int fds[2], int flags) -> int`: adopt mints the
            // two ends into `fds`.
            let params_ok =
                shape.params == [ValType::I64] || shape.params == [ValType::I64, ValType::I32];
            if !params_ok || shape.results.len() > 1 {
                return Err(LengError::Unsupported(format!(
                    "POSIX leaf `{name}` (C `pipe`/`pipe2`) is {}, not `(ptr[, flags]) -> (int)`",
                    functype_text(&shape.params, &shape.results),
                )));
            }
            fwds.push((
                name.clone(),
                shape.clone(),
                opname,
                opsig.clone(),
                Vec::new(),
                body,
            ));
            continue;
        }
        let pad = c == "fork" && shape.params.is_empty() && opsig.params.len() == 1;
        let arity_ok = shape.params.len() == opsig.params.len() || pad;
        let args_ok = shape
            .params
            .iter()
            .all(|t| matches!(t, ValType::I32 | ValType::I64));
        let results_ok = matches!(
            (opsig.results.as_slice(), shape.results.as_slice()),
            ([], []) | ([ValType::I64], [] | [ValType::I64] | [ValType::I32])
        );
        if !(arity_ok && args_ok && results_ok) {
            return Err(LengError::Unsupported(format!(
                "POSIX leaf `{name}` (C `{c}`) is {} but `{opname}` is {} — a leaf whose ABI differs \
                 from its op's needs an adapter (the NUL walk in POSIX_OPEN_ADAPTER), not a forward",
                functype_text(&shape.params, &shape.results),
                functype_text(&opsig.params, &opsig.results),
            )));
        }
        let lead = if pad { vec![0] } else { Vec::new() };
        fwds.push((
            name.clone(),
            shape.clone(),
            opname,
            opsig.clone(),
            lead,
            body,
        ));
    }
    // The guest libc's streams and exit ([`LIBC_CAP_STUBS`]): its stdout, stdin and stderr are fds 1,
    // 0 and 2 (`stream_write(buf, len)` is `write(1, buf, len)`), and its exit status is the process's.
    let stream = temen_ir::FuncType {
        params: vec![ValType::I64; 2],
        results: vec![ValType::I64],
    };
    let exit = temen_ir::FuncType {
        params: vec![ValType::I32],
        results: Vec::new(),
    };
    for (name, c, lead, body, shape) in [
        (
            "stream_write",
            "write",
            vec![1],
            EdgeBody::Tagged(1),
            &stream,
        ),
        ("stream_read", "read", vec![0], EdgeBody::Tagged(0), &stream),
        ("stderr", "write", vec![2], EdgeBody::Tagged(1), &stream),
        ("exit", "exit", Vec::new(), EdgeBody::Plain, &exit),
    ] {
        if let Some((opname, opsig)) = op(c) {
            fwds.push((
                name.into(),
                shape.clone(),
                opname,
                opsig.clone(),
                lead,
                body,
            ));
        }
    }

    let mut imports: Vec<(String, temen_ir::FuncType)> = Vec::new();
    let mut text = String::new();
    let mut funcs = String::new();
    let mut exports = Vec::new();
    for (i, (name, shape, opname, opsig, lead, body)) in fwds.iter().enumerate() {
        let k = match imports.iter().position(|(n, _)| n == opname) {
            Some(k) => k,
            None => {
                imports.push((opname.clone(), opsig.clone()));
                imports.len() - 1
            }
        };
        if *body == EdgeBody::Pipe {
            funcs.push_str(&pipe_body(k, &shape.params, &shape.results));
            exports.push((name.clone(), i as u32));
            continue;
        }
        let params: Vec<String> = shape
            .params
            .iter()
            .enumerate()
            .map(|(j, t)| format!("v{j}: {}", valtype_text(*t)))
            .collect();
        funcs.push_str(&format!(
            "func {} {{\nblock 0 ({}) {{\n",
            functype_text(&shape.params, &shape.results),
            params.join(", ")
        ));
        let mut next = shape.params.len();
        let mut args = Vec::new();
        for c in lead {
            funcs.push_str(&format!("  v{next} = i64.const {c}\n"));
            args.push(format!("v{next}"));
            next += 1;
        }
        for (j, t) in shape.params.iter().enumerate() {
            if *t == ValType::I32 {
                funcs.push_str(&format!("  v{next} = i64.extend_i32_s v{j}\n"));
                args.push(format!("v{next}"));
                next += 1;
            } else {
                args.push(format!("v{j}"));
            }
        }
        if opsig.results.is_empty() {
            funcs.push_str(&format!(
                "  call.import {k} ({})\n  return\n",
                args.join(", ")
            ));
        } else {
            let r = next;
            funcs.push_str(&format!("  v{r} = call.import {k} ({})\n", args.join(", ")));
            let mut r = format!("v{r}");
            if let EdgeBody::Tagged(core_op) = body {
                funcs.push_str(&tag_reissue(*core_op, &r, &args));
                r = "t0".to_string();
            }
            match shape.results.as_slice() {
                [] => funcs.push_str("  return\n"),
                [ValType::I32] => {
                    funcs.push_str(&format!("  n0 = i32.wrap_i64 {r}\n  return n0\n"))
                }
                _ => funcs.push_str(&format!("  return {r}\n")),
            }
        }
        funcs.push_str("  }\n}\n\n");
        exports.push((name.clone(), i as u32));
    }
    for (k, (n, t)) in imports.iter().enumerate() {
        text.push_str(&format!(
            "import {k} \"{n}\" {}\n",
            functype_text(&t.params, &t.results)
        ));
    }
    text.push('\n');
    text.push_str(&funcs);
    let module = temen_text::parse_module(&text)
        .map_err(|e| LengError::Malformed(format!("posix edge parse: {e:?}\n{text}")))?;
    Ok(temen_ir::LinkUnit {
        module,
        exports,
        ..Default::default()
    })
}

/// What a [`posix_edge_unit`] forwarder does with its op.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum EdgeBody {
    /// Forward the arguments, narrow the answer.
    Plain,
    /// Forward, then — when the personality answers a tag, because the fd is an adopted core pipe
    /// end (#972) — re-issue on that end with the core `Stream` op (`0` read, `1` write, `2` close).
    Tagged(u32),
    /// `pipe`: mint a core pipe, then adopt its ends as fds.
    Pipe,
}

/// `temen_posix`'s tag base (`PX_TAG_BASE`): an answer at or below it names the core handle
/// `PIPE_TAG_BASE - answer`, well below every errno.
const PIPE_TAG_BASE: i64 = -(1 << 20);

/// The rest of a [`EdgeBody::Tagged`] forwarder's block after the op's answer `r`: a tag re-issues
/// the transfer on the core end it names (`read`/`write` take the forwarded `(buf, len)`, `close`
/// takes nothing and answers `0`, as the C shim's does). Ends in block 2 with the answer as `t0`.
fn tag_reissue(core_op: u32, r: &str, args: &[String]) -> String {
    let xfer = core_op < 2;
    let pass = if xfer {
        format!("{r}, {}, {}", args[1], args[2])
    } else {
        r.to_string()
    };
    let params = if xfer {
        "t0: i64, t1: i64, t2: i64"
    } else {
        "t0: i64"
    };
    let reissue = if xfer {
        format!("  t6 = call.cap 0 {core_op} (i64, i64) -> (i64) t5 (t1, t2)\n")
    } else {
        "  t7 = call.cap 0 2 () -> (i64) t5 ()\n  t6 = i64.const 0\n".to_string()
    };
    format!(
        "  u0 = i64.const {PIPE_TAG_BASE}\n  u1 = i64.le_s {r} u0\n  br_if u1 1({pass}) 2({r})\n  }}\n\
         block 1 ({params}) {{\n  t3 = i64.const {PIPE_TAG_BASE}\n  t4 = i64.sub t3 t0\n  \
         t5 = i32.wrap_i64 t4\n{reissue}  br 2(t6)\n  }}\nblock 2 (t0: i64) {{\n"
    )
}

/// The `pipe(int fds[2])` / `pipe2(int fds[2], int flags)` forwarder ([`EdgeBody::Pipe`]): mint a
/// core pipe into `fds` (its two powerbox handles, read end first), then `pipe_adopt` (import
/// `adopt`) turns them into fds, written over the handles. An errno from either is the answer.
fn pipe_body(adopt: usize, params: &[ValType], results: &[ValType]) -> String {
    let ret = match results {
        [] => "  return\n",
        [ValType::I32] => "  r1 = i32.wrap_i64 r0\n  return r1\n",
        _ => "  return r0\n",
    };
    let b0_params = if params.len() == 2 {
        "v0: i64, p1: i32"
    } else {
        "v0: i64"
    };
    format!(
        "func {} {{\n\
         block 0 ({b0_params}) {{\n  v1 = i32.const 0\n  \
         v2 = call.cap 4294967295 14 (i64) -> (i64) v1 (v0)\n  v3 = i64.eqz v2\n  \
         br_if v3 1(v0) 2(v2)\n  }}\n\
         block 1 (v0: i64) {{\n  v1 = i32.load v0\n  v2 = i64.const 4\n  v3 = i64.add v0 v2\n  \
         v4 = i32.load v3\n  v5 = i64.extend_i32_s v1\n  v6 = i64.extend_i32_s v4\n  \
         v7 = call.import {adopt} (v5, v6, v0)\n  br 2(v7)\n  }}\n\
         block 2 (r0: i64) {{\n{ret}  }}\n}}\n\n",
        functype_text(params, results)
    )
}

/// Every import the POSIX runtime emits must be a personality op, spelled and shaped exactly as the
/// personality publishes it — or one of the core's memory ops [`HEAP_GROW`] declares, or served by
/// another runtime unit (the mmap adapter's call into the shim's allocator). A drift here is a
/// bind-time refusal in every consumer, root and `execve` alike, so it is caught while linking
/// instead.
fn check_personality_imports(
    units: &[temen_ir::LinkUnit],
    (px_names, px_sigs): PersonalityVtable,
) -> Result<(), LengError> {
    let core = temen_text::parse_module(HEAP_GROW)
        .map_err(|e| LengError::Malformed(format!("heap grow parse: {e:?}")))?;
    for u in units {
        for imp in &u.module.imports {
            if units
                .iter()
                .any(|v| v.exports.iter().any(|(e, _)| *e == imp.name))
            {
                continue;
            }
            let shape = import_sig(&u.module, imp);
            let published = px_names.iter().zip(px_sigs).any(|(n, t)| {
                *n == imp.name && shape == Some((t.params.as_slice(), t.results.as_slice()))
            });
            let core_op = core
                .imports
                .iter()
                .any(|c| c.name == imp.name && import_sig(&core, c) == shape);
            if !(published || core_op) {
                return Err(LengError::Malformed(format!(
                    "POSIX runtime import `{}` {:?} is neither a personality op as published nor \
                     one of the core's memory ops",
                    imp.name, shape
                )));
            }
        }
    }
    Ok(())
}

/// [`POWERBOX_COMPUTE_SHIM`] as a link unit exporting `exports` (its func order is the table's).
///
/// Only the leaves the program references keep their bodies; every other function becomes a trap
/// (#1407's dead-code stub, which keeps each index). The engines treat a module with a thread or
/// futex op anywhere in it as threaded, and `pthread_create`, `pthread_join` and `syscall` have them,
/// so a program that imports none of them must not carry them.
fn compute_shim_unit(exports: Vec<(String, u32)>) -> Result<temen_ir::LinkUnit, LengError> {
    let mut module = temen_text::parse_module(POWERBOX_COMPUTE_SHIM)
        .map_err(|e| LengError::Malformed(format!("compute shim parse: {e:?}")))?;
    let roots: Vec<u32> = exports.iter().map(|(_, f)| *f).collect();
    temen_ir::stub_unreachable_funcs(&mut module, &roots)
        .map_err(|e| LengError::Malformed(format!("compute shim dead-code stub: {e:?}")))?;
    Ok(temen_ir::LinkUnit {
        module,
        exports,
        ..Default::default()
    })
}

/// Which [`COMPUTE_LEAVES`] rows `units` actually reference, plus the **pass-1 link** they were
/// discovered against (whose surviving imports are the true syscalls — what the caller binds next).
/// `program` is `units` lowered ([`lower_program`]): pass 1 links it, and the caller links it again.
fn nim_compute_exports(
    units: &[Parsed],
    program: &[temen_ir::LinkUnit],
) -> Result<(Vec<(String, u32)>, Module), LengError> {
    // The compute shim must know which leaf names to export; discover them from the `system` unit's
    // imports, in its lowered object (every pure-compute leaf originates there). The program's units
    // follow its powerbox `_start` ([`lower_program`]).
    let sys = units
        .iter()
        .position(|u| u.stem.starts_with("sysv"))
        .ok_or_else(|| LengError::Malformed("no `system` unit (stem `sysv…`) to link".into()))?;
    let sys_obj = &program[1 + sys].module;
    let importc_leaves = importc_leaves_of(units)?;
    let mut compute_exports: Vec<(String, u32)> = Vec::new();
    let widen = |m: &Module, exports: &mut Vec<(String, u32)>| {
        for imp in &m.imports {
            let sig = import_sig(m, imp);
            let leaf = compute_leaf_index(&imp.name, sig).or_else(|| {
                let c_name = importc_leaves
                    .iter()
                    .find(|(sym, _)| *sym == imp.name)
                    .map(|(_, c)| c.as_str())?;
                vm_builtin_leaf_index(c_name, sig)
            });
            if let Some(i) = leaf {
                if exports.iter().all(|(n, _)| n != &imp.name) {
                    exports.push((imp.name.clone(), i));
                }
            }
        }
    };
    widen(sys_obj, &mut compute_exports);

    // Pass 1: link with only the compute shim, so the true syscalls survive as retained imports.
    let m1 = link_lowered(
        program,
        &[compute_shim_unit(compute_exports.clone())?],
        true,
        true,
    )?;

    // Widen the compute set with any leaf the shim serves that survived pass 1. The `system` scan
    // above finds every leaf that module declares, but a leaf declared by *another* stdlib module
    // (`std/posix`'s `clock_gettime`, reached through `std/times`) only shows up once the whole
    // program is linked. Both passes feed one export list, so the final compute unit serves both.
    widen(&m1, &mut compute_exports);

    Ok((compute_exports, m1))
}

/// A translated Temen value: its SSA id and type. The unit the expression translator threads.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Val {
    pub id: u32,
    pub ty: ValType,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The edge reads a tag with the personality's base: a drift would read every tag as an errno,
    /// and every read of a pipe would fail.
    #[test]
    fn the_edge_reads_tags_at_the_personalitys_base() {
        assert_eq!(PIPE_TAG_BASE, temen_posix::PX_TAG_BASE);
    }

    /// The shim's one import is the heap hook, and both of its implementations have the hook's
    /// shape: the shim's own fixed heap, where [`SHIM_HEAP_FIXED`] says it is, and [`HEAP_GROW`].
    #[test]
    fn both_heap_hooks_have_the_hooks_shape() {
        let hook = (vec![ValType::I64, ValType::I64], vec![ValType::I64]);
        let shim = temen_text::parse_module(POWERBOX_COMPUTE_SHIM).expect("shim parses");
        let names: Vec<&str> = shim.imports.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(names, [HEAP_GROW_HOOK]);
        let fixed = &shim.funcs[SHIM_HEAP_FIXED as usize];
        assert_eq!((fixed.params.clone(), fixed.results.clone()), hook);
        let grow = heap_grow_unit().expect("heap grow parses");
        let f = &grow.module.funcs[0];
        assert_eq!((f.params.clone(), f.results.clone()), hook);
    }

    /// A leaf the capability edge takes from the compute shim is served at the shape the shim served
    /// it at, nim's own. A drift would fail every program's link (#1524), and the end-to-end tests
    /// that would show it need the toolchain.
    #[test]
    fn the_capability_edge_takes_the_shims_leaves_at_their_shapes() {
        let shim = temen_text::parse_module(POWERBOX_COMPUTE_SHIM).expect("shim parses");
        let edge = temen_text::parse_module(CAPS_EDGE).expect("capability edge parses");
        let sig = |m: &Module, f: u32| {
            let f = &m.funcs[f as usize];
            (f.params.clone(), f.results.clone())
        };
        let mut taken = Vec::new();
        for (leaf, f) in CAPS_EDGE_LEAVES {
            // A system call has no shim row: pass 1 leaves it for the edge.
            if let Some(i) = compute_leaf_index(leaf, None) {
                assert_eq!(sig(&edge, *f), sig(&shim, i), "`{leaf}`");
                taken.push(*leaf);
            }
        }
        assert_eq!(taken, ["cWriteErr", "cExitSys", "exitnow"]);
    }

    /// What the guest libc leaves after its stubs, its streams and exit, both edges serve at the
    /// libc's shapes: the capability edge imports the same capabilities, and the POSIX edge forwards
    /// each to the personality. A gap would leave the libc an import no host binds, and a shape drift
    /// would fail the link.
    #[test]
    fn the_libcs_streams_and_exit_are_the_edges() {
        let Ok(libc) = std::fs::read("../../browser/web/assets/pg_libc.temeno") else {
            eprintln!("SKIP: browser/web/assets/pg_libc.temeno absent");
            return;
        };
        let units = nim_libc_units(&libc, &[]).expect("build libc + stub link units");
        let left = temen_ir::link_with_manifest(&units).expect("link the libc against its stubs");
        assert!(!left.imports.is_empty(), "the libc reaches no stream");
        let caps = temen_text::parse_module(CAPS_EDGE).expect("capability edge parses");
        let (names, sigs) = temen_posix::cap_vtable();
        let posix = posix_edge_unit(&[], &[], (&names, &sigs)).expect("POSIX edge");
        for imp in &left.imports {
            let want = import_sig(&left, imp);
            let cap = caps.imports.iter().find(|c| c.name == imp.name);
            assert_eq!(
                cap.and_then(|c| import_sig(&caps, c)),
                want,
                "`{}` on the capability edge",
                imp.name
            );
            let fwd = posix.exports.iter().find(|(e, _)| *e == imp.name);
            let fwd = fwd.map(|(_, f)| &posix.module.funcs[*f as usize]);
            assert_eq!(
                fwd.map(|f| (f.params.as_slice(), f.results.as_slice())),
                want,
                "`{}` on the POSIX edge",
                imp.name
            );
        }
    }

    /// One step of a scenario against the compute shim's page allocator ([`run_heap_steps`]). Each
    /// step leaves one word: an address, a return code, or what a load read.
    #[derive(Clone, Copy)]
    enum Step {
        /// `mmap(NULL, len, PROT_READ|PROT_WRITE, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0)`.
        Map(i64),
        /// `munmap(step i's address + off, len)`.
        Unmap(usize, i64, i64),
        /// Store `val` at step i's address + off. Leaves 0.
        Poke(usize, i64, i64),
        /// The word at step i's address + off.
        Peek(usize, i64),
        /// The shim's `errno`.
        Errno,
    }
    use Step::*;

    /// The scenarios' heap: the break is seeded here, above the units' data.
    const BASE: i64 = 1 << 20;
    /// Where the driver unit keeps the steps' words, above the NULL guard and its scratch page (the
    /// driver is the first unit, so its data is placed at the window's start).
    const WORDS: u64 = 2 * temen_ir::POWERBOX_NULL_GUARD;
    const PAGE: i64 = 4096;

    /// `driver` linked as the first unit over the compute shim, each of its imports bound to the leaf
    /// [`COMPUTE_LEAVES`] routes it to, with the heap seeded to `[BASE, window top)`.
    fn link_over_shim(driver: &str) -> Module {
        let driver = temen_text::parse_module(driver).expect("parses");
        let mut exports: Vec<(String, u32)> = driver
            .imports
            .iter()
            .map(|imp| {
                let leaf = compute_leaf_index(&imp.name, import_sig(&driver, imp));
                (imp.name.clone(), leaf.expect("a leaf serves each import"))
            })
            .collect();
        exports.push((HEAP_GROW_HOOK.into(), SHIM_HEAP_FIXED));
        let mut shim = temen_text::parse_module(POWERBOX_COMPUTE_SHIM).expect("parses");
        shim.memory = Some(FIXED_HEAP_WINDOW);
        let mut m = temen_ir::link(&[
            temen_ir::LinkUnit {
                module: driver,
                ..Default::default()
            },
            temen_ir::LinkUnit {
                module: shim,
                exports,
                ..Default::default()
            },
        ])
        .expect("links");
        let top = 1u64 << m.memory.expect("a window").size_log2;
        let mut heap = (BASE as u64).to_le_bytes().to_vec();
        heap.extend_from_slice(&top.to_le_bytes());
        m.data.push(temen_ir::Data {
            offset: temen_ir::POWERBOX_NULL_GUARD + temen_ir::POWERBOX_HEAP_BRK,
            readonly: false,
            bytes: heap,
        });
        temen_verify::verify_module(&m).expect("verifies");
        m
    }

    /// Run `steps` in one call over the compute shim, its heap seeded to `[BASE, window top)`, on the
    /// interpreter and the JIT; the word each step leaves. The engines must agree on the whole window.
    fn run_heap_steps(steps: &[Step]) -> Vec<i64> {
        use std::fmt::Write;
        let mut body = String::new();
        let mut n = 5;
        let mut val = |body: &mut String, rhs: String| {
            let _ = writeln!(body, "  v{n} = {rhs}");
            n += 1;
            n - 1
        };
        for (k, step) in steps.iter().enumerate() {
            let mut addr = |body: &mut String, i: usize, off: i64| {
                let b = val(body, format!("i64.load v0 offset={}", 8 * i));
                let o = val(body, format!("i64.const {off}"));
                val(body, format!("i64.add v{b} v{o}"))
            };
            let word = match *step {
                Map(len) => {
                    let l = val(&mut body, format!("i64.const {len}"));
                    val(
                        &mut body,
                        format!("call.import 0 (v1, v{l}, v2, v3, v4, v1)"),
                    )
                }
                Unmap(i, off, len) => {
                    let p = addr(&mut body, i, off);
                    let l = val(&mut body, format!("i64.const {len}"));
                    let r = val(&mut body, format!("call.import 1 (v{p}, v{l})"));
                    val(&mut body, format!("i64.extend_i32_s v{r}"))
                }
                Poke(i, off, x) => {
                    let p = addr(&mut body, i, off);
                    let x = val(&mut body, format!("i64.const {x}"));
                    let _ = writeln!(body, "  i64.store v{p} v{x}");
                    1
                }
                Peek(i, off) => {
                    let p = addr(&mut body, i, off);
                    val(&mut body, format!("i64.load v{p}"))
                }
                Errno => {
                    let p = val(&mut body, "call.import 2 ()".into());
                    let e = val(&mut body, format!("i32.load v{p}"));
                    val(&mut body, format!("i64.extend_i32_s v{e}"))
                }
            };
            let _ = writeln!(body, "  i64.store v0 v{word} offset={}", 8 * k);
        }
        let driver = format!(
            "import 0 \"mmap\" (i64, i64, i32, i32, i32, i64) -> (i64)\n\
             import 1 \"munmap\" (i64, i64) -> (i32)\n\
             import 2 \"errnoLocation\" () -> (i64)\n\
             data {WORDS} \"{}\"\n\
             func () -> () {{\nblock 0 () {{\n  v0 = data.self {WORDS}\n  v1 = i64.const 0\n  \
             v2 = i32.const 3\n  v3 = i32.const 34\n  v4 = i32.const -1\n{body}  return\n  }}\n}}\n",
            "\\x00".repeat(8 * steps.len())
        );
        let m = link_over_shim(&driver);
        // The driver is the first unit: its func 0 and its data are placed first.
        let (f, at) = (0, WORDS as usize);
        // The interpreter captures as much of the window as it was seeded with: the heap's first MiB.
        let seed = vec![0; 2 * BASE as usize];
        let (ir, mem) = temen_interp::run_capture(&m, f, &[], &mut 1_000_000, &seed);
        ir.expect("the interpreter runs the scenario");
        let (jit, jmem) = temen_jit::compile_and_run_capture(&m, f, &[], &seed).expect("compiles");
        assert!(
            matches!(jit, temen_jit::JitOutcome::Returned(_)),
            "the JIT runs the scenario: {jit:?}"
        );
        assert!(
            mem.len() == seed.len() && jmem.starts_with(&mem),
            "the engines leave different windows"
        );
        (0..steps.len())
            .map(|k| i64::from_le_bytes(mem[at + 8 * k..at + 8 * k + 8].try_into().unwrap()))
            .collect()
    }

    /// #2178: a mapping `munmap` frees is handed out again, zeroed as a fresh anonymous mapping is.
    #[test]
    fn munmap_gives_pages_back_to_mmap() {
        let words = run_heap_steps(&[
            Map(3 * PAGE),
            Poke(0, 8, 7),
            Poke(0, 2 * PAGE + 16, 9),
            Unmap(0, 0, 3 * PAGE),
            Map(0),
            Map(3 * PAGE),
            Peek(5, 8),
            Peek(5, 2 * PAGE + 16),
            Map(PAGE),
            Errno,
        ]);
        assert_eq!(words[0], BASE);
        assert_eq!(words[3], 0, "munmap succeeds");
        assert_eq!(words[4], BASE + 3 * PAGE, "a zero-length map takes nothing");
        assert_eq!(words[5], BASE, "the freed pages come back");
        assert_eq!(&words[6..8], [0, 0], "zeroed");
        assert_eq!(words[8], BASE + 3 * PAGE, "the run was taken whole");
        assert_eq!(words[9], 0, "no errno");
    }

    /// Freed runs split from their end to serve a smaller mapping, and merge with free neighbours on
    /// either side, so a later mapping as large as all of them fits again.
    #[test]
    fn freed_runs_split_and_merge() {
        let words = run_heap_steps(&[
            Map(4 * PAGE),
            Map(PAGE),
            Poke(0, 3 * PAGE + 8, 5),
            Unmap(0, 0, 4 * PAGE),
            Map(PAGE),
            Peek(4, 8),
            Map(3 * PAGE),
            Map(PAGE),
            Unmap(6, 0, PAGE),
            Unmap(6, 2 * PAGE, PAGE),
            Unmap(4, 0, PAGE),
            Unmap(6, PAGE, PAGE),
            Map(4 * PAGE),
            Map(3 * PAGE),
            Unmap(13, PAGE, 100),
            Map(PAGE),
        ]);
        assert_eq!(words[1], BASE + 4 * PAGE);
        assert_eq!(
            words[4],
            BASE + 3 * PAGE,
            "a small mapping takes the run's end"
        );
        assert_eq!(words[5], 0, "zeroed");
        assert_eq!(words[6], BASE, "and the rest is taken whole");
        assert_eq!(words[7], BASE + 5 * PAGE, "then the heap grows");
        assert_eq!(&words[8..12], [0; 4]);
        assert_eq!(words[12], BASE, "four freed pages merged into one run");
        assert_eq!(words[13], BASE + 6 * PAGE);
        assert_eq!(words[14], 0, "a partial unmap frees its pages");
        assert_eq!(words[15], BASE + 7 * PAGE);
    }

    /// The parallel test's worker: `(sp, tag) -> faults`. It takes 512 pages, tagging each with
    /// `(tag, i)`, frees every other one, takes those back, and counts the pages whose tag is no
    /// longer its own: a page another vCPU was handed too.
    #[cfg(unix)]
    const WORKER: &str = "\
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 0
  v3 = i64.const 4096
  v4 = i32.const 3
  v5 = i32.const 34
  v6 = i32.const -1
  v7 = call.import 0 (v2, v3, v4, v5, v6, v2)
  br 1(v1, v7, v2)
  }
block 1 (v0: i64, v1: i64, v2: i64) {
  v3 = i64.const 512
  v4 = i64.lt_u v2 v3
  br_if v4 2(v0, v1, v2) 3(v0, v1)
  }
block 2 (v0: i64, v1: i64, v2: i64) {
  v3 = call 2 (v0, v2)
  v4 = i64.const 3
  v5 = i64.shl v2 v4
  v6 = i64.add v1 v5
  i64.store v6 v3
  v7 = i64.const 1
  v8 = i64.add v2 v7
  br 1(v0, v1, v8)
  }
block 3 (v0: i64, v1: i64) {
  v2 = i64.const 0
  br 4(v0, v1, v2)
  }
block 4 (v0: i64, v1: i64, v2: i64) {
  v3 = i64.const 512
  v4 = i64.lt_u v2 v3
  br_if v4 5(v0, v1, v2) 6(v0, v1)
  }
block 5 (v0: i64, v1: i64, v2: i64) {
  v3 = i64.const 3
  v4 = i64.shl v2 v3
  v5 = i64.add v1 v4
  v6 = i64.load v5
  v7 = i64.const 4096
  v8 = call.import 1 (v6, v7)
  v9 = i64.const 2
  v10 = i64.add v2 v9
  br 4(v0, v1, v10)
  }
block 6 (v0: i64, v1: i64) {
  v2 = i64.const 0
  br 7(v0, v1, v2)
  }
block 7 (v0: i64, v1: i64, v2: i64) {
  v3 = i64.const 512
  v4 = i64.lt_u v2 v3
  br_if v4 8(v0, v1, v2) 9(v0, v1)
  }
block 8 (v0: i64, v1: i64, v2: i64) {
  v3 = call 2 (v0, v2)
  v4 = i64.const 3
  v5 = i64.shl v2 v4
  v6 = i64.add v1 v5
  i64.store v6 v3
  v7 = i64.const 2
  v8 = i64.add v2 v7
  br 7(v0, v1, v8)
  }
block 9 (v0: i64, v1: i64) {
  v2 = i64.const 0
  br 10(v0, v1, v2, v2)
  }
block 10 (v0: i64, v1: i64, v2: i64, v3: i64) {
  v4 = i64.const 512
  v5 = i64.lt_u v2 v4
  br_if v5 11(v0, v1, v2, v3) 12(v3)
  }
block 11 (v0: i64, v1: i64, v2: i64, v3: i64) {
  v4 = i64.const 3
  v5 = i64.shl v2 v4
  v6 = i64.add v1 v5
  v7 = i64.load v6
  v8 = i64.load v7
  v9 = i64.load v7 offset=8
  v10 = i64.ne v8 v0
  v11 = i64.ne v9 v2
  v12 = i32.or v10 v11
  v13 = i64.extend_i32_u v12
  v14 = i64.add v3 v13
  v15 = i64.const 1
  v16 = i64.add v2 v15
  br 10(v0, v1, v16, v14)
  }
block 12 (v0: i64) {
  return v0
  }
}
func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 0
  v3 = i64.const 4096
  v4 = i32.const 3
  v5 = i32.const 34
  v6 = i32.const -1
  v7 = call.import 0 (v2, v3, v4, v5, v6, v2)
  i64.store v7 v0
  i64.store v7 v1 offset=8
  return v7
  }
}
";

    /// #1884: vCPUs taking and freeing pages at the same time are never handed the same page. Four
    /// threads, one OS thread each on the parallel driver, run [`WORKER`] over one heap.
    #[test]
    #[cfg(unix)]
    fn parallel_threads_are_never_handed_the_same_page() {
        use std::fmt::Write;
        const THREADS: usize = 4;
        let mut main = String::from(
            "func () -> (i64) {\nblock 0 () {\n  v0 = i64.const 0\n  v1 = i64.const 65536\n  \
             v2 = i32.const 3\n  v3 = i32.const 34\n  v4 = i32.const -1\n",
        );
        // Each thread's stack is pages of its own, its `sp` their top.
        for t in 0..THREADS {
            let v = 10 + 4 * t;
            let _ = write!(
                main,
                "  v{v} = call.import 0 (v0, v1, v2, v3, v4, v0)\n  v{} = i64.add v{v} v1\n  \
                 v{} = i64.const {}\n  v{} = thread.spawn 1 v{} v{}\n",
                v + 1,
                v + 2,
                t + 1,
                v + 3,
                v + 1,
                v + 2
            );
        }
        let mut sum = 0;
        for t in 0..THREADS {
            let (h, r) = (10 + 4 * t + 3, 100 + 2 * t);
            let _ = write!(
                main,
                "  v{r}_st, v{r} = thread.join v{h}\n  v{} = i64.add v{sum} v{r}\n",
                r + 1
            );
            sum = r + 1;
        }
        let _ = write!(main, "  return v{sum}\n  }}\n}}\n");
        // The driver's data, unused, places the shim's after it, above the NULL guard.
        let driver = format!(
            "import 0 \"mmap\" (i64, i64, i32, i32, i32, i64) -> (i64)\n\
             import 1 \"munmap\" (i64, i64) -> (i32)\n\
             data {WORDS} \"\\x00\"\n{main}{WORKER}"
        );
        let m = link_over_shim(&driver);
        let run = temen_run::instantiate(m)
            .expect("instantiates")
            .run_with_caps_parallel(&temen_run::RunConfig::default(), &[])
            .map(|r| r.outcome);
        // A shared page shows as a wrong tag, or as a trap: a tag written over a free run's link.
        assert!(
            matches!(&run, Ok(temen_run::Outcome::Returned(v)) if v[..] == [temen_interp::Value::I64(0)]),
            "vCPUs were handed the same pages: {run:?}"
        );
    }

    /// The atomics test's driver (#2202): four threads each take `n` turns over all eighteen atomic
    /// leaves, and main returns a mask of the cells that came out wrong. Each turn:
    /// - adds 1 to a counter, or takes 1 from one, through each read-modify-write leaf;
    /// - adds 1 to a counter through a compare-exchange loop, at each width;
    /// - adds 1 to a plain counter under a lock: an exchange lock at each width, and two
    ///   `testAndSet` flags in bytes 1 and 2 of a word whose bytes 0 and 3 must survive.
    ///
    /// A waiter that finds a lock held sleeps on its word (`atomic.wait`) until the holder's release
    /// notifies it, rather than spinning a bounded number of times: on a real CPU a holder can be
    /// descheduled for longer than any spin count, and a waiter that gave up would leave every
    /// summed cell short (#2467). A release that is lost leaves every thread parked, which the run
    /// ends as a stall, so the test fails instead of hanging. Bit 15 of the mask is set when a
    /// joined thread returned nonzero.
    #[cfg(unix)]
    fn atomics_driver(n: i64) -> String {
        use std::fmt::Write;
        // The cells, from WORDS: (offset, 32-bit, the value 4 threads × n turns leave).
        let t = 4 * n;
        let cells: [(u64, bool, i64); 15] = [
            (0, false, t),
            (8, false, -t),
            (16, false, t),
            (24, false, -t),
            (32, true, t),
            (36, true, -t),
            (40, false, t),
            (48, true, t),
            (56, false, 0),
            (64, false, t),
            (72, true, 0),
            (80, false, t),
            (88, true, 0x5a00_00a5),
            (96, false, t),
            (104, false, t),
        ];
        let c = WORDS;
        let mut data = [0u8; 192];
        data[88] = 0xa5;
        data[91] = 0x5a;
        let data: String = data.iter().map(|b| format!("\\x{b:02x}")).collect();
        let mut s = format!(
            "import 0 \"atomicLoadN\" (i64, i32) -> (i64)\n\
             import 1 \"atomicStoreN\" (i64, i64, i32) -> ()\n\
             import 2 \"atomicCompareExchangeN\" (i64, i64, i64, i32, i32, i32) -> (i32)\n\
             import 3 \"atomicExchangeN\" (i64, i64, i32) -> (i64)\n\
             import 4 \"atomicAddFetch\" (i64, i64, i32) -> (i64)\n\
             import 5 \"atomicSubFetch\" (i64, i64, i32) -> (i64)\n\
             import 6 \"builtinTestAndSet\" (i64, i32) -> (i32)\n\
             import 7 \"builtinClear\" (i64, i32) -> ()\n\
             import 8 \"builtinThreadFence\" (i32) -> ()\n\
             import 9 \"builtinSignalFence\" (i32) -> ()\n\
             import 10 \"builtinLoadN.32\" (i64, i32) -> (i32)\n\
             import 11 \"builtinStoreN.32\" (i64, i32, i32) -> ()\n\
             import 12 \"builtinCompareExchangeN.32\" (i64, i64, i32, i32, i32, i32) -> (i32)\n\
             import 13 \"builtinExchangeN.32\" (i64, i32, i32) -> (i32)\n\
             import 14 \"builtinFetchAdd.32\" (i64, i32, i32) -> (i32)\n\
             import 15 \"builtinFetchSub.32\" (i64, i32, i32) -> (i32)\n\
             import 16 \"builtinFetchAdd.64\" (i64, i64, i32) -> (i64)\n\
             import 17 \"builtinFetchSub.64\" (i64, i64, i32) -> (i64)\n\
             data {c} \"{data}\"\n\
             func () -> (i64) {{\nblock 0 () {{\n  sp = i64.const 0\n"
        );
        // Each thread's scratch (its compare-exchange's expected values) is 16 bytes past the cells.
        for k in 0..4 {
            let _ = write!(
                s,
                "  e{k} = i64.const {}\n  h{k} = thread.spawn 1 sp e{k}\n",
                c + 128 + 16 * k
            );
        }
        for k in 0..4 {
            let _ = writeln!(s, "  j{k}_st, j{k} = thread.join h{k}");
        }
        s.push_str("  m0 = i64.const 0\n");
        for (k, (off, narrow, want)) in cells.iter().enumerate() {
            let ty = if *narrow { "i32" } else { "i64" };
            let _ = write!(
                s,
                "  a{k} = i64.const {}\n  x{k} = {ty}.load a{k}\n  w{k} = {ty}.const {want}\n  \
                 d{k} = {ty}.ne x{k} w{k}\n  b{k} = i64.extend_i32_u d{k}\n  k{k} = i64.const {k}\n  \
                 s{k} = i64.shl b{k} k{k}\n  m{} = i64.or m{k} s{k}\n",
                c + off,
                k + 1
            );
        }
        // A joined thread returns 0; anything else sets bit 15.
        let _ = write!(
            s,
            "  j01 = i64.or j0 j1\n  j23 = i64.or j2 j3\n  j = i64.or j01 j23\n  \
             kj = i64.const {n}\n  sj = i64.shl j kj\n  m = i64.or m{n} sj\n  return m\n  }}\n}}\n",
            n = cells.len()
        );
        let _ = write!(
            s,
            "func (i64, i64) -> (i64) {{
block 0 (sp: i64, e: i64) {{
  i = i64.const 0
  br 1(e, i)
  }}
block 1 (e: i64, i: i64) {{
  n = i64.const {n}
  more = i64.lt_u i n
  br_if more 2(e, i) 14()
  }}
block 2 (e: i64, i: i64) {{
  mo = i32.const 5
  one = i64.const 1
  one32 = i32.const 1
  a = i64.const {c0}
  ra = call.import 4 (a, one, mo)
  b = i64.const {c8}
  rb = call.import 5 (b, one, mo)
  p = i64.const {c16}
  rp = call.import 16 (p, one, mo)
  q = i64.const {c24}
  rq = call.import 17 (q, one, mo)
  u = i64.const {c32}
  ru = call.import 14 (u, one32, mo)
  w = i64.const {c36}
  rw = call.import 15 (w, one32, mo)
  call.import 8 (mo)
  call.import 9 (mo)
  g = i64.const {c40}
  x = call.import 0 (g, mo)
  i64.store e x
  br 3(e, i)
  }}
block 3 (e: i64, i: i64) {{
  mo = i32.const 5
  g = i64.const {c40}
  x = i64.load e
  one = i64.const 1
  y = i64.add x one
  weak = i32.const 0
  ok = call.import 2 (g, e, y, weak, mo, mo)
  br_if ok 4(e, i) 3(e, i)
  }}
block 4 (e: i64, i: i64) {{
  mo = i32.const 5
  h = i64.const {c48}
  x = call.import 10 (h, mo)
  eight = i64.const 8
  e32 = i64.add e eight
  i32.store e32 x
  br 5(e, i)
  }}
block 5 (e: i64, i: i64) {{
  mo = i32.const 5
  h = i64.const {c48}
  eight = i64.const 8
  e32 = i64.add e eight
  x = i32.load e32
  one = i32.const 1
  y = i32.add x one
  weak = i32.const 0
  ok = call.import 12 (h, e32, y, weak, mo, mo)
  br_if ok 6(e, i) 5(e, i)
  }}
block 6 (e: i64, i: i64) {{
  mo = i32.const 5
  l = i64.const {c56}
  one = i64.const 1
  was = call.import 3 (l, one, mo)
  zero = i64.const 0
  held = i64.ne was zero
  br_if held 15(e, i) 7(e, i)
  }}
block 7 (e: i64, i: i64) {{
  p = i64.const {c64}
  x = i64.load p
  one = i64.const 1
  y = i64.add x one
  i64.store p y
  mo = i32.const 5
  l = i64.const {c56}
  zero = i64.const 0
  call.import 1 (l, zero, mo)
  all = i32.const -1
  woke = atomic.notify l all
  br 8(e, i)
  }}
block 8 (e: i64, i: i64) {{
  mo = i32.const 5
  l = i64.const {c72}
  one = i32.const 1
  was = call.import 13 (l, one, mo)
  br_if was 16(e, i) 9(e, i)
  }}
block 9 (e: i64, i: i64) {{
  p = i64.const {c80}
  x = i64.load p
  one = i64.const 1
  y = i64.add x one
  i64.store p y
  mo = i32.const 5
  l = i64.const {c72}
  zero = i32.const 0
  call.import 11 (l, zero, mo)
  all = i32.const -1
  woke = atomic.notify l all
  br 10(e, i)
  }}
block 10 (e: i64, i: i64) {{
  mo = i32.const 5
  f = i64.const {c89}
  was = call.import 6 (f, mo)
  br_if was 17(e, i) 11(e, i)
  }}
block 11 (e: i64, i: i64) {{
  p = i64.const {c96}
  x = i64.load p
  one = i64.const 1
  y = i64.add x one
  i64.store p y
  mo = i32.const 5
  f = i64.const {c89}
  call.import 7 (f, mo)
  wd = i64.const {c88}
  all = i32.const -1
  woke = atomic.notify wd all
  br 12(e, i)
  }}
block 12 (e: i64, i: i64) {{
  mo = i32.const 5
  f = i64.const {c90}
  was = call.import 6 (f, mo)
  br_if was 18(e, i) 13(e, i)
  }}
block 13 (e: i64, i: i64) {{
  p = i64.const {c104}
  x = i64.load p
  one = i64.const 1
  y = i64.add x one
  i64.store p y
  mo = i32.const 5
  f = i64.const {c90}
  call.import 7 (f, mo)
  wd = i64.const {c88}
  all = i32.const -1
  woke = atomic.notify wd all
  ni = i64.add i one
  br 1(e, ni)
  }}
block 14 () {{
  r = i64.const 0
  return r
  }}
block 15 (e: i64, i: i64) {{
  l = i64.const {c56}
  one = i64.const 1
  ever = i64.const -1
  r = i64.atomic.wait l one ever
  br 6(e, i)
  }}
block 16 (e: i64, i: i64) {{
  l = i64.const {c72}
  one = i32.const 1
  ever = i64.const -1
  r = i32.atomic.wait l one ever
  br 8(e, i)
  }}
block 17 (e: i64, i: i64) {{
  wd = i64.const {c88}
  w = i32.atomic.load wd
  w64 = i64.extend_i32_u w
  k = i64.const 8
  sh = i64.shr_u w64 k
  ff = i64.const 255
  flag = i64.and sh ff
  zero = i64.const 0
  set = i64.ne flag zero
  br_if set 19(e, i, w) 10(e, i)
  }}
block 18 (e: i64, i: i64) {{
  wd = i64.const {c88}
  w = i32.atomic.load wd
  w64 = i64.extend_i32_u w
  k = i64.const 16
  sh = i64.shr_u w64 k
  ff = i64.const 255
  flag = i64.and sh ff
  zero = i64.const 0
  set = i64.ne flag zero
  br_if set 20(e, i, w) 12(e, i)
  }}
block 19 (e: i64, i: i64, w: i32) {{
  wd = i64.const {c88}
  ever = i64.const -1
  r = i32.atomic.wait wd w ever
  br 10(e, i)
  }}
block 20 (e: i64, i: i64, w: i32) {{
  wd = i64.const {c88}
  ever = i64.const -1
  r = i32.atomic.wait wd w ever
  br 12(e, i)
  }}
}}
",
            c0 = c,
            c8 = c + 8,
            c16 = c + 16,
            c24 = c + 24,
            c32 = c + 32,
            c36 = c + 36,
            c40 = c + 40,
            c48 = c + 48,
            c56 = c + 56,
            c64 = c + 64,
            c72 = c + 72,
            c80 = c + 80,
            c88 = c + 88,
            c89 = c + 89,
            c90 = c + 90,
            c96 = c + 96,
            c104 = c + 104,
        );
        s
    }

    /// A program that starts threads through the shim the way nim's `std/rawthreads` does
    /// (`pthread_attr_*`, `pthread_create`, `pthread_join`) and locks the way `std/locks` does, with
    /// a futex through `syscall`. Four threads each take `n` turns: add `k + 1` to a thread-local,
    /// then add 1 to a plain shared counter under the lock. `main` returns a mask of what came out
    /// wrong:
    /// - bit 0: the counter is not 4·n, so the lock let two threads in;
    /// - bits 1–4: thread k's thread-local is not n·(k + 1), so it was not the thread's own;
    /// - bit 5: the root thread's thread-local, 7 before the threads started, changed;
    /// - bit 6: a `pthread_*` call failed, or a second join of thread 0 did not answer `ESRCH`
    ///   (#2667);
    /// - bits 7–9: a futex wait that times out, one on a word that no longer holds the value it
    ///   expects, and an unknown syscall don't each fail with `ETIMEDOUT`, `EAGAIN` and `ENOSYS`.
    #[cfg(unix)]
    fn threads_driver(n: i64) -> String {
        use std::fmt::Write;
        let c = WORDS;
        // The lock at +0, the counter at +8, nim's attr blob at +16, the handles at +80, the joined
        // values at +112, a 1 ms timespec at +144, main's syscall arguments at +160, a 0 at +192.
        let mut data = [0u8; 200];
        data[152..160].copy_from_slice(&1_000_000i64.to_le_bytes());
        let data: String = data.iter().map(|b| format!("\\x{b:02x}")).collect();
        // This thread's thread-local: its block, or the root block while its `vcpu.tls` is 0.
        let mine = "  w = vcpu.tls.get\n  root = data.sym \"__tls_root\" 0\n  z = i64.eqz w\n  \
                    blk = select z root w\n  off = data.self tls 0\n  mine = i64.add blk off\n";
        // `syscall(202, va)` with `va` = [uaddr, op, val, timeout], into `r`.
        let futex = |va: &str, uaddr: &str, op: i64, val: i64, ts: &str| {
            format!(
                "  i64.store {va} {uaddr}\n  fo = i64.const {op}\n  i64.store {va} fo offset=8\n  \
                 fv = i64.const {val}\n  i64.store {va} fv offset=16\n  i64.store {va} {ts} offset=24\n  \
                 nr = i64.const 202\n  r = call.import 5 (nr, {va})\n"
            )
        };
        let mut s = format!(
            "import 0 \"pthread_attr_init\" (i64) -> (i32)\n\
             import 1 \"pthread_attr_setstacksize\" (i64, i64) -> (i32)\n\
             import 2 \"pthread_create\" (i64, i64, i32, i64) -> (i32)\n\
             import 3 \"pthread_attr_destroy\" (i64) -> (i32)\n\
             import 4 \"pthread_join\" (i64, i64) -> (i32)\n\
             import 5 \"syscall\" (i64, i64) -> (i64)\n\
             import 6 \"errnoLocation\" () -> (i64)\n\
             data {c} \"{data}\"\n\
             data tls 0 \"\\x00\\x00\\x00\\x00\\x00\\x00\\x00\\x00\"\n\
             func () -> (i64) {{\nblock 0 () {{\n{mine}  seven = i64.const 7\n  i64.store mine seven\n  \
             attr = i64.const {attr}\n  p0 = call.import 0 (attr)\n  stk = i64.const 65536\n  \
             p1 = call.import 1 (attr, stk)\n  f = ref.func 1\n",
            attr = c + 16,
        );
        for k in 0..4 {
            let _ = write!(
                s,
                "  t{k} = i64.const {}\n  k{k} = i64.const {k}\n  \
                 q{k} = call.import 2 (t{k}, attr, f, k{k})\n",
                c + 80 + 8 * k
            );
        }
        s.push_str("  p2 = call.import 3 (attr)\n");
        for k in 0..4 {
            let _ = write!(
                s,
                "  h{k} = i64.load t{k}\n  o{k} = i64.const {}\n  j{k} = call.import 4 (h{k}, o{k})\n",
                c + 112 + 8 * k
            );
        }
        // Bit 6: any pthread call that did not return 0, or a second join of thread 0 (its
        // handle spent) that did not return `ESRCH`, 3.
        s.push_str(
            "  nul = i64.const 0\n  j4 = call.import 4 (h0, nul)\n  \
             e0 = i32.or p0 p1\n  e1 = i32.or e0 p2\n  e2 = i32.or e1 q0\n  e3 = i32.or e2 q1\n  \
             e4 = i32.or e3 q2\n  e5 = i32.or e4 q3\n  e6 = i32.or e5 j0\n  e7 = i32.or e6 j1\n  \
             e8 = i32.or e7 j2\n  e9 = i32.or e8 j3\n  srch = i32.const 3\n  jx = i32.ne j4 srch\n  \
             e10 = i32.or e9 jx\n  ez = i32.const 0\n  ef = i32.ne e10 ez\n  \
             eb = i64.extend_i32_u ef\n  es = i64.const 6\n  m0 = i64.shl eb es\n",
        );
        // Bits 0–5: the counter, each thread's thread-local, the root's.
        let checks: Vec<(String, i64)> = std::iter::once((format!("i64.const {}", c + 8), 4 * n))
            .chain(
                (0..4u64).map(|k| (format!("i64.const {}", c + 112 + 8 * k), n * (k as i64 + 1))),
            )
            .collect();
        for (bit, (addr, want)) in checks.iter().enumerate() {
            let _ = write!(
                s,
                "  a{bit} = {addr}\n  x{bit} = i64.load a{bit}\n  w{bit} = i64.const {want}\n  \
                 d{bit} = i64.ne x{bit} w{bit}\n  b{bit} = i64.extend_i32_u d{bit}\n  \
                 n{bit} = i64.const {bit}\n  s{bit} = i64.shl b{bit} n{bit}\n  \
                 m{} = i64.or m{bit} s{bit}\n",
                bit + 1
            );
        }
        s.push_str(
            "  rl = i64.load mine\n  rw = i64.const 7\n  rd = i64.ne rl rw\n  rb = i64.extend_i32_u rd\n  \
             rs = i64.const 5\n  rsh = i64.shl rb rs\n  m6 = i64.or m5 rsh\n  br 1(m6)\n  }\n",
        );
        // Bits 7–9: each failing call returns -1 and leaves its errno.
        let fails = [
            ("i32.atomic.wait times out", 128, 0, c + 144, 110),
            ("the word no longer holds 1", 128, 1, 0, 11),
            ("syscall 39 is not served", -1, 0, 0, 38),
        ];
        for (i, (_, op, val, ts, errno)) in fails.iter().enumerate() {
            let call = if *op < 0 {
                "  nr = i64.const 39\n  r = call.import 5 (nr, va)\n".to_string()
            } else {
                format!(
                    "  tsp = i64.const {ts}\n{}",
                    futex("va", "ua", *op, *val, "tsp")
                )
            };
            let _ = write!(
                s,
                "block {b} (m: i64) {{\n  va = i64.const {va}\n  ua = i64.const {ua}\n{call}  \
                 neg = i64.const -1\n  bad = i64.ne r neg\n  el = call.import 6 ()\n  \
                 ev = i32.load el\n  ew = i32.const {errno}\n  ed = i32.ne ev ew\n  \
                 either = i32.or bad ed\n  fb = i64.extend_i32_u either\n  fs = i64.const {bit}\n  \
                 fsh = i64.shl fb fs\n  mm = i64.or m fsh\n  br {next}(mm)\n  }}\n",
                b = i + 1,
                va = c + 160,
                ua = c + 192,
                bit = 7 + i,
                next = i + 2,
            );
        }
        s.push_str("block 4 (m: i64) {\n  return m\n  }\n}\n");
        // Each thread's turns, its own data stack holding its syscall arguments.
        let _ = write!(
            s,
            "func (i64, i64) -> (i64) {{\nblock 0 (sp: i64, k: i64) {{\n{mine}  one = i64.const 1\n  \
             inc = i64.add k one\n  i = i64.const 0\n  br 1(sp, mine, inc, i)\n  }}\n\
             block 1 (sp: i64, mine: i64, inc: i64, i: i64) {{\n  n = i64.const {n}\n  \
             done = i64.ge_s i n\n  br_if done 5(mine) 2(sp, mine, inc, i)\n  }}\n\
             block 2 (sp: i64, mine: i64, inc: i64, i: i64) {{\n  x = i64.load mine\n  \
             y = i64.add x inc\n  i64.store mine y\n  br 3(sp, mine, inc, i)\n  }}\n\
             block 3 (sp: i64, mine: i64, inc: i64, i: i64) {{\n  lk = i64.const {c}\n  \
             held = i32.const 1\n  old = i32.atomic.rmw.xchg lk held\n  free = i32.eqz old\n  \
             br_if free 4(sp, mine, inc, i) 6(sp, mine, inc, i)\n  }}\n\
             block 4 (sp: i64, mine: i64, inc: i64, i: i64) {{\n  cp = i64.const {cnt}\n  \
             cv = i64.load cp\n  one = i64.const 1\n  cv2 = i64.add cv one\n  i64.store cp cv2\n  \
             lk = i64.const {c}\n  open = i32.const 0\n  i32.atomic.store lk open\n  \
             nots = i64.const 0\n{wake}  i2 = i64.add i one\n  br 1(sp, mine, inc, i2)\n  }}\n\
             block 5 (mine: i64) {{\n  v = i64.load mine\n  return v\n  }}\n\
             block 6 (sp: i64, mine: i64, inc: i64, i: i64) {{\n  lk = i64.const {c}\n  \
             nots = i64.const 0\n{wait}  br 3(sp, mine, inc, i)\n  }}\n}}\n",
            cnt = c + 8,
            wake = futex("sp", "lk", 129, 1, "nots"),
            wait = futex("sp", "lk", 128, 1, "nots"),
        );
        s
    }

    /// #2202: threads start, join and lock through the shim on every engine, each with a
    /// thread-local block of its own. Each bit of a failure's mask is a check of
    /// [`threads_driver`].
    #[test]
    #[cfg(unix)]
    fn threads_start_join_and_lock_through_the_shim() {
        use temen_interp::Value;
        use temen_run::{Backend, Outcome, RunConfig};
        let m = link_over_shim(&threads_driver(500));
        for backend in [Backend::Bytecode, Backend::Jit] {
            let run = temen_run::instantiate(m.clone())
                .expect("instantiates")
                .run(backend, &RunConfig::default())
                .map(|r| r.outcome);
            assert!(
                matches!(&run, Ok(Outcome::Returned(v)) if v[..] == [Value::I64(0)]),
                "{backend:?}: {run:?}"
            );
        }
        let run = temen_run::instantiate(link_over_shim(&threads_driver(20_000)))
            .expect("instantiates")
            .run_with_caps_parallel(&RunConfig::default(), &[])
            .map(|r| r.outcome);
        assert!(
            matches!(&run, Ok(Outcome::Returned(v)) if v[..] == [Value::I64(0)]),
            "parallel: {run:?}"
        );
    }

    /// #2202: threads that run at the same time lose no atomic update, on any engine. The
    /// interpreters run a thread until it parks, so they pin the arithmetic. The parallel driver
    /// runs each thread on an OS thread of its own, where a plain read-modify-write loses updates
    /// and a plain lock lets two threads in. Each bit of a failure's mask is a cell of
    /// [`atomics_driver`], in its order.
    #[test]
    #[cfg(unix)]
    fn parallel_threads_lose_no_atomic_update() {
        use temen_interp::Value;
        use temen_run::{Backend, Outcome, RunConfig};
        let m = link_over_shim(&atomics_driver(500));
        for backend in [Backend::Bytecode, Backend::Jit] {
            let run = temen_run::instantiate(m.clone())
                .expect("instantiates")
                .run(backend, &RunConfig::default())
                .map(|r| r.outcome);
            assert!(
                matches!(&run, Ok(Outcome::Returned(v)) if v[..] == [Value::I64(0)]),
                "{backend:?}: cells came out wrong: {run:?}"
            );
        }
        let run = temen_run::instantiate(link_over_shim(&atomics_driver(100_000)))
            .expect("instantiates")
            .run_with_caps_parallel(&RunConfig::default(), &[])
            .map(|r| r.outcome);
        assert!(
            matches!(&run, Ok(Outcome::Returned(v)) if v[..] == [Value::I64(0)]),
            "parallel: cells came out wrong: {run:?}"
        );
    }

    /// `munmap` refuses what it cannot free (an unaligned address, an empty or overflowing length,
    /// pages past the heap, pages already free) with `EINVAL`, and leaves the free list as it was.
    /// The `errno` is what tells nim: its `pcall` reads a `-1` as `-errno`, so a `-1` with `errno` 0
    /// would read as success.
    #[test]
    fn munmap_refuses_what_it_cannot_free() {
        let words = run_heap_steps(&[
            Map(2 * PAGE),
            Map(PAGE),
            Unmap(0, 8, PAGE),
            Unmap(0, 0, 0),
            Unmap(0, 0, -1),
            Unmap(1, PAGE, PAGE),
            Unmap(0, 0, 2 * PAGE),
            Unmap(0, PAGE, PAGE),
            Unmap(0, -PAGE, 2 * PAGE),
            Map(2 * PAGE),
            Unmap(1, 0, PAGE),
            Unmap(1, 0, PAGE),
            Map(PAGE),
            Errno,
        ]);
        assert_eq!(
            &words[2..6],
            [-1; 4],
            "unaligned, empty, overflowing, past the heap"
        );
        assert_eq!(words[6], 0);
        assert_eq!(&words[7..9], [-1; 2], "overlapping a free run");
        assert_eq!(words[9], BASE, "the run survived the refusals");
        assert_eq!(&words[10..12], [0, -1], "a double unmap is refused");
        assert_eq!(words[12], BASE + 2 * PAGE);
        assert_eq!(words[13], 22, "EINVAL");
    }

    /// Regression test (#3466): when another subsystem (e.g. `SharedRegion::map_any` in `unir`)
    /// maps an obstacle directly above the initial window (`1 << size_log2`), `HEAP_GROW` must
    /// place subsequent `mmap` allocations disjointly via `vm_map_any` instead of hitting `-EEXIST`,
    /// and `munmap` + `mmap` must recycle those spans cleanly.
    #[test]
    fn heap_grow_coexists_with_vm_map_any_obstacle() {
        use temen_run::{Backend, Outcome, RunConfig, Value};

        // Driver allocates an obstacle via `vm_map_any` (landing right at `1 << 16 = 65536`),
        // then calls shim `mmap` twice for 65536 bytes each (crossing `POWERBOX_HEAP_TOP = 65536`),
        // writes distinct sentinels to obstacle + both allocations, checks none overlap, then
        // `munmap`s + re-`mmap`s the first grown span.
        let driver_ir = "\
memory 16
data 32768 \"\\x00\"
import 0 \"mmap\" (i64, i64, i32, i32, i32, i64) -> (i64)
import 1 \"munmap\" (i64, i64) -> (i32)
import 2 \"vm_map_any\" (i64, i64, i32) -> (i64)

func () -> (i64) {
block 0 () {
  v0 = i64.const 16416
  v1 = i64.const 49152
  i64.store v0 v1
  v2 = i64.const 16424
  v3 = i64.const 65536
  i64.store v2 v3
  v4 = i32.const 3
  v5 = call.import 2 (v3, v3, v4)
  v6 = i64.const 0
  v7 = i64.lt_s v5 v6
  br_if v7 1() 2(v5, v3)
  }
block 1 () {
  v0 = i64.const -100
  return v0
  }
block 2 (v0: i64, v1: i64) {
  v2 = i64.const 123456789012345
  i64.store v0 v2
  v3 = i64.const 0
  v4 = i32.const 3
  v5 = i32.const 34
  v6 = i32.const -1
  v7 = call.import 0 (v3, v1, v4, v5, v6, v3)
  v8 = i64.lt_s v7 v3
  br_if v8 3() 4(v0, v1, v7)
  }
block 3 () {
  v0 = i64.const -200
  return v0
  }
block 4 (v0: i64, v1: i64, v2: i64) {
  v3 = i64.const 987654321098765
  i64.store v2 v3
  v4 = i64.const 0
  v5 = i32.const 3
  v6 = i32.const 34
  v7 = i32.const -1
  v8 = call.import 0 (v4, v1, v5, v6, v7, v4)
  v9 = i64.lt_s v8 v4
  br_if v9 5() 6(v0, v1, v2, v8)
  }
block 5 () {
  v0 = i64.const -300
  return v0
  }
block 6 (v0: i64, v1: i64, v2: i64, v3: i64) {
  v4 = i64.const 555666777888999
  i64.store v3 v4
  v5 = i64.load v0
  v6 = i64.const 123456789012345
  v7 = i64.ne v5 v6
  v8 = i64.load v2
  v9 = i64.const 987654321098765
  v10 = i64.ne v8 v9
  v11 = i32.or v7 v10
  br_if v11 7() 8(v1, v2)
  }
block 7 () {
  v0 = i64.const -400
  return v0
  }
block 8 (v0: i64, v1: i64) {
  v2 = call.import 1 (v1, v0)
  v3 = i32.const 0
  v4 = i32.ne v2 v3
  br_if v4 9() 10(v0, v1)
  }
block 9 () {
  v0 = i64.const -500
  return v0
  }
block 10 (v0: i64, v1: i64) {
  v2 = i64.const 0
  v3 = i32.const 3
  v4 = i32.const 34
  v5 = i32.const -1
  v6 = call.import 0 (v2, v0, v3, v4, v5, v2)
  v7 = i64.eq v6 v1
  v8 = select v7 v2 v6
  return v8
  }
}";
        let driver = temen_ir::LinkUnit {
            module: temen_text::parse_module(driver_ir).expect("driver parses"),
            exports: vec![("_start".into(), 0)],
            data_exports: vec![],
        };
        let shim = temen_ir::LinkUnit {
            module: temen_text::parse_module(POWERBOX_COMPUTE_SHIM).expect("shim parses"),
            exports: vec![("mmap".into(), 6), ("munmap".into(), 36)],
            data_exports: vec![],
        };
        let grow = heap_grow_unit().expect("heap grow");
        let linked = temen_ir::link_with_manifest(&[driver, shim, grow]).expect("links");
        temen_verify::verify_module(&linked).expect("verifies");
        for backend in [Backend::Bytecode, Backend::Jit] {
            let run = temen_run::instantiate(linked.clone())
                .expect("instantiates")
                .run(backend, &RunConfig::default())
                .map(|r| r.outcome);
            assert!(
                matches!(&run, Ok(Outcome::Returned(v)) if v[..] == [Value::I64(0)]),
                "{backend:?}: HEAP_GROW failed to coexist with vm_map_any obstacle: {run:?}"
            );
        }
    }

    #[test]
    fn vm_builtin_leaves_match_compute_shim_shapes_and_stub_cleanly() {
        let shim = temen_text::parse_module(POWERBOX_COMPUTE_SHIM).expect("shim parses");
        // Every VM_BUILTIN_LEAVES row must match the parsed shim func's exact signature,
        // and wrong signatures must fail closed (None).
        for &(name, (params, results), idx) in VM_BUILTIN_LEAVES {
            let f = &shim.funcs[idx as usize];
            assert_eq!(f.params, params, "{name} params mismatch at func {idx}");
            assert_eq!(f.results, results, "{name} results mismatch at func {idx}");
            assert_eq!(
                vm_builtin_leaf_index(name, Some((params, results))),
                Some(idx)
            );
            assert_eq!(
                vm_builtin_leaf_index(
                    name,
                    Some((&[ValType::I32, ValType::I32, ValType::I32], results))
                ),
                None,
                "{name} must fail closed on signature mismatch"
            );
        }
        // When no fiber leaf is exported, stub_unreachable_funcs removes all fiber ops so
        // non-fiber programs keep `uses_fibers() == false`.
        let non_fiber = compute_shim_unit(vec![("malloc".into(), 0)]).expect("non-fiber shim");
        assert!(
            !non_fiber.module.funcs.iter().any(|f| f.uses_fibers()),
            "stubbed compute shim must not retain fiber ops"
        );
        // When fiber leaves ARE exported, the real fiber ops stay live.
        let with_fibers = compute_shim_unit(vec![
            ("__vm_fiber_new".into(), 103),
            ("__vm_fiber_resume".into(), 104),
            ("__vm_fiber_suspend".into(), 106),
        ])
        .expect("fiber shim");
        assert!(
            with_fibers.module.funcs.iter().any(|f| f.uses_fibers()),
            "live fiber exports must keep fiber ops"
        );
    }

    #[test]
    fn fiber_primitives_link_and_run_on_both_engines() {
        use temen_run::{Backend, Outcome, RunConfig, Value};
        // Minimal guest module using __vm_fiber_new / _resume / _suspend / _notify / _ready_pop:
        // fiber entry adds 10 to its first arg, suspends that, then returns (second_arg + 1).
        let driver_ir = "\
memory 16
import 0 \"__vm_fiber_new\" (i32, i64) -> (i64)
import 1 \"__vm_fiber_resume\" (i64, i64, i64) -> (i64)
import 2 \"__vm_fiber_suspend\" (i64) -> (i64)
import 3 \"__vm_fiber_notify\" (i32) -> (i32)
import 4 \"__vm_fiber_ready_pop\" () -> (i64)
data 32768 \"\\x00\\x00\\x00\\x00\"

func () -> (i64) {
block 0 () {
  v0 = ref.func 1
  v1 = i64.const 49152
  v2 = call.import 0 (v0, v1)
  v3 = data.self 32768
  v4 = i64.const 32
  v5 = call.import 1 (v2, v4, v3)
  v6 = i32.load v3
  v7 = i64.const 100
  v8 = call.import 1 (v2, v7, v3)
  v9 = i32.load v3
  v10 = i32.const -1
  v11 = call.import 3 (v10)
  v12 = call.import 4 ()
  ; Pack: v5 (42) * 1000 + v8 (101) + v6 (0) + v9 (1) + v11 (0) + v12 (-1) = 42101
  v13 = i64.const 1000
  v14 = i64.mul v5 v13
  v15 = i64.add v14 v8
  v16 = i64.extend_i32_s v6
  v17 = i64.add v15 v16
  v18 = i64.extend_i32_s v9
  v19 = i64.add v17 v18
  v20 = i64.extend_i32_s v11
  v21 = i64.add v19 v20
  v22 = i64.add v21 v12
  return v22
  }
}

func (i64, i64) -> (i64) {
block 0 (v0: i64, v1: i64) {
  v2 = i64.const 10
  v3 = i64.add v1 v2
  v4 = call.import 2 (v3)
  v5 = i64.const 1
  v6 = i64.add v4 v5
  return v6
  }
}";
        let driver = temen_ir::LinkUnit {
            module: temen_text::parse_module(driver_ir).expect("driver parses"),
            exports: vec![("_start".into(), 0)],
            data_exports: vec![],
        };
        let shim = compute_shim_unit(
            VM_BUILTIN_LEAVES
                .iter()
                .map(|&(name, _, idx)| (name.to_string(), idx))
                .collect(),
        )
        .expect("fiber compute shim");
        let grow = heap_grow_unit().expect("heap grow");
        let linked = temen_ir::link_with_manifest(&[driver, shim, grow]).expect("links");
        temen_verify::verify_module(&linked).expect("verifies");
        for backend in [Backend::Bytecode, Backend::Jit] {
            let run = temen_run::instantiate(linked.clone())
                .expect("instantiates")
                .run(backend, &RunConfig::default())
                .map(|r| r.outcome);
            assert!(
                matches!(&run, Ok(Outcome::Returned(v)) if v[..] == [Value::I64(42101)]),
                "{backend:?}: fiber primitives returned unexpected outcome: {run:?}"
            );
        }
    }
}
