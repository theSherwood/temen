//! Leng-NIF → TEMEN-text translation (NIM.md Phase 2).
//!
//! Emits Temen text (chibicc's `codegen_ir.c` model), let `temen_text::parse_module` build the IR.
//! Anything outside the supported subset is a fail-closed [`LengError::Unsupported`] — never a
//! silent mistranslation.
//!
//! **Locals as block parameters (the chibicc/on-ramp φ model).** Every non-address-taken local
//! (params + `var`s) is a *slot*, threaded as a parameter of **every** block. Within a block a slot
//! holds a current SSA value; a branch passes the current values as block args, so a control-flow
//! merge is just the successor's block parameter — no separate φ/dominance analysis. Value numbers
//! reset per block (temen-text convention): a block's params are `v0..v(nslots-1)`, instructions
//! continue from `nslots`. Most slots are dead in most blocks, so the parsed module is pruned
//! (`temen_ir::prune_block_params`, in `module_of`) before anyone runs it: the text keeps the simple
//! uniform shape, the module carries only what is live (#1831).
//!
//! **Address-taken locals live in a window frame.** A local whose address is taken (`(addr x)`) is
//! demoted from an SSA slot to a byte offset in a per-call data-stack frame; the proc gains a
//! leading `$sp` stack-pointer param (slot 0) and reads/writes it via `load`/`store` at `sp+off`,
//! and a call to a frame-needing proc passes `sp + frame_size` as the callee's frame. An address
//! dereferenced where it is taken, `(deref (haddr x))`, is `x` itself and takes nothing: the
//! parser folds it (`nif::parse`), which keeps loop counters and `+=` targets in slots (#2685).
//!
//! **Aggregates via `lvalue_addr` (the `gen_addr` model).** Named `(type … (object …))`/`(array …)`
//! layouts are registered up front; `dot`/`at`/`pat`/`deref` and a frame/aggregate symbol all
//! resolve to `(address, type descriptor)`, then a scalar leaf loads/stores. Object params are
//! passed by address; aggregate `var`s are frame-resident. Whole-aggregate copy/constructors and
//! C-ABI field offsets remain later refinements.

use crate::dethash::{HashMap, HashSet};
use std::cell::RefCell;

use temen_ir::ValType;

use crate::{LengError, Node, Val};

/// A cross-module callee lowered to an Temen `import` — its declared signature and slot. The runtime
/// binds it by name at instantiation (like `write`), exactly as the embedder binds the powerbox.
struct ImportDecl {
    name: String,
    params: Vec<ValType>,
    ret: Option<ValType>,
}

/// Imports discovered while emitting a module. Interior-mutable because they're found during
/// (immutable-`&self`) proc emission and materialized into the module header afterward.
#[derive(Default)]
struct ImportTable {
    decls: Vec<ImportDecl>, // slot = index
    slot_of: HashMap<String, u32>,
}

/// Escape raw bytes as an temen-text string body: every byte as `\xHH` (round-trips through the
/// lexer's `\xHH` escape; simple and unambiguous for the short scalar-initializer payloads here).
fn escape_bytes(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 4);
    for b in bytes {
        s.push_str(&format!("\\x{b:02x}"));
    }
    s
}

/// `{.emit.}` bodies that are **pure hints with no semantics**, lowered to nothing (#1443). Exact,
/// whitespace-normalized matches — see `FuncGen::emit_stmt` for why this is a list and not a pattern.
const EMIT_NOPS: &[&str] = &[
    // `std/atomics` `cpuRelax()` — the x86 `PAUSE` / ARM `YIELD` spin-wait hint.
    r#"asm volatile("pause");"#,
    r#"asm volatile("yield");"#,
];

/// Decode a NIF string atom — strip the surrounding quotes and undo the `\HH` byte escapes the
/// format uses for anything outside its bare-token alphabet (`\22` is `"`, `\28`/`\29` are the
/// parens). Lossy on non-UTF-8, which is fine: the callers compare or display the result.
fn nif_unquote(raw: &str) -> String {
    let inner = raw
        .strip_prefix('"')
        .and_then(|r| r.strip_suffix('"'))
        .unwrap_or(raw);
    let b = inner.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\' && i + 2 < b.len() {
            if let Ok(v) = u8::from_str_radix(&inner[i + 1..i + 3], 16) {
                out.push(v);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// The RTTI type-header field every `RootObj`-derived object carries at offset 0: an 8-byte pointer
/// to the object's `Rtti` (vtable / type descriptor). nimony spells the field `vt.00` and accesses
/// it as `(dot (deref x) vt.00 <inheritance-level>)`; `temen-leng` synthesizes it under this exact name
/// when the real `RootObj` layout isn't in scope, so those accesses resolve (#859).
const RTTI_VT_FIELD: &str = "vt.00";

/// True if a proc is an **intrinsic/instruction declaration** — `(pragmas (intrinsic "Bswap") …)`
/// or `(instruction …)` — which v0.6.2's hexer emits with a non-void return and an **empty** body
/// (`(stmts .)`). It is metadata for the `instr` application form, not code: `leng_tags.InstrC`
/// requires an `instr`'s `SYM` to carry exactly one of these pragmas.
///
/// Treated like an `importc` extern, because that is what it is from here: no body to translate, and
/// its applications become imports the link binds — for nimony's intrinsics, to the compute-shim
/// funcs `COMPUTE_LEAVES` already lists (`bswap64` is row 13). v0.4.0 declared the same operations
/// as `importc` C externs, so the binding path is unchanged; only the declaration's spelling moved.
///
/// Without this they translated as ordinary procs and tripped "non-void proc falls off the end
/// without `ret`" — a bodyless proc cannot return its non-void result.
fn is_intrinsic_proc(proc_node: &Node) -> bool {
    matches!(proc_node.args().get(3), Some(p)
        if p.tag() == Some("pragmas")
            && p.args()
                .iter()
                .any(|x| matches!(x.tag(), Some("intrinsic" | "instruction"))))
}

/// Either kind of bodyless declaration: a C extern or an intrinsic. Every site that skipped
/// `importc` procs has to skip these too, and for the same reason.
fn is_bodyless_proc(proc_node: &Node) -> bool {
    is_importc_proc(proc_node) || is_intrinsic_proc(proc_node)
}

/// True if a `(proc :name params ret pragmas body)` carries an `importc` pragma — a C extern with no
/// translatable body (calls to it become Temen imports the host binds at link).
fn is_importc_proc(proc_node: &Node) -> bool {
    matches!(proc_node.args().get(3), Some(p)
        if p.tag() == Some("pragmas") && p.args().iter().any(|x| x.tag() == Some("importc")))
}

/// If `proc_node` is **variadic** — its params end in one typed `(varargs)`, nimony's spelling of a
/// `{.varargs.}` C import (`c_snprintf(buf, n, frmt: cstring): cint {.importc, varargs.}` → a final
/// `(param :vanon.0 . (varargs))`) — return the count of *fixed* params before it (here 3). A
/// variadic callee can't be a fixed-arity `call.import`, so the caller marshals the trailing args
/// into a data-stack buffer and passes one pointer (DESIGN §"Varargs → clang-wasm-style"). `None`
/// for a non-variadic proc.
fn varargs_fixed_count(proc_node: &Node) -> Option<usize> {
    let params = proc_node.args().get(1)?;
    if params.tag() != Some("params") {
        return None;
    }
    params
        .args()
        .iter()
        .position(|p| p.args().get(2).is_some_and(|t| t.tag() == Some("varargs")))
}

/// `call` and `instr` are the same application shape. Per `leng_tags.InstrC`, an `instr` is "typed
/// exactly like `(call SYM X*)` — `SYM`'s params and return type drive everything — but a distinct
/// tag, so a consumer sees 'not an ABI call' from the tag alone", and its `SYM` carries
/// `(instruction …)`/`(intrinsic …)`. We do not select opcodes, so the distinction buys us nothing
/// and both lower through the call path; the intrinsics it carries (nimony's `atomic*` family) are
/// already bound as compute leaves.
///
/// Every site that asks "is this a call?" has to ask it this way, including the pre-scans. The
/// frame-need fixpoint and the arg/return-type scans drive frame threading and import binding, so a
/// site that still matched only `call` would leave an `instr`'s callee unframed or unbound — the
/// same trap `haddr` had with `collect_addr_taken`.
fn is_call_tag(t: Option<&str>) -> bool {
    matches!(t, Some("call" | "instr"))
}

/// True if `node` can be **re-evaluated** without changing observable behavior — no `(call …)`
/// anywhere in the tree (a call may have side effects or a non-idempotent result). Used to gate a
/// sparse-`case` discriminant, which is recomputed in each comparison block (#858); nimony pre-binds
/// anything heavier than a pure read (symbol / `deref` / field access), so this holds in practice.
fn expr_side_effect_free(node: &Node) -> bool {
    !is_call_tag(node.tag()) && node.args().iter().all(expr_side_effect_free)
}

/// The C name in a `(pragmas … (exportc "name") …)` node, if present. `pragmas` is the optional
/// `(pragmas …)` at a proc/gvar's pragma slot (or `.`/absent — then `None`).
fn exportc_name(pragmas: Option<&Node>) -> Option<String> {
    let p = pragmas?;
    if p.tag() != Some("pragmas") {
        return None;
    }
    for prag in p.args() {
        if prag.tag() == Some("exportc") {
            if let Some(name) = prag.args().first().and_then(|n| n.as_atom()) {
                return Some(name.trim_matches('"').to_string());
            }
        }
    }
    None
}

/// The C name in a `(pragmas … (importc "name") …)` node — the symbol a bottom-edge leaf actually
/// binds to (`c_snprintf` is `snprintf`, nim's `sin(float32)` overload is `sinf`). The nim symbol
/// alone can't say which: the `float32`/`float64` overloads share a name and differ only by their
/// `importc`. `None` when the pragma carries no explicit name (the C name is then the nim symbol's).
fn importc_name(pragmas: Option<&Node>) -> Option<String> {
    let p = pragmas?;
    if p.tag() != Some("pragmas") {
        return None;
    }
    for prag in p.args() {
        if prag.tag() == Some("importc") {
            if let Some(name) = prag.args().first().and_then(|n| n.as_atom()) {
                return Some(name.trim_matches('"').to_string());
            }
        }
    }
    None
}

/// The **seed value for an `importc` *global***, by C name — the data twin of the `importc` *proc*
/// leaves `temen_leng`'s `COMPUTE_LEAVES` binds. An `importc` gvar has no definition anywhere in the
/// compiled program (that is what `importc` means); nimony's C backend gets one from libc or from
/// the generated `main`'s prologue. Leng lowers it to an ordinary zero-initialized global instead, so
/// unless it is seeded here it is a null pointer forever.
///
/// `nimEnviron` is the only one today: `std/envvars`' `getEnvVarsC` walks it until it reads NULL, so
/// a null pointer faults on the first load against the #1094 guard rather than reporting "no
/// variables" — taking `getEnv`/`existsEnv`, and every module that reaches them, down with it
/// (#1422). Seeding it with the address of the empty `envp` vector `_start` builds
/// ([`temen_ir::POWERBOX_EMPTY_ENVP`]) makes the scan terminate immediately: the sandbox's
/// environment is empty, which is exactly what it is.
fn importc_global_seed(cname: &str) -> Option<[u8; 8]> {
    match cname {
        "nimEnviron" => {
            Some((temen_ir::POWERBOX_NULL_GUARD + temen_ir::POWERBOX_EMPTY_ENVP).to_le_bytes())
        }
        _ => None,
    }
}

/// True if a node is a NIF string literal (a quote-delimited atom, e.g. a `LongString`'s `data`).
fn is_string_literal(node: &Node) -> bool {
    node.as_atom().is_some_and(is_string_atom)
}

/// True if an atom is a NIF string literal, quotes included. No symbol starts with a quote, so a
/// pointer in static data can name the C string literal it points at by its atom
/// ([`Translator::resolve_data_ptrs`]).
fn is_string_atom(a: &str) -> bool {
    a.starts_with('"') && a.ends_with('"') && a.len() >= 2
}

/// Decode a NIF string-literal atom (quotes included) to its raw bytes. NIF escapes a byte as `\HH`
/// (two hex digits); a `\` before any other byte is that literal byte (`\\`, `\"`). Everything else
/// is copied verbatim. (The tokenizer keeps the escapes intact in the atom text.)
fn nif_str_bytes(atom: &str) -> Result<Vec<u8>, LengError> {
    let s = atom
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .ok_or_else(|| LengError::Malformed("expected a string literal".into()))?;
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'\\'
            && i + 2 < b.len()
            && b[i + 1].is_ascii_hexdigit()
            && b[i + 2].is_ascii_hexdigit()
        {
            let hi = (b[i + 1] as char).to_digit(16).unwrap();
            let lo = (b[i + 2] as char).to_digit(16).unwrap();
            out.push((hi * 16 + lo) as u8);
            i += 3;
        } else if b[i] == b'\\' && i + 1 < b.len() {
            out.push(b[i + 1]);
            i += 2;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    Ok(out)
}

/// A pointer in static data to the data named `name`, before [`Translator::resolve_data_ptrs`] says
/// whose it is.
fn pointee(name: String) -> temen_ir::DataPtrTarget {
    temen_ir::DataPtrTarget::Sym { name, addend: 0 }
}

/// Escape a symbol for an temen-text string literal (e.g. an `import` name). Printable ASCII passes
/// through; `\` and `"` are backslash-escaped; anything else is `\xHH`. Necessary because mangled
/// Leng names carry NIF hex escapes — the `[]` operator is literally `\5B\5D…`, whose bare backslash
/// the lexer would reject as an unknown escape.
fn escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'"' => out.push_str("\\\""),
            0x20..=0x7e => out.push(b as char),
            _ => out.push_str(&format!("\\x{b:02x}")),
        }
    }
    out
}

/// The temen-text prefix for a value type (`i32`/`i64`). This subset only produces integer types.
fn prefix(ty: ValType) -> &'static str {
    match ty {
        ValType::I32 => "i32",
        ValType::I64 => "i64",
        ValType::F32 => "f32",
        ValType::F64 => "f64",
        _ => "i64",
    }
}

/// A cross-module proc's pooled signature under its stem-suffixed global name: `(name, param
/// ValTypes, return ValType)` (`None` return = void/sret). The linker pools these across units so a
/// cross-module call coerces its args and result to the callee's real signature (#1400 / #1404).
pub type ProcParamSig = (String, Vec<ValType>, Option<ValType>);

/// Globals' descriptors under their stem-suffixed global names, as [`Translator::export_globals`]
/// lists them for the units that reference them.
pub type GlobalDescs = Vec<(String, TyDesc)>;

/// A proc's TEMEN-visible signature, collected so calls can resolve names → indices.
struct Sig {
    index: u32,
    params: Vec<ValType>,
    ret: Option<ValType>, // None = void
    /// True if the proc takes the address of a local, so its emitted signature has a leading
    /// stack-pointer param and callers must pass a fresh frame.
    needs_frame: bool,
    /// `Some(desc)` if the proc returns an aggregate by value: it returns `void` and instead takes a
    /// hidden `$sret` pointer param (after `$sp`, before the Leng params) into which `ret` copies the
    /// result. Callers pass the destination's address as that pointer.
    sret: Option<TyDesc>,
}

/// The Temen signature of a **function pointer** (nimony `proctype`), as an indirect call needs it:
/// the `call.dyn` `FuncType`. An aggregate-returning proctype is sret-lowered here — a leading
/// `i64` `$sret` pointer param and no result — exactly as a direct aggregate-returning proc is, so
/// the two ABIs match and a proc can be called either directly or through a pointer.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct FnPtrSig {
    params: Vec<ValType>,
    results: Vec<ValType>,
    /// True if this proctype returns an aggregate by sret — `params[0]` is then the `$sret` pointer
    /// and `results` is empty. Such a call must flow to an aggregate destination (`call_sret`).
    sret: bool,
}

/// What a computed lvalue address points at — a scalar (with load/store width) or a named
/// aggregate (whose fields/elements are reached by further `dot`/`at`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum TyDesc {
    /// A full-width scalar: `i32`/`i64`/`f32`/`f64`, loaded/stored with the plain `iN.load`/`store`.
    ///
    /// `unsigned` records what `int_ty_signed` already knows at construction and this used to
    /// discard. Leng's `eq`/`neq`/`lt`/`le` carry **no type node** — unlike `div`/`shr`/the arith
    /// forms — so [`Translator::compare`] has to recover signedness from its operands, and an
    /// lvalue's only witness is its `TyDesc`. Without the bit, every comparison of a `uint64` field
    /// lowered to `lt_s`, which is right for every value below `2^63` and wrong above it (#1612:
    /// nimsem's `10 <= high(uint64)` came out false, so an integer literal could never adopt a
    /// `uint64` parameter). Sub-word integers already carried it as `Narrow::signed`.
    Scalar {
        ty: ValType,
        unsigned: bool,
    },
    /// A **sub-word integer** — 1 or 2 bytes (`u8`/`i8`/`u16`/`i16`, e.g. `char`) — loaded and
    /// stored with `iN.load8/16`/`store8/16`. Its SSA value type is `i32` (the load zero-/sign-
    /// extends per `signed`). nimony reads these through pointer casts (`=destroy` checks a string's
    /// low length byte via `(deref (cast (ptr (u 8)) …))`).
    Narrow {
        bytes: u8,
        signed: bool,
    },
    /// A **typed pointer** — value type `i64`, but carrying what it points at, so a `deref` of a
    /// *computed* pointer (a pointer-valued field, `(deref (dot s more))`) recovers the pointee's
    /// layout. nimony's ARC ops walk `string.more → LongString.rc` this way.
    Ptr(Box<TyDesc>),
    /// An **inline flexible array** (`uarray`/`UncheckedArray` — `LongString.data`): a size-0 tail
    /// whose *own address* is the array base. `at`/`pat` index it by the element (boxed) type; you
    /// never load the whole thing.
    FlexArray(Box<TyDesc>),
    /// A **function pointer** (`proctype`) — a callable value. Its machine representation is an `i32`
    /// **function index** (`ref.func`'s result; `call.dyn`'s masked table index, §3c), but its
    /// storage slot is a full 8-byte pointer word in nimony's layout, so `sizeof` is 8 while
    /// load/store use `i32`. Carries the signature an indirect call through it needs.
    FnPtr(Box<FnPtrSig>),
    Agg(String),
}

impl TyDesc {
    /// The machine type of a value held in one SSA slot / scalar memory cell (a pointer is `i64`);
    /// `None` for a `Narrow` char cell or an aggregate (handled on their own paths).
    /// Whether this describes an **unsigned integer** — the question Leng's untyped `eq`/`neq`/
    /// `lt`/`le` forms cannot answer from the node alone (#1612). A pointer is not one: nimony
    /// compares pointers for identity, and `eq`/`ne` are signedness-agnostic anyway.
    fn is_unsigned_int(&self) -> bool {
        match self {
            TyDesc::Scalar { ty, unsigned } => {
                *unsigned && !matches!(ty, ValType::F32 | ValType::F64)
            }
            TyDesc::Narrow { signed, .. } => !*signed,
            _ => false,
        }
    }

    fn scalar_ty(&self) -> Option<ValType> {
        match self {
            TyDesc::Scalar { ty: t, .. } => Some(*t),
            TyDesc::Ptr(_) => Some(ValType::I64),
            // A funcref value is an `i32` function index (its 8-byte slot notwithstanding).
            TyDesc::FnPtr(_) => Some(ValType::I32),
            _ => None,
        }
    }
}

/// The in-memory layout of a named type (`(type :Name … Body)`): an aggregate, or a named scalar.
///
/// **Laid out as C lays it out** (#2201), since native nimony's C compiler is what lays out the
/// objects nim code shares with C, Rust and the wire: each field at its type's alignment, each object
/// as large as its last field rounded up to its own alignment. `{.packed.}` is the one exception, as
/// it is in C.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Layout {
    /// `(object … (fld :f … T)*)` or a C-style `(union …)`.
    Object {
        fields: Vec<(String, u64, TyDesc)>, // (name, byte offset, type)
        size: u64,
        /// The object's alignment: its most-aligned field's, or 1 for `{.packed.}`. Carried because a
        /// sibling unit that embeds the object cannot recompute it from the fields of a packed one.
        align: u64,
    },
    /// `(array Elem Count)` — `Count` elements of `Elem`.
    Array {
        elem: TyDesc,
        elem_size: u64,
        size: u64,
    },
    /// A **named scalar**: an enum, whose width is its base type's (`(enum (u 8) …)`), or a named
    /// integer such as a `distinct uint32` or `cchar`. A field of the type is that wide in C, so it
    /// is here; it was an 8-byte `i64` slot. Pooled across units with the aggregates, because a value
    /// of the type crosses modules as a field, a parameter and a result.
    Scalar(TyDesc),
}

/// Sibling units' layouts, under the stem-suffixed names a unit references them by: the table
/// [`export_types_pooled`](Translator::export_types_pooled) pools across a link. A link builds it once
/// per round, and each unit's translator reads that one table beneath its own
/// ([`Translator::import_types`]), so no unit copies it.
pub(crate) type TypePool = std::sync::Arc<HashMap<String, Layout>>;

pub(crate) struct Translator {
    procs: HashMap<String, Sig>,
    /// Names of every proc **defined** in this module — populated at the top of [`collect_globals`],
    /// *before* the `procs` signature table exists, so [`const_aggregate_bytes`](Self::const_aggregate_bytes)
    /// can tell a **vtable method-table entry** (a proc symbol → a funcref reloc) from a **data pointer**
    /// (another global) while materializing an `Rtti` const's `mt` array. Without this, a `method`
    /// dispatch's vtable stayed a zeroed placeholder and dynamic dispatch silently called func 0 (#979).
    proc_names: HashSet<String>,
    /// This unit's layouts. [`layout`](Self::layout) reads them over `ext_types`.
    types: HashMap<String, Layout>,
    /// Sibling units' layouts ([`TypePool`], [`import_types`](Self::import_types)).
    ext_types: TypePool,
    /// Names of locally-declared `object`/`array` aggregate types. A bare-symbol type is treated as
    /// an aggregate (held by address, indexed by `dot`/`at`) iff it is in this set; every other named
    /// type (`enum`, `distinct` int, `proctype`, opaque/external) is a scalar.
    agg_names: HashSet<String>,
    /// This unit's `{.packed.}` types: laid out with no padding, as C's `__attribute__((packed))`.
    packed_types: HashSet<String>,
    /// Named-type **pointer aliases** — a `(type :RootRef … (ptr T))` declares `RootRef` as an alias
    /// for a typed pointer. Without this, a bare-symbol type not in `agg_names` falls back to a plain
    /// `i64` scalar, so a param typed `RootRef` wouldn't `deref`. Records the resolved `TyDesc::Ptr`
    /// (or any non-scalar alias) so `tydesc` recovers the pointee for `deref`/`dot`.
    ty_aliases: HashMap<String, TyDesc>,
    /// Named `proctype` declarations → their function-pointer signature. Populated before object
    /// layouts resolve, so a field/param typed by a proctype name (or a `(ptr proctype)` alias)
    /// resolves to `TyDesc::FnPtr` and an indirect call through it recovers the `call.dyn` sig.
    proctypes: HashMap<String, FnPtrSig>,
    /// Mutable module globals (`gvar`) → (fixed window offset, type). Zero-initialized (the window
    /// starts zeroed); non-zero initializers are a later slice.
    globals: HashMap<String, (u64, TyDesc)>,
    /// Names of globals whose Leng type is **unsigned** (`(u N)`). The per-proc `unsigned` set covers
    /// params and locals only; without this a `(u 32)` *global* with bit 31 set sign-extended on its
    /// way into a 64-bit context, exactly as params did before #1472.
    unsigned_globals: HashSet<String>,
    /// Scalar integer `const`s, inlined at use.
    consts: HashMap<String, i64>,
    /// **External scalar-int `const`s** — another unit's top-level `const` folded to an integer, under
    /// the stem-suffixed name this module references it by ([`export_consts`]). A scalar `const` is
    /// inlined at use, never emitted as data, so a *cross-module* reference (`replRune.0.<unicode>`,
    /// which `fastRuneAt` expands into every consumer) has no data symbol to bind — it fell through to
    /// an unresolved `data.sym`. Pooled here, the reference inlines the same value the defining unit
    /// does, exactly as a same-module `const` reference does. Empty unless the linker pooled siblings.
    ext_consts: HashMap<String, i64>,
    /// Materialized **aggregate `const`s** in this module (local name → bytes + relocs), so a
    /// `gvar` or another `const` initialized from a `const` by name (`let g1 = a`) copies its exact
    /// bytes and relocations instead of reserving zeros (`#2826`).
    const_aggs: HashMap<String, ConstAggBlob>,
    /// **External aggregate `const`s** pooled across linked units (stem-suffixed name → bytes +
    /// globalized relocs; [`export_const_aggs`]), the cross-module twin of `const_aggs` (`#2826`).
    ext_const_aggs: HashMap<String, ConstAggBlob>,
    /// Non-zero scalar global initializers → `(unit-local offset, little-endian bytes)`, folded into
    /// the globals `data` segment. Zero-init globals stay zero (the segment is zero-filled).
    data_inits: Vec<(u64, Vec<u8>)>,
    /// **Data-image pointer relocations** (link mode): a pointer stored *inside* a const's bytes — a
    /// `string` literal's `more = (addr strlit)`. Collected by the target's name, then resolved once
    /// every global is placed ([`Self::resolve_data_ptrs`]): to this unit's own data (`data.ptr <at>
    /// self <off>`), or to a sibling unit's data symbol (`data.ptr <at> sym "<name>" 0`), which the
    /// linker binds or refuses (temen_ir D-LINK). Runnable mode bakes each resolved address instead,
    /// so this ends empty there.
    data_ptrs: Vec<(u64, temen_ir::DataPtrTarget)>,
    /// **Data-image funcref relocations** (link mode): a `proctype` gvar whose static initializer is
    /// a proc (`var oomHandler = continueAfterOutOfMem`). Each `(off, sym)` is the gvar's slot offset
    /// and the initializer proc's *local* name; `translate_object_module` suffixes `sym` with the
    /// module stem and emits a `temen_ir::DataFuncref` the linker resolves to the merged funcidx. Empty
    /// in runnable mode (no linker to fix it up).
    funcref_inits: Vec<(u64, String)>,
    /// End of the globals region (unit-local). The globals occupy `[16, globals_top)`.
    globals_top: u64,
    /// **C string literals**: the bytes of each string literal a proc uses as a value (`var s:
    /// cstring = "abc"`, `(call f "lit")`), NUL-terminated, at `[globals_top, globals_top + len)`.
    /// Filled while proc bodies are translated, because only there is an atom known to be a value
    /// rather than a pragma's or a suffix's spelling; nothing is placed after it, so no global moves.
    cstr_pool: RefCell<Vec<u8>>,
    /// **Link-unit mode.** When true, the module is emitted as a relocatable link unit (`.temeno`
    /// shape): a global's address is a `data.self <off>` the linker rewrites, and one zero-filled
    /// `data` segment covers `[16, globals_top)` so the linker reserves and relocates the whole
    /// region. When false (the default, runnable `.temen` shape), globals sit at fixed absolute
    /// window offsets (`i64.const`) and only non-zero initializers emit `data` — so the module runs
    /// directly, without a link step.
    link_mode: bool,
    /// Cross-module callees lowered to Temen imports (discovered during emission).
    imports: RefCell<ImportTable>,
    /// **External globals' descriptors** — another unit's `gvar`/`const` of any type but a signed
    /// `i64`, under the stem-suffixed name this module references it by ([`export_globals`]). A
    /// cross-module symbol with no entry here falls back to a bare `data.sym` + `Scalar(I64)`, which
    /// is right for a signed `i64` and wrong for everything else:
    ///
    /// - a `proctype` global — `(call oomHandler.0.<sys> …)` targets a function-*pointer* data
    ///   symbol, not a proc, so `lvalue_type`/`lvalue_addr` must see `FnPtr` for `indirect_callee`
    ///   to lower it to a `data.sym` load + `call.dyn`;
    /// - an **aggregate** global — `x in Digits` compiles to `(at Digits.0.<strutils> (shr … 3))`,
    ///   a byte index into a sibling's `set[char]` (an `array[uint8, 32]`). Without the layout here
    ///   that is "`at` on a non-array": the data symbol resolves at link, but the *descriptor* the
    ///   indexing needs does not cross the unit boundary on its own;
    /// - a **narrower, unsigned or float scalar** — since #2201 an enum, a `distinct` number and a
    ///   `bool` are narrower than a word: `system`'s `ATOMIC_SEQ_CST`, a `distinct cint`, read as an
    ///   `i64` failed verification where an atomic takes an `i32`.
    ///
    /// One table rather than two, because both cases are the same question — what is this foreign
    /// symbol's type? — and a second parallel list would be one more thing to keep in step.
    /// Empty unless the linker pooled sibling units' globals.
    ext_globals: HashMap<String, TyDesc>,
    /// **`importc` globals another unit `exportc`s** — local gvar name → (C name, type). An
    /// `importc` gvar is a declaration, not a definition: nimony's C backend resolves it to whatever
    /// object the C linker finds under that name. Two of them are written by the program's own
    /// generated `main` (`cmdCount`/`cmdLine`, from its `argc`/`argv`; `nimEnviron`, from `envp`) and
    /// read by `std/cmdline` / `std/envvars` — *different modules*, so the declaration and the
    /// definition are in different link units, spelled by different nim symbols (`` `cmdCount.0. ``
    /// vs `cmdCount.0.~9`) and related only by their shared C name.
    ///
    /// Lowering each declaration to its own zero-initialized local global therefore silently split
    /// the object in two: `main` wrote `argc` into the program unit's copy and `paramCount()` read
    /// `std/cmdline`'s, which was zero forever — so `paramCount()` was `-1` and `paramStr(i)` was
    /// `""` however the host was invoked (#763). A declaration listed here instead resolves to a
    /// `data.sym "<C name>"` that the linker binds to the defining unit's `exportc` data export
    /// ([`exportc_exports`]) — the same object, as C meant.
    ///
    /// Only names some unit actually exports land here; one nothing defines keeps the local-global
    /// lowering (plus any [`importc_global_seed`]), so this can never turn a program that links
    /// today into an unresolved-symbol link error.
    ext_c_globals: HashMap<String, (String, TyDesc)>,
    /// **Sibling units' `importc` global aliases** — a diverted declaration's *stem-suffixed nim*
    /// name → the C name it binds by, pooled by the linker ([`export_c_global_aliases`]). A unit that
    /// diverts `posix_environ.0.` to `data.sym "nimEnviron"` no longer allocates a slot for it, so it
    /// no longer exports `posix_environ.0.<stem>` either — and a sibling that references that name
    /// (`std/posix` is read from `std/os`) would fail the link as unresolved. Listed here, the sibling
    /// emits the same `data.sym "<C name>"` and lands on the one object. The descriptor still comes
    /// from [`ext_globals`](Self::ext_globals) (unchanged: the alias moves the *address*, not the type).
    ext_c_aliases: HashMap<String, String>,
    /// The C names sibling units **define** (`exportc` gvars), pooled by the linker — the filter for
    /// [`ext_c_globals`](Self::ext_c_globals).
    c_global_defs: HashSet<String>,
    /// **External frame-needing procs** — sibling units' procs whose emitted signature has a leading
    /// `$sp` param (they take a local's address; see [`proc_needs_frame`](Self::proc_needs_frame)),
    /// under the stem-suffixed names this module calls them by ([`export_proc_frames`]). A
    /// cross-module call lowers to an import whose signature `call_import` derives from the *args* —
    /// blind to the callee's hidden `$sp`. With the callee named here, `call_import` prepends
    /// `sp + frame_size` (the caller's own frame top) as the leading arg, exactly as a direct call
    /// to a frame-needing proc does. Empty unless the linker pooled sibling units' proc frames.
    ext_frame_procs: HashSet<String>,
    /// **External aggregate-returning (sret) procs** — sibling units' procs that return an aggregate
    /// by hidden `$sret` pointer, under the stem-suffixed names this module calls them by
    /// ([`export_sret_procs`]), mapped to the returned aggregate's [`TyDesc`]. A cross-module call
    /// lowers to an import whose signature `call_import` derives from the *args* — blind to the
    /// callee's hidden `$sret`. With the callee named here, a call to it in statement or argument
    /// position materializes a result temp and passes its address as `$sret` (via `call_import_sret`),
    /// exactly as a local sret call assigned to an aggregate destination does. Empty unless the
    /// linker pooled sibling units' sret procs.
    ext_sret_procs: HashMap<String, TyDesc>,
    /// **External proc parameter types** — sibling units' procs' declared scalar param [`ValType`]s
    /// (one per nim param, aligned to the args a call passes; aggregates by-address are `i64`), under
    /// the stem-suffixed names this module calls them by ([`export_proc_params`]). A cross-module call
    /// lowers to an import whose signature `call_import` would otherwise derive from the *args* — so a
    /// narrow (`i32`) result passed to a wider (`int`/`i64`) param went unwidened, and the module
    /// failed to verify post-link (a `TypeMismatch`, #1400). With the callee's params known here,
    /// `call_import` coerces each scalar arg to its param type via [`expr_typed`](FuncGen::expr_typed),
    /// exactly as the local [`call_arg`](FuncGen::call_arg) path does. Empty unless the linker pooled
    /// sibling units' proc params.
    ext_proc_params: HashMap<String, Vec<ValType>>,
    /// **External proc return types** — sibling units' procs' declared scalar return [`ValType`] (the
    /// return-side twin of [`ext_proc_params`](Self::ext_proc_params)), under the stem-suffixed names
    /// this module calls them by. `None` maps a void/sret callee. A cross-module call otherwise
    /// declared its import's *return* from the call-site's expected type — but the resolved callee's
    /// real return can be narrower (a `bool`-returning `equalStrings` is `i32`, used in an `i64`
    /// context), and the linker binds by name without reconciling it, so the narrow result surfaced in
    /// a wide slot as a post-link `TypeMismatch` (#1404). With the real return known, `call_import`
    /// declares the import returning it and converts the result to the call site's expected type,
    /// exactly as the local call path produces `sig.ret` and lets [`expr_typed`](FuncGen::expr_typed)
    /// coerce it. Empty unless the linker pooled sibling units' proc returns.
    ext_proc_rets: HashMap<String, Option<ValType>>,
    /// **Funcref targets** — proc names taken as a funcref (`ref.func`) anywhere in the program: a
    /// proc name in value position (a call argument, a `gvar`/field initializer), not a call head.
    /// The **funcref ABI** gives every funcref a leading `$sp` param (so an indirect call can thread
    /// the stack pointer a frame-needing target needs, exactly as a direct call to a frame-needing
    /// proc does), so a funcref target is compiled frame-needing whether or not its body needs a
    /// frame — the extra `$sp` slot is harmless for a frameless one, and a *missing* one is an ABI
    /// mismatch. Populated per module before proc signatures are fixed, and pooled across the link
    /// (a proc funcref'd in a sibling unit must still carry `$sp`). See [`funcref_value`] /
    /// [`emit_call.dyn`].
    funcref_targets: HashSet<String>,
    /// **Sibling units' procs taken as values** (stored into a dispatch record, passed as a
    /// callback), under their global names. This unit has no func index for one, so
    /// [`funcref_value`] names it with `ref.sym`, which the linker resolves to the proc's merged
    /// index (#2210). Identity is preserved: every unit referencing the same proc resolves to the
    /// one funcidx, which a per-unit forwarding wrapper would not do.
    xmod_funcrefs: HashSet<String>,
    /// **Thread-locals** (NIM.md §3d). Set when the program can start a thread — the linker saw a
    /// `pthread_create` import ([`import_thread_locals`](Self::import_thread_locals)). A `tvar` then
    /// lives in this unit's thread-local template (#1715) rather than the window, so every thread
    /// reads its own copy: the address is this thread's block plus the variable's offset in it
    /// ([`emit_tls_addr`](FnCtx::emit_tls_addr)). Unset, a `tvar` is a plain global, which is
    /// exact for a program with one thread.
    tls_mode: bool,
    /// This unit's thread-locals (`tls_mode` only): each `tvar` → its offset in the unit's
    /// thread-local template, and its type.
    tls_vars: HashMap<String, (u64, TyDesc)>,
    /// The size of this unit's thread-local template: the next `tvar`'s offset.
    tls_top: u64,
    /// **Sibling units' thread-locals** under the stem-suffixed names this unit references them by,
    /// with their types ([`export_globals`](Self::export_globals) pools them). Such a reference is a
    /// `data.sym tls`, which the linker resolves to the variable's offset in the per-thread block.
    ext_tls: HashMap<String, TyDesc>,
    /// **Global-scan leniency** for the linker's funcref/frame pre-passes ([`export_globals`]),
    /// which run [`collect_globals`](Self::collect_globals) on a *fresh,
    /// import-less* translator purely to enumerate funcref/thread-var globals. Such a translator
    /// has no pooled sibling types, so an aggregate global whose constructor type is defined in
    /// another module (every `var s = "…"` — `string` lives in `system`) can't be materialized. In
    /// lenient mode that reserves a zeroed placeholder instead of failing closed, so the pre-scan
    /// completes; the **real** translation pass (this flag off, sibling types pooled) still
    /// fail-closes on a genuinely unmaterializable aggregate global and materializes the rest.
    scan_lenient: bool,
    /// **Variadic C imports** (`{.varargs.}`, e.g. `c_snprintf`) → their count of *fixed* params. Such
    /// a callee can't be a fixed-arity `call.import` (call sites pass different variadic counts), so
    /// [`call_import`](FnCtx::call_import) marshals the trailing variadic args into a data-stack buffer
    /// (each in an 8-byte slot, integers widened / floats promoted per C's default argument promotions)
    /// and passes one pointer — DESIGN §"Varargs → clang-wasm-style". That gives the import a stable
    /// `fixed + 1` signature regardless of the call site. Populated by
    /// [`collect_varargs_imports`](Self::collect_varargs_imports) *before* any frame sizing, so
    /// [`agg_temp_bytes`](Self::agg_temp_bytes) can reserve the buffer.
    varargs_imports: HashMap<String, usize>,
}

/// A materialized **aggregate `const`** — its little-endian window bytes, type descriptor, and any
/// embedded data-pointer / funcref relocations — cached so a `gvar` or another `const` initialized
/// from it by symbol name copies its exact bytes (`#2826`).
#[derive(Clone, Debug)]
pub struct ConstAggBlob {
    pub bytes: Vec<u8>,
    pub desc: TyDesc,
    pub relocs: Vec<(u64, String)>,
    pub funcrelocs: Vec<(u64, String)>,
}

impl Translator {
    pub fn new() -> Self {
        Translator {
            procs: HashMap::default(),
            proc_names: HashSet::default(),
            types: HashMap::default(),
            ext_types: TypePool::default(),
            agg_names: HashSet::default(),
            packed_types: HashSet::default(),
            ty_aliases: HashMap::default(),
            proctypes: HashMap::default(),
            data_inits: Vec::new(),
            data_ptrs: Vec::new(),
            funcref_inits: Vec::new(),
            globals_top: 16,
            cstr_pool: RefCell::default(),
            link_mode: false,
            globals: HashMap::default(),
            unsigned_globals: HashSet::default(),
            consts: HashMap::default(),
            ext_consts: HashMap::default(),
            const_aggs: HashMap::default(),
            ext_const_aggs: HashMap::default(),
            imports: RefCell::new(ImportTable::default()),
            ext_globals: HashMap::default(),
            ext_c_globals: HashMap::default(),
            ext_c_aliases: HashMap::default(),
            c_global_defs: HashSet::default(),
            ext_frame_procs: HashSet::default(),
            ext_sret_procs: HashMap::default(),
            ext_proc_params: HashMap::default(),
            ext_proc_rets: HashMap::default(),
            funcref_targets: HashSet::default(),
            xmod_funcrefs: HashSet::default(),
            tls_mode: false,
            tls_vars: HashMap::default(),
            tls_top: 0,
            ext_tls: HashMap::default(),
            scan_lenient: false,
            varargs_imports: HashMap::default(),
        }
    }

    /// A translator that emits a **relocatable link unit** (`.temeno` shape) instead of a directly
    /// runnable module — globals via `data.self`, so several units link into one (NIM.md W2).
    pub fn new_for_link() -> Self {
        Translator {
            link_mode: true,
            ..Translator::new()
        }
    }

    /// The window offset the globals region starts at. A **link unit** (a powerbox program, linked
    /// with the runtime) bases its globals one 16 KiB NULL guard **plus** a scratch page up — at
    /// [`temen_ir::POWERBOX_NULL_GUARD`] + [`temen_ir::POWERBOX_STACK_PAGE`] (32768, #964/#1059/#1091).
    /// `[0, POWERBOX_NULL_GUARD)` is reserved empty so a NULL deref traps (the guard is unconditional —
    /// #1094, the one canonical layout; see [`synth_start_unit`]); the guard's scratch page
    /// `[POWERBOX_NULL_GUARD, +POWERBOX_STACK_PAGE)` holds the shifted heap-brk words
    /// (`guard + POWERBOX_HEAP_BRK`/`TOP`) and, for an argv program, the args buffer. The data stack
    /// (`$sp` = `powerbox_entry_sp`, above the globals) and heap (above the stack reserve) never
    /// collide with globals or that scratch. A runnable single module is not a powerbox entry (no
    /// allocator/stack discipline), but the NULL guard is now **unconditional** (#1094) — the host
    /// seeds `[0, POWERBOX_NULL_GUARD)` `Unmapped` for *every* module — so its globals must clear the
    /// guard too: base them one guard above the old null sentinel (`POWERBOX_NULL_GUARD + 16`), the
    /// same +16384 shift the whole layout takes, so a NULL deref traps here as well.
    fn globals_base(&self) -> u64 {
        if self.link_mode {
            temen_ir::POWERBOX_NULL_GUARD + temen_ir::POWERBOX_STACK_PAGE
        } else {
            temen_ir::POWERBOX_NULL_GUARD + 16
        }
    }

    /// Register (or reuse) an import slot for a cross-module callee. First use fixes its signature;
    /// a later call with a different arg count fail-closes (rather than emit a mismatched
    /// `call.import` the verifier would reject).
    fn register_import(
        &self,
        name: &str,
        argtys: &[ValType],
        ret: Option<ValType>,
    ) -> Result<u32, LengError> {
        let mut t = self.imports.borrow_mut();
        if let Some(&slot) = t.slot_of.get(name) {
            if t.decls[slot as usize].params.len() != argtys.len() {
                return Err(LengError::Unsupported(format!(
                    "import `{name}` called with inconsistent arity"
                )));
            }
            return Ok(slot);
        }
        let slot = t.decls.len() as u32;
        t.decls.push(ImportDecl {
            name: name.to_string(),
            params: argtys.to_vec(),
            ret,
        });
        t.slot_of.insert(name.to_string(), slot);
        Ok(slot)
    }

    /// Add a C string literal (its NIF atom, quotes included) to [`cstr_pool`](Self::cstr_pool) and
    /// return its unit-local offset.
    fn intern_cstr(&self, lit: &str) -> Result<u64, LengError> {
        let mut pool = self.cstr_pool.borrow_mut();
        let off = self.globals_top + pool.len() as u64;
        pool.extend(nif_str_bytes(lit)?);
        pool.push(0);
        Ok(off)
    }

    /// Assemble the final module text: `memory` (if used) + `import` declarations + the globals
    /// `data` segment (relocatable; addressed via `data.self`) + funcs. The emitted module is a
    /// **link unit** whenever it has globals — its `data.self`/imports resolve at `link` time (a
    /// single-unit link makes a globals-only module runnable).
    fn assemble(&self, used_memory: bool, funcs: String) -> String {
        let base = self.globals_base();
        // The C string literals follow the globals: one more initialized range of the unit's data.
        let pool = self.cstr_pool.borrow();
        let inits: Vec<(u64, &[u8])> = self
            .data_inits
            .iter()
            .map(|(off, bytes)| (*off, bytes.as_slice()))
            .chain((!pool.is_empty()).then_some((self.globals_top, pool.as_slice())))
            .collect();
        let top = self.globals_top + pool.len() as u64;
        let has_globals = top > base;
        let mut out = String::new();
        // Data segments (globals) and loads/stores write the window, so declare `memory`.
        if used_memory || has_globals || self.tls_top > 0 {
            out.push_str("memory 16\n\n");
        }
        let t = self.imports.borrow();
        for (slot, d) in t.decls.iter().enumerate() {
            let ps = d
                .params
                .iter()
                .map(|t| prefix(*t))
                .collect::<Vec<_>>()
                .join(", ");
            let rs = d.ret.map(prefix).unwrap_or("");
            out.push_str(&format!(
                "import {slot} \"{}\" ({ps}) -> ({rs})\n",
                escape_str(&d.name)
            ));
        }
        if !t.decls.is_empty() {
            out.push('\n');
        }
        if self.link_mode && has_globals {
            // Link unit: one `data` segment over the whole globals region and the C string literals
            // after it — zero-filled, non-zero initializers patched in — referenced by `data.self`,
            // so the linker relocates every global when it places this unit's data.
            let mut image = vec![0u8; top as usize];
            for (off, bytes) in inits {
                let o = off as usize;
                image[o..o + bytes.len()].copy_from_slice(bytes);
            }
            out.push_str(&format!(
                "data {base} \"{}\"\n",
                escape_bytes(&image[base as usize..])
            ));
            // Pointers stored inside const data (a `string`'s `more = (addr strlit)`) are relocated
            // by the linker; the placeholder bytes above are overwritten with the resolved address.
            for (at, target) in &self.data_ptrs {
                out.push_str(&match target {
                    temen_ir::DataPtrTarget::SelfOff(off) => format!("data.ptr {at} self {off}\n"),
                    temen_ir::DataPtrTarget::Sym { name, addend } => {
                        format!("data.ptr {at} sym \"{}\" {addend}\n", escape_str(name))
                    }
                });
            }
            out.push('\n');
        } else {
            // Runnable module: globals are fixed absolute offsets in the zeroed window, so only
            // non-zero initializers need a `data` segment.
            for (off, bytes) in &inits {
                out.push_str(&format!("data {off} \"{}\"\n", escape_bytes(bytes)));
            }
            if !inits.is_empty() {
                out.push('\n');
            }
        }
        // The unit's thread-local template (#1715): one segment over the whole block, since a gap is
        // not part of it. All zero — a `tvar` has no initial value.
        if self.tls_top > 0 {
            out.push_str(&format!(
                "data tls 0 \"{}\"\n\n",
                escape_bytes(&vec![0u8; self.tls_top as usize])
            ));
        }
        out.push_str(&funcs);
        out
    }

    /// Collect `gvar`/`const` top-levels: globals get fixed window offsets (below the stack the
    /// caller passes in); scalar int consts are recorded for inlining.
    fn collect_globals(&mut self, root: &Node) -> Result<(), LengError> {
        // Record every proc **defined** here up front (the signature table doesn't exist yet), so
        // `const_aggregate_bytes` can classify a vtable `mt` entry (a proc symbol → funcref) apart
        // from a data pointer while materializing an `Rtti` const (#979).
        for item in root.args() {
            if item.tag() == Some("proc") {
                if let Ok(n) = sym_def(&item.args()[0]) {
                    self.proc_names.insert(n);
                }
            }
        }
        // Globals start at the link-unit base (`POWERBOX_STACK_PAGE` for a powerbox program, so page
        // 0 stays reserved for the heap-brk words + args buffer; 16 for a runnable single module).
        let mut off = self.globals_base();
        // Pass 1: materialize top-level `const` items first so any `gvar` whose initializer names a
        // `const` by symbol (`let g1 = a`, `#2826`) sees its folded scalar or aggregate bytes.
        for item in root.args() {
            if item.tag() != Some("const") {
                continue;
            }
            let a = item.args();
            if a.len() >= 4 {
                let name = sym_def(&a[0])?;
                if let Some(v) = int_literal(&a[3]) {
                    self.consts.insert(name, v);
                } else if let Some((bytes, desc, relocs, frelocs)) =
                    self.const_aggregate_bytes(&a[3])?
                {
                    // A constant aggregate with data (a `LongString` string-literal blob, a `const`
                    // seq/array, or an `Rtti` **vtable** — its `mt` method table now materialized as
                    // funcref relocs, #979): materialize its exact bytes into a data segment and
                    // register it as an addressable global, so `(addr strlit…)`/`(addr Type.vt)`
                    // resolve. A const-to-const pointer inside becomes a `data.ptr`; a funcref slot
                    // (a vtable's `mt` entry) becomes a `data.funcref` the linker fills.
                    let sz = bytes.len() as u64;
                    self.const_aggs.insert(
                        name.clone(),
                        ConstAggBlob {
                            bytes: bytes.clone(),
                            desc: desc.clone(),
                            relocs: relocs.clone(),
                            funcrelocs: frelocs.clone(),
                        },
                    );
                    self.data_inits.push((off, bytes));
                    for (rel_at, rname) in relocs {
                        self.data_ptrs.push((off + rel_at, pointee(rname)));
                    }
                    for (rel_at, sym) in frelocs {
                        self.funcref_inits.push((off + rel_at, sym));
                    }
                    self.globals.insert(name, (off, desc));
                    off += global_slot(sz);
                } else {
                    // A non-scalar const we still can't materialize — reserve an addressable,
                    // opaque placeholder global so `(addr name)` yields a valid window address.
                    // (An `Rtti` vtable now materializes above; this remains for genuinely
                    // opaque RTTI internals whose bytes no translatable code reads.)
                    const VT_PLACEHOLDER: u64 = 64;
                    self.globals.insert(
                        name,
                        (
                            off,
                            TyDesc::Scalar {
                                ty: ValType::I64,
                                unsigned: false,
                            },
                        ),
                    );
                    off += VT_PLACEHOLDER;
                }
            }
        }
        // Pass 2: materialize top-level `gvar` and `tvar` items.
        for item in root.args() {
            // `gvar` (global) and `tvar` (Leng thread-var, nimony's `__thread`) lower the same
            // unless the program can start a thread: one plain global at a fixed window offset.
            // A program with one thread has one instance of each thread-local, so that global
            // *is* it (NIM.md §3d).
            if let Some(kind @ ("gvar" | "tvar")) = item.tag() {
                let a = item.args();
                if a.len() < 3 {
                    return Err(LengError::Malformed("gvar needs :name pragmas type".into()));
                }
                let name = sym_def(&a[0])?;
                let desc = self.tydesc(&a[2])?;
                // In a program that can start a thread, a `tvar` takes the next slot of the
                // unit's thread-local template instead of the window. The template is zeros:
                // nimony rejects a `threadvar` with an initial value, so one here is malformed.
                if self.tls_mode && kind == "tvar" {
                    if let Some(init) = a.get(3) {
                        let nonzero = !init.is_empty_marker()
                            && init.tag() != Some("nil")
                            && int_literal(init) != Some(0);
                        if nonzero {
                            return Err(LengError::Unsupported(format!(
                                "thread-var `{name}` with an initial value"
                            )));
                        }
                    }
                    let off = self.tls_top;
                    self.tls_top += global_slot(self.sizeof(&desc));
                    if ty_is_unsigned(&a[2]) {
                        self.unsigned_globals.insert(name.clone());
                    }
                    self.tls_vars.insert(name, (off, desc));
                    continue;
                }
                // An `importc` gvar whose C name another unit **defines** (`exportc`) is not
                // this unit's object at all — it is that one. Bind it by C name instead of
                // giving it private storage the definition would never write (see
                // [`ext_c_globals`](Self::ext_c_globals)); it reserves no window slot.
                if let Some(cname) = importc_name(a.get(1)) {
                    if self.c_global_defs.contains(&cname) {
                        self.ext_c_globals.insert(name, (cname, desc));
                        continue;
                    }
                }
                // An `importc` gvar (`nimEnviron`) has no definition to link against — seed it
                // with the value the powerbox runtime stands behind it (see
                // [`importc_global_seed`]) rather than leaving the null the window is zeroed to.
                if let Some(bytes) = importc_name(a.get(1))
                    .as_deref()
                    .and_then(importc_global_seed)
                {
                    self.data_inits.push((off, bytes.to_vec()));
                }
                // A non-zero scalar initializer becomes a `data` segment at the global's offset
                // (the window is otherwise zero).
                if let Some(init) = a.get(3) {
                    if !init.is_empty_marker() && init.tag() != Some("nil") {
                        if let Some(0) = int_literal(init) {
                            // zero — the window is already zero-filled.
                        } else if let (Some(v), Some(w)) =
                            (const_scalar_int(init), int_store_width(&desc))
                        {
                            // A scalar/narrow **integer** global. Fold the constant — seeing
                            // through a `(conv T int)` wrapper (nimony lowers a typed/distinct
                            // int literal that way) — and seed the window with its `w`
                            // little-endian bytes. Narrow (`u8`/`i8`/`u16`/`i16`) globals store
                            // in their byte width; a float global is excluded here
                            // (`int_store_width` → `None`) and handled just below.
                            self.data_inits
                                .push((off, (v as u64).to_le_bytes()[..w].to_vec()));
                        } else if let TyDesc::Scalar {
                            ty: ValType::F32 | ValType::F64,
                            ..
                        } = &desc
                        {
                            // A **float scalar global** (`var pi = 3.14`, `let x = foo[float]()`
                            // → `(conv (f 64) 123)`). Fold the constant to its little-endian
                            // float bytes and seed the window, exactly as the int-scalar case
                            // above does. Fails closed if unfoldable / `float` off.
                            self.data_inits.push((off, const_float_bytes(init, &desc)?));
                        } else if let (Some(sym), TyDesc::FnPtr(_)) = (init.as_atom(), &desc) {
                            // A **funcref gvar** with a static proc initializer (`var oomHandler =
                            // continueAfterOutOfMem`, `var gExitFlush = nimNoopFlush`). The func
                            // index isn't known until the linker assigns func bases, so record a
                            // `data.funcref` reloc: the linker writes `ref.func sym`'s value into
                            // this slot. Without it the slot stays 0 and the first indirect call
                            // through the gvar traps — the system `ini` does *not* write it (its
                            // value *is* this initializer). The name is suffixed with the module
                            // stem in `translate_object_module` (the linker resolves it there).
                            self.funcref_inits.push((off, sym.to_string()));
                        } else if let (Some("addr"), Some(target)) =
                            (init.tag(), init.args().first().and_then(|n| n.as_atom()))
                        {
                            // A **data pointer** global: a module-level `let q = addr p` is
                            // `(addr p.0.)`. Seed the slot, and point it at `p` once every
                            // global is placed ([`Self::resolve_data_ptrs`]), as a string's
                            // `more = (addr strlit…)` is.
                            self.data_inits.push((off, vec![0; 8]));
                            self.data_ptrs.push((off, pointee(target.to_string())));
                        } else if let Some(sym) = init.as_atom() {
                            // A **symbol** initializer: if it names a known `const` (same-module
                            // or cross-module pooled, `#2826`), copy its folded scalar bytes or
                            // materialized aggregate bytes + relocs into this global's slot.
                            // Otherwise it is another global's opaque address — reserve zeros.
                            if let (Some(&v), Some(w)) = (
                                self.consts.get(sym).or_else(|| self.ext_consts.get(sym)),
                                int_store_width(&desc),
                            ) {
                                self.data_inits
                                    .push((off, (v as u64).to_le_bytes()[..w].to_vec()));
                            } else if let Some(blob) = self
                                .const_aggs
                                .get(sym)
                                .or_else(|| self.ext_const_aggs.get(sym))
                                .cloned()
                            {
                                let n = blob.bytes.len() as u64;
                                self.data_inits.push((off, blob.bytes));
                                for (rel_at, rname) in blob.relocs {
                                    self.data_ptrs.push((off + rel_at, pointee(rname)));
                                }
                                for (rel_at, fsym) in blob.funcrelocs {
                                    self.funcref_inits.push((off + rel_at, fsym));
                                }
                                self.globals.insert(name, (off, blob.desc));
                                off += global_slot(n.max(self.sizeof(&desc)));
                                continue;
                            }
                        } else if let Some((bytes, adesc, relocs, frelocs)) =
                            self.const_aggregate_bytes(init)?
                        {
                            // An **aggregate `gvar` initializer** — an object/array/string constant
                            // assigned to a *mutable* global (`var x = Obj(a: 1, b: 2)`, a `var`
                            // string). Materialize its exact bytes into a data segment at the
                            // global's offset, exactly as an aggregate `const` does; the global just
                            // stays writable. A blob may exceed the fixed type size (a `string`/
                            // `LongString` tail), so reserve the larger of the two. Any const-to-const
                            // pointer inside (a string's `more = (addr strlit)`) becomes a `data.ptr`;
                            // a funcref slot (a vtable's `mt`) becomes a `data.funcref`.
                            let n = bytes.len() as u64;
                            self.data_inits.push((off, bytes));
                            for (rel_at, name) in relocs {
                                self.data_ptrs.push((off + rel_at, pointee(name)));
                            }
                            for (rel_at, sym) in frelocs {
                                self.funcref_inits.push((off + rel_at, sym));
                            }
                            self.globals.insert(name, (off, adesc));
                            off += global_slot(n.max(self.sizeof(&desc)));
                            continue;
                        } else if self.scan_lenient
                            && matches!(init.tag(), Some("oconstr") | Some("aconstr"))
                        {
                            // A cross-module **aggregate constructor** global we can't fold in a
                            // pre-scan (its type lives in a sibling module, not pooled here; in a
                            // fresh translator the type name isn't even known to be an aggregate,
                            // so `desc` is a scalar fallback — key off the init node). Only the
                            // funcref/frame pre-passes (`export_globals`) set
                            // `scan_lenient`; they run `collect_globals` on a fresh, import-less
                            // translator purely to enumerate funcref/tls globals, and erroring
                            // here aborted the whole link for any program with a module-level
                            // cross-module aggregate `var` (every `var s = "…"`). Fall through to
                            // reserve a zeroed placeholder slot — the pre-scan's globals are
                            // discarded anyway. The **real** translation pass (this flag off,
                            // sibling types pooled) materializes the true bytes above.
                        } else {
                            return Err(LengError::Unsupported(format!(
                                "non-scalar-int global initializer for `{name}`"
                            )));
                        }
                    }
                }
                let sz = self.sizeof(&desc);
                if ty_is_unsigned(&a[2]) {
                    self.unsigned_globals.insert(name.clone());
                }
                self.globals.insert(name, (off, desc));
                off += global_slot(sz);
            }
        }
        // **Local** consts inside proc bodies that are *aggregates* (a local `const` string/table)
        // are materialized module-wide too (their mangled names are unique), so `(addr name)`
        // resolves. Scalar local consts stay inlined per-function (see the `const` statement).
        for item in root.args() {
            if item.tag() == Some("proc") {
                if let Some(body) = item.args().get(4) {
                    self.collect_local_aggregate_consts(body, &mut off)?;
                }
            }
        }
        self.globals_top = off;
        self.resolve_data_ptrs()
    }

    /// Resolve every pointer stored in static data ([`Self::data_ptrs`]) now that the unit's globals
    /// are all placed, so a const may point at one placed after it. A name this unit defines is its
    /// own data, and so is a C string literal (a `cstring` field or element). Any other names a
    /// sibling unit's: hexer's dead-code elimination keeps one copy of a string literal (or a type's
    /// data) program-wide, in one module, and every other module points at it by that module's name
    /// — for the linker to bind, or refuse. A runnable module has no siblings, so there such a name
    /// is an error. Pointing at nothing is never silently a null.
    fn resolve_data_ptrs(&mut self) -> Result<(), LengError> {
        for (at, target) in std::mem::take(&mut self.data_ptrs) {
            let temen_ir::DataPtrTarget::Sym { name, .. } = &target else {
                self.data_ptrs.push((at, target));
                continue;
            };
            // A C string literal is this unit's data too, in its pool, which starts where the
            // globals end, now known.
            let goff = if is_string_atom(name) {
                Some(self.intern_cstr(name)?)
            } else {
                self.globals.get(name).map(|(goff, _)| *goff)
            };
            // The data that holds the pointer. A blob records only pointers inside it, so one that
            // lies outside means a layout and the value laid out by it disagree.
            let (base, bytes) = self
                .data_inits
                .iter_mut()
                .find(|(o, b)| *o <= at && at + 8 <= o + b.len() as u64)
                .ok_or_else(|| {
                    LengError::Malformed(format!("a pointer to `{name}` at {at} lies in no data"))
                })?;
            match (goff, self.link_mode) {
                (Some(goff), true) => self
                    .data_ptrs
                    .push((at, temen_ir::DataPtrTarget::SelfOff(goff))),
                (Some(goff), false) => {
                    let i = (at - *base) as usize;
                    bytes[i..i + 8].copy_from_slice(&goff.to_le_bytes());
                }
                (None, true) => self.data_ptrs.push((at, target)),
                // An enumerating pre-scan (`scan_lenient`) keeps none of its data, and tolerates a
                // sibling's name as it does a sibling's type.
                (None, false) if self.scan_lenient => {}
                (None, false) => {
                    return Err(LengError::Unsupported(format!(
                        "static data points at `{name}`, which this module does not define"
                    )))
                }
            }
        }
        Ok(())
    }

    /// Recurse a proc body, materializing each **aggregate** local `const` (a `const` whose value is
    /// an `oconstr`/`aconstr`) into a module data segment + addressable global — the same treatment
    /// top-level aggregate consts get.
    fn collect_local_aggregate_consts(
        &mut self,
        node: &Node,
        off: &mut u64,
    ) -> Result<(), LengError> {
        if node.tag() == Some("const") {
            let a = node.args();
            if a.len() >= 4 {
                let name = sym_def(&a[0])?;
                if !self.globals.contains_key(&name) && int_literal(&a[3]).is_none() {
                    if let Some((bytes, desc, relocs, frelocs)) =
                        self.const_aggregate_bytes(&a[3])?
                    {
                        let sz = bytes.len() as u64;
                        self.data_inits.push((*off, bytes));
                        for (rel_at, name) in relocs {
                            self.data_ptrs.push((*off + rel_at, pointee(name)));
                        }
                        for (rel_at, sym) in frelocs {
                            self.funcref_inits.push((*off + rel_at, sym));
                        }
                        self.globals.insert(name, (*off, desc));
                        *off += global_slot(sz);
                    }
                }
            }
        }
        if let Node::List(items) = node {
            for c in items {
                self.collect_local_aggregate_consts(c, off)?;
            }
        }
        Ok(())
    }

    /// This unit's globals as **cross-module data exports** (NIM.md W2): each `gvar`'s global
    /// (stem-suffixed) name → its unit-local data offset, the counterpart of a proc export. Another
    /// unit's `data.sym "<name>"` binds here. A local `gvar` name ends in `.`, so `name + stem`
    /// yields the same `<name>.<stem>` a referencing module emits. A thread-local exports its offset
    /// in the unit's template, for another unit's `data.sym tls`.
    pub fn global_exports(&self, stem: &str) -> Vec<temen_ir::DataExport> {
        let globals = self
            .globals
            .iter()
            .map(|(name, (off, _))| (name, off, false));
        let tls = self
            .tls_vars
            .iter()
            .map(|(name, (off, _))| (name, off, true));
        let mut out: Vec<temen_ir::DataExport> = globals
            .chain(tls)
            .map(|(name, off, tls)| temen_ir::DataExport {
                name: format!("{name}{stem}"),
                offset: *off,
                tls,
            })
            .collect();
        out.sort_by(|a, b| a.name.cmp(&b.name)); // deterministic order
        out
    }

    /// This unit's **funcref data relocations** as `temen_ir::DataFuncref`s: each `proctype` gvar with
    /// a static proc initializer, at its slot offset, naming the initializer proc under its global
    /// name (the form the linker's func-symbol table resolves): a proc this unit defines takes the
    /// unit's stem, and a sibling's name is already global. See
    /// [`funcref_inits`](Self::funcref_inits); called after translation (link mode only).
    pub fn funcref_relocs(&self, stem: &str) -> Vec<temen_ir::DataFuncref> {
        self.funcref_inits
            .iter()
            .map(|(at, sym)| temen_ir::DataFuncref {
                at: *at,
                name: if self.proc_names.contains(sym) {
                    format!("{sym}{stem}")
                } else {
                    sym.clone()
                },
            })
            .collect()
    }

    /// True if `sym` names a proc: one this module defines ([`proc_names`](Self::proc_names)), or a
    /// sibling unit's under its global name ([`ext_proc_params`](Self::ext_proc_params), the linker's
    /// table of every proc in the program). A vtable's `mt` table can hold both: a closure
    /// iterator's coroutine has its own `=destroy` and `system`'s `cancel`. Recognizing only the
    /// first left the whole `Rtti` const a zeroed placeholder, so destroying the iterator called
    /// through a null method slot.
    fn is_proc_sym(&self, sym: &str) -> bool {
        self.proc_names.contains(sym) || self.ext_proc_params.contains_key(sym)
    }

    /// The module's **`exportc` symbols** as exports under their *C* names — the conventional entry
    /// points a host or `temen-run` binds to (the C `main`, `cmdCount`, `cmdLine`, `nimEnviron`), in
    /// addition to the mangled Leng names. A proc `(proc … (pragmas (exportc "cname") …) …)` exports
    /// as a func under `cname`; a `gvar` with `(exportc "cname")` as a data symbol. Call after
    /// translation (uses the populated proc/global tables). Path A: makes a whole-module object's
    /// C-ABI surface findable (`temen-run --link` can enter at `main`).
    pub fn exportc_exports(
        &self,
        root: &Node,
    ) -> Result<(Vec<temen_ir::Export>, Vec<temen_ir::DataExport>), LengError> {
        let mut procs = Vec::new();
        let mut data = Vec::new();
        for item in root.args() {
            match item.tag() {
                Some("proc") => {
                    // `(proc :name params ret pragmas body)` — pragmas at index 3.
                    if let Some(cname) = exportc_name(item.args().get(3)) {
                        let local = sym_def(&item.args()[0])?;
                        if let Some(sig) = self.procs.get(&local) {
                            procs.push(temen_ir::Export {
                                name: cname,
                                func: sig.index,
                            });
                        }
                    }
                }
                Some("gvar" | "tvar") => {
                    // `tvar` (thread-var) exports as a plain data symbol, same as `gvar` — the
                    // single-threaded TLS model (see `collect_globals`).
                    // `(gvar :name pragmas type init)` — pragmas at index 1.
                    if let Some(cname) = exportc_name(item.args().get(1)) {
                        let local = sym_def(&item.args()[0])?;
                        if let Some((off, _)) = self.globals.get(&local) {
                            data.push(temen_ir::DataExport {
                                name: cname,
                                offset: *off,
                                tls: false,
                            });
                        }
                    }
                }
                _ => {}
            }
        }
        Ok((procs, data))
    }

    /// Materialize a **constant aggregate** value — `(oconstr AggType (kv field val)*)` — into its
    /// little-endian window bytes, given the aggregate's (already resolved) layout. Scalar-int fields
    /// write width-appropriate bytes at their offset; a **string literal** (a `LongString`'s `data`
    /// flexible tail) writes its raw bytes there, growing the blob past the fixed size. Returns
    /// `None` for anything outside that shape (a non-`oconstr`, an unresolved type, an unsupported
    /// field value) so the caller falls back to an opaque placeholder. This is how a **long string
    /// literal** lowers: nimony emits it as a `const` `LongString` blob that the `string` value's
    /// `more` field points at (`(addr strlit…)`), NIM.md W2.
    #[allow(clippy::type_complexity)]
    fn const_aggregate_bytes(
        &self,
        val: &Node,
    ) -> Result<Option<(Vec<u8>, TyDesc, Vec<(u64, String)>, Vec<(u64, String)>)>, LengError> {
        // Relocations `(rel_at, target)`: a pointer at `rel_at` (relative to these bytes) to the data
        // named `target` — a const-to-const pointer (a `string`'s `more = (addr strlit)`), resolved
        // once every global is placed ([`Self::resolve_data_ptrs`]).
        let mut relocs: Vec<(u64, String)> = Vec::new();
        // **Funcref relocations** `(rel_at, proc_sym)`: an 8-byte slot at `rel_at` that must hold a
        // function index — an `Rtti` vtable's `mt` method-table entry (a `method` override). Zeroed
        // here; the linker writes `ref.func proc_sym`'s value (the funcref-gvar mechanism, #979).
        let mut funcrelocs: Vec<(u64, String)> = Vec::new();
        // A bare symbol naming another materialized `const` aggregate (`#2826`, e.g. `const b = a`).
        if let Some(blob) = val.as_atom().and_then(|s| {
            self.const_aggs
                .get(s)
                .or_else(|| self.ext_const_aggs.get(s))
        }) {
            return Ok(Some((
                blob.bytes.clone(),
                blob.desc.clone(),
                blob.relocs.clone(),
                blob.funcrelocs.clone(),
            )));
        }
        // An **array constructor** `(aconstr ArrayType elem0 elem1 …)` — a `const` table (e.g.
        // `fsLookupTable`, 256 `i8`s; or a vtable's `mt` funcptr table). The type may be a **named**
        // array or an **inline** `(flexarray|uarray ElemT)` (the shape an `Rtti`'s `mt` uses). Each
        // element writes at `i * elem_size`.
        if val.tag() == Some("aconstr") {
            let a = val.args();
            // `desc` is the const's registered type: the **named** array type for `(aconstr Named …)`
            // (unchanged), or a `FlexArray` for an **inline** `(flexarray|uarray ElemT)` (a vtable `mt`).
            let (elem_size, total, desc): (usize, usize, TyDesc) = match a.first() {
                Some(t) if t.as_atom().is_some() => match self.layout(t.as_atom().unwrap()) {
                    Some(Layout::Array {
                        elem_size, size, ..
                    }) => (
                        *elem_size as usize,
                        *size as usize,
                        TyDesc::Agg(t.as_atom().unwrap().to_string()),
                    ),
                    _ => return Ok(None),
                },
                // Inline `(flexarray|uarray ElemT)`: element size from `ElemT`, count from the elems.
                Some(t) if matches!(t.tag(), Some("flexarray") | Some("uarray")) => {
                    let ed = t.args().first().and_then(|e| self.tydesc(e).ok());
                    let es = ed
                        .as_ref()
                        .map(|d| self.sizeof(d) as usize)
                        .unwrap_or(8)
                        .max(1);
                    (
                        es,
                        a.len().saturating_sub(1) * es,
                        TyDesc::FlexArray(Box::new(ed.unwrap_or(TyDesc::Scalar {
                            ty: ValType::I64,
                            unsigned: false,
                        }))),
                    )
                }
                _ => return Ok(None),
            };
            let w = elem_size.min(8);
            let mut bytes = vec![0u8; total];
            let felem = TyDesc::Scalar {
                ty: if elem_size == 4 {
                    ValType::F32
                } else {
                    ValType::F64
                },
                unsigned: false,
            };
            for (i, v) in a[1..].iter().enumerate() {
                let off = i * elem_size;
                let inner = peel_cast(v);
                if let Some(n) = int_literal(v) {
                    if off + w <= bytes.len() {
                        bytes[off..off + w].copy_from_slice(&(n as u64).to_le_bytes()[..w]);
                    }
                } else if inner.tag() == Some("nil") {
                    // Explicit null pointer element: bytes are already zeroed.
                } else if let Some(sym) = inner.as_atom().filter(|s| self.is_proc_sym(s)) {
                    // A **funcref element** — a `(cast (ptr void) proc)` (or bare proc) in a vtable's
                    // `mt` table. Emit a funcref reloc at this slot; the linker writes its func index.
                    funcrelocs.push((off as u64, sym.to_string()));
                } else if let (Some("addr"), Some(target)) =
                    (inner.tag(), inner.args().first().and_then(|n| n.as_atom()))
                {
                    // A **pointer-to-const/global element**, bare or cast-wrapped (`#3147`).
                    relocs.push((off as u64, target.to_string()));
                } else if let Some(lit) = v.as_atom().filter(|a| is_string_atom(a)) {
                    // A **C string element** (`array[2, cstring]`): a pointer to the literal's bytes.
                    relocs.push((off as u64, lit.to_string()));
                } else if let Some(blob) = inner.as_atom().and_then(|s| {
                    self.const_aggs
                        .get(s)
                        .or_else(|| self.ext_const_aggs.get(s))
                }) {
                    // An aggregate `const` referenced by name as an array element (`#2826`).
                    let end = (off + blob.bytes.len()).min(bytes.len());
                    if off < end {
                        bytes[off..end].copy_from_slice(&blob.bytes[..end - off]);
                    }
                    relocs.extend(
                        blob.relocs
                            .iter()
                            .map(|(at, t)| (*at + off as u64, t.clone())),
                    );
                    funcrelocs.extend(
                        blob.funcrelocs
                            .iter()
                            .map(|(at, s)| (*at + off as u64, s.clone())),
                    );
                } else if let Some((ebytes, _, erelocs, efrelocs)) =
                    self.const_aggregate_bytes(v)?
                {
                    // An **aggregate** element (an array of `string`s — each an SSO `oconstr`):
                    // materialize it recursively and place its bytes; shift its relocs by `off`.
                    let end = (off + ebytes.len()).min(bytes.len());
                    if off < end {
                        bytes[off..end].copy_from_slice(&ebytes[..end - off]);
                    }
                    relocs.extend(erelocs.into_iter().map(|(at, t)| (at + off as u64, t)));
                    funcrelocs.extend(efrelocs.into_iter().map(|(at, s)| (at + off as u64, s)));
                } else if let Ok(fb) = const_float_bytes(v, &felem) {
                    // A **float element** (`powtens = [1e0, 1e1, …]` in `parseutils.parseFloat`, an
                    // `array[..22, float64]`). Fold to the element-width float bits, exactly as the
                    // `oconstr` float-field path does. `const_float_bytes` fails closed when the value
                    // isn't a foldable float or the `float` feature is off, falling to the placeholder.
                    let end = (off + fb.len()).min(bytes.len());
                    if off < end {
                        bytes[off..end].copy_from_slice(&fb[..end - off]);
                    }
                } else {
                    return Ok(None);
                }
            }
            return Ok(Some((bytes, desc, relocs, funcrelocs)));
        }
        if val.tag() != Some("oconstr") {
            return Ok(None);
        }
        let a = val.args();
        let tyname = match a.first().and_then(|n| n.as_atom()) {
            Some(n) => n,
            None => return Ok(None),
        };
        let (fields, base_size) = match self.layout(tyname) {
            Some(Layout::Object { fields, size, .. }) => (fields.clone(), *size),
            _ => return Ok(None),
        };
        let mut bytes = vec![0u8; base_size as usize];
        for kv in &a[1..] {
            if kv.tag() != Some("kv") {
                continue;
            }
            let ka = kv.args();
            if ka.len() < 2 {
                continue;
            }
            let fname = ka[0]
                .as_atom()
                .ok_or_else(|| LengError::Malformed("const kv needs a field name".into()))?;
            let (_, off, fdesc) = fields.iter().find(|(n, _, _)| n == fname).ok_or_else(|| {
                LengError::Unsupported(format!("const field `{fname}` not in `{tyname}`"))
            })?;
            let off = *off as usize;
            let inner = peel_cast(&ka[1]);
            if let Some(v) = int_literal(&ka[1]) {
                let w = match fdesc {
                    TyDesc::Scalar {
                        ty: ValType::I32 | ValType::F32,
                        ..
                    } => 4,
                    _ => 8,
                };
                if bytes.len() < off + w {
                    bytes.resize(off + w, 0);
                }
                bytes[off..off + w].copy_from_slice(&(v as u64).to_le_bytes()[..w]);
            } else if is_string_literal(&ka[1]) && matches!(fdesc, TyDesc::Ptr(_)) {
                // A **C string field** (`name: cstring`): a pointer to the literal's bytes.
                relocs.push((off as u64, ka[1].as_atom().unwrap().to_string()));
            } else if is_string_literal(&ka[1]) {
                // The characters themselves, inline: a `LongString`'s `data`.
                let data = nif_str_bytes(ka[1].as_atom().unwrap())?;
                if bytes.len() < off + data.len() {
                    bytes.resize(off + data.len(), 0);
                }
                bytes[off..off + data.len()].copy_from_slice(&data);
            } else if ka[1].tag() == Some("aconstr") {
                // An **inline array field** — a vtable's `mt` funcptr table (`(kv mt.0 (aconstr …))`).
                // Materialize it recursively (funcref elements included) at the field's offset, growing
                // the fixed-size blob to hold the tail, and shift its relocs by `off`.
                let Some((ebytes, _, erelocs, efrelocs)) = self.const_aggregate_bytes(&ka[1])?
                else {
                    return Ok(None);
                };
                if bytes.len() < off + ebytes.len() {
                    bytes.resize(off + ebytes.len(), 0);
                }
                bytes[off..off + ebytes.len()].copy_from_slice(&ebytes);
                relocs.extend(erelocs.into_iter().map(|(at, t)| (at + off as u64, t)));
                funcrelocs.extend(efrelocs.into_iter().map(|(at, s)| (at + off as u64, s)));
            } else if ka[1].tag() == Some("oconstr") {
                // A **nested aggregate field** — most often a `string`, which nimony lowers to an SSO
                // object: `(kv name (oconstr string (kv bytes <packed>) (kv more (nil))))`. Same
                // treatment as the inline-array arm above: materialize it recursively at the field's
                // offset and shift its relocations. Without this arm any object holding a string fell
                // to the placeholder path, so a module-level `let s = Shape(name: "sq", area: 16)`
                // failed the whole link with "non-scalar-int global initializer" (#1444).
                let Some((ebytes, _, erelocs, efrelocs)) = self.const_aggregate_bytes(&ka[1])?
                else {
                    return Ok(None);
                };
                if bytes.len() < off + ebytes.len() {
                    bytes.resize(off + ebytes.len(), 0);
                }
                bytes[off..off + ebytes.len()].copy_from_slice(&ebytes);
                relocs.extend(erelocs.into_iter().map(|(at, t)| (at + off as u64, t)));
                funcrelocs.extend(efrelocs.into_iter().map(|(at, s)| (at + off as u64, s)));
            } else if inner.tag() == Some("nil") {
                // An explicit null pointer field — an SSO string's `more` when the text fits inline.
                // The blob is already zeroed, so this is a no-op; it exists to stop `(nil)` falling
                // through to the placeholder path and discarding the whole aggregate.
            } else if matches!(inner.as_atom(), Some(s) if self.is_proc_sym(s)) {
                // A **funcref pointer field** — a bare/`cast`-wrapped proc symbol in a pointer slot.
                let sym = inner.as_atom().unwrap();
                funcrelocs.push((off as u64, sym.to_string()));
            } else if matches!(fdesc, TyDesc::Agg(_))
                && inner.as_atom().is_some_and(|s| {
                    self.const_aggs.contains_key(s) || self.ext_const_aggs.contains_key(s)
                })
            {
                // A nested aggregate field initialized from another `const` by name (`#2826`).
                let sym = inner.as_atom().unwrap();
                let blob = self
                    .const_aggs
                    .get(sym)
                    .or_else(|| self.ext_const_aggs.get(sym))
                    .unwrap();
                if bytes.len() < off + blob.bytes.len() {
                    bytes.resize(off + blob.bytes.len(), 0);
                }
                bytes[off..off + blob.bytes.len()].copy_from_slice(&blob.bytes);
                relocs.extend(
                    blob.relocs
                        .iter()
                        .map(|(at, t)| (*at + off as u64, t.clone())),
                );
                funcrelocs.extend(
                    blob.funcrelocs
                        .iter()
                        .map(|(at, s)| (*at + off as u64, s.clone())),
                );
            } else if inner.tag() == Some("addr")
                || inner
                    .as_atom()
                    .is_some_and(|s| self.globals.contains_key(s))
            {
                // A pointer to another const/global — `more = (addr strlit…)`, a `const` seq's
                // `data = (cast (ptr T) (addr anonArr…))` (`#3147`), or a vtable's `dy` display-info
                // pointer (`(cast (ptr u32) Type.dy)`) — by name, resolved once every global is
                // placed ([`Self::resolve_data_ptrs`]): this unit's data, or a sibling's. Any
                // `(cast …)` wrapping `(addr …)` or the symbol is transparent here (`inner`).
                let target = if inner.tag() == Some("addr") {
                    inner.args().first().and_then(|n| n.as_atom())
                } else {
                    inner.as_atom()
                };
                if let Some(t) = target {
                    relocs.push((off as u64, t.to_string()));
                } else {
                    return Ok(None);
                }
            } else if matches!(
                fdesc,
                TyDesc::Scalar {
                    ty: ValType::F32 | ValType::F64,
                    ..
                }
            ) {
                // A **float field** value (`(kv x 1.0)`, `(kv y 2.0)` — nimony emits object consts
                // with float members, e.g. a shared 2-D `Shape`). Fold to the field's-width float
                // bits. `const_float_bytes` fails closed if the value isn't a foldable float or the
                // `float` feature is off, in which case we fall to the placeholder path.
                let Ok(fb) = const_float_bytes(&ka[1], fdesc) else {
                    return Ok(None);
                };
                if bytes.len() < off + fb.len() {
                    bytes.resize(off + fb.len(), 0);
                }
                bytes[off..off + fb.len()].copy_from_slice(&fb);
            } else {
                return Ok(None); // an unsupported const field value — fall back to a placeholder
            }
        }
        Ok(Some((
            bytes,
            TyDesc::Agg(tyname.to_string()),
            relocs,
            funcrelocs,
        )))
    }

    /// The C alignment of a value of type `d`: a scalar's size, an array's element's, an object's own.
    fn alignof(&self, d: &TyDesc) -> u64 {
        match d {
            TyDesc::Scalar {
                ty: ValType::I32 | ValType::F32,
                ..
            } => 4,
            TyDesc::Scalar {
                ty: ValType::V128, ..
            } => 16,
            TyDesc::Scalar { .. } | TyDesc::Ptr(_) | TyDesc::FnPtr(_) => 8,
            TyDesc::Narrow { bytes, .. } => *bytes as u64,
            TyDesc::FlexArray(elem) => self.alignof(elem),
            TyDesc::Agg(name) => match self.layout(name) {
                Some(Layout::Object { align, .. }) => *align,
                Some(Layout::Array { elem, .. }) => self.alignof(elem),
                Some(Layout::Scalar(d)) => self.alignof(d),
                None => 8,
            },
        }
    }

    /// Byte size of a type descriptor.
    fn sizeof(&self, d: &TyDesc) -> u64 {
        match d {
            TyDesc::Scalar {
                ty: ValType::I32 | ValType::F32,
                ..
            } => 4,
            TyDesc::Scalar { .. } => 8,
            TyDesc::Ptr(_) => 8,
            TyDesc::FnPtr(_) => 8, // a full pointer-word slot, though accessed as an i32 index
            TyDesc::FlexArray(_) => 0, // a size-0 inline tail
            TyDesc::Narrow { bytes, .. } => *bytes as u64,
            TyDesc::Agg(name) => match self.layout(name) {
                Some(Layout::Object { size, .. }) | Some(Layout::Array { size, .. }) => *size,
                Some(Layout::Scalar(d)) => self.sizeof(d),
                None => 8,
            },
        }
    }

    /// The aggregate a call to `name` returns by sret, if any — the [`Translator`]-level twin of
    /// `FuncGen::callee_sret`, reading the local proc table or the pooled [`ext_sret_procs`]. Used by
    /// [`agg_temp_bytes`](Self::agg_temp_bytes) to reserve a cross-module sret call's result temp.
    fn sret_return(&self, name: &Node) -> Option<TyDesc> {
        let n = name.as_atom()?;
        self.ext_sret_procs
            .get(n)
            .cloned()
            .or_else(|| self.procs.get(n).and_then(|s| s.sret.clone()))
    }

    /// The frame bytes needed for aggregate-rvalue temps in a body: each aggregate `(oconstr T …)` /
    /// `(aconstr T …)` in **call-argument** position (the only spot emission builds a temp — an
    /// aggregate arg passes by-address). Matching emission exactly matters: an aggregate constructor
    /// in *return*/assign position builds in place, not a temp, and must NOT reserve space (else the
    /// proc becomes spuriously frame-needing and its ABI changes). See [`FuncGen::agg_rvalue_temp`].
    /// Pre-pass: record every **variadic `importc` proc** (`{.varargs.}`) → its fixed-param count in
    /// [`varargs_imports`](Self::varargs_imports), so a call to it lowers via the va-buffer ABI. Runs
    /// before frame sizing — a varargs call reserves a data-stack buffer ([`agg_temp_bytes`]) — so it
    /// must not depend on the decl preceding its callers in the module. Non-import/non-variadic procs
    /// are skipped.
    fn collect_varargs_imports(&mut self, root: &Node) -> Result<(), LengError> {
        for item in root.args() {
            if item.tag() == Some("proc") && is_bodyless_proc(item) {
                if let Some(fixed) = varargs_fixed_count(item) {
                    let name = sym_def(&item.args()[0])?;
                    self.varargs_imports.insert(name, fixed);
                }
            }
        }
        Ok(())
    }

    /// Field `(offset, type)` in an object descriptor.
    fn field_of(&self, bdesc: &TyDesc, fname: &str) -> Result<(u64, TyDesc), LengError> {
        if let TyDesc::Agg(n) = bdesc {
            if let Some(Layout::Object { fields, .. }) = self.layout(n) {
                for (fnm, off, fd) in fields {
                    if fnm == fname {
                        return Ok((*off, fd.clone()));
                    }
                }
                return Err(LengError::Unsupported(format!(
                    "no field `{fname}` in `{n}`"
                )));
            }
        }
        // Name the field and the base's descriptor: "`dot` on a non-object" alone gives whoever hits
        // this nothing to search for, and the base is exactly what went wrong.
        Err(LengError::Unsupported(format!(
            "`dot` field `{fname}` on a non-object base ({bdesc:?})"
        )))
    }

    /// Element `(size, type)` of an array descriptor.
    fn array_of(&self, bdesc: &TyDesc) -> Result<(u64, TyDesc), LengError> {
        match bdesc {
            TyDesc::Agg(n) => {
                if let Some(Layout::Array {
                    elem, elem_size, ..
                }) = self.layout(n)
                {
                    return Ok((*elem_size, elem.clone()));
                }
                Err(LengError::Unsupported(format!(
                    "`at` on a non-array (`{n}` is {:?})",
                    self.layout(n)
                )))
            }
            // An inline flexible array (`LongString.data`): element size from the element type.
            TyDesc::FlexArray(elem) => Ok((self.sizeof(elem).max(1), (**elem).clone())),
            // Name what the base actually resolved to. "`at` on a non-array" alone says nothing
            // about *which* wrong thing it is, and the answers differ: an unresolved cross-module
            // symbol (`Scalar(I64)`), a pointer that wanted `pat`, a tuple.
            other => Err(LengError::Unsupported(format!(
                "`at` on a non-array ({other:?})"
            ))),
        }
    }

    /// The type descriptor of an lvalue, computed **without emitting** (for dispatching aggregate
    /// vs scalar assignment and sizing caller-side by-value aggregate copies). Shared between
    /// frame sizing (`agg_temp_bytes`) and emission (`FuncGen::lvalue_type`) so the two cannot
    /// disagree.
    fn lvalue_type_in(
        &self,
        node: &Node,
        local_desc: &HashMap<String, TyDesc>,
        pointee: &HashMap<String, TyDesc>,
    ) -> Option<TyDesc> {
        match node {
            Node::Atom(name) => {
                if let Some(d) = local_desc.get(name) {
                    return Some(d.clone());
                }
                if let Some((_, d)) = self.globals.get(name) {
                    return Some(d.clone());
                }
                if let Some((_, d)) = self.ext_c_globals.get(name) {
                    return Some(d.clone());
                }
                if let Some((_, d)) = self.tls_vars.get(name) {
                    return Some(d.clone());
                }
                if let Some(d) = self.ext_tls.get(name) {
                    return Some(d.clone());
                }
                if let Some(d) = self.ext_globals.get(name) {
                    // A cross-module global's own descriptor (see `ext_globals`).
                    return Some(d.clone());
                }
                None
            }
            Node::List(_) => match node.tag() {
                Some("deref") => {
                    // A symbol pointer's tracked pointee, or a **computed** pointer (`(deref (dot s
                    // more))`) whose lvalue type is a `Ptr` → its pointee.
                    let op = node.args().first()?;
                    if let Some(p) = op.as_atom() {
                        return pointee.get(p).cloned();
                    }
                    // A cast to a typed pointer (`(deref (cast (ptr T) …))`) yields the pointee `T` —
                    // the same rule `pointer_operand` uses at runtime. Without it the static-type
                    // chain breaks on RTTI walks (`(cast (ptr RootObj) …)` → `.vt` → `.mt`).
                    if op.tag() == Some("cast") {
                        if let Some(pt) = op.args().first().and_then(ptr_pointee) {
                            return self.tydesc(pt).ok();
                        }
                    }
                    match self.lvalue_type_in(op, local_desc, pointee)? {
                        TyDesc::Ptr(pt) => Some(*pt),
                        _ => None,
                    }
                }
                Some("pat") => {
                    // Indexing an **inline flexible array** yields its element; indexing a symbol
                    // pointer yields its pointee.
                    let op = node.args().first()?;
                    if let Some(TyDesc::FlexArray(e)) = self.lvalue_type_in(op, local_desc, pointee)
                    {
                        return Some(*e);
                    }
                    op.as_atom().and_then(|p| pointee.get(p).cloned())
                }
                Some("dot") => {
                    let a = node.args();
                    let bd = self.lvalue_type_in(a.first()?, local_desc, pointee)?;
                    let f = a.get(1)?.as_atom()?;
                    self.field_of(&bd, f).ok().map(|(_, d)| d)
                }
                Some("at") => {
                    let bd = self.lvalue_type_in(node.args().first()?, local_desc, pointee)?;
                    self.array_of(&bd).ok().map(|(_, d)| d)
                }
                // `(baseobj BaseType Levels Obj)` — a base sub-object, typed as the base aggregate.
                Some("baseobj") => node
                    .args()
                    .first()
                    .and_then(|n| n.as_atom())
                    .map(|b| TyDesc::Agg(b.to_string())),
                _ => None,
            },
        }
    }

    fn agg_temp_bytes(
        &self,
        node: &Node,
        local_desc: &HashMap<String, TyDesc>,
        pointee: &HashMap<String, TyDesc>,
    ) -> u64 {
        // `materializes` = whether a constructor *at this node* would materialize a scratch temp (the
        // top level of a body is a `stmts`, never a constructor, so start `true`).
        self.agg_temp_bytes_at(node, true, local_desc, pointee)
    }

    /// Frame scratch for aggregate-rvalue temps, **position-aware**. A constructor materializes a temp
    /// exactly when [`FuncGen::agg_rvalue_temp`] runs on it — a **call argument** or a general
    /// **expression** position (`discard Obj(…)`, #990) — and *not* when it builds in place (the direct
    /// value of `ret`/`asgn`/`store`/`keepovf`/`var`, a `kv` field value, an `aconstr` element). So
    /// count a constructor iff `materializes`, and recurse marking each build-in-place child slot
    /// `false` (recomputed per level, so a call *nested inside* a build-in-place value still has its own
    /// args materialize). This matches emission exactly — an under-count corrupts, an over-count would
    /// spuriously frame a proc and change its ABI.
    fn agg_temp_bytes_at(
        &self,
        node: &Node,
        materializes: bool,
        local_desc: &HashMap<String, TyDesc>,
        pointee: &HashMap<String, TyDesc>,
    ) -> u64 {
        let mut total = 0;
        match node.tag() {
            Some("call" | "instr") => {
                // A **variadic import** call marshals its trailing variadic args into a data-stack
                // buffer (one 8-byte slot each), so reserve that here — the frame predicate
                // (`proc_needs_frame`) and this sizing both route through `agg_temp_bytes`, so they
                // agree that such a call frames the proc.
                if let Some(callee) = node.args().first().and_then(|c| c.as_atom()) {
                    if let Some(&fixed) = self.varargs_imports.get(callee) {
                        let nargs = node.args().len() - 1;
                        total += frame_slot((nargs.saturating_sub(fixed) as u64) * 8);
                    }
                }
                for arg in node.args().iter().skip(1) {
                    if is_call_tag(arg.tag()) {
                        // An **aggregate-returning call in argument position** (`f($ x)`) materializes
                        // a result temp (`agg_rvalue_temp`); reserve its return aggregate's bytes. (An
                        // `oconstr`/`aconstr` *argument*'s temp is reserved by the constructor clause
                        // below — a call arg is a materializing position — so it is not double-counted.)
                        if let Some(d) = arg.args().first().and_then(|c| self.sret_return(c)) {
                            total += frame_slot(self.sizeof(&d));
                        }
                    } else if let Some(d @ TyDesc::Agg(_)) =
                        self.lvalue_type_in(arg, local_desc, pointee)
                    {
                        // A **by-value aggregate lvalue** argument (e.g. `(deref ptr)` or a local
                        // struct passed to `(param :x . T)`) is copied into a fresh caller scratch
                        // slot (`agg_lvalue_temp`) so the callee receives an independent copy rather
                        // than an aliasing pointer into caller storage (#3063).
                        total += frame_slot(self.sizeof(&d));
                    }
                }
            }
            Some("stmts") => {
                // A **discarded** aggregate-returning call in statement position (`$ x` on its own,
                // `writeLine(...)` returning a temp) also materializes a result temp (the `call()`
                // discard path). Count it at the statement level so a sret call in *return*/assign
                // position — which builds in place into the destination's own `$sret`, no temp — is
                // *not* counted (it is a child of `ret`/`asgn`/`var`, not a direct statement/arg).
                for stmt in node.args() {
                    if is_call_tag(stmt.tag()) {
                        if let Some(d) = stmt.args().first().and_then(|c| self.sret_return(c)) {
                            total += frame_slot(self.sizeof(&d));
                        }
                    }
                }
            }
            _ => {}
        }
        // Reserve for an aggregate constructor **only** in a materializing position (#990), or when
        // an assignment/return constructor may read memory aliasing its destination (#3009).
        if materializes && matches!(node.tag(), Some("oconstr") | Some("aconstr")) {
            if let Some(Ok(d @ TyDesc::Agg(_))) = node.args().first().map(|t| self.tydesc(t)) {
                total += frame_slot(self.sizeof(&d));
            }
        }
        if let Node::List(items) = node {
            // `items[0]` is the head atom; `items[i]` for `i>=1` is `args[i-1]`. A constructor sitting
            // in one of these build-in-place value slots is constructed in place (no temp), so mark it
            // non-materializing. Everything else (call args, `discard`, operands) materializes.
            let tag = node.tag();
            let last = items.len().saturating_sub(1);
            for (i, c) in items.iter().enumerate() {
                let build_in_place = match tag {
                    Some("ret") => {
                        i == 1 && !(items.len() >= 2 && agg_ctor_needs_scratch(None, &items[1]))
                    }
                    Some("asgn") => {
                        i == 2
                            && !(items.len() == 3
                                && agg_ctor_needs_scratch(Some(&items[1]), &items[2]))
                    }
                    Some("store") => {
                        i == 1
                            && !(items.len() == 3
                                && agg_ctor_needs_scratch(Some(&items[2]), &items[1]))
                    }
                    Some("keepovf") => i == 1, // (keepovf Expr Dest)
                    // (var/const :n . type Init) — a `var` builds into its slot, a `const` into a data
                    // segment; either way the initializer constructor is *not* a frame temp.
                    Some("var" | "const") => i == last && i >= 4,
                    Some("kv") => i == 2, // (kv Field Value) — into the parent field
                    Some("aconstr") => i >= 2, // (aconstr Type Elem*) — into the array slot
                    Some("conv") => i == 2 && !materializes,
                    _ => false,
                };
                total += self.agg_temp_bytes_at(c, !build_in_place, local_desc, pointee);
            }
        }
        total
    }

    /// The type descriptor of a Leng type node: a named symbol is an aggregate; `ptr`/`aptr` are
    /// scalar `i64` (the pointer itself); otherwise an integer scalar.
    fn tydesc(&self, node: &Node) -> Result<TyDesc, LengError> {
        match node.tag() {
            // A **function pointer** written inline: `(proctype …)`.
            Some("proctype") => Ok(TyDesc::FnPtr(Box::new(self.proctype_sig(node)?))),
            // A **typed pointer**: value type `i64`, carrying the pointee for `deref`. A pointer to
            // an opaque/void pointee (`(ptr (void))`, `(ptr)`) stays a bare `i64` scalar. A pointer
            // to a `proctype` points at a funcref slot, as in nimony's C backend, where a proctype
            // is already the function pointer: an `openArray` of procs holds an `(aptr <proctype>)`
            // and its `[]` returns a `(ptr <proctype>)`.
            Some("ptr") | Some("aptr") => match node.args().first() {
                Some(t) if t.tag() != Some("void") => Ok(TyDesc::Ptr(Box::new(self.tydesc(t)?))),
                _ => Ok(TyDesc::Scalar {
                    ty: ValType::I64,
                    unsigned: false,
                }),
            },
            Some("f") => Ok(TyDesc::Scalar {
                ty: float_ty(node)?,
                unsigned: false,
            }),
            // A sub-word integer (`u8`/`i8`/`u16`/`i16`, `char`) is a `Narrow` scalar — loaded and
            // stored at its true width, not widened to a 4/8-byte access.
            Some("i" | "u" | "c") => {
                let (vt, signed, _) = int_ty_signed(node)?;
                match vt {
                    ValType::I32 => {
                        let bytes = int_bits(
                            node.args()
                                .first()
                                .and_then(|n| n.as_atom())
                                .unwrap_or("+32"),
                        )?;
                        if bytes <= 8 {
                            Ok(TyDesc::Narrow { bytes: 1, signed })
                        } else if bytes <= 16 {
                            Ok(TyDesc::Narrow { bytes: 2, signed })
                        } else {
                            Ok(TyDesc::Scalar {
                                ty: ValType::I32,
                                unsigned: !signed,
                            })
                        }
                    }
                    _ => Ok(TyDesc::Scalar {
                        ty: vt,
                        unsigned: !signed,
                    }),
                }
            }
            // `bool` is one byte, as it is in C; its value is an `i32` 0/1 like any narrow integer's.
            Some("bool") => Ok(TyDesc::Narrow {
                bytes: 1,
                signed: false,
            }),
            Some(_) => Ok(TyDesc::Scalar {
                ty: int_ty(node)?,
                unsigned: false,
            }),
            None => match node.as_atom() {
                // A bare-symbol type is an aggregate only if it's a declared object/array, a
                // function pointer if it's a proctype, and a typed pointer if it's a declared pointer
                // alias (`(type :RootRef … (ptr T))`), which carries a pointee so `deref` works. An
                // enum or named integer is its base type ([`Layout::Scalar`]); anything else (an
                // opaque external) is a word.
                Some(name) if self.is_agg(name) => Ok(TyDesc::Agg(name.to_string())),
                Some(name) if self.proctypes.contains_key(name) => {
                    Ok(TyDesc::FnPtr(Box::new(self.proctypes[name].clone())))
                }
                Some(name) if self.ty_aliases.contains_key(name) => {
                    Ok(self.ty_aliases[name].clone())
                }
                Some(name) => match self.layout(name) {
                    // A named scalar (an enum, a named integer) is as wide as its base type.
                    Some(Layout::Scalar(d)) => Ok(d.clone()),
                    _ => Ok(TyDesc::Scalar {
                        ty: ValType::I64,
                        unsigned: false,
                    }),
                },
                None => Err(LengError::Malformed("expected a type".into())),
            },
        }
    }

    /// The `call.dyn` signature of a `proctype` — a named one (looked up) or an inline
    /// `(proctype <base> (params …) <rettype> (pragmas …))`. An aggregate return is sret-lowered
    /// (leading `i64` `$sret` pointer param, no result), matching a direct aggregate-returning proc.
    fn proctype_sig(&self, node: &Node) -> Result<FnPtrSig, LengError> {
        if let Some(name) = node.as_atom() {
            return self
                .proctypes
                .get(name)
                .cloned()
                .ok_or_else(|| LengError::Unsupported(format!("unknown proctype `{name}`")));
        }
        let a = node.args();
        let pi = a
            .iter()
            .position(|n| n.tag() == Some("params"))
            .ok_or_else(|| LengError::Malformed("proctype needs (params …)".into()))?;
        let mut params = Vec::new();
        for prm in a[pi].args() {
            if prm.tag() == Some("param") {
                let pa = prm.args();
                if pa.len() >= 3 {
                    params.push(self.param_val_ty(&pa[2])?);
                }
            }
        }
        // The return type node sits just after `(params …)`; `.` (Empty) is void.
        let ret_node = a.get(pi + 1);
        let (results, sret) = match ret_node {
            None => (vec![], false),
            Some(r) if r.is_empty_marker() => (vec![], false),
            Some(r) => match self.tydesc(r)? {
                // An aggregate return becomes an sret pointer param — no direct result.
                TyDesc::Agg(_) => {
                    params.insert(0, ValType::I64);
                    (vec![], true)
                }
                d => (vec![d.scalar_ty().unwrap_or(ValType::I32)], false),
            },
        };
        Ok(FnPtrSig {
            params,
            results,
            sret,
        })
    }

    /// The Temen value type of a **param**: a funcref (`proctype`) param is an `i32` function index;
    /// everything else follows [`val_ty`] (aggregates/pointers by-address `i64`, ints, floats).
    fn param_val_ty(&self, t: &Node) -> Result<ValType, LengError> {
        if matches!(self.tydesc(t)?, TyDesc::FnPtr(_)) {
            return Ok(ValType::I32);
        }
        self.val_ty(t)
    }

    /// The value type of a type node, as [`val_ty`] gives it, but a **named scalar** (an enum, a
    /// named integer) is its base's: a `(u 8)` enum is an `i32`, as its narrow field is. Every
    /// signature, local and conversion asks this, so a proc and a `proctype` naming the same type
    /// agree on it, which `call.dyn` checks.
    fn val_ty(&self, t: &Node) -> Result<ValType, LengError> {
        match t.as_atom().and_then(|n| self.layout(n)) {
            Some(Layout::Scalar(d)) => Ok(d.scalar_ty().unwrap_or(ValType::I32)),
            _ => val_ty(t),
        }
    }

    /// Collect all `(type :Name … Body)` top-level declarations into the layout registry, resolving
    /// forward references (nimony emits array types *after* their use).
    fn collect_types(&mut self, root: &Node) -> Result<(), LengError> {
        let mut raw: HashMap<String, &Node> = HashMap::default();
        for item in root.args() {
            if item.tag() == Some("type") {
                let a = item.args();
                if a.len() >= 3 {
                    let name = sym_def(&a[0])?;
                    if a[1].tag() == Some("pragmas")
                        && a[1].args().iter().any(|p| p.tag() == Some("packed"))
                    {
                        self.packed_types.insert(name.clone());
                    }
                    raw.insert(name, &a[2]);
                }
            }
        }
        // Record which declared types are aggregates (object/array/union) *before* resolving, so
        // `tydesc` classifies every other named type (enum/distinct/…) as a scalar as it resolves
        // fields. Extend (don't overwrite): external types registered by `import_types` stay.
        //
        // `union` is a whole type body, not just the variant-object child: a C-style `{.union.}`
        // object (`std/posix`'s `EpollData`) is spelled `(type :X . (union (fld …)+))`. Leaving it
        // out classified the *field* as a scalar before any layout ran, so `ev.data.ptr` failed as
        // "`dot` field `ptr.0` on a non-object base" no matter what `resolve_type` did with it.
        self.agg_names.extend(
            raw.iter()
                .filter(|(_, body)| {
                    matches!(body.tag(), Some("object") | Some("array") | Some("union"))
                })
                .map(|(n, _)| n.clone()),
        );
        // Named scalars first, since a field, a parameter or a result of one is as wide as its base:
        // an enum is its `(enum Base …)`, a named integer its body. Before the proctypes, whose
        // signatures `call.dyn` checks against the procs' own, and before any object is laid out. A
        // fixpoint resolves a name given as another named scalar's.
        loop {
            let mut progress = false;
            for (name, &body) in &raw {
                if self.has_layout(name) {
                    continue;
                }
                let base = match body.tag() {
                    Some("enum" | "distinct") => body.args().first(),
                    Some("i" | "u" | "c" | "f" | "bool") => Some(body),
                    None => body
                        .as_atom()
                        .filter(|s| matches!(self.layout(s), Some(Layout::Scalar(_))))
                        .map(|_| body),
                    _ => None,
                };
                // A `distinct` object or pointer is not a scalar; only a number is.
                let d = match base {
                    Some(base) => self.tydesc(base)?,
                    None => continue,
                };
                if matches!(d, TyDesc::Scalar { .. } | TyDesc::Narrow { .. }) {
                    self.types.insert(name.clone(), Layout::Scalar(d));
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
        // Record `proctype` signatures next — after `agg_names` (so an aggregate return classifies as
        // sret) but before object layouts resolve (so a `(ptr proctype)` field lowers to `FnPtr`). A
        // fixpoint handles a proctype whose signature references another proctype (higher-order).
        loop {
            let mut progress = false;
            for (name, body) in &raw {
                if body.tag() != Some("proctype") || self.proctypes.contains_key(name) {
                    continue;
                }
                if let Ok(sig) = self.proctype_sig(body) {
                    self.proctypes.insert(name.clone(), sig);
                    progress = true;
                }
            }
            if !progress {
                break;
            }
        }
        let names: Vec<String> = raw.keys().cloned().collect();
        for name in &names {
            self.resolve_type(name, &raw)?;
        }
        // Record named-type **pointer aliases** (`(type :RootRef … (ptr T))`) so a param/field typed
        // by that name resolves to a typed pointer, not a bare `i64`. A fixpoint handles one alias
        // naming another (`(type :A . B)` where `B` is itself a ptr alias); it converges once no new
        // alias resolves. Object/array names are excluded — those are aggregates, handled above.
        loop {
            let mut progress = false;
            for name in &names {
                if self.is_agg(name) || self.ty_aliases.contains_key(name) {
                    continue;
                }
                let body = raw[name];
                let desc = match body.tag() {
                    Some("ptr") | Some("aptr") => self.tydesc(body)?,
                    // A bare-symbol alias to a name we've already recognized as a pointer alias.
                    None => match body.as_atom().and_then(|s| self.ty_aliases.get(s)) {
                        Some(d) => d.clone(),
                        None => continue,
                    },
                    _ => continue,
                };
                self.ty_aliases.insert(name.clone(), desc);
                progress = true;
            }
            if !progress {
                break;
            }
        }
        Ok(())
    }

    /// Lay out one `(fld :name pragmas Type)` member: returns `(name, desc, advance, align)`, where
    /// `advance` is the bytes the field occupies (0 for a flexible-array tail — `uarray`/`flexarray`,
    /// an `UncheckedArray` like `LongString.data`, whose own address is the array base and which
    /// stops the object's fixed size) and `align` its C alignment: its type's, raised by an
    /// `{.align: N.}` pragma as C's `NIM_ALIGN` raises it (nimony's allocator aligns its chunks' data
    /// tails so). Shared by the plain-object loop and the variant-object `union`-branch layout, so
    /// both classify nested aggregate fields and flex tails identically.
    fn layout_field(
        &mut self,
        fld: &Node,
        raw: &HashMap<String, &Node>,
    ) -> Result<(String, TyDesc, u64, u64), LengError> {
        let fa = fld.args();
        if fa.len() < 3 {
            return Err(LengError::Malformed("fld needs :name pragmas type".into()));
        }
        let fname = sym_def(&fa[0])?;
        let pragma_align = if fa[1].tag() == Some("pragmas") {
            fa[1]
                .args()
                .iter()
                .filter(|p| p.tag() == Some("align"))
                .filter_map(|p| p.args().first().and_then(|n| n.as_atom()))
                .filter_map(|n| n.trim_start_matches('+').parse::<u64>().ok())
                .max()
                .unwrap_or(1)
        } else {
            1
        };
        if matches!(fa[2].tag(), Some("uarray") | Some("flexarray")) {
            let elem = fa[2]
                .args()
                .first()
                .map(|e| self.tydesc(e))
                .transpose()?
                .unwrap_or(TyDesc::Narrow {
                    bytes: 1,
                    signed: false,
                });
            let align = self.alignof(&elem).max(pragma_align);
            return Ok((fname, TyDesc::FlexArray(Box::new(elem)), 0, align));
        }
        let fdesc = self.tydesc(&fa[2])?;
        if let TyDesc::Agg(n) = &fdesc {
            self.resolve_type(n, raw)?;
        }
        let fsize = self.sizeof(&fdesc);
        let align = self.alignof(&fdesc).max(pragma_align);
        Ok((fname, fdesc, fsize, align))
    }

    fn resolve_type(&mut self, name: &str, raw: &HashMap<String, &Node>) -> Result<(), LengError> {
        if self.has_layout(name) {
            return Ok(());
        }
        let body = match raw.get(name) {
            Some(b) => *b,
            None => return Ok(()), // an external/opaque type; leave unresolved (sizeof falls back)
        };
        let layout = match body.tag() {
            // A **C-style `{.union.}` object** — `(union (fld …)+)` as the whole type body, not the
            // `(object … (union …))` of a Nim variant. Every field starts at offset 0 and the type is
            // as large as its largest member, which is the same flat field list the variant case
            // builds, with `union_base` fixed at 0. `std/posix`'s `EpollData` is one; without this the
            // body tag matched nothing, the type resolved to a scalar, and `ev.data.ptr` failed as
            // "`dot` field `ptr.0` on a non-object base".
            Some("union") => {
                let mut fields = Vec::new();
                let (mut size, mut align) = (0u64, 1u64);
                for fld in body.args() {
                    if fld.tag() != Some("fld") {
                        continue;
                    }
                    let (fname, fdesc, fsize, falign) = self.layout_field(fld, raw)?;
                    fields.push((fname, 0, fdesc));
                    size = size.max(fsize);
                    align = align.max(falign);
                }
                if self.packed_types.contains(name) {
                    align = 1;
                }
                Layout::Object {
                    fields,
                    size: size.next_multiple_of(align),
                    align,
                }
            }
            Some("object") => {
                // `(object [Empty|Base] (fld :f pragmas Type)*)`, laid out as C lays out the struct
                // nimony's C backend emits for it: each field at its alignment (`{.packed.}`: 1), the
                // object rounded up to its own.
                let packed = self.packed_types.contains(name);
                let place = |align: u64| if packed { 1 } else { align };
                let mut fields = Vec::new();
                let mut off = 0u64;
                let mut align = 1u64;
                // The first son is the base: `.` = no base; a symbol = inheritance. An inheritable
                // object carries a leading vtable/type-header pointer (the positional slot an
                // `(oconstr T <vtable> …)` fills), then the base's fields, then its own — so the base
                // layout is inlined at the front.
                if let Some(base) = body.args().first().and_then(|n| n.as_atom()) {
                    if base != "." {
                        self.resolve_type(base, raw)?;
                        match self.layout(base).cloned() {
                            // C embeds the base as the leading member, so the derived fields
                            // start past its padded size.
                            Some(Layout::Object {
                                fields: bf,
                                size: bsize,
                                align: balign,
                            }) => {
                                fields.extend(bf);
                                off = bsize;
                                align = balign;
                            }
                            // External inheritable root (`RootObj`/`Exception`) whose own layout
                            // isn't in scope here — `export_types_pooled` with an empty pool runs per-module with no
                            // imports, so an intermediate module (`BaseLexer = object of RootObj`)
                            // can't see `RootObj` and lands here. Synthesize the *real* RTTI header
                            // `RootObj` carries: a single field `vt.00` (an 8-byte `ptr Rtti` at
                            // offset 0), under the exact name nimony's `(dot (deref x) vt.00 <lvl>)`
                            // accesses — so inherited-object vtable reads/writes resolve (#859), and
                            // the offset matches the real `RootObj` (also 8 bytes) so a module that
                            // *does* pool it lays the base's other fields at the same offsets.
                            _ => {
                                fields.push((
                                    RTTI_VT_FIELD.to_string(),
                                    0,
                                    TyDesc::Scalar {
                                        ty: ValType::I64,
                                        unsigned: false,
                                    },
                                ));
                                off = 8;
                                align = 8;
                            }
                        }
                    }
                }
                for fld in body.args() {
                    match fld.tag() {
                        Some("fld") => {
                            let (fname, fdesc, fsize, falign) = self.layout_field(fld, raw)?;
                            let falign = place(falign);
                            off = off.next_multiple_of(falign);
                            fields.push((fname, off, fdesc));
                            off += fsize;
                            align = align.max(falign);
                        }
                        Some("union") => {
                            // A **variant/case object**: `(union (object (fld…))+)` — each `of`
                            // branch is a sub-object whose fields **overlap** (Nim's tagged union;
                            // the discriminant field precedes the union). All branch fields join the
                            // one flat field list, so a `foo.y` access or a `Foo(x: …, y: …)`
                            // constructor resolves any branch's field — which variant is *live* is
                            // guarded by the discriminant at run time (nimony emits those checks;
                            // overlapping storage is the correct layout regardless).
                            //
                            // C lays the union out as nimony's C backend emits it: an anonymous
                            // union of one anonymous struct per branch. So each branch is laid out
                            // as a struct of its own, the union is as aligned as its most-aligned
                            // branch and as large as its largest, and it starts at its alignment.
                            let mut branches = Vec::new();
                            let (mut union_size, mut union_align) = (0u64, 1u64);
                            for branch in fld.args() {
                                // v0.6.2 wraps each branch in its `of` clause —
                                // `(union (of (ranges N…) (object (fld…)))+)` — where v0.4.0 listed
                                // the branch objects bare. The `ranges` are the discriminant values
                                // that select the branch, which the layout does not depend on: every
                                // branch still overlaps in the union. So unwrap the clause and lay
                                // the object out exactly as before. Unwrapping (rather than matching
                                // `object` at one fixed depth) keeps both spellings working, which is
                                // what the pooled type table needs — a module compiled by either
                                // frontend has to resolve the same way.
                                let branch = match branch.tag() {
                                    Some("object") => branch,
                                    Some("of") => {
                                        match branch
                                            .args()
                                            .iter()
                                            .find(|n| n.tag() == Some("object"))
                                        {
                                            Some(o) => o,
                                            None => continue,
                                        }
                                    }
                                    _ => continue,
                                };
                                let (mut boff, mut balign) = (0u64, 1u64);
                                for bf in branch.args() {
                                    if bf.tag() != Some("fld") {
                                        continue;
                                    }
                                    let (fname, fdesc, fsize, falign) =
                                        self.layout_field(bf, raw)?;
                                    boff = boff.next_multiple_of(falign);
                                    branches.push((fname, boff, fdesc));
                                    boff += fsize;
                                    balign = balign.max(falign);
                                }
                                union_size = union_size.max(boff.next_multiple_of(balign));
                                union_align = union_align.max(balign);
                            }
                            let union_base = off.next_multiple_of(place(union_align));
                            fields.extend(
                                branches
                                    .into_iter()
                                    .map(|(fname, boff, fdesc)| (fname, union_base + boff, fdesc)),
                            );
                            off = union_base + union_size.next_multiple_of(union_align);
                            align = align.max(place(union_align));
                        }
                        _ => {} // the base/Empty slot (an atom), or anything else
                    }
                }
                let align = place(align);
                Layout::Object {
                    fields,
                    size: off.next_multiple_of(align),
                    align,
                }
            }
            Some("array") => {
                // `(array Elem Count)`.
                let a = body.args();
                if a.len() < 2 {
                    return Err(LengError::Malformed("array needs elem and count".into()));
                }
                let elem = self.tydesc(&a[0])?;
                if let TyDesc::Agg(n) = &elem {
                    self.resolve_type(n, raw)?;
                }
                let elem_size = self.sizeof(&elem);
                let count = a[1]
                    .as_atom()
                    .and_then(|s| s.parse::<u64>().ok())
                    .ok_or_else(|| LengError::Unsupported("non-constant array length".into()))?;
                Layout::Array {
                    elem,
                    elem_size,
                    size: elem_size * count,
                }
            }
            // proctype / enum / other named types aren't aggregates we index into — skip.
            _ => return Ok(()),
        };
        self.types.insert(name.to_string(), layout);
        Ok(())
    }

    /// Register **external** type layouts: sibling modules' types, under the stem-suffixed global
    /// names this module references them by ([`TypePool`]). Must run before `collect_types`, whose
    /// `resolve_type` skips already-registered names.
    pub fn import_types(&mut self, pool: &TypePool) {
        self.ext_types = TypePool::clone(pool);
    }

    /// The layout of type `name`: this unit's, else a sibling's ([`TypePool`]).
    fn layout(&self, name: &str) -> Option<&Layout> {
        self.types.get(name).or_else(|| self.ext_types.get(name))
    }

    fn has_layout(&self, name: &str) -> bool {
        self.layout(name).is_some()
    }

    /// Whether the bare-symbol type `name` is an aggregate: an `object`, `array` or `union` this unit
    /// declares ([`agg_names`](Self::agg_names)), or a sibling's that is not a named scalar.
    fn is_agg(&self, name: &str) -> bool {
        self.agg_names.contains(name)
            || self
                .ext_types
                .get(name)
                .is_some_and(|l| !matches!(l, Layout::Scalar(_)))
    }

    /// Pre-register **external globals' descriptors** — another module's `gvar`s/`const`s of any
    /// type but a signed `i64`, under the stem-suffixed names this module references them by
    /// ([`export_globals`]). See the [`ext_globals`](Self::ext_globals) field for why a bare
    /// `data.sym` is not enough for them.
    pub fn import_globals(&mut self, ext: &[(String, TyDesc)]) {
        for (name, desc) in ext {
            self.ext_globals.insert(name.clone(), desc.clone());
        }
    }

    /// Pre-register the **C names sibling units define** (`exportc` gvars, from
    /// [`export_c_global_names`](Self::export_c_global_names)), so this unit's matching `importc`
    /// gvar declarations resolve to them rather than each becoming a private zero global. See
    /// [`ext_c_globals`](Self::ext_c_globals).
    pub fn import_c_global_defs(&mut self, names: &[String]) {
        for n in names {
            self.c_global_defs.insert(n.clone());
        }
    }

    /// The **C names this unit defines**: every `gvar` carrying an `exportc` pragma. The pool the
    /// linker feeds back to every unit via [`import_c_global_defs`](Self::import_c_global_defs).
    pub fn export_c_global_names(root: &Node) -> Vec<String> {
        root.args()
            .iter()
            .filter(|item| item.tag() == Some("gvar"))
            .filter_map(|item| exportc_name(item.args().get(1)))
            .collect()
    }

    /// Pre-register sibling units' **`importc` global aliases** (from
    /// [`export_c_global_aliases`](Self::export_c_global_aliases)). See
    /// [`ext_c_aliases`](Self::ext_c_aliases).
    pub fn import_c_global_aliases(&mut self, aliases: &[(String, String)]) {
        for (name, cname) in aliases {
            self.ext_c_aliases.insert(name.clone(), cname.clone());
        }
    }

    /// This unit's **diverted `importc` globals** as `(stem-suffixed nim name, C name)` — every `gvar`
    /// declaring a C name in `defs` (i.e. one some unit actually defines). These are the symbols this
    /// unit stops exporting because it stops owning storage for them, so every *other* unit must be
    /// told to reach them by C name instead. Runs over the same `defs` pool
    /// [`import_c_global_defs`](Self::import_c_global_defs) takes, so the two sides cannot disagree
    /// about which declarations were diverted.
    pub fn export_c_global_aliases(
        root: &Node,
        stem: &str,
        defs: &[String],
    ) -> Vec<(String, String)> {
        root.args()
            .iter()
            .filter(|item| item.tag() == Some("gvar"))
            .filter_map(|item| {
                let name = sym_def(item.args().first()?).ok()?;
                let cname = importc_name(item.args().get(1))?;
                defs.contains(&cname)
                    .then(|| (format!("{name}{stem}"), cname))
            })
            .collect()
    }

    /// Pre-register **external scalar-int `const`s** — another module's top-level `const`s that fold
    /// to an integer, under the stem-suffixed names this module references them by ([`export_consts`]).
    /// See the [`ext_consts`](Self::ext_consts) field: this lets a cross-module reference to a sibling's
    /// scalar `const` inline the value directly, instead of failing closed on an unresolved `data.sym`.
    pub fn import_consts(&mut self, ext: &[(String, i64)]) {
        for (name, v) in ext {
            self.ext_consts.insert(name.clone(), *v);
        }
    }

    /// Pre-register **external aggregate `const`s** pooled across linked units
    /// ([`export_const_aggs`]), so a `gvar` or `const` initialized by naming a sibling unit's
    /// aggregate `const` copies its exact bytes and relocations (`#2826`).
    pub fn import_const_aggs(&mut self, ext: &[(String, ConstAggBlob)]) {
        for (name, blob) in ext {
            self.ext_const_aggs.insert(name.clone(), blob.clone());
        }
    }

    /// Make this unit's `tvar`s **thread-locals** — the program can start a thread — and register the
    /// siblings' (from [`export_globals`](Self::export_globals)) under the stem-suffixed names this
    /// unit references them by. See [`tls_mode`](Self::tls_mode).
    pub fn import_thread_locals(&mut self, ext: &[(String, TyDesc)]) {
        self.tls_mode = true;
        for (name, desc) in ext {
            self.ext_tls.insert(name.clone(), desc.clone());
        }
    }

    /// Collect a module's globals' descriptors under their stem-suffixed global names — the form
    /// *other* modules reference them by — for every global a bare `data.sym` would misread: all but
    /// a signed `i64`. A `gvar`/`tvar` whose type is a `proctype` (e.g. the
    /// stdlib's `oomHandler`) is a function-*pointer* data symbol; a sibling unit that calls through
    /// it needs the `call.dyn` signature at translate time (the funcref value itself, an `i32`
    /// index, resolves at link time via `data.sym`). This is the funcref counterpart of
    /// [`export_types_pooled`]; [`link_selected`] pools these across its units before translating any.
    ///
    /// With `tls` (the program can start a thread), the second list is the unit's thread-locals, every
    /// one of them: a sibling reaches each through a `data.sym tls`, never a plain `data.sym`.
    pub fn export_globals(
        root: &Node,
        stem: &str,
        pooled: &TypePool,
        tls: bool,
    ) -> Result<(GlobalDescs, GlobalDescs), LengError> {
        let mut t = Translator::new();
        t.tls_mode = tls;
        t.scan_lenient = true; // enumerating globals; tolerate unresolvable cross-module aggregates
                               // The **pooled** cross-module layouts, as the real translation pass gets them — and, as there,
                               // before this unit's own types resolve against them (`array[1, string]` is sized by the pooled
                               // `string`). Without these a global whose type is declared in a sibling module resolves to the
                               // `scan_lenient` scalar placeholder, and exporting that is worse than exporting nothing: the
                               // consumer then indexes `TagData.0.<tags>` as a `Scalar(I64)` and fails with "`at` on a
                               // non-array". The pool is complete before this runs (`link_selected_with_extra` drives it to a
                               // fixpoint first), so there is no ordering cost to using it.
        t.import_types(pooled);
        t.collect_types(root)?;
        t.collect_globals(root)?;
        // This unit's own type names, which the descriptors below must be rewritten into their
        // stem-suffixed global form — the same rewrite `export_types_pooled` applies to a field or
        // element descriptor, and for the same reason: the consumer's table is keyed by the global
        // name, so an unsuffixed `Agg("`t.0.IAarray…`")` resolves to nothing there.
        let local: HashSet<&String> = t.types.keys().collect();
        let mut out: Vec<(String, TyDesc)> = t
            .globals
            .iter()
            // Only a signed `i64` is absent: the `data.sym` + `Scalar(I64)` fallback reads one
            // correctly, and a scalar `const` never reaches here at all (`export_consts` inlines it).
            // Every other descriptor travels. A symbol you *index into* or *call through* needs it,
            // and so does any scalar the fallback would misread: an unsigned or float word, and one
            // narrower than a word, which since #2201 includes an enum, a `distinct` number and a
            // `bool` (`system`'s `ATOMIC_SEQ_CST`, a `distinct cint`, passed where an `i32` goes).
            .filter(|(_, (_, desc))| {
                !matches!(
                    desc,
                    TyDesc::Scalar {
                        ty: ValType::I64,
                        unsigned: false
                    }
                )
            })
            .map(|(name, (_, desc))| {
                (
                    format!("{name}{stem}"),
                    rewrite_agg_names(desc, &local, stem),
                )
            })
            .collect();
        let mut tls: Vec<(String, TyDesc)> = t
            .tls_vars
            .iter()
            .map(|(name, (_, desc))| {
                (
                    format!("{name}{stem}"),
                    rewrite_agg_names(desc, &local, stem),
                )
            })
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0)); // HashMap order → deterministic output
        tls.sort_by(|a, b| a.0.cmp(&b.0));
        Ok((out, tls))
    }

    /// A module's **top-level scalar-int `const`s** — each folded to its integer value, under the
    /// stem-suffixed global name a sibling references it by (`replRune.0.` + `<stem>`). The `const`
    /// counterpart of [`export_globals`]; [`link_selected`] pools these across its units so a
    /// cross-module reference inlines the value ([`import_consts`]) rather than emitting an unresolved
    /// `data.sym`. Only the scalar-int consts (the ones [`collect_globals`] inlines and never exports);
    /// an aggregate `const` is materialized as an addressable global and already exports as data.
    pub fn export_consts(root: &Node, stem: &str) -> Result<Vec<(String, i64)>, LengError> {
        let mut out: Vec<(String, i64)> = Vec::new();
        for item in root.args() {
            if item.tag() != Some("const") {
                continue;
            }
            let a = item.args();
            if a.len() >= 4 {
                if let Some(v) = int_literal(&a[3]) {
                    out.push((format!("{}{stem}", sym_def(&a[0])?), v));
                }
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0)); // deterministic order
        Ok(out)
    }

    /// A module's **top-level aggregate `const`s** — each materialized to its little-endian bytes,
    /// stem-rewritten type descriptor, and globalized data/funcref relocations, under the
    /// stem-suffixed name a sibling references it by (`#2826`). Lets a module-level `let`/`var`
    /// initialized from a sibling's `const` array/object/seq copy its exact bytes instead of zeros.
    pub fn export_const_aggs(
        root: &Node,
        stem: &str,
        pooled: &TypePool,
        pooled_proc_params: &[ProcParamSig],
    ) -> Result<Vec<(String, ConstAggBlob)>, LengError> {
        let mut t = Translator::new_for_link();
        t.scan_lenient = true;
        t.import_types(pooled);
        t.import_proc_params(pooled_proc_params);
        t.collect_types(root)?;
        t.collect_globals(root)?;
        let local_types: HashSet<&String> = t.types.keys().collect();
        let mut out: Vec<(String, ConstAggBlob)> = t
            .const_aggs
            .iter()
            .map(|(name, blob)| {
                let relocs = blob
                    .relocs
                    .iter()
                    .map(|(at, target)| {
                        let global_target =
                            if !is_string_atom(target) && t.globals.contains_key(target) {
                                format!("{target}{stem}")
                            } else {
                                target.clone()
                            };
                        (*at, global_target)
                    })
                    .collect();
                let funcrelocs = blob
                    .funcrelocs
                    .iter()
                    .map(|(at, sym)| {
                        let global_sym = if t.proc_names.contains(sym) {
                            format!("{sym}{stem}")
                        } else {
                            sym.clone()
                        };
                        (*at, global_sym)
                    })
                    .collect();
                (
                    format!("{name}{stem}"),
                    ConstAggBlob {
                        bytes: blob.bytes.clone(),
                        desc: rewrite_agg_names(&blob.desc, &local_types, stem),
                        relocs,
                        funcrelocs,
                    },
                )
            })
            .collect();
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(out)
    }

    /// Pre-register **external frame-needing procs** — sibling units' procs whose emitted signature
    /// carries a leading `$sp` param, under the stem-suffixed names this module calls them by
    /// ([`export_proc_frames`]). See the [`ext_frame_procs`](Self::ext_frame_procs) field: this is
    /// what makes a cross-module call to such a proc pass the hidden `$sp`.
    pub fn import_proc_frames(&mut self, ext: &[String]) {
        for name in ext {
            self.ext_frame_procs.insert(name.clone());
        }
    }

    /// A module's **aggregate-returning (sret) procs** under their stem-suffixed global names, mapped
    /// to the returned aggregate's [`TyDesc`] — the input the linker pools so a *cross-module* caller
    /// knows a callee returns by `$sret` (and must pass a destination), the sret twin of
    /// [`proc_frame_nodes`]. A proc is sret iff its return type is a known aggregate ([`ret_sret`]);
    /// the returned type name is stem-suffixed exactly as [`export_types_pooled`] suffixes a local type, so
    /// the importing unit resolves the same pooled layout when it sizes the result temp.
    pub fn export_sret_procs(
        root: &Node,
        stem: &str,
        pooled: &TypePool,
    ) -> Result<Vec<(String, TyDesc)>, LengError> {
        let mut t = Translator::new();
        t.import_types(pooled);
        t.collect_types(root)?;
        let local: HashSet<&String> = t.types.keys().collect();
        let suffix = |d: &TyDesc| match d {
            TyDesc::Agg(n) if local.contains(n) => TyDesc::Agg(format!("{n}{stem}")),
            other => other.clone(),
        };
        let mut out: Vec<(String, TyDesc)> = Vec::new();
        for item in root.args() {
            if item.tag() != Some("proc") || is_bodyless_proc(item) {
                continue;
            }
            let a = item.args();
            if a.len() < 3 {
                continue;
            }
            if let Some(desc) = t.ret_sret(&a[2])? {
                out.push((format!("{}{stem}", sym_def(&a[0])?), suffix(&desc)));
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0)); // HashMap order → deterministic output
        Ok(out)
    }

    /// Pre-register **external sret procs** — sibling units' aggregate-returning procs, under the
    /// stem-suffixed names this module calls them by ([`export_sret_procs`]). See
    /// [`ext_sret_procs`](Self::ext_sret_procs): this is what makes a cross-module call to such a
    /// proc materialize a result temp and pass it as the hidden `$sret`.
    pub fn import_sret_procs(&mut self, ext: &[(String, TyDesc)]) {
        for (name, desc) in ext {
            self.ext_sret_procs.insert(name.clone(), desc.clone());
        }
    }

    /// Every **`importc` proc** a module declares, as `(leng symbol, C name)` — `("c_snprintf.0.",
    /// "snprintf")`, `("sin.1.", "sinf")`, `("sin.2.", "sin")`. These are the bottom-edge leaves: procs
    /// with no body, whose calls lower to Temen imports the runtime must bind. The C name is what
    /// decides which leaf the prebuilt guest libc can serve — the nim symbol can't, because the
    /// `float32`/`float64` overloads share one name and differ only in their `importc`. The linker
    /// needs this *before* any unit is translated (to mark libc-served leaves frame-needing), which is
    /// why it is a standalone scan. Falls back to the nim symbol when the pragma names no C symbol.
    pub fn importc_procs(root: &Node) -> Result<Vec<(String, String)>, LengError> {
        let mut out = Vec::new();
        for item in root.args() {
            if item.tag() == Some("proc") && is_importc_proc(item) {
                let a = item.args();
                if let Some(first) = a.first() {
                    let sym = sym_def(first)?;
                    let c = importc_name(a.get(3))
                        .unwrap_or_else(|| sym.split('.').next().unwrap_or(&sym).to_string());
                    out.push((sym, c));
                }
            }
        }
        out.sort();
        out.dedup();
        Ok(out)
    }

    /// Every **`exportc` proc** a module defines, as `(leng symbol, C name)`: the procs C can call
    /// by name. The linker needs them before any unit is translated, to give the ones a C library
    /// calls the on-ramp's ABI, so this is a standalone scan like [`importc_procs`](Self::importc_procs).
    pub fn exportc_procs(root: &Node) -> Result<Vec<(String, String)>, LengError> {
        let mut out = Vec::new();
        for item in root.args() {
            if item.tag() == Some("proc") && !is_bodyless_proc(item) {
                if let Some(c) = exportc_name(item.args().get(3)) {
                    out.push((sym_def(&item.args()[0])?, c));
                }
            }
        }
        out.sort();
        Ok(out)
    }

    /// A module's procs under their stem-suffixed global names, mapped to their **declared scalar
    /// param [`ValType`]s and return [`ValType`]** — one param per nim param, in order, plus the
    /// return (`None` for a void/sret proc), exactly as [`proc_sig`](Self::proc_sig) /
    /// [`proc_body`](Self::proc_body) derive a local proc's signature (an aggregate param is
    /// by-address, so its slot is `i64`; an aggregate return is by `$sret`, so the scalar return is
    /// `None`). This is the input the linker pools so a *cross-module* caller can coerce each argument
    /// to the callee's real param type and its result from the callee's real return type (the
    /// arg/return-width twin of [`export_sret_procs`]). Without it, a cross-module call declared its
    /// import signature from the *call site* — the arg types and the expected return — so a narrow
    /// value passed to a wider param went unwidened (#1400) and a narrow return landed in a wide slot
    /// (#1404), both failing to verify post-link. Only real procs are listed (`importc` procs are true
    /// libc imports whose signature the shim, not a sibling unit, defines — leave those to call-site
    /// typing).
    pub fn export_proc_params(
        root: &Node,
        stem: &str,
        pooled: &TypePool,
    ) -> Result<Vec<ProcParamSig>, LengError> {
        // Resolve named types (proctypes, enums, distinct ints) exactly as the real per-unit
        // translation does, so `param_val_ty` classifies a funcref param as `i32` (not the `i64` a
        // bare named-type atom collapses to) — matching the callee's actually-emitted signature. This
        // is why `export_sret_procs` collects types too; omitting it here declared a funcref param as
        // `i64` and a call site then widened the `ref.func` to `i64` (a fresh mismatch). The pool too,
        // as the translation gets it: a `.raises` proc returns `system`'s `ErrorCode`, an enum another
        // unit declares, and without its width the signature exported here said `i64` where the
        // callee returns `i32`.
        let mut t = Translator::new();
        t.scan_lenient = true; // tolerate cross-unit aggregate/proctype refs while enumerating
        t.import_types(pooled);
        t.collect_types(root)?;
        let mut out: Vec<(String, Vec<ValType>, Option<ValType>)> = Vec::new();
        for item in root.args() {
            // `is_importc_proc`, NOT `is_bodyless_proc`: an **intrinsic** declaration is bodyless but
            // its signature is authoritative — `leng_tags.InstrC` says `SYM`'s params and return type
            // drive everything about an `(instr SYM …)`. `builtinCompareExchangeN[T]` returns `bool`,
            // and without its declared return here the call site's default `i64` value-hint wins: the
            // import is declared `[I64]`, which both fails to verify against the `i32`-returning
            // wrapper AND misses its signature-pinned `COMPUTE_LEAVES` row (#1499), leaving the leaf
            // unbound. A C extern stays excluded: those bind to the guest libc and the compute shim,
            // whose signatures are settled against call-site derivation.
            if item.tag() != Some("proc") || is_importc_proc(item) {
                continue;
            }
            let a = item.args();
            if a.len() < 3 {
                continue;
            }
            let params = t.params(&a[1])?;
            // Mirror `proc_body`: an aggregate return is by `$sret`, so the scalar return is `None`.
            let ret = if t.ret_sret(&a[2])?.is_some() {
                None
            } else {
                t.ret_ty(&a[2])?
            };
            out.push((
                format!("{}{stem}", sym_def(&a[0])?),
                params.into_iter().map(|(_, ty)| ty).collect(),
                ret,
            ));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0)); // HashMap order → deterministic output
        Ok(out)
    }

    /// Pre-register **external proc params and returns** — sibling units' procs' declared param types
    /// and return type, under the stem-suffixed names this module calls them by ([`export_proc_params`]).
    /// See [`ext_proc_params`](Self::ext_proc_params) / [`ext_proc_rets`](Self::ext_proc_rets): this is
    /// what lets a cross-module call coerce each scalar arg to the callee's real param type and its
    /// result from the callee's real return type.
    pub fn import_proc_params(&mut self, ext: &[ProcParamSig]) {
        for (name, params, ret) in ext {
            self.ext_proc_params.insert(name.clone(), params.clone());
            self.ext_proc_rets.insert(name.clone(), *ret);
        }
    }

    /// A module's proc **frame-graph nodes** for the linker's whole-program frame fixpoint: one
    /// `(global_name, base_needs_frame, global_callees)` per proc. `global_name` is the stem-suffixed
    /// name other modules call it by; `base_needs_frame` is its *own* [`proc_needs_frame`] (address
    /// of a local, aggregate local, arg temp — no propagation yet); `global_callees` are the callees'
    /// global names (a bare `foo.0.` local call resolves to `foo.0.<stem>`; a cross-module
    /// `foo.0.<other>` is already global). A proc's emitted signature carries a leading `$sp` iff it
    /// is frame-needing, and a cross-module caller must pass that `$sp` — but frame-need propagates
    /// transitively across module boundaries (`alloc.1.` → `alloc.0.`, and a program proc → the
    /// stdlib's `alloc`), so [`link_selected`] runs the fixpoint over *all* units' nodes before
    /// translating any, rather than each unit guessing in isolation.
    pub fn proc_frame_nodes(
        root: &Node,
        stem: &str,
        ext_types: &TypePool,
        ext_sret: &[(String, TyDesc)],
        ext_proc_params: &[ProcParamSig],
        pooled_funcrefs: &HashSet<String>,
    ) -> Result<Vec<(String, bool, Vec<String>)>, LengError> {
        let mut t = Translator::new();
        // Enumerating proc frames; tolerate unresolvable cross-module aggregates.
        t.scan_lenient = true;
        // Import the pooled sibling-unit type layouts **before** scanning, exactly as the real
        // per-unit translation ([`translate_object_module`]) does. `proc_needs_frame` classifies a
        // local whose type is a cross-module aggregate as frame-resident only if `tydesc` resolves
        // that name to an aggregate — which needs the sibling's layout. Without it the pre-scan
        // under-reported frame-need for a proc using a cross-module aggregate (a `string`/seq local, a
        // top-level `ini` const), so the callee was emitted with a hidden `$sp` the caller never
        // passed — a post-link `CallArgCountMismatch` (#1405). Sret-return sizing (`agg_temp_bytes`)
        // likewise needs these layouts.
        t.import_types(ext_types);
        t.collect_types(root)?;
        t.collect_globals(root)?;
        // A funcref target / indirect caller is frame-needing under the funcref ABI (`proc_needs_frame`
        // consults `funcref_targets`), so the fixpoint pre-scan must see the same set the real pass does.
        // Same inputs as the real pass, or the pre-scan and emission disagree about which procs
        // carry the funcref ABI's `$sp` — the `CallArgCountMismatch` class the comment above
        // records. A sibling's funcref of *this* unit's proc is only visible through the pool.
        t.import_proc_params(ext_proc_params);
        t.compute_funcref_targets(root)?;
        t.import_funcref_targets(root, stem, pooled_funcrefs);
        t.collect_varargs_imports(root)?;
        // A proc that calls an **sret** proc materializes a result temp → is frame-needing. So the
        // frame predicate (`proc_needs_frame` → `agg_temp_bytes`) must know which callees are sret:
        // pooled sibling procs (`ext_sret`) and this module's own (registered by name here, so a
        // local `(call mk.0. …)` is counted alongside a cross-module `(call mk.0.<other> …)`).
        t.import_sret_procs(ext_sret);
        for item in root.args() {
            if item.tag() == Some("proc") && !is_bodyless_proc(item) {
                if let Some(sret) = t.ret_sret(&item.args()[2])? {
                    let name = sym_def(&item.args()[0])?;
                    t.procs.insert(
                        name,
                        Sig {
                            index: 0,
                            params: Vec::new(),
                            ret: None,
                            needs_frame: false,
                            sret: Some(sret),
                        },
                    );
                }
            }
        }
        // Resolve a callee name to its global form: a local proc's name ends in `.` (the empty
        // module-hash slot) → suffix with this stem; a cross-module reference already carries a stem.
        let globalize = |callee: &str| -> String {
            if callee.ends_with('.') {
                format!("{callee}{stem}")
            } else {
                callee.to_string()
            }
        };
        let mut out = Vec::new();
        for item in root.args() {
            if item.tag() == Some("proc") && !is_bodyless_proc(item) {
                let name = sym_def(&item.args()[0])?;
                let base = t.proc_needs_frame(item);
                let mut callees = HashSet::default();
                if let Some(body) = item.args().get(4) {
                    collect_calls(body, &mut callees);
                }
                let callees = callees.iter().map(|c| globalize(c)).collect();
                out.push((format!("{name}{stem}"), base, callees));
            }
        }
        Ok(out)
    }

    /// Collect a module's aggregate type layouts under their **stem-suffixed global names** — the
    /// form *other* modules reference them by (a type `T.0.` defined in module `stem` is `T.0.<stem>`
    /// elsewhere, the same mangling as procs/gvars). Field/element types that name a sibling type
    /// from the same module are rewritten to their suffixed form too, so nested aggregates resolve in
    /// the importing translator. This is the cross-module *type* half of linking (NIM.md W2): layouts
    /// are baked at translate time, unlike proc/data symbols, which resolve at link time — so
    /// [`link_selected`] pools these across its units before translating any.
    ///
    /// `pool` holds **already-resolved sibling layouts** to pre-register, so a type whose base (or
    /// field) is defined in *another* module resolves against the pool rather than falling to the
    /// lossy synthesized-vtable-root placeholder. A base class is inlined at the front of a derived
    /// object, but a single per-module pass has no cross-module input — so an object inheriting a base
    /// from another unit (`JsonParser = object of BaseLexer`, `BaseLexer` in a different unit) would
    /// lose every inherited field, exporting a layout with only the synthetic vtable slot.
    /// [`link_selected`] calls this to a **fixpoint** — each round feeds the prior round's pool back
    /// in — so a cross-module inheritance chain of any depth is fully inlined before any unit is
    /// translated (#859). Only the unit's *own* types are returned, in no particular order: the pool
    /// stays beneath them ([`layout`](Self::layout)), out of `types`.
    pub fn export_types_pooled(
        root: &Node,
        stem: &str,
        pool: &TypePool,
    ) -> Result<Vec<(String, Layout)>, LengError> {
        let mut t = Translator::new();
        t.import_types(pool);
        t.collect_types(root)?;
        let local: HashSet<&String> = t.types.keys().collect();
        // Rewrite every aggregate **type name** in a field/element descriptor to its stem-suffixed
        // global form — recursing through `Ptr`/`FlexArray` pointees, not just the top level. Missing
        // the nested case left a field like `vt: ptr Rtti` exporting `Ptr(Agg("Rtti.0."))` unsuffixed,
        // so the importing unit couldn't resolve the pointee (`Rtti` — the RTTI struct behind a vtable
        // walk) and a `dot` through it fail-closed. Only local names are suffixed; already-global
        // (cross-module) names pass through.
        let rewrite = |d: &TyDesc| rewrite_agg_names(d, &local, stem);
        let out: Vec<(String, Layout)> = t
            .types
            .iter()
            .map(|(name, layout)| {
                let l = match layout {
                    Layout::Object {
                        fields,
                        size,
                        align,
                    } => Layout::Object {
                        fields: fields
                            .iter()
                            .map(|(f, off, d)| (f.clone(), *off, rewrite(d)))
                            .collect(),
                        size: *size,
                        align: *align,
                    },
                    Layout::Scalar(d) => Layout::Scalar(rewrite(d)),
                    Layout::Array {
                        elem,
                        elem_size,
                        size,
                    } => Layout::Array {
                        elem: rewrite(elem),
                        elem_size: *elem_size,
                        size: *size,
                    },
                };
                (format!("{name}{stem}"), l)
            })
            .collect();
        Ok(out)
    }

    /// Translate a `(stmts TopLevelConstruct*)` module to Temen text (all procs).
    pub fn module(&mut self, root: &Node) -> Result<String, LengError> {
        Ok(self.module_with_names(root)?.0)
    }

    /// Translate an **entire** module (every proc, in source order) to Temen text, also returning each
    /// proc's **local name** in func-index order — the whole-module counterpart of [`some_procs`],
    /// for compiling a real nimony module (all its scaffolding: `ini`, C `main`, the exportc gvars)
    /// as a link object. The names feed the object's export table so *other* modules' cross-module
    /// calls (`callee.<stem>`) resolve against it (NIM.md W2, Path A).
    pub fn module_with_names(&mut self, root: &Node) -> Result<(String, Vec<String>), LengError> {
        if root.tag() != Some("stmts") {
            return Err(LengError::Malformed(format!(
                "module root must be (stmts …), got {:?}",
                root.tag()
            )));
        }
        self.collect_types(root)?;
        self.collect_globals(root)?;
        self.compute_funcref_targets(root)?;
        self.collect_varargs_imports(root)?;
        let mut proc_nodes = Vec::new();
        let mut names = Vec::new();
        for item in root.args() {
            match item.tag() {
                // An `importc` proc is an **extern** (a C bottom-edge function — `memcpy`, `mmap`):
                // it has no body to translate. Skip it, so a call to it lowers to an Temen import the
                // host/runtime binds at link (the same seam the ~15 C funcs already use).
                //
                // An **intrinsic** declaration is skipped the same way, but its *return type* is
                // recorded first. `leng_tags.InstrC` makes `SYM`'s signature authoritative, and
                // unlike a C extern the intrinsic is declared in the very module that applies it —
                // so nothing else carries the type. Without it `call_import` falls back to the call
                // site's default `i64` value-hint: `builtinCompareExchangeN[T]` returns `bool`, and
                // an import declared `[I64]` both fails to verify against its `i32`-returning wrapper
                // and misses its signature-pinned `COMPUTE_LEAVES` row (#1499), leaving the leaf
                // unbound. `ext_proc_rets` is exactly the "this import's real return" table (#1404),
                // so this reuses it under the bare local name rather than adding a second one.
                Some("proc") if is_bodyless_proc(item) => {
                    if is_intrinsic_proc(item) {
                        if let Ok((name, _, ret0)) = self.proc_sig(item) {
                            let ret = if self.ret_sret(&item.args()[2])?.is_some() {
                                None
                            } else {
                                ret0
                            };
                            self.ext_proc_rets.insert(name, ret);
                        }
                    }
                }
                Some("proc") => {
                    let (name, params, ret0) = self.proc_sig(item)?;
                    let sret = self.ret_sret(&item.args()[2])?;
                    let ret = if sret.is_some() { None } else { ret0 };
                    let index = proc_nodes.len() as u32;
                    let needs_frame = self.proc_needs_frame(item);
                    self.procs.insert(
                        name.clone(),
                        Sig {
                            index,
                            params,
                            ret,
                            needs_frame,
                            sret,
                        },
                    );
                    names.push(name);
                    proc_nodes.push(item);
                }
                Some("type" | "gvar" | "tvar" | "const") => {} // handled by collect_types/globals
                Some(other) => {
                    return Err(LengError::Unsupported(format!(
                        "top-level construct `{other}` (proc/type/gvar/const supported)"
                    )))
                }
                None => {
                    if !item.is_empty_marker() {
                        return Err(LengError::Malformed("headless top-level node".into()));
                    }
                }
            }
        }
        self.propagate_frames(&proc_nodes)?;
        let mut out = String::new();
        let mut used_memory = false;
        for p in &proc_nodes {
            used_memory |= self.proc_body(p, &mut out)?;
        }
        Ok((self.assemble(used_memory, out), names))
    }

    /// **Transitive frame propagation.** A proc that calls a frame-needing proc must itself own an
    /// `$sp` (to hand a fresh sub-frame down), so it is frame-needing too. Iterate the call graph to
    /// a fixpoint over the registered proc sigs. (Externals/imports don't take `$sp`, so a call to
    /// one never forces a frame.)
    fn propagate_frames(&mut self, nodes: &[&Node]) -> Result<(), LengError> {
        loop {
            let mut to_frame = Vec::new();
            for node in nodes {
                let name = sym_def(&node.args()[0])?;
                // `map_or(true, …)` not `is_none_or` — temen-leng must compile under the W5 guest
                // toolchain (rustc 1.81 / LLVM-18, to match the on-ramp's `llvm-*-18` tools, §3e),
                // which predates `Option::is_none_or` (1.82). clippy (on modern rustc) suggests
                // `is_none_or`; keep `map_or` for the toolchain floor.
                #[allow(clippy::unnecessary_map_or)]
                if self.procs.get(&name).map_or(true, |s| s.needs_frame) {
                    continue;
                }
                if let Some(b) = node.args().get(4) {
                    if body_calls_framed(b, &self.procs, &self.ext_frame_procs) {
                        to_frame.push(name);
                    }
                }
            }
            if to_frame.is_empty() {
                return Ok(());
            }
            for name in to_frame {
                if let Some(s) = self.procs.get_mut(&name) {
                    s.needs_frame = true;
                }
            }
        }
    }

    /// True if `body` performs an **indirect call** — a `(call HEAD …)` whose `HEAD` is a funcref
    /// value, not a named proc: a non-atom (a `(cast <proctype> …)`, or a funcref field/slot lvalue
    /// `(dot …)`/`(deref …)`/`(pat …)`), a funcref-typed param/local (`funcref_locals`), or a
    /// **funcref global** — a local `proctype` gvar, or a pooled cross-module funcref gvar
    /// ([`ext_globals`](Self::ext_globals)). Such a proc must own a frame to hand `$sp` to the
    /// callee (the funcref ABI). A bare-atom head naming a proc/import is a direct call — it does not
    /// count (a call *to* the proc, resolved by name).
    fn body_has_indirect_call(&self, node: &Node, funcref_locals: &HashSet<String>) -> bool {
        if is_call_tag(node.tag()) {
            if let Some(head) = node.args().first() {
                match head.as_atom() {
                    None => return true, // a computed funcref head (cast / field / slot)
                    Some(a) if funcref_locals.contains(a) => return true,
                    Some(a) if matches!(self.ext_globals.get(a), Some(TyDesc::FnPtr(_))) => {
                        return true
                    }
                    Some(a) if matches!(self.globals.get(a), Some((_, TyDesc::FnPtr(_)))) => {
                        return true
                    }
                    _ => {}
                }
            }
        }
        if let Node::List(items) = node {
            return items
                .iter()
                .any(|c| self.body_has_indirect_call(c, funcref_locals));
        }
        false
    }

    /// Populate [`funcref_targets`](Self::funcref_targets) from a module root — the local procs taken
    /// as funcrefs. Must run **before** proc signatures are fixed, since [`proc_needs_frame`] consults
    /// it to give a funcref target the funcref ABI's leading `$sp`.
    fn compute_funcref_targets(&mut self, root: &Node) -> Result<(), LengError> {
        let mut proc_names: HashSet<String> = HashSet::default();
        for item in root.args() {
            if item.tag() == Some("proc") && !is_bodyless_proc(item) {
                proc_names.insert(sym_def(&item.args()[0])?);
            }
        }
        // Scan for **sibling units' procs** taken as funcrefs too, not just this module's. nimony
        // builds dispatch records out of them (`cps.nim` stores `coro_transform`'s
        // `transformCoroutineDecl` into a `trCoroutine` field), and without this the name falls
        // through to a data-symbol reference no unit exports — a fail-closed `Unresolved` at link.
        // `ext_proc_params` is the linker's pooled table of every proc in the program under its
        // global name, so it is exactly the "is this atom a sibling's proc" oracle.
        let mut scan = proc_names.clone();
        scan.extend(self.ext_proc_params.keys().cloned());
        let mut found: HashSet<String> = HashSet::default();
        collect_funcref_targets(root, &scan, &mut found);
        for name in found {
            if proc_names.contains(&name) {
                self.funcref_targets.insert(name);
            } else {
                self.xmod_funcrefs.insert(name);
            }
        }
        Ok(())
    }

    /// Every proc name this unit takes as a **funcref**, under its *global* (stem-suffixed) name —
    /// the pool feeding [`import_funcref_targets`]. A local proc is suffixed with this unit's
    /// `stem`; a sibling's is already global and passes through. The linker needs the whole-program
    /// union *before* translating any unit, because the funcref ABI gives a target a leading `$sp`
    /// and the unit that **defines** a proc cannot see that a **sibling** funcrefs it.
    pub fn export_funcref_uses(
        root: &Node,
        stem: &str,
        ext_proc_params: &[ProcParamSig],
    ) -> Result<Vec<String>, LengError> {
        let mut local: HashSet<String> = HashSet::default();
        for item in root.args() {
            if item.tag() == Some("proc") && !is_bodyless_proc(item) {
                local.insert(sym_def(&item.args()[0])?);
            }
        }
        let mut scan = local.clone();
        scan.extend(ext_proc_params.iter().map(|p| p.0.clone()));
        let mut found: HashSet<String> = HashSet::default();
        collect_funcref_targets(root, &scan, &mut found);
        let mut out: Vec<String> = found
            .into_iter()
            .map(|n| {
                if local.contains(&n) {
                    format!("{n}{stem}")
                } else {
                    n
                }
            })
            .collect();
        out.sort();
        Ok(out)
    }

    /// Adopt the whole-program funcref-target pool: a proc **this** unit defines is compiled
    /// frame-needing (the funcref ABI's leading `$sp`) when any unit in the program takes it as a
    /// funcref, not merely when this one does. Call after [`compute_funcref_targets`], which has
    /// already added the locally-visible uses.
    pub fn import_funcref_targets(&mut self, root: &Node, stem: &str, pooled: &HashSet<String>) {
        for item in root.args() {
            if item.tag() != Some("proc") || is_bodyless_proc(item) {
                continue;
            }
            let Ok(name) = sym_def(&item.args()[0]) else {
                continue;
            };
            if pooled.contains(&format!("{name}{stem}")) {
                self.funcref_targets.insert(name);
            }
        }
    }

    /// A proc's **own** frame need — computed exactly as `proc_body` decides `frame_size > 0`, so the
    /// two never disagree: a `(var …)` is frame-resident iff it is a true aggregate (`object`/`array`,
    /// via `tydesc` — a scalar enum/distinct named type is not) *or* its address is taken; plus any
    /// aggregate-rvalue argument temp. An address-taken **global/param** does not frame the proc
    /// (globals live in the data segment, aggregate params are already by-address).
    fn proc_needs_frame(&self, p: &Node) -> bool {
        let body = match p.args().get(4) {
            Some(b) => b,
            None => return false,
        };
        let mut addr = HashSet::default();
        collect_addr_taken(body, &mut addr);
        let mut var_descs = Vec::new();
        let mut pointee = HashMap::default();
        let mut unsigned = HashSet::default();
        if self
            .collect_var_descs(body, &mut var_descs, &mut pointee, &mut unsigned)
            .is_err()
        {
            return true; // be conservative if the body doesn't scan cleanly
        }
        let mut local_desc: HashMap<String, TyDesc> = HashMap::default();
        let framed_var = var_descs
            .iter()
            .any(|(vn, d)| matches!(d, TyDesc::Agg(_)) || addr.contains(vn));
        // An address-taken **scalar** param is spilled to a frame slot (an aggregate param is not).
        let mut spilled_param = false;
        let mut funcref_locals: HashSet<String> = var_descs
            .iter()
            .filter(|(_, d)| matches!(d, TyDesc::FnPtr(_)))
            .map(|(n, _)| n.clone())
            .collect();
        if let Ok(pts) = self.param_types(&p.args()[1]) {
            for (pn, tnode) in pts {
                if let Ok(d) = self.tydesc(tnode) {
                    if addr.contains(&pn) && !matches!(d, TyDesc::Agg(_)) {
                        spilled_param = true;
                    }
                    if matches!(d, TyDesc::FnPtr(_)) {
                        funcref_locals.insert(pn.clone());
                    }
                    local_desc.insert(pn.clone(), d);
                }
                if let Ok(Some(pt)) = self.pointee_desc(tnode) {
                    pointee.insert(pn, pt);
                }
            }
        }
        for (vn, d) in &var_descs {
            local_desc.insert(vn.clone(), d.clone());
        }
        // The **funcref ABI** frames a proc that is a funcref *target* (it must carry the leading
        // `$sp` an indirect caller hands it, whether or not its body needs a frame) or that performs
        // an **indirect call** (it must own an `$sp` to hand the callee down — the funcref twin of
        // `body_calls_framed`). Funcref-typed params/locals are the possible indirect-call heads.
        #[allow(clippy::unnecessary_map_or)]
        let is_funcref_target =
            sym_def(&p.args()[0]).map_or(false, |n| self.funcref_targets.contains(&n));
        framed_var
            || spilled_param
            || self.agg_temp_bytes(body, &local_desc, &pointee) > 0
            || is_funcref_target
            || self.body_has_indirect_call(body, &funcref_locals)
    }

    /// Translate a **single named proc** as func 0 (NIM.md Phase 2 "go deep"): the real hexer output
    /// carries `gvar`/`type`/other procs the skeleton can't lower yet, so we locate just the target.
    /// Only its own signature is registered, so a call to any other proc fail-closes.
    pub fn one_proc(&mut self, root: &Node, name: &str) -> Result<String, LengError> {
        if root.tag() != Some("stmts") {
            return Err(LengError::Malformed("module root must be (stmts …)".into()));
        }
        self.collect_types(root)?;
        self.collect_globals(root)?;
        self.compute_funcref_targets(root)?;
        self.collect_varargs_imports(root)?;
        for item in root.args() {
            if item.tag() != Some("proc") {
                continue;
            }
            let pname = item
                .args()
                .first()
                .and_then(|n| n.as_atom())
                .map(|a| a.strip_prefix(':').unwrap_or(a).to_string());
            if pname.as_deref() != Some(name) {
                continue;
            }
            let (n, params, ret0) = self.proc_sig(item)?;
            let sret = self.ret_sret(&item.args()[2])?;
            let ret = if sret.is_some() { None } else { ret0 };
            let needs_frame = self.proc_needs_frame(item);
            self.procs.insert(
                n,
                Sig {
                    index: 0,
                    params,
                    ret,
                    needs_frame,
                    sret,
                },
            );
            let mut out = String::new();
            let used_memory = self.proc_body(item, &mut out)?;
            return Ok(self.assemble(used_memory, out));
        }
        Err(LengError::Malformed(format!(
            "proc `{name}` not found in module"
        )))
    }

    /// Translate a **named subset** of a module's procs together (in the order `names` lists them),
    /// so intra-subset calls resolve by index — the multi-proc generalization of [`one_proc`], for
    /// running a real caller→callee pair (e.g. `mkSum` calling the sret `mk`) lifted out of a module
    /// whose `ini`/`main`/`gvar` top-levels the skeleton can't lower wholesale. A call to any proc
    /// outside the subset (and not a defined import) fail-closes as usual.
    pub fn some_procs(&mut self, root: &Node, names: &[&str]) -> Result<String, LengError> {
        if root.tag() != Some("stmts") {
            return Err(LengError::Malformed("module root must be (stmts …)".into()));
        }
        self.collect_types(root)?;
        self.collect_globals(root)?;
        self.compute_funcref_targets(root)?;
        self.collect_varargs_imports(root)?;
        // Register the requested procs first (indices in `names` order), so calls between them bind.
        let mut selected: Vec<&Node> = Vec::new();
        for (index, want) in names.iter().enumerate() {
            let node = root.args().iter().find(|item| {
                item.tag() == Some("proc")
                    && item
                        .args()
                        .first()
                        .and_then(|n| n.as_atom())
                        .map(|a| a.strip_prefix(':').unwrap_or(a))
                        == Some(want)
            });
            let node =
                node.ok_or_else(|| LengError::Malformed(format!("proc `{want}` not found")))?;
            let (n, params, ret0) = self.proc_sig(node)?;
            let sret = self.ret_sret(&node.args()[2])?;
            let ret = if sret.is_some() { None } else { ret0 };
            self.procs.insert(
                n,
                Sig {
                    index: index as u32,
                    params,
                    ret,
                    needs_frame: self.proc_needs_frame(node),
                    sret,
                },
            );
            selected.push(node);
        }
        self.propagate_frames(&selected)?;
        let mut out = String::new();
        let mut used_memory = false;
        for node in &selected {
            used_memory |= self.proc_body(node, &mut out)?;
        }
        Ok(self.assemble(used_memory, out))
    }

    /// Extract `(proc :Sym Params RetType Pragmas [Body])` → (name, param types, ret).
    fn proc_sig(&self, p: &Node) -> Result<(String, Vec<ValType>, Option<ValType>), LengError> {
        let a = p.args();
        if a.len() < 4 {
            return Err(LengError::Malformed(
                "proc needs :name params ret pragmas".into(),
            ));
        }
        let name = sym_def(&a[0])?;
        let params = self.params(&a[1])?;
        let ret = self.ret_ty(&a[2])?;
        Ok((name, params.into_iter().map(|(_, t)| t).collect(), ret))
    }

    /// `Params ::= Empty | (params (param :Sym Pragmas Type)*)` → ordered (name, ValType).
    fn params(&self, node: &Node) -> Result<Vec<(String, ValType)>, LengError> {
        if node.is_empty_marker() {
            return Ok(vec![]);
        }
        if node.tag() != Some("params") {
            return Err(LengError::Malformed("expected (params …) or `.`".into()));
        }
        let mut out = Vec::new();
        for prm in node.args() {
            if prm.tag() != Some("param") {
                return Err(LengError::Malformed("expected (param …)".into()));
            }
            let pa = prm.args();
            if pa.len() < 3 {
                return Err(LengError::Malformed(
                    "param needs :name pragmas type".into(),
                ));
            }
            out.push((sym_def(&pa[0])?, self.param_val_ty(&pa[2])?));
        }
        Ok(out)
    }

    /// Param name + its (borrowed) type node, for descriptor computation.
    fn param_types<'n>(&self, node: &'n Node) -> Result<Vec<(String, &'n Node)>, LengError> {
        if node.is_empty_marker() {
            return Ok(vec![]);
        }
        if node.tag() != Some("params") {
            return Err(LengError::Malformed("expected (params …) or `.`".into()));
        }
        let mut out = Vec::new();
        for prm in node.args() {
            if prm.tag() != Some("param") {
                return Err(LengError::Malformed("expected (param …)".into()));
            }
            let pa = prm.args();
            if pa.len() < 3 {
                return Err(LengError::Malformed(
                    "param needs :name pragmas type".into(),
                ));
            }
            out.push((sym_def(&pa[0])?, &pa[2]));
        }
        Ok(out)
    }

    /// If `node` is `(ptr T)`/`(aptr T)`, the descriptor `T` points at. A `void`/opaque pointee has
    /// no typed target (a `deref` of it fail-closes), so it yields `None`.
    fn pointee_desc(&self, node: &Node) -> Result<Option<TyDesc>, LengError> {
        // A typed pointer — whether written inline as `(ptr T)`/`(aptr T)` or named via a pointer
        // alias (`(type :RootRef … (ptr T))`) — resolves through `tydesc` to `TyDesc::Ptr(pointee)`.
        // An opaque `(ptr (void))` is a bare `i64` scalar (no pointee to track).
        match self.tydesc(node)? {
            TyDesc::Ptr(pointee) => Ok(Some(*pointee)),
            _ => Ok(None),
        }
    }

    /// Collect every `(var :name … Type …)` in a body → (name, descriptor), and record pointer vars'
    /// pointees.
    fn collect_var_descs(
        &self,
        node: &Node,
        out: &mut Vec<(String, TyDesc)>,
        pointee: &mut HashMap<String, TyDesc>,
        unsigned: &mut HashSet<String>,
    ) -> Result<(), LengError> {
        if let Node::List(_) = node {
            if node.tag() == Some("var") {
                let a = node.args();
                if a.len() >= 3 {
                    let name = sym_def(&a[0])?;
                    let d = self.tydesc(&a[2])?;
                    if !out.iter().any(|(n, _)| n == &name) {
                        out.push((name.clone(), d));
                    }
                    if ty_is_unsigned(&a[2]) {
                        unsigned.insert(name.clone());
                    }
                    if let Some(pt) = self.pointee_desc(&a[2])? {
                        pointee.insert(name, pt);
                    }
                }
            }
            for c in node.args() {
                self.collect_var_descs(c, out, pointee, unsigned)?;
            }
        }
        Ok(())
    }

    /// Return type: `(void)`/`.` → None, otherwise the scalar value type (int, float, or pointer).
    fn ret_ty(&self, node: &Node) -> Result<Option<ValType>, LengError> {
        if node.tag() == Some("void") || node.is_empty_marker() {
            return Ok(None);
        }
        Ok(Some(self.val_ty(node)?))
    }

    /// `Some(desc)` if the return type is a named aggregate (object/array) — returned by sret rather
    /// than as a scalar. A named non-aggregate type (enum/distinct-int/proctype) is still scalar.
    fn ret_sret(&self, node: &Node) -> Result<Option<TyDesc>, LengError> {
        if node.tag() == Some("void") || node.is_empty_marker() {
            return Ok(None);
        }
        let d = self.tydesc(node)?;
        if let TyDesc::Agg(n) = &d {
            if self.has_layout(n) {
                return Ok(Some(d));
            }
        }
        Ok(None)
    }

    /// Emit one proc's `func {…}` into `out`; returns whether it touched the window (so the caller
    /// can emit the module `memory` declaration).
    fn proc_body(&self, p: &Node, out: &mut String) -> Result<bool, LengError> {
        let a = p.args();
        let params = self.params(&a[1])?;
        // An aggregate return is by sret: the proc returns `void` and gets a hidden `$sret` pointer.
        let sret_desc = self.ret_sret(&a[2])?;
        let ret = if sret_desc.is_some() {
            None
        } else {
            self.ret_ty(&a[2])?
        };
        let body = a.get(4);

        // Type descriptor of every local (aggregate params are by-address), and the pointee of every
        // pointer local — for `lvalue_addr` / `deref`.
        let mut local_desc: HashMap<String, TyDesc> = HashMap::default();
        let mut pointee: HashMap<String, TyDesc> = HashMap::default();
        // Unsigned-typed scalar slots (params + vars): comparisons on these lower to `lt_u`/`le_u`.
        let mut unsigned: HashSet<String> = HashSet::default();
        for (name, tnode) in self.param_types(&a[1])? {
            local_desc.insert(name.clone(), self.tydesc(tnode)?);
            if ty_is_unsigned(tnode) {
                unsigned.insert(name.clone());
            }
            if let Some(pt) = self.pointee_desc(tnode)? {
                pointee.insert(name, pt);
            }
        }
        // Vars, with their type descriptors.
        let mut var_descs: Vec<(String, TyDesc)> = Vec::new();
        if let Some(b) = body {
            self.collect_var_descs(b, &mut var_descs, &mut pointee, &mut unsigned)?;
        }

        // Which locals are address-taken (`(addr x)`).
        let mut addr_taken = HashSet::default();
        if let Some(b) = body {
            collect_addr_taken(b, &mut addr_taken);
        }
        // An address-taken **aggregate** param is already passed by-address — its slot value *is*
        // the address, so `(addr p)` works with no spill. An address-taken **scalar** param is
        // *spilled*: it gets a frame slot, its incoming value is stored there at entry, and all
        // reads/writes/`(addr p)` go through the frame.
        let spill_params: Vec<(String, ValType)> = params
            .iter()
            .filter(|(pn, _)| {
                addr_taken.contains(pn) && !matches!(local_desc.get(pn), Some(TyDesc::Agg(_)))
            })
            .cloned()
            .collect();

        // A var is frame-resident if it is an aggregate (indexed by `at`/`dot`) or address-taken;
        // the rest are SSA slots. Frame locals sit at their C alignment, as on a C stack: an object a
        // local holds is laid out as C lays it out, and an atomic on a field needs the field aligned.
        let mut mem: HashMap<String, (u64, TyDesc)> = HashMap::default();
        let mut frame_size = 0u64;
        let mut ssa_vars: Vec<(String, ValType)> = Vec::new();
        for (vn, desc) in &var_descs {
            local_desc.insert(vn.clone(), desc.clone());
            let framed = matches!(desc, TyDesc::Agg(_)) || addr_taken.contains(vn);
            if framed {
                if !mem.contains_key(vn) {
                    let sz = self.sizeof(desc);
                    frame_size = frame_size.next_multiple_of(self.alignof(desc));
                    mem.insert(vn.clone(), (frame_size, desc.clone()));
                    frame_size += sz;
                }
            } else if let Some(vt) = desc.scalar_ty() {
                if !ssa_vars.iter().any(|(n, _)| n == vn) {
                    ssa_vars.push((vn.clone(), vt));
                }
            } else if matches!(desc, TyDesc::Narrow { .. }) {
                // A sub-word (`i8`/`i16`) local not address-taken lives in an `i32` SSA slot — the
                // narrow width only matters when it crosses memory.
                if !ssa_vars.iter().any(|(n, _)| n == vn) {
                    ssa_vars.push((vn.clone(), ValType::I32));
                }
            }
        }
        // Spilled scalar params get a frame slot too (their incoming value is stored there at entry).
        for (pn, _) in &spill_params {
            if !mem.contains_key(pn) {
                let desc = local_desc.get(pn).cloned().unwrap_or(TyDesc::Scalar {
                    ty: ValType::I64,
                    unsigned: false,
                });
                let sz = self.sizeof(&desc);
                frame_size = frame_size.next_multiple_of(8);
                mem.insert(pn.clone(), (frame_size, desc));
                frame_size += sz.max(8);
            }
        }
        // Reserve scratch frame space above the named locals for **aggregate rvalue temps** (an
        // `(oconstr T …)` passed as a call argument is constructed here and passed by-address).
        let temp_base = frame_size.next_multiple_of(FRAME_ALIGN);
        frame_size = temp_base;
        if let Some(b) = body {
            frame_size += self.agg_temp_bytes(b, &local_desc, &pointee);
        }
        // A whole frame is a multiple of [`FRAME_ALIGN`], so the callee's, at `sp + frame_size`, starts
        // aligned as the entry stack does.
        let frame_size = frame_size.next_multiple_of(FRAME_ALIGN);
        // A proc is frame-needing if it holds a frame/temp *or* its (propagated) sig says so — i.e.
        // it calls a frame-needing proc and must own an `$sp` to hand down (`propagate_frames`).
        let sig_framed = self
            .procs
            .get(&sym_def(&a[0])?)
            .is_some_and(|s| s.needs_frame);
        let needs_frame = frame_size > 0 || sig_framed;
        let has_sret = sret_desc.is_some();

        // SSA slots (block-parameter set): [$sp] ++ [$sret] ++ params ++ non-framed scalar vars.
        // `$sret` (the aggregate-return destination pointer) sits right after `$sp` so `$sp` stays
        // slot 0 and callers thread the frame the same way.
        let mut slots: Vec<(String, ValType)> = Vec::new();
        if needs_frame {
            slots.push(("$sp".into(), ValType::I64));
        }
        if has_sret {
            slots.push(("$sret".into(), ValType::I64));
        }
        slots.extend(params.clone());
        slots.extend(ssa_vars);
        // One i32 temp per short-circuit nesting level (#763). Reserved here, before any block is
        // rendered, because the slot set is every block's parameter list.
        for i in 0..body.map(max_and_or_depth).unwrap_or(0) {
            slots.push((format!("$sc{i}"), ValType::I32));
        }
        let nparams = usize::from(needs_frame) + usize::from(has_sret) + params.len();
        let sret = sret_desc.map(|d| (usize::from(needs_frame), d));

        // Signature: `i64` stack pointer (if frame-needing), `i64` sret pointer (if agg-returning),
        // then the Leng params. The return type is `void` when sret.
        let mut ptys: Vec<String> = Vec::new();
        if needs_frame {
            ptys.push("i64".into());
        }
        if has_sret {
            ptys.push("i64".into());
        }
        ptys.extend(params.iter().map(|(_, t)| prefix(*t).to_string()));
        let rty = ret.map(|t| prefix(t).to_string()).unwrap_or_default();
        out.push_str(&format!("func ({}) -> ({}) {{\n", ptys.join(", "), rty));

        let mut f = FuncGen::new(
            self,
            ret,
            nparams,
            slots,
            pointee,
            local_desc,
            needs_frame,
            mem,
            frame_size,
            temp_base,
            spill_params,
            sret,
            unsigned,
        );
        // Entry block: params default to their block-param value (slot i = v i); a var not yet
        // assigned reads 0 until its declaration binds it (matches Leng default-init semantics).
        f.open_entry();
        // Pre-allocate a block id for every `(lab :L)` so forward `(jmp L)` can target it.
        if let Some(b) = body {
            f.declare_labels(b);
        }
        // Name the proc in EVERY error out of the body. "unsupported construct: lvalue `haddr`" or
        // "non-void proc falls off the end without `ret`" on its own is unactionable in a module with
        // a hundred procs — the system module is exactly that, and finding which proc a bare message
        // came from meant bisecting the whole stdlib by hand.
        let named = |e: LengError| -> LengError {
            let who = a.first().and_then(|n| n.as_atom()).unwrap_or("?");
            match e {
                LengError::Malformed(m) => LengError::Malformed(format!("{m} (proc `{who}`)")),
                LengError::Unsupported(m) => LengError::Unsupported(format!("{m} (proc `{who}`)")),
                other => other,
            }
        };
        match body {
            Some(b) if !matches!(b, Node::Atom(_)) => {
                f.stmt_list(b).map_err(named)?;
            }
            _ => {}
        }
        f.close_fallthrough().map_err(named)?;
        f.close_block_gaps().map_err(named)?;
        let used_memory = f.used_memory;
        for blk in f.blocks {
            out.push_str(&blk);
        }
        out.push_str("}\n");
        Ok(used_memory)
    }
}

/// Per-function emission over multiple blocks. Slots (params + vars) are the block-parameter set;
/// `cur` maps slot → current SSA value id in the block under construction.
struct FuncGen<'a> {
    t: &'a Translator,
    ret: Option<ValType>,
    slots: Vec<(String, ValType)>,
    slot_of: HashMap<String, usize>,
    /// The first `nparams` slots are the function parameters; the entry block (id 0) must carry
    /// **only** those (the ABI: entry params == function params). Var slots follow and are carried
    /// as parameters of every *successor* block only.
    nparams: usize,
    /// Pointer-typed locals → the type descriptor they point at (`deref`/`at`/`pat` element).
    pointee: HashMap<String, TyDesc>,
    /// Every local → its type descriptor (aggregate params are by-address; used by `lvalue_addr`).
    local_desc: HashMap<String, TyDesc>,
    /// This proc takes the address of a local (or frames an aggregate), so slot 0 is `$sp`.
    has_sp: bool,
    /// Frame-resident locals → (byte offset, type). Scalars are load/stored; aggregates are bases
    /// for `at`/`dot`. Address is `sp + off`.
    mem: HashMap<String, (u64, TyDesc)>,
    /// Total frame bytes; a call to a frame-needing proc passes `sp + frame_size` as its frame.
    frame_size: u64,
    /// Bump pointer into the aggregate-rvalue temp region (`[temp_base, frame_size)`) — the next
    /// scratch offset an `(oconstr …)` argument is constructed at.
    temp_next: u64,
    /// Address-taken scalar params to **spill** at entry: their incoming SSA value is stored into a
    /// frame slot (they're also in `mem`), so `(addr p)` and later reads/writes go through the frame.
    spill_params: Vec<(String, ValType)>,
    /// `Some((slot, desc))` when this proc returns an aggregate by sret: `cur[slot]` is the caller's
    /// destination pointer, into which `ret` copies/constructs the aggregate before a void return.
    sret: Option<(usize, TyDesc)>,
    /// Leng label name (`(lab :L)`) → its pre-allocated block id, so a `(jmp L)` can branch to a
    /// label defined later (forward jumps: `break`, `block`-`break`). All labels are declared before
    /// any body statement is emitted.
    label_block: HashMap<String, u32>,
    /// Stack of enclosing `while` loops as `(header, exit)` block ids, so a bare `(break)` branches to
    /// the innermost exit and `(continue)` to the innermost header (nimony's `for` lowers to
    /// `while (true) { … else break }`).
    loop_stack: Vec<(u32, u32)>,
    /// Scalar-int **local `const`s** declared in the body (`(const :name T value)`), inlined at use.
    local_consts: HashMap<String, i64>,
    /// Slot names (params + vars) whose nimony type is **unsigned** (`(u N)`) — a comparison with an
    /// operand in this set lowers to the unsigned Temen op (`lt_u`/`le_u`) so a high-bit-set value
    /// orders correctly (the TLSF allocator's `uint32` bitmaps depend on this).
    unsigned: HashSet<String>,
    /// Set once the function emits a load/store (so the module declares a window).
    used_memory: bool,
    /// Rendered blocks (header + body + terminator), indexed by block id.
    blocks: Vec<String>,
    next_block: u32,
    // Current block being built:
    cur_id: u32,
    cur_buf: String,
    cur_next: u32, // value counter within the block
    cur: Vec<u32>, // slot → current value id
    // Nesting depth of the `and`/`or` short-circuit currently being lowered — the index into the
    // `$sc*` temp slots [`max_and_or_depth`] reserved. Bumped for the operands, so a nested
    // `(or A (and B C))` gets its own live temp per level.
    sc_depth: usize,
    terminated: bool,
}

impl<'a> FuncGen<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        t: &'a Translator,
        ret: Option<ValType>,
        nparams: usize,
        slots: Vec<(String, ValType)>,
        pointee: HashMap<String, TyDesc>,
        local_desc: HashMap<String, TyDesc>,
        has_sp: bool,
        mem: HashMap<String, (u64, TyDesc)>,
        frame_size: u64,
        temp_base: u64,
        spill_params: Vec<(String, ValType)>,
        sret: Option<(usize, TyDesc)>,
        unsigned: HashSet<String>,
    ) -> Self {
        let slot_of = slots
            .iter()
            .enumerate()
            .map(|(i, (n, _))| (n.clone(), i))
            .collect();
        FuncGen {
            t,
            ret,
            slots,
            slot_of,
            nparams,
            pointee,
            local_desc,
            has_sp,
            mem,
            temp_next: temp_base,
            spill_params,
            frame_size,
            sret,
            unsigned,
            label_block: HashMap::default(),
            loop_stack: Vec::new(),
            local_consts: HashMap::default(),
            used_memory: false,
            blocks: Vec::new(),
            next_block: 0,
            cur_id: 0,
            cur_buf: String::new(),
            cur_next: 0,
            cur: Vec::new(),
            terminated: false,
            sc_depth: 0,
        }
    }

    /// The block-parameter header. The entry block carries only the function params; every other
    /// block carries all slots (params + vars) — the merge points where a var's value flows in.
    fn block_params(&self, id: u32) -> String {
        let upto = if id == 0 {
            self.nparams
        } else {
            self.slots.len()
        };
        let ps: Vec<String> = self.slots[..upto]
            .iter()
            .enumerate()
            .map(|(i, (_, t))| format!("v{i}: {}", prefix(*t)))
            .collect();
        format!("({})", ps.join(", "))
    }

    /// Branch-argument list carrying the current slot values: `(vX, vY, …)`.
    fn branch_args(&self) -> String {
        let a: Vec<String> = self.cur.iter().map(|id| format!("v{id}")).collect();
        format!("({})", a.join(", "))
    }

    fn open_entry(&mut self) {
        self.next_block = 1;
        self.cur_id = 0;
        self.cur_buf.clear();
        self.terminated = false;
        // Entry params are v0..v(nparams-1). Var slots get a default `const 0` (Leng default-init),
        // so every slot has a value before any branch passes the full slot set as block args.
        self.cur = (0..self.nparams as u32).collect();
        self.cur_next = self.nparams as u32;
        for i in self.nparams..self.slots.len() {
            let ty = self.slots[i].1;
            let v = self.emit_const(ty, 0);
            self.cur.push(v.id);
        }
        // Spill each address-taken scalar param: store its incoming SSA value into its frame slot.
        // (Only reachable when there are spills, hence a frame with `$sp` at slot 0.)
        if self.spill_params.is_empty() {
            return;
        }
        let sp = self.cur[0];
        for (name, _) in self.spill_params.clone() {
            let (off, desc) = self.mem[&name].clone();
            let val = self.cur[self.slot_of[&name]];
            self.used_memory = true;
            match desc {
                TyDesc::Narrow { bytes, .. } => self.cur_buf.push_str(&format!(
                    "  i32.store{} v{sp} v{val} offset={off}\n",
                    bytes * 8
                )),
                _ => {
                    let ty = desc.scalar_ty().unwrap_or(ValType::I64);
                    self.cur_buf.push_str(&format!(
                        "  {}.store v{sp} v{val} offset={off}\n",
                        prefix(ty)
                    ));
                }
            }
        }
    }

    /// Assign a fresh block id to each `(lab :L)` in the body (document order), so a `(jmp L)` to a
    /// forward label resolves. Structured control flow allocates its blocks after these.
    fn declare_labels(&mut self, body: &Node) {
        let mut names = Vec::new();
        collect_labels(body, &mut names);
        for name in names {
            if !self.label_block.contains_key(&name) {
                let id = self.new_block_id();
                self.label_block.insert(name, id);
            }
        }
    }

    fn reset_cur_state(&mut self) {
        // Successor blocks carry every slot as a parameter, so slot i starts as block param v i.
        let n = self.slots.len() as u32;
        self.cur_next = n;
        self.cur = (0..n).collect();
        self.cur_buf.clear();
        self.terminated = false;
    }

    /// Emit a stub for any block a lowering **allocated but never finished**, so the label sequence
    /// stays contiguous.
    ///
    /// Blocks are stored by id and concatenated in index order, and the text IR requires ascending
    /// consecutive labels — so an unfilled slot renders as a gap and the emitted IR fails to reparse
    /// with "block label N out of order". The `case` lowering allocates its `cont` join up front;
    /// when every arm ends in `ret` — which v0.6.2's `system` module does and v0.4.0's did not —
    /// nothing ever branches there and the slot stays empty. Other lowerings that pre-allocate a
    /// join have the same latent shape, so this closes the class rather than that one site.
    ///
    /// **Only genuinely unreferenced blocks get stubbed.** If some terminator does target the
    /// missing block then the lowering dropped a block it still branches to, and quietly emitting
    /// `unreachable` would convert that into a trap at run instead of an error at compile time. That
    /// one fails the translation and names the block.
    fn close_block_gaps(&mut self) -> Result<(), LengError> {
        for id in 0..self.blocks.len() {
            if !self.blocks[id].is_empty() {
                continue;
            }
            // A block reference in a terminator is the bare id followed by its argument list
            // (`br 3(v0)`, `br_if v4 3(v0) 2(v0)`, `br_table v4 [3(v0)] 2(v0)`); nothing else in the
            // text puts a bare integer immediately before `(`.
            let needle = format!("{id}(");
            let referenced = self.blocks.iter().any(|b| {
                b.match_indices(&needle).any(|(at, _)| {
                    // Not a longer number (`13(` is not block 3) and not a value (`v3(`).
                    at == 0 || {
                        let prev = b.as_bytes()[at - 1];
                        !prev.is_ascii_digit() && prev != b'v'
                    }
                })
            });
            if referenced {
                return Err(LengError::Malformed(format!(
                    "block {id} is branched to but was never emitted"
                )));
            }
            let params = self.block_params(id as u32);
            self.blocks[id] = format!("block {id} {params} {{\n  unreachable\n  }}\n");
        }
        Ok(())
    }

    fn new_block_id(&mut self) -> u32 {
        let id = self.next_block;
        self.next_block += 1;
        id
    }

    /// Finish the current block with `terminator` and store it; then begin building block `id`.
    fn finish_block(&mut self, terminator: String, next_id: u32) {
        let header = format!(
            "block {} {} {{\n",
            self.cur_id,
            self.block_params(self.cur_id)
        );
        let mut rendered = header;
        rendered.push_str(&self.cur_buf);
        rendered.push_str(&format!("  {terminator}\n  }}\n"));
        // Store at index cur_id (blocks may be created out of order; pad as needed).
        let idx = self.cur_id as usize;
        if self.blocks.len() <= idx {
            self.blocks.resize(idx + 1, String::new());
        }
        self.blocks[idx] = rendered;
        self.cur_id = next_id;
        self.reset_cur_state();
    }

    /// Terminate the (final) current block by falling off the end: `return` for void, else an error.
    fn close_fallthrough(&mut self) -> Result<(), LengError> {
        if self.terminated {
            // Already terminated (e.g. a trailing `ret`); still must store the block.
            return Ok(());
        }
        match self.ret {
            None => {
                self.finish_block("return".into(), self.next_block);
                Ok(())
            }
            Some(_) => Err(LengError::Malformed(
                "non-void proc falls off the end without `ret`".into(),
            )),
        }
    }

    fn fresh(&mut self) -> u32 {
        let id = self.cur_next;
        self.cur_next += 1;
        id
    }

    fn set_slot(&mut self, name: &str, v: Val) -> Result<(), LengError> {
        let i = *self.slot_of.get(name).ok_or_else(|| {
            LengError::Unsupported(format!("assignment to unknown local `{name}`"))
        })?;
        let want = self.slots[i].1;
        let vid = if v.ty != want {
            self.convert(v, want, false).id
        } else {
            v.id
        };
        self.cur[i] = vid;
        Ok(())
    }

    fn lookup(&self, name: &str) -> Option<Val> {
        self.slot_of.get(name).map(|&i| Val {
            id: self.cur[i],
            ty: self.slots[i].1,
        })
    }

    /// Read a scalar local by name: a frame scalar emits a `load` at `sp+off`; an SSA slot returns
    /// its current value. Aggregate frame locals return `None` (not a scalar rvalue).
    fn read_local(&mut self, name: &str) -> Option<Val> {
        if let Some((off, desc)) = self.mem.get(name).cloned() {
            let sp = self.cur[0];
            if let TyDesc::Narrow { bytes, signed } = desc {
                let id = self.fresh();
                self.used_memory = true;
                let ext = if signed { 's' } else { 'u' };
                self.cur_buf.push_str(&format!(
                    "  v{id} = i32.load{}_{ext} v{sp} offset={off}\n",
                    bytes * 8
                ));
                return Some(Val {
                    id,
                    ty: ValType::I32,
                });
            }
            if let Some(ty) = desc.scalar_ty() {
                let id = self.fresh();
                self.used_memory = true;
                self.cur_buf.push_str(&format!(
                    "  v{id} = {}.load v{sp} offset={off}\n",
                    prefix(ty)
                ));
                return Some(Val { id, ty });
            }
        }
        self.lookup(name)
    }

    /// Write a scalar local by name: a frame scalar emits a `store`; an SSA slot rebinds.
    fn write_local(&mut self, name: &str, v: Val) -> Result<(), LengError> {
        if let Some((off, TyDesc::Narrow { bytes, .. })) = self.mem.get(name).cloned() {
            let val = if v.ty != ValType::I32 {
                self.convert(v, ValType::I32, false)
            } else {
                v
            };
            let sp = self.cur[0];
            self.used_memory = true;
            self.cur_buf.push_str(&format!(
                "  i32.store{} v{sp} v{} offset={off}\n",
                bytes * 8,
                val.id
            ));
            return Ok(());
        }
        if let Some((off, ty)) = self
            .mem
            .get(name)
            .cloned()
            .and_then(|(off, d)| d.scalar_ty().map(|t| (off, t)))
        {
            let val = if v.ty != ty {
                self.convert(v, ty, false)
            } else {
                v
            };
            let sp = self.cur[0];
            self.used_memory = true;
            self.cur_buf.push_str(&format!(
                "  {}.store v{sp} v{} offset={off}\n",
                prefix(ty),
                val.id
            ));
            return Ok(());
        }
        self.set_slot(name, v)
    }

    /// The **address** of an lvalue and what it points at. Unifies `deref`/`dot`/`at`/`pat` and a
    /// frame/aggregate symbol into `(addr value id, type descriptor)` — the `codegen_ir.c` `gen_addr`.
    fn lvalue_addr(&mut self, node: &Node) -> Result<(u32, TyDesc), LengError> {
        match node {
            Node::Atom(name) => {
                if let Some((off, desc)) = self.mem.get(name).cloned() {
                    let sp = self.cur[0];
                    return Ok((self.add_const_off(sp, off), desc));
                }
                // A thread-local's address is this thread's block plus the variable's offset in it:
                // `data.self tls` for one this unit defines, `data.sym tls` for a sibling's. Only in a
                // program that can start a thread; otherwise a `tvar` is a global, handled below.
                if let Some((off, desc)) = self.t.tls_vars.get(name).cloned() {
                    let addr = self.emit_tls_addr(&format!("data.self tls {off}"));
                    return Ok((addr, desc));
                }
                if let Some(desc) = self.t.ext_tls.get(name).cloned() {
                    let addr =
                        self.emit_tls_addr(&format!("data.sym tls \"{}\" 0", escape_str(name)));
                    return Ok((addr, desc));
                }
                // An `importc` declaration of a global another unit defines: its address is the
                // defining unit's, resolved by C name at link (see `ext_c_globals`).
                if let Some((cname, desc)) = self.t.ext_c_globals.get(name).cloned() {
                    let addr = self.emit_data_sym(&cname, 0);
                    return Ok((addr, desc));
                }
                // A **sibling unit's** diverted `importc` declaration, referenced by its nim name:
                // same object, reached by the same C name (see `ext_c_aliases`). The descriptor is
                // the pooled one, or the scalar-i64 a bare cross-module `data.sym` assumes.
                if let Some(cname) = self.t.ext_c_aliases.get(name).cloned() {
                    let desc = self
                        .t
                        .ext_globals
                        .get(name)
                        .cloned()
                        .unwrap_or(TyDesc::Scalar {
                            ty: ValType::I64,
                            unsigned: false,
                        });
                    let addr = self.emit_data_sym(&cname, 0);
                    return Ok((addr, desc));
                }
                // A module global's address.
                if let Some((off, desc)) = self.t.globals.get(name).cloned() {
                    return Ok((self.emit_own_data(off), desc));
                }
                // An aggregate passed by address: its slot value *is* the address.
                if let Some(desc @ TyDesc::Agg(_)) = self.local_desc.get(name).cloned() {
                    if let Some(v) = self.lookup(name) {
                        return Ok((v.id, desc));
                    }
                }
                // A **pointer-typed local** used where an object is expected — C's `p->f`, which
                // hexer writes as `(dot p f 0)` with no `deref` in the generated `=copy`/`=destroy`
                // hooks of a variant object. Its slot value *is* the address, pointing at the
                // pointee: the same rule as the aggregate param above, one indirection further out.
                if let Some(TyDesc::Ptr(pointee)) = self.local_desc.get(name).cloned() {
                    if let Some(v) = self.lookup(name) {
                        return Ok((v.id, *pointee));
                    }
                }
                // A cross-module **funcref global** (a sibling unit's proctype `gvar`): its address
                // is a `data.sym`, and its `FnPtr` desc lets `load_lvalue` read the `i32` funcref
                // and `indirect_callee` recover the `call.dyn` signature.
                if let Some(d) = self.t.ext_globals.get(name).cloned() {
                    let addr = self.emit_data_sym(name, 0);
                    return Ok((addr, d));
                }
                // In a link unit, an atom resolved by none of the above is a **cross-module data
                // symbol** (a `gvar` another unit defines) → a relocatable `data.sym`. Assumed i64
                // scalar; the linker binds it, and an unresolved name is a fail-closed link error.
                // (A runnable module has nothing to bind to, so it stays the error below.)
                // A name this proc *declares* is never that: silently aliasing a local to a foreign
                // symbol is a miscompile, so it falls to the error below instead (#1480).
                if self.t.link_mode && !self.local_desc.contains_key(name) {
                    let addr = self.emit_data_sym(name, 0);
                    return Ok((
                        addr,
                        TyDesc::Scalar {
                            ty: ValType::I64,
                            unsigned: false,
                        },
                    ));
                }
                Err(LengError::Unsupported(format!(
                    "`{name}` is not an addressable lvalue"
                )))
            }
            Node::List(_) => match node.tag() {
                Some("deref") => {
                    let operand = node
                        .args()
                        .first()
                        .ok_or_else(|| LengError::Malformed("deref needs an operand".into()))?;
                    self.pointer_operand(operand)
                }
                Some("baseobj") => {
                    // `(baseobj BaseType Levels ObjExpr)` — the base sub-object of `ObjExpr`. Single
                    // inheritance inlines the base at offset 0 (see `resolve_type`), so the base's
                    // address is the object's own address, retyped to the base aggregate.
                    let a = node.args();
                    let obj = a.get(2).ok_or_else(|| {
                        LengError::Malformed("baseobj needs BaseType Levels Obj".into())
                    })?;
                    let (addr, _) = self.lvalue_addr(obj)?;
                    let base = a[0]
                        .as_atom()
                        .ok_or_else(|| LengError::Malformed("baseobj needs a base type".into()))?;
                    Ok((addr, TyDesc::Agg(base.to_string())))
                }
                Some("dot") => {
                    let a = node.args();
                    let (mut baddr, mut bdesc) = self.lvalue_addr(&a[0])?;
                    // C's `p->f`: hexer writes a field access on a POINTER-valued base with no
                    // `deref` of its own — `(dot (deref dest) r.00)` where `dest: ptr RootRef` is
                    // `dest[][].r`. The atom case is already handled one level up (a pointer local's
                    // slot value *is* the object address); here the base is an expression whose
                    // lvalue is the cell holding the pointer, so follow it with a load.
                    if let TyDesc::Ptr(pointee) = bdesc {
                        let pv = self.fresh();
                        self.used_memory = true;
                        self.cur_buf
                            .push_str(&format!("  v{pv} = i64.load v{baddr}\n"));
                        baddr = pv;
                        bdesc = *pointee;
                    }
                    let fname = a
                        .get(1)
                        .and_then(|n| n.as_atom())
                        .ok_or_else(|| LengError::Malformed("dot needs a field name".into()))?;
                    let (foff, fdesc) = self.field_of(&bdesc, fname).map_err(|e| match e {
                        LengError::Unsupported(m) => LengError::Unsupported(match a[0].as_atom() {
                            Some(n) => format!("{m}, base `{n}`"),
                            None => format!("{m}, base a `{}`", a[0].tag().unwrap_or("?")),
                        }),
                        other => other,
                    })?;
                    Ok((self.add_const_off(baddr, foff), fdesc))
                }
                Some("at") => {
                    let a = node.args();
                    let (baddr, bdesc) = self.lvalue_addr(&a[0])?;
                    // Name the base in the error. "`at` on a non-array" is the same message whether
                    // the base is an unresolved cross-module symbol, a pointer that wanted `pat`, or
                    // a tuple — and the symbol is what tells you which.
                    let (esize, edesc) = self.array_of(&bdesc).map_err(|e| match e {
                        LengError::Unsupported(m) => LengError::Unsupported(match a[0].as_atom() {
                            Some(n) => format!("{m} indexing `{n}`"),
                            None => format!("{m} indexing a `{}`", a[0].tag().unwrap_or("?")),
                        }),
                        other => other,
                    })?;
                    let idx = self.expr_typed(&a[1], ValType::I64)?;
                    Ok((self.add_scaled(baddr, idx.id, esize), edesc))
                }
                Some("pat") => {
                    // `(pat ptr idx)` — pointer-indexed lvalue: `*(ptr + idx)`. An **inline flexible
                    // array** (`LongString.data`) indexes off the field's *own address* (no load);
                    // otherwise the pointer is a symbol or computed pointer (as `deref`).
                    let a = node.args();
                    if let Some(bd @ TyDesc::FlexArray(_)) = self.lvalue_type(&a[0]) {
                        let (base, _) = self.lvalue_addr(&a[0])?;
                        let (esize, edesc) = self.array_of(&bd)?;
                        let idx = self.expr_typed(&a[1], ValType::I64)?;
                        return Ok((self.add_scaled(base, idx.id, esize), edesc));
                    }
                    let (pv, pdesc) = self.pointer_operand(&a[0])?;
                    let esize = self.t.sizeof(&pdesc);
                    let idx = self.expr_typed(&a[1], ValType::I64)?;
                    Ok((self.add_scaled(pv, idx.id, esize), pdesc))
                }
                // An **aggregate rvalue where an lvalue is expected** — `[TagA, TagB][i]`, a
                // constant array literal indexed by a runtime value. hexer emits it for table
                // lookups (`lifter.nim`'s `addParLe([ParLe, ParRi][k])`). There is no existing
                // object to take the address of, so materialize the constructor into a frame temp
                // — the same `agg_rvalue_temp` a call argument uses, not a second route — and let
                // `at`/`dot`/`pat` index off that address.
                //
                // The frame prescan already agrees: `at`/`dot`/`pat` are not build-in-place slots,
                // so `agg_temp_bytes_at` counts a constructor under them as materializing. This
                // arm makes emission match the reservation that was already being made.
                //
                // Read-only by construction: an array literal is not an assignable location in
                // Nim, so nimony never emits one as an assignment target. A scalar-typed
                // constructor is not an aggregate, so it still fail-closes below.
                t @ Some("oconstr" | "aconstr") => match self.agg_rvalue_temp(node)? {
                    Some(materialized) => Ok(materialized),
                    None => Err(LengError::Unsupported(format!(
                        "lvalue `{}` of non-aggregate type",
                        t.unwrap_or("?")
                    ))),
                },
                other => Err(LengError::Unsupported(format!(
                    "lvalue `{}`",
                    other.unwrap_or("<headless>")
                ))),
            },
        }
    }

    /// Resolve a **pointer expression** to `(value id, pointee descriptor)` — shared by `deref`/`pat`.
    /// A pointer is a **symbol** local (its tracked pointee), a `(cast (ptr T) e)` **computed
    /// pointer** (evaluate `e`, pointee `T`), or a **pointer-valued lvalue** (`(dot s more)` — load
    /// the pointer, pointee from the `Ptr` field type). Anything else fail-closes.
    fn pointer_operand(&mut self, operand: &Node) -> Result<(u32, TyDesc), LengError> {
        if let Some(pname) = operand.as_atom() {
            // A tracked **local** pointer — its SSA value + tracked pointee. If the name isn't a local
            // pointer (a **global** `var x: ref T`, a pointer-valued field), don't fail here: fall
            // through to the lvalue path below, which loads a global pointer's value (`lvalue_addr`
            // yields the global's slot address and a `Ptr` desc) or a `(dot s more)` field pointer.
            if let (Some(desc), Some(pv)) = (self.pointee.get(pname).cloned(), self.lookup(pname)) {
                return Ok((pv.id, desc));
            }
        }
        if operand.tag() == Some("cast") {
            let ca = operand.args();
            if ca.len() >= 2 {
                if let Some(pointee) = ptr_pointee(&ca[0]) {
                    let desc = self.t.tydesc(pointee)?;
                    let addr = self.expr_typed(&ca[1], ValType::I64)?;
                    return Ok((addr.id, desc));
                }
            }
        }
        // A **typed `nil`**, `(nil (ptr T))`: nimony types a `nil` by the pointer type it meets
        // (nim-lang/nimony#2611), and hexer inlines a `ref`'s copy hook with it as the source, so
        // `fs.f = nil` comes out as `(if (elif (nil (ptr T)) … (addr (dot (deref (nil (ptr T)))
        // r.00 0)) …))`. The branch never runs; the pointer is null and points at a `T`.
        if operand.tag() == Some("nil") {
            if let Some(pointee) = operand.args().first().and_then(ptr_pointee) {
                let desc = self.t.tydesc(pointee)?;
                return Ok((self.emit_const(ValType::I64, 0).id, desc));
            }
        }
        // `(addr X)` / `(haddr X)` — an address-of IS a pointer expression, and its value is `X`'s
        // address. `(deref (haddr X))` is then the identity, which is how hexer spells an inlined
        // `var` parameter's use site: `off += k` comes out as
        // `(asgn (deref (haddr off)) (add (deref (haddr off)) k))`.
        if matches!(operand.tag(), Some("addr" | "haddr")) {
            let inner = operand
                .args()
                .first()
                .ok_or_else(|| LengError::Malformed("`addr` without an operand".into()))?;
            return self.lvalue_addr(inner);
        }
        let (laddr, ldesc) = self.lvalue_addr(operand)?;
        // An **inline flexible array** (`LongString.data`) is not a pointer field: the data begins
        // at the field's own address, so `(deref (dot L data))` — `L.data[0]` — is that address with
        // NO load. Same rule the `pat` lvalue arm applies one level up.
        if let TyDesc::FlexArray(elem) = &ldesc {
            return Ok((laddr, (**elem).clone()));
        }
        if let TyDesc::Ptr(pointee) = ldesc {
            let pv = self.fresh();
            self.used_memory = true;
            self.cur_buf
                .push_str(&format!("  v{pv} = i64.load v{laddr}\n"));
            return Ok((pv, *pointee));
        }
        Err(LengError::Unsupported(format!(
            "not a pointer expression (`{}` resolved to {:?})",
            operand.tag().unwrap_or("<atom>"),
            ldesc
        )))
    }

    /// Load the scalar value of an lvalue.
    fn load_lvalue(&mut self, node: &Node) -> Result<Val, LengError> {
        let (addr, desc) = self.lvalue_addr(node)?;
        match desc {
            TyDesc::Scalar { ty, .. } => {
                let id = self.fresh();
                self.used_memory = true;
                self.cur_buf
                    .push_str(&format!("  v{id} = {}.load v{addr}\n", prefix(ty)));
                Ok(Val { id, ty })
            }
            TyDesc::Ptr(_) => {
                let id = self.fresh();
                self.used_memory = true;
                self.cur_buf
                    .push_str(&format!("  v{id} = i64.load v{addr}\n"));
                Ok(Val {
                    id,
                    ty: ValType::I64,
                })
            }
            TyDesc::FnPtr(_) => {
                // A funcref value is an `i32` function index in a pointer-word slot: load 4 bytes.
                let id = self.fresh();
                self.used_memory = true;
                self.cur_buf
                    .push_str(&format!("  v{id} = i32.load v{addr}\n"));
                Ok(Val {
                    id,
                    ty: ValType::I32,
                })
            }
            TyDesc::Narrow { bytes, signed } => {
                // A sub-word load, widened to `i32` (`i32.load8_u` / `load16_s` / …).
                let id = self.fresh();
                self.used_memory = true;
                let ext = if signed { 's' } else { 'u' };
                self.cur_buf
                    .push_str(&format!("  v{id} = i32.load{}_{ext} v{addr}\n", bytes * 8));
                Ok(Val {
                    id,
                    ty: ValType::I32,
                })
            }
            TyDesc::FlexArray(_) => Err(LengError::Unsupported(
                "reading a flexible array as a value (index it with `at`/`pat`)".into(),
            )),
            TyDesc::Agg(_) => {
                // An aggregate read **as a value** *is* its address — aggregates are by-address in
                // this model (a call arg, an sret source, an aggregate `asgn` rhs all pass the
                // address). `addr` already points at the aggregate's bytes; any copy happens at the
                // consuming site (`assign_aggregate`'s `mem.copy`). Real nimony reads object/string
                // fields in value position (`discard obj.field`, passing a nested field along).
                Ok(Val {
                    id: addr,
                    ty: ValType::I64,
                })
            }
        }
    }

    /// Store `rhs` through an lvalue.
    fn store_lvalue(&mut self, lhs: &Node, rhs: &Node) -> Result<(), LengError> {
        let (addr, desc) = self.lvalue_addr(lhs)?;
        if let TyDesc::Narrow { bytes, .. } = desc {
            // A sub-word store (`i32.store8` / `store16`), truncating the `i32` value.
            let v = self.expr_typed(rhs, ValType::I32)?;
            self.used_memory = true;
            self.cur_buf
                .push_str(&format!("  i32.store{} v{addr} v{}\n", bytes * 8, v.id));
            return Ok(());
        }
        if let TyDesc::FnPtr(_) = desc {
            // Store the `i32` funcref (a proc name → `ref.func`, else a funcref value) into the slot.
            let v = self.funcref_value(rhs)?;
            self.used_memory = true;
            self.cur_buf
                .push_str(&format!("  i32.store v{addr} v{v}\n"));
            return Ok(());
        }
        if let TyDesc::Agg(_) = desc {
            // Storing an aggregate **through an lvalue** — `s.field = other` / `= (oconstr …)`, or
            // `p[i] = obj`, where the `dot`/`at`/`deref` target is itself an object/array. A
            // whole-aggregate copy or in-place construct into the field/element address, exactly as an
            // aggregate `asgn` to a bare local (`assign_aggregate`). Real nimony hits this assigning
            // one object/string field into another (`x.left = node`, string fields).
            return self.assign_aggregate(addr, &desc, rhs);
        }
        let ty = match desc {
            TyDesc::Scalar { ty: t, .. } => t,
            TyDesc::Ptr(_) => ValType::I64,
            TyDesc::Narrow { .. } => unreachable!("handled above"),
            TyDesc::FnPtr(_) => unreachable!("handled above"),
            TyDesc::Agg(_) => unreachable!("handled above"),
            TyDesc::FlexArray(_) => {
                return Err(LengError::Unsupported(
                    "assigning to a flexible array (index it with `at`/`pat`)".into(),
                ))
            }
        };
        let v = self.expr_typed(rhs, ty)?;
        self.used_memory = true;
        self.cur_buf
            .push_str(&format!("  {}.store v{addr} v{}\n", prefix(ty), v.id));
        Ok(())
    }

    /// The address of a thread-local (#1715): this thread's block plus `off`, the link form of the
    /// variable's offset in it (`data.self tls` or `data.sym tls`). The block is the vCPU's `vcpu.tls`
    /// word, or the root block while that word is 0 — the root thread never sets one, and a thread
    /// the compute shim starts sets its own before it runs any nim code. chibicc's `_Thread_local`
    /// reads the same way.
    fn emit_tls_addr(&mut self, off: &str) -> u32 {
        let w = self.fresh();
        self.cur_buf.push_str(&format!("  v{w} = vcpu.tls.get\n"));
        let root = self.emit_data_sym(temen_ir::TLS_ROOT_SYM, 0);
        let z = self.fresh();
        self.cur_buf.push_str(&format!("  v{z} = i64.eqz v{w}\n"));
        let block = self.fresh();
        self.cur_buf
            .push_str(&format!("  v{block} = select v{z} v{root} v{w}\n"));
        let o = self.fresh();
        self.cur_buf.push_str(&format!("  v{o} = {off}\n"));
        let id = self.fresh();
        self.cur_buf
            .push_str(&format!("  v{id} = i64.add v{block} v{o}\n"));
        id
    }

    /// `base + off` (an unchanged base when `off == 0`).
    fn add_const_off(&mut self, base: u32, off: u64) -> u32 {
        if off == 0 {
            return base;
        }
        let ko = self.emit_const(ValType::I64, off as i64);
        let id = self.fresh();
        self.cur_buf
            .push_str(&format!("  v{id} = i64.add v{base} v{}\n", ko.id));
        id
    }

    /// `base + idx * size` (element/aptr addressing).
    fn add_scaled(&mut self, base: u32, idx: u32, size: u64) -> u32 {
        let ks = self.emit_const(ValType::I64, size as i64);
        let m = self.fresh();
        self.cur_buf
            .push_str(&format!("  v{m} = i64.mul v{idx} v{}\n", ks.id));
        let id = self.fresh();
        self.cur_buf
            .push_str(&format!("  v{id} = i64.add v{base} v{m}\n"));
        id
    }

    /// Field `(offset, type)` in an object descriptor.
    fn field_of(&self, bdesc: &TyDesc, fname: &str) -> Result<(u64, TyDesc), LengError> {
        self.t.field_of(bdesc, fname)
    }

    /// Element `(size, type)` of an array descriptor.
    fn array_of(&self, bdesc: &TyDesc) -> Result<(u64, TyDesc), LengError> {
        self.t.array_of(bdesc)
    }

    /// The type descriptor of an lvalue, computed **without emitting** (for dispatching aggregate
    /// vs scalar assignment). `None` for a plain SSA-scalar local (which has no address).
    fn lvalue_type(&self, node: &Node) -> Option<TyDesc> {
        self.t.lvalue_type_in(node, &self.local_desc, &self.pointee)
    }

    /// `(asgn Lvalue Expr)`. An **aggregate** destination copies/constructs whole; a scalar symbol
    /// rebinds its slot; a scalar `deref`/`dot`/`at`/`pat`/global stores through its address.
    fn assign(&mut self, lhs: &Node, rhs: &Node) -> Result<(), LengError> {
        if let Some(ddesc @ TyDesc::Agg(_)) = self.lvalue_type(lhs) {
            let (daddr, _) = self.lvalue_addr(lhs)?;
            return self.assign_aggregate_maybe_scratch(daddr, &ddesc, rhs, Some(lhs));
        }
        if matches!(lhs.tag(), Some("deref" | "dot" | "at" | "pat")) {
            return self.store_lvalue(lhs, rhs);
        }
        let name = lhs.as_atom().ok_or_else(|| {
            LengError::Unsupported(format!("assignment to lvalue `{:?}`", lhs.tag()))
        })?;
        // A global is stored through its window address; a cross-module data symbol (link unit,
        // not a local) stores through its `data.sym` address; a local rebinds/stores its slot.
        if self.t.globals.contains_key(name)
            || self.t.tls_vars.contains_key(name)
            || (self.t.link_mode && !self.is_local(name))
        {
            return self.store_lvalue(lhs, rhs);
        }
        // Pass the local's own type as `want` (mirroring `var` and `store_lvalue`), so an `importc`
        // call on the RHS derives its real return type (`i32` for `sysClose`) instead of defaulting
        // to `i64` and mismatching the bound shim.
        let target_ty = self
            .slot_of
            .get(name)
            .map(|&i| self.slots[i].1)
            .or_else(|| {
                self.mem.get(name).and_then(|(_, d)| match d {
                    TyDesc::Narrow { .. } => Some(ValType::I32),
                    other => other.scalar_ty(),
                })
            });
        let v = match target_ty {
            Some(ty) => self.expr_typed(rhs, ty)?,
            None => self.expr(rhs)?,
        };
        self.write_local(name, v)
    }

    /// Assign into an aggregate at `daddr`, constructing into a fresh scratch temporary first when
    /// `rhs` is an aggregate constructor whose later elements may read memory aliasing `lhs`
    /// (`#3009`, e.g. `x = T(a: x.b, b: x.a)`). Frame space for the temporary is reserved by the
    /// matching `agg_ctor_needs_scratch` check in [`Translator::agg_temp_bytes_at`].
    fn assign_aggregate_maybe_scratch(
        &mut self,
        daddr: u32,
        ddesc: &TyDesc,
        rhs: &Node,
        lhs: Option<&Node>,
    ) -> Result<(), LengError> {
        if agg_ctor_needs_scratch(lhs, rhs) {
            let size = self.t.sizeof(ddesc);
            let tmp = self.alloc_temp(size);
            let zero = self.emit_const(ValType::I32, 0);
            let szc = self.emit_const(ValType::I64, size as i64);
            self.used_memory = true;
            self.cur_buf
                .push_str(&format!("  mem.fill v{tmp} v{} v{}\n", zero.id, szc.id));
            self.assign_aggregate(tmp, ddesc, rhs)?;
            self.cur_buf
                .push_str(&format!("  mem.copy v{daddr} v{tmp} v{}\n", szc.id));
            return Ok(());
        }
        self.assign_aggregate(daddr, ddesc, rhs)
    }

    /// Assign into an aggregate at address `daddr`: an `oconstr`/`aconstr` constructs field-by-field
    /// in place; any other rhs is a whole-aggregate copy (`mem.copy` of the source's bytes).
    fn assign_aggregate(
        &mut self,
        daddr: u32,
        ddesc: &TyDesc,
        rhs: &Node,
    ) -> Result<(), LengError> {
        match rhs.tag() {
            Some("oconstr") => {
                // `(oconstr T [Vtable] (kv Field Expr)*)`. For an inheritable object the first
                // positional element is the vtable/type-header pointer → the RTTI header field
                // `vt.00` at offset 0 (see the object-layout comment); the rest are keyed fields.
                for elem in &rhs.args()[1..] {
                    if elem.tag() == Some("kv") {
                        let ka = elem.args();
                        let fname = ka
                            .first()
                            .and_then(|n| n.as_atom())
                            .ok_or_else(|| LengError::Malformed("kv needs a field name".into()))?;
                        let (foff, fdesc) = self.field_of(ddesc, fname)?;
                        let faddr = self.add_const_off(daddr, foff);
                        self.store_member(faddr, &fdesc, &ka[1])?;
                    } else if !elem.is_empty_marker() {
                        // A positional element: the vtable pointer of an inheritable object.
                        let (voff, vdesc) = self.field_of(ddesc, RTTI_VT_FIELD)?;
                        let vaddr = self.add_const_off(daddr, voff);
                        self.store_member(vaddr, &vdesc, elem)?;
                    }
                }
                Ok(())
            }
            Some("aconstr") => {
                // `(aconstr T Elem*)`. Upstream emits an empty `(aconstr T)` with no elements for
                // an all-zero `default(array)` (nim-lang/nimony#2846); zero `sizeof(T)` in place.
                if rhs.args().len() <= 1 {
                    let size = self.t.sizeof(ddesc);
                    if size > 0 {
                        let zero = self.emit_const(ValType::I32, 0);
                        let szc = self.emit_const(ValType::I64, size as i64);
                        self.used_memory = true;
                        self.cur_buf
                            .push_str(&format!("  mem.fill v{daddr} v{} v{}\n", zero.id, szc.id));
                    }
                    return Ok(());
                }
                let (esize, edesc) = self.array_of(ddesc)?;
                for (i, ee) in rhs.args()[1..].iter().enumerate() {
                    let eaddr = self.add_const_off(daddr, i as u64 * esize);
                    self.store_member(eaddr, &edesc, ee)?;
                }
                Ok(())
            }
            Some("call" | "instr") => {
                // An aggregate-returning call: hand `daddr` to the callee as its `$sret` pointer, so
                // it writes the result straight into the destination (no temporary).
                self.call_sret(rhs, daddr)
            }
            Some("conv") => {
                // `(conv T X)` to an aggregate moves no bits, so the destination takes `X` as it is.
                // A closure's `default(T)` is `T(nil)` (`system/defaults`), which hexer lowers to
                // `(conv T (oconstr T (kv fld.0 (nil)) (kv fld.1 (nil))))`.
                let x = rhs.args().get(1).ok_or_else(|| {
                    LengError::Malformed("conv needs a type and an operand".into())
                })?;
                self.assign_aggregate(daddr, ddesc, x)
            }
            _ => {
                // Whole-aggregate copy: the rhs is an aggregate lvalue; copy its bytes.
                let (saddr, _) = self.lvalue_addr(rhs)?;
                let size = self.t.sizeof(ddesc);
                let szc = self.emit_const(ValType::I64, size as i64);
                self.used_memory = true;
                self.cur_buf
                    .push_str(&format!("  mem.copy v{daddr} v{saddr} v{}\n", szc.id));
                Ok(())
            }
        }
    }

    /// Store one member (field/element) at `addr`: a scalar stores directly; a nested aggregate
    /// constructs/copies via [`assign_aggregate`].
    fn store_member(&mut self, addr: u32, desc: &TyDesc, expr: &Node) -> Result<(), LengError> {
        match desc {
            TyDesc::Scalar { ty, .. } => {
                let v = self.expr_typed(expr, *ty)?;
                self.used_memory = true;
                self.cur_buf
                    .push_str(&format!("  {}.store v{addr} v{}\n", prefix(*ty), v.id));
                Ok(())
            }
            TyDesc::Narrow { bytes, .. } => {
                let v = self.expr_typed(expr, ValType::I32)?;
                self.used_memory = true;
                self.cur_buf
                    .push_str(&format!("  i32.store{} v{addr} v{}\n", bytes * 8, v.id));
                Ok(())
            }
            TyDesc::Ptr(_) => {
                let v = self.expr_typed(expr, ValType::I64)?;
                self.used_memory = true;
                self.cur_buf
                    .push_str(&format!("  i64.store v{addr} v{}\n", v.id));
                Ok(())
            }
            TyDesc::FnPtr(_) => {
                // A funcref member: store the `i32` function index (4 bytes of the pointer slot).
                let v = self.funcref_value(expr)?;
                self.used_memory = true;
                self.cur_buf
                    .push_str(&format!("  i32.store v{addr} v{v}\n"));
                Ok(())
            }
            TyDesc::FlexArray(_) => Err(LengError::Unsupported(
                "storing to a flexible array member (index it with `at`/`pat`)".into(),
            )),
            TyDesc::Agg(_) => self.assign_aggregate(addr, desc, expr),
        }
    }

    /// Evaluate a **funcref-producing** expression to its `i32` function index. A bare proc symbol
    /// becomes `ref.func <idx>` (its function index); anything else is an already-computed funcref
    /// value (a funcref field/param/local), loaded as an `i32`. A proc taken as a funcref is compiled
    /// frame-needing (the funcref ABI's leading `$sp`, forced via [`funcref_targets`]), so an indirect
    /// call through it hands `$sp` down exactly as a direct call to a frame-needing proc does.
    fn funcref_value(&mut self, expr: &Node) -> Result<u32, LengError> {
        if let Some(name) = expr.as_atom() {
            if let Some(sig) = self.t.procs.get(name) {
                let idx = sig.index;
                let id = self.fresh();
                self.cur_buf
                    .push_str(&format!("  v{id} = ref.func {idx}\n"));
                return Ok(id);
            }
            // A **sibling unit's** proc as a value. No local func index exists for it, so name it
            // by its global name: the linker resolves `ref.sym` to the proc's merged index.
            if self.t.xmod_funcrefs.contains(name) {
                let id = self.fresh();
                self.cur_buf
                    .push_str(&format!("  v{id} = ref.sym \"{}\"\n", escape_str(name)));
                return Ok(id);
            }
        }
        // An already-materialized funcref value (a `proctype` local/param/field).
        let v = self.expr_typed(expr, ValType::I32)?;
        Ok(v.id)
    }

    /// `StmtList ::= (stmts SCOPE? Stmt*)` — real hexer often omits the leading SCOPE atom.
    fn stmt_list(&mut self, node: &Node) -> Result<(), LengError> {
        if node.is_empty_marker() {
            return Ok(());
        }
        if node.tag() != Some("stmts") {
            return Err(LengError::Malformed("expected (stmts …)".into()));
        }
        let children = node.args();
        let start = usize::from(matches!(children.first(), Some(Node::Atom(_))));
        for stmt in &children[start..] {
            // After a terminator, statements are dead — except a `(lab L)`, which reopens a block
            // reachable via `(jmp L)` from elsewhere.
            if self.terminated && stmt.tag() != Some("lab") {
                continue;
            }
            self.stmt(stmt)?;
        }
        Ok(())
    }

    fn stmt(&mut self, s: &Node) -> Result<(), LengError> {
        // A `.` Empty marker or an empty `()` placeholder carries no statement — nimony emits these
        // in module scaffolding (`ini`/C-`main`). Inert: skip.
        if s.is_empty_marker()
            || (s.tag().is_none() && s.as_atom().is_none() && s.args().is_empty())
        {
            return Ok(());
        }
        match s.tag() {
            // Nested block / scope: recurse (hexer emits `(stmts (stmts …))` and `(scope (stmts …))`).
            Some("stmts") => self.stmt_list(s),
            // A `scope`'s children ARE its statements. They are *usually* wrapped in one `stmts`,
            // but hexer emits them bare whenever it inlines a proc whose body is a single statement
            // plus its return label — `off += k` comes out as
            // `(scope (scope (asgn (deref (haddr off)) …) (lab returnLabel)))`. Recursing only into
            // `stmts`-tagged children silently DROPPED every such statement: the write path's
            // `wbuf.setLen`, `copyMem` and every `+=` loop increment vanished, leaving programs that
            // ran to completion and did nothing (and loops that never advanced). Run every child —
            // `stmt` already skips the `.` markers and rejects a tag that is not a statement, so
            // nothing needs filtering here, and an unexpected child fails loudly instead of quietly.
            Some("scope") => {
                for child in s.args() {
                    self.stmt(child)?;
                }
                Ok(())
            }
            Some("ret") => {
                let a = s.args();
                // Aggregate return by sret: construct/copy the result into the caller's destination
                // pointer (`cur[slot]`), then a plain void return.
                if let Some((slot, desc)) = self.sret.clone() {
                    if !(a.is_empty() || a[0].is_empty_marker()) {
                        let dst = self.cur[slot];
                        self.assign_aggregate_maybe_scratch(dst, &desc, &a[0], None)?;
                    }
                    self.finish_block("return".into(), self.next_block);
                    self.terminated = true;
                    return Ok(());
                }
                let term = if a.is_empty() || a[0].is_empty_marker() {
                    "return".to_string()
                } else {
                    // Coerce the returned value to the function's result type (a bare literal
                    // defaults to i64, but the proc may return i32).
                    let v = match self.ret {
                        Some(t) => self.expr_typed(&a[0], t)?,
                        None => self.expr(&a[0])?,
                    };
                    format!("return v{}", v.id)
                };
                self.finish_block(term, self.next_block);
                self.terminated = true;
                Ok(())
            }
            Some("var") => {
                let a = s.args();
                if a.len() < 3 {
                    return Err(LengError::Malformed("var needs :name pragmas type".into()));
                }
                let name = sym_def(&a[0])?;
                // An aggregate frame local's storage is the (zeroed) frame: a default-init is a
                // no-op; an initializer (`oconstr`/`aconstr`/another aggregate) constructs in place.
                if let Some((off, ddesc)) = self.mem.get(&name).cloned() {
                    if matches!(ddesc, TyDesc::Agg(_)) {
                        return match a.get(3) {
                            Some(init) if !init.is_empty_marker() => {
                                let sp = self.cur[0];
                                let daddr = self.add_const_off(sp, off);
                                self.assign_aggregate(daddr, &ddesc, init)
                            }
                            _ => Ok(()),
                        };
                    }
                }
                let ty = self.t.val_ty(&a[2])?;
                let v = match a.get(3) {
                    Some(init) if !init.is_empty_marker() => self.expr_typed(init, ty)?,
                    _ => self.emit_const(ty, 0),
                };
                self.write_local(&name, v)
            }
            Some("const") => {
                // A **local `const`** `(const :name pragmas type value)`: a scalar int/char/bool is
                // inlined at use; an aggregate was already materialized as a module global by
                // `collect_local_aggregate_consts` (so nothing to do here).
                let a = s.args();
                if a.len() >= 4 {
                    let name = sym_def(&a[0])?;
                    if let Some(v) = int_literal(&a[3]) {
                        self.local_consts.insert(name, v);
                        return Ok(());
                    }
                    if self.t.globals.contains_key(&name) {
                        return Ok(()); // pre-materialized aggregate const
                    }
                    return Err(LengError::Unsupported(format!(
                        "non-scalar local const `{name}`"
                    )));
                }
                Ok(())
            }
            Some("asgn") => {
                // `(asgn Lvalue Expr)`.
                let a = s.args();
                if a.len() != 2 {
                    return Err(LengError::Malformed("asgn needs lvalue and expr".into()));
                }
                self.assign(&a[0], &a[1])
            }
            Some("store") => {
                // `(store Expr Lvalue)` — asgn with reversed operands (Leng StoreStmt).
                let a = s.args();
                if a.len() != 2 {
                    return Err(LengError::Malformed("store needs value and lvalue".into()));
                }
                self.assign(&a[1], &a[0])
            }
            Some("keepovf") => {
                // `(keepovf Expr Dest)` — overflow-*keeping* (wrapping) arithmetic into `Dest`.
                // Overflow checks are off (temen integer arithmetic wraps), so it's a plain store of
                // the wrapping result — `Dest = Expr`.
                let a = s.args();
                if a.len() != 2 {
                    return Err(LengError::Malformed(
                        "keepovf needs an expr and a dest".into(),
                    ));
                }
                self.assign(&a[1], &a[0])
            }
            Some("discard") => {
                if let Some(e) = s.args().first() {
                    if !e.is_empty_marker() {
                        self.expr(e)?;
                    }
                }
                Ok(())
            }
            Some("call" | "instr") => {
                self.call(s, None)?; // statement position: result (if any) discarded
                Ok(())
            }
            Some("if") => self.if_stmt(s),
            Some("ite") => self.ite_stmt(s),
            Some("while") => self.while_stmt(s),
            Some("loop") => self.loop_stmt(s),
            Some("case") => self.case_stmt(s),
            Some("jmp") => self.jmp_stmt(s),
            Some("lab") => self.lab_stmt(s),
            Some("break") => self.loop_jump(false, "break"),
            Some("continue") => self.continue_stmt(s),
            Some("emit") => self.emit_stmt(s),
            other => Err(LengError::Unsupported(format!(
                "statement `{}`",
                other.unwrap_or("<headless>")
            ))),
        }
    }

    /// `(emit "<raw C>")` — nim's `{.emit.}`, which splices raw C into the generated source.
    ///
    /// There is no C front-end on this path and inventing one would be a second route through code
    /// generation (the prime directive), so the general case fails closed. But **one** emit body was
    /// blocking six stdlib modules (#1443): `cpuRelax`'s spin-wait hint,
    ///
    /// ```c
    /// asm volatile("pause");   // amd64/i386
    /// asm volatile("yield");   // arm64/arm
    /// ```
    ///
    /// `std/atomics` is the only module in the vendored stdlib with a C-reaching `emit` at all, and
    /// `ticketlocks`/`threadpool`/`ioring` import it directly while `locks`/`rlocks` reach it
    /// transitively — so this single hint is the whole of the reported `emit` gap.
    ///
    /// A `PAUSE`/`YIELD` is a **hint with no architectural effect**: it asks the core to back off
    /// inside a spin loop. Dropping it cannot change what a program computes, and on a confined
    /// single-vCPU guest there is nothing to back off for. So it lowers to nothing.
    ///
    /// The allow-list is deliberately exact rather than a pattern. Silently dropping *arbitrary*
    /// inline asm would be a correctness hole wearing a compatibility hat: the next emit to appear
    /// might have real semantics, and we would not find out. Anything unrecognized still fails the
    /// link — now quoting the body, so the next one takes a minute to triage instead of an hour
    /// (the old message was a bare "statement `emit`", which said nothing about *which* emit).
    fn emit_stmt(&mut self, s: &Node) -> Result<(), LengError> {
        let args = s.args();
        let raw = args
            .first()
            .and_then(|n| n.as_atom())
            .ok_or_else(|| LengError::Malformed("`emit` without a body".into()))?;
        let norm_atom = |n: &Node| -> Option<String> {
            let s = nif_unquote(n.as_atom()?);
            Some(s.split_whitespace().collect::<Vec<_>>().join(" "))
        };
        if args.len() == 1 {
            let norm = norm_atom(&args[0]).unwrap();
            if EMIT_NOPS.contains(&norm.as_str()) {
                return Ok(());
            }
        }
        // `lib/std/system/pow5.nim`'s GCC/Clang 64x64->128 widening multiply (`fullMul`), reached
        // when translating C-backend (`nimony c`) Leng without `-d:temen` (`nimony t` takes
        // `fullMulPortable` directly). Exact match on every C fragment; lowers to the same
        // four 32-bit products as `fullMulPortable`.
        if args.len() == 9
            && norm_atom(&args[0]).as_deref()
                == Some("{ unsigned __int128 p_ = (unsigned __int128)")
            && norm_atom(&args[2]).as_deref() == Some("*")
            && norm_atom(&args[4]).as_deref() == Some(";")
            && norm_atom(&args[6]).as_deref() == Some("= (unsigned long long)p_;")
            && norm_atom(&args[8]).as_deref() == Some("= (unsigned long long)(p_ >> 64); }")
        {
            return self.emit_full_mul(&args[1], &args[3], &args[5], &args[7]);
        }
        let body = nif_unquote(raw);
        let shown: String = body.chars().take(120).collect();
        Err(LengError::Unsupported(format!(
            "`emit` of raw C: `{shown}` (no C front-end on this path; if it is a pure hint with no \
             semantics, add it to EMIT_NOPS)"
        )))
    }

    /// Lower `pow5.nim`'s `fullMul(a, b) -> (lo, hi)` 64x64->128 unsigned product via four 32-bit
    /// products (`fullMulPortable`), storing the low word into `lo_lhs` and the high word into
    /// `hi_lhs`.
    fn emit_full_mul(
        &mut self,
        a_node: &Node,
        b_node: &Node,
        lo_lhs: &Node,
        hi_lhs: &Node,
    ) -> Result<(), LengError> {
        let a = self.expr_typed(a_node, ValType::I64)?;
        let b = self.expr_typed(b_node, ValType::I64)?;
        let mask32 = self.emit_const(ValType::I64, 0xFFFF_FFFF);
        let sh32 = self.emit_const(ValType::I64, 32);
        let a_lo = self.emit_bin("and", ValType::I64, a, mask32);
        let a_hi = self.emit_bin("shr_u", ValType::I64, a, sh32);
        let b_lo = self.emit_bin("and", ValType::I64, b, mask32);
        let b_hi = self.emit_bin("shr_u", ValType::I64, b, sh32);
        let b00 = self.emit_bin("mul", ValType::I64, a_lo, b_lo);
        let b01 = self.emit_bin("mul", ValType::I64, a_lo, b_hi);
        let b10 = self.emit_bin("mul", ValType::I64, a_hi, b_lo);
        let b11 = self.emit_bin("mul", ValType::I64, a_hi, b_hi);
        let b00_hi = self.emit_bin("shr_u", ValType::I64, b00, sh32);
        let mid1 = self.emit_bin("add", ValType::I64, b10, b00_hi);
        let mid1_lo = self.emit_bin("and", ValType::I64, mid1, mask32);
        let mid2 = self.emit_bin("add", ValType::I64, b01, mid1_lo);
        let mid1_hi = self.emit_bin("shr_u", ValType::I64, mid1, sh32);
        let mid2_hi = self.emit_bin("shr_u", ValType::I64, mid2, sh32);
        let hi0 = self.emit_bin("add", ValType::I64, b11, mid1_hi);
        let hi = self.emit_bin("add", ValType::I64, hi0, mid2_hi);
        let b00_lo = self.emit_bin("and", ValType::I64, b00, mask32);
        let mid2_sh = self.emit_bin("shl", ValType::I64, mid2, sh32);
        let lo = self.emit_bin("or", ValType::I64, b00_lo, mid2_sh);
        self.assign_i64_val(lo_lhs, lo)?;
        self.assign_i64_val(hi_lhs, hi)
    }

    /// Store an already-evaluated `i64` value into a scalar lvalue (local, deref, field, or global).
    fn assign_i64_val(&mut self, lhs: &Node, v: Val) -> Result<(), LengError> {
        if let Some(name) = lhs.as_atom() {
            if !self.t.globals.contains_key(name)
                && !self.t.tls_vars.contains_key(name)
                && (!self.t.link_mode || self.is_local(name))
            {
                return self.write_local(name, v);
            }
        }
        let (addr, _) = self.lvalue_addr(lhs)?;
        self.used_memory = true;
        self.cur_buf
            .push_str(&format!("  i64.store v{addr} v{}\n", v.id));
        Ok(())
    }

    /// `(if (elif Cond Body)+ (else Body)?)` → a chain of `br_if`s over blocks.
    fn if_stmt(&mut self, s: &Node) -> Result<(), LengError> {
        let mut elifs = Vec::new();
        let mut else_body = None;
        for clause in s.args() {
            match clause.tag() {
                Some("elif") => {
                    let c = clause.args();
                    if c.len() < 2 {
                        return Err(LengError::Malformed("elif needs cond and body".into()));
                    }
                    elifs.push((&c[0], &c[1]));
                }
                Some("else") => {
                    else_body = clause.args().first();
                }
                _ => return Err(LengError::Malformed("if expects elif/else clauses".into())),
            }
        }
        if elifs.is_empty() {
            return Err(LengError::Malformed("if with no elif".into()));
        }
        let cont = self.new_block_id();
        for (cond, body) in elifs {
            let then_id = self.new_block_id();
            let next_id = self.new_block_id(); // next elif's test, or the else/cont
            let vc = self.expr(cond)?;
            let vc = self.as_i32_cond(vc);
            let args = self.branch_args();
            self.finish_block(
                format!("br_if v{vc} {then_id}{args} {next_id}{args}"),
                then_id,
            );
            // then block
            self.stmt_list_or_single(body)?;
            if !self.terminated {
                let a = self.branch_args();
                self.finish_block(format!("br {cont}{a}"), next_id);
            } else {
                // then already returned; still must open next_id.
                self.cur_id = next_id;
                self.reset_cur_state();
            }
        }
        // `cur` is now the last `next_id` block: the else arm (or a fallthrough to cont).
        if let Some(eb) = else_body {
            self.stmt_list_or_single(eb)?;
        }
        if !self.terminated {
            let a = self.branch_args();
            self.finish_block(format!("br {cont}{a}"), cont);
        } else {
            self.cur_id = cont;
            self.reset_cur_state();
        }
        Ok(())
    }

    /// `(ite Cond Then Else? ...)` — Leng's binary if-then-else (trailing join/label metadata is
    /// ignored). When `Cond` is a platform test `(defined "a" ...)`, only the taken arm is emitted
    /// so target-specific code in the untaken arm is never translated.
    fn ite_stmt(&mut self, s: &Node) -> Result<(), LengError> {
        let a = s.args();
        if a.len() < 2 {
            return Err(LengError::Malformed("ite needs cond and then body".into()));
        }
        let cond = &a[0];
        let then_body = &a[1];
        let else_body = a.get(2).filter(|n| !n.is_empty_marker());
        if cond.tag() == Some("defined") {
            if platform_test_holds(cond)? {
                return self.stmt_list_or_single(then_body);
            }
            if let Some(eb) = else_body {
                return self.stmt_list_or_single(eb);
            }
            return Ok(());
        }
        let then_id = self.new_block_id();
        let cont = self.new_block_id();
        let next_id = if else_body.is_some() {
            self.new_block_id()
        } else {
            cont
        };
        let vc = self.expr(cond)?;
        let vc = self.as_i32_cond(vc);
        let args = self.branch_args();
        self.finish_block(
            format!("br_if v{vc} {then_id}{args} {next_id}{args}"),
            then_id,
        );
        self.stmt_list_or_single(then_body)?;
        if !self.terminated {
            let a = self.branch_args();
            self.finish_block(format!("br {cont}{a}"), next_id);
        } else {
            self.cur_id = next_id;
            self.reset_cur_state();
        }
        if let Some(eb) = else_body {
            self.stmt_list_or_single(eb)?;
            if !self.terminated {
                let a = self.branch_args();
                self.finish_block(format!("br {cont}{a}"), cont);
            } else {
                self.cur_id = cont;
                self.reset_cur_state();
            }
        }
        Ok(())
    }

    /// `(while Cond Body)` → header/body/exit blocks.
    fn while_stmt(&mut self, s: &Node) -> Result<(), LengError> {
        let a = s.args();
        if a.len() < 2 {
            return Err(LengError::Malformed("while needs cond and body".into()));
        }
        let header = self.new_block_id();
        let body = self.new_block_id();
        let exit = self.new_block_id();
        // Enter the loop header.
        let args = self.branch_args();
        self.finish_block(format!("br {header}{args}"), header);
        // Header: test.
        let vc = self.expr(&a[0])?;
        let vc = self.as_i32_cond(vc);
        let hargs = self.branch_args();
        self.finish_block(format!("br_if v{vc} {body}{hargs} {exit}{hargs}"), body);
        // Body: run (with this loop's break/continue targets in scope), then back to header.
        self.loop_stack.push((header, exit));
        let r = self.stmt_list_or_single(&a[1]);
        self.loop_stack.pop();
        r?;
        if !self.terminated {
            let bargs = self.branch_args();
            self.finish_block(format!("br {header}{bargs}"), exit);
        } else {
            self.cur_id = exit;
            self.reset_cur_state();
        }
        Ok(())
    }

    /// `(loop Body)` → infinite loop entered unconditionally; left by `(jmp L)`, `(break)`, or a
    /// trailing conditional `(continue Cond)`.
    fn loop_stmt(&mut self, s: &Node) -> Result<(), LengError> {
        let body = s
            .args()
            .first()
            .ok_or_else(|| LengError::Malformed("loop needs a body".into()))?;
        let header = self.new_block_id();
        let exit = self.new_block_id();
        let args = self.branch_args();
        self.finish_block(format!("br {header}{args}"), header);
        self.loop_stack.push((header, exit));
        let r = self.stmt_list_or_single(body);
        self.loop_stack.pop();
        r?;
        if !self.terminated {
            let bargs = self.branch_args();
            self.finish_block(format!("br {header}{bargs}"), exit);
        } else {
            self.cur_id = exit;
            self.reset_cur_state();
        }
        Ok(())
    }

    /// `(continue)` / `(continue .)` → jump to loop header; `(continue Cond)` → repeat while
    /// `Cond` holds and otherwise exit the loop.
    fn continue_stmt(&mut self, s: &Node) -> Result<(), LengError> {
        let cond = s.args().first().filter(|n| !n.is_empty_marker());
        let Some(cond) = cond else {
            return self.loop_jump(true, "continue");
        };
        let &(header, exit) = self
            .loop_stack
            .last()
            .ok_or_else(|| LengError::Malformed("`continue` outside a loop".into()))?;
        let vc = self.expr(cond)?;
        let vc = self.as_i32_cond(vc);
        let args = self.branch_args();
        self.finish_block(
            format!("br_if v{vc} {header}{args} {exit}{args}"),
            self.next_block,
        );
        self.terminated = true;
        Ok(())
    }

    /// `(break)` / `(continue)` → branch to the innermost enclosing loop's `exit` / `header` block,
    /// threading the current slots. The block is terminated (following code is dead until a `lab`).
    fn loop_jump(&mut self, to_header: bool, kw: &str) -> Result<(), LengError> {
        let &(header, exit) = self
            .loop_stack
            .last()
            .ok_or_else(|| LengError::Malformed(format!("`{kw}` outside a loop")))?;
        let target = if to_header { header } else { exit };
        let args = self.branch_args();
        self.finish_block(format!("br {target}{args}"), self.next_block);
        self.terminated = true;
        Ok(())
    }

    /// `(jmp L)` → an unconditional branch to label `L`'s block, threading the current slot values.
    /// Forward (`break`, `block`-`break`) and backward jumps both work: every block carries all
    /// slots, so any edge just passes the live slot set. The block is terminated; following code is
    /// dead until the next `(lab …)` reopens a reachable block.
    fn jmp_stmt(&mut self, s: &Node) -> Result<(), LengError> {
        let name = s
            .args()
            .first()
            .and_then(|n| n.as_atom())
            .ok_or_else(|| LengError::Malformed("jmp needs a label".into()))?;
        let lb = *self
            .label_block
            .get(name)
            .ok_or_else(|| LengError::Unsupported(format!("jmp to unknown label `{name}`")))?;
        let args = self.branch_args();
        self.finish_block(format!("br {lb}{args}"), self.next_block);
        self.terminated = true;
        Ok(())
    }

    /// `(lab :L)` → open label `L`'s pre-allocated block. If the current block is still live it falls
    /// through into `L` (threading slots); otherwise `L` is reached only by `(jmp L)` edges and we
    /// just switch to emitting there.
    fn lab_stmt(&mut self, s: &Node) -> Result<(), LengError> {
        let name = s
            .args()
            .first()
            .map(sym_def)
            .transpose()?
            .ok_or_else(|| LengError::Malformed("lab needs a name".into()))?;
        let lb = *self
            .label_block
            .get(&name)
            .ok_or_else(|| LengError::Unsupported(format!("undeclared label `{name}`")))?;
        if self.terminated {
            self.cur_id = lb;
            self.reset_cur_state();
        } else {
            let args = self.branch_args();
            self.finish_block(format!("br {lb}{args}"), lb);
        }
        Ok(())
    }

    /// `(case Disc (of (ranges V+) Body)* (else Body)?)` → a `br_table` over a dense integer span
    /// (normalized index; out-of-range → default). Sparse/large-span or non-integer discriminants
    /// fail-closed (a comparison-chain lowering for those is a later refinement).
    fn case_stmt(&mut self, s: &Node) -> Result<(), LengError> {
        let a = s.args();
        if a.is_empty() {
            return Err(LengError::Malformed("case needs a discriminant".into()));
        }
        // Parse the `of`/`else` clauses into integer value sets.
        struct Branch<'n> {
            vals: Vec<i64>,
            ranges: Vec<(i64, i64)>,
            body: &'n Node,
        }
        let mut branches: Vec<Branch> = Vec::new();
        let mut else_body: Option<&Node> = None;
        for clause in &a[1..] {
            match clause.tag() {
                Some("of") => {
                    let c = clause.args();
                    if c.len() < 2 || c[0].tag() != Some("ranges") {
                        return Err(LengError::Malformed(
                            "of needs (ranges …) and a body".into(),
                        ));
                    }
                    let mut vals = Vec::new();
                    let mut ranges = Vec::new();
                    for v in c[0].args() {
                        if let Some(n) = int_literal(v) {
                            vals.push(n);
                        } else if v.tag() == Some("range") {
                            let ra = v.args();
                            let lo = ra.first().and_then(int_literal);
                            let hi = ra.get(1).and_then(int_literal);
                            match (lo, hi) {
                                (Some(l), Some(h)) => ranges.push((l, h)),
                                _ => {
                                    return Err(LengError::Unsupported(
                                        "non-integer case range".into(),
                                    ))
                                }
                            }
                        } else {
                            return Err(LengError::Unsupported(
                                "non-integer case branch value (symbol/char) — later slice".into(),
                            ));
                        }
                    }
                    branches.push(Branch {
                        vals,
                        ranges,
                        body: &c[1],
                    });
                }
                Some("else") => else_body = clause.args().first(),
                _ => return Err(LengError::Malformed("case expects of/else clauses".into())),
            }
        }
        if branches.is_empty() {
            return Err(LengError::Malformed("case with no `of`".into()));
        }

        // Dense span across all branch values; bail (fail-closed) if sparse/huge.
        let mut lo = i64::MAX;
        let mut hi = i64::MIN;
        for b in &branches {
            for &v in &b.vals {
                lo = lo.min(v);
                hi = hi.max(v);
            }
            for &(l, h) in &b.ranges {
                lo = lo.min(l);
                hi = hi.max(h);
            }
        }
        let span = (hi as i128) - (lo as i128) + 1;
        if !(1..=256).contains(&span) {
            // Sparse or huge span (scattered enum/char ordinals, sum-type tags that aren't dense) →
            // an **if-else comparison chain** instead of a `br_table`: each branch tests `disc == v`
            // (OR over its values, `l <= disc <= h` for a range) and `br_if`s to its body, else the
            // next test; the tail falls to the `else`/continuation. Real nimony emits these for
            // string-dispatch case statements (`tsso`, `tsplit_and_append`) and non-dense tag
            // matches. Mirrors the `br_table` arm's block/`terminated` bookkeeping.
            // The discriminant is re-derived in **each** comparison block, not computed once up
            // front. The block-arg protocol threads only named slots (see `branch_args`), not a bare
            // temporary — so a discriminant evaluated once in the entry block is out of scope in the
            // 2nd+ comparison blocks, which is the "unknown value" the emitted IR failed to re-parse
            // on (#858). Re-evaluating a side-effect-free read (symbol / `deref` / field access) is
            // value-equivalent: the comparison chain runs no branch body between tests (a matched
            // branch jumps straight to `cont`), so nothing mutates the discriminant between blocks.
            // A discriminant containing a `call` can't be safely re-run; nimony pre-binds those to a
            // temp, so fail closed rather than double its effect.
            if !expr_side_effect_free(&a[0]) {
                return Err(LengError::Unsupported(
                    "sparse-`case` discriminant has side effects (expected a pre-bound value)"
                        .into(),
                ));
            }
            let cont = self.new_block_id();
            let nbr = branches.len();
            let bodies: Vec<u32> = (0..nbr).map(|_| self.new_block_id()).collect();
            for bi in 0..nbr {
                let disc = self.expr(&a[0])?;
                let then_id = bodies[bi];
                let next_id = self.new_block_id(); // next branch's test, or the else/cont
                                                   // Condition = OR of this branch's value-equalities and range-membership tests.
                let mut acc: Option<u32> = None;
                for &v in &branches[bi].vals {
                    let c = self.emit_const(disc.ty, v);
                    let eq = self.emit_rel("eq", disc.ty, disc.id, c.id);
                    acc = Some(match acc {
                        None => eq,
                        Some(p) => self.emit_i32bin("or", p, eq),
                    });
                }
                for &(l, h) in &branches[bi].ranges {
                    let cl = self.emit_const(disc.ty, l);
                    let ch = self.emit_const(disc.ty, h);
                    let ge = self.emit_rel("le_s", disc.ty, cl.id, disc.id); // l <= disc
                    let le = self.emit_rel("le_s", disc.ty, disc.id, ch.id); // disc <= h
                    let both = self.emit_i32bin("and", ge, le);
                    acc = Some(match acc {
                        None => both,
                        Some(p) => self.emit_i32bin("or", p, both),
                    });
                }
                let cond =
                    acc.ok_or_else(|| LengError::Malformed("case `of` with no values".into()))?;
                let args = self.branch_args();
                self.finish_block(
                    format!("br_if v{cond} {then_id}{args} {next_id}{args}"),
                    then_id,
                );
                self.stmt_list_or_single(branches[bi].body)?;
                if !self.terminated {
                    let a2 = self.branch_args();
                    self.finish_block(format!("br {cont}{a2}"), next_id);
                } else {
                    self.cur_id = next_id;
                    self.reset_cur_state();
                }
            }
            // `cur` is the last `next_id`: the else arm (or a fallthrough to cont).
            if let Some(eb) = else_body {
                self.stmt_list_or_single(eb)?;
            }
            if !self.terminated {
                let a2 = self.branch_args();
                self.finish_block(format!("br {cont}{a2}"), cont);
            } else {
                self.cur_id = cont;
                self.reset_cur_state();
            }
            return Ok(());
        }
        let span = span as usize;

        // Discriminant → i32 index normalized to `lo`. Out-of-range → br_table default (a negative
        // or over-large index selects `default`).
        let disc = self.expr(&a[0])?;
        let disc32 = if disc.ty == ValType::I32 {
            disc
        } else {
            self.convert(disc, ValType::I32, false)
        };
        let loc = self.emit_const(ValType::I32, lo);
        let nidx = self.fresh();
        self.cur_buf
            .push_str(&format!("  v{nidx} = i32.sub v{} v{}\n", disc32.id, loc.id));

        // Blocks: one per branch body, an optional else, and the continuation.
        let cont = self.new_block_id();
        let bblocks: Vec<u32> = (0..branches.len()).map(|_| self.new_block_id()).collect();
        let else_block = else_body.map(|_| self.new_block_id());
        let default_target = else_block.unwrap_or(cont);

        // One table entry per value in [lo, hi]; each maps to its covering branch, else default.
        let args = self.branch_args();
        let mut targets = Vec::with_capacity(span);
        for i in 0..span {
            let v = lo + i as i64;
            let tgt = branches
                .iter()
                .position(|b| {
                    b.vals.contains(&v) || b.ranges.iter().any(|&(l, h)| v >= l && v <= h)
                })
                .map(|bi| bblocks[bi])
                .unwrap_or(default_target);
            targets.push(format!("{tgt}{args}"));
        }
        self.finish_block(
            format!(
                "br_table v{nidx} [{}] {default_target}{args}",
                targets.join(", ")
            ),
            bblocks[0],
        );

        // Branch bodies, each falling through to `cont`.
        let nbr = branches.len();
        for bi in 0..nbr {
            let body = branches[bi].body;
            let next = if bi + 1 < nbr {
                bblocks[bi + 1]
            } else {
                else_block.unwrap_or(cont)
            };
            self.stmt_list_or_single(body)?;
            if !self.terminated {
                let a2 = self.branch_args();
                self.finish_block(format!("br {cont}{a2}"), next);
            } else {
                self.cur_id = next;
                self.reset_cur_state();
            }
        }
        // else body (cur is `else_block` if present).
        if let Some(eb) = else_body {
            self.stmt_list_or_single(eb)?;
            if !self.terminated {
                let a2 = self.branch_args();
                self.finish_block(format!("br {cont}{a2}"), cont);
            } else {
                self.cur_id = cont;
                self.reset_cur_state();
            }
        }
        Ok(())
    }

    /// A control-flow arm body: a `(stmts …)`, or a single statement.
    fn stmt_list_or_single(&mut self, node: &Node) -> Result<(), LengError> {
        if node.tag() == Some("stmts") {
            self.stmt_list(node)
        } else {
            self.stmt(node)
        }
    }

    /// Ensure a value is an `i32` condition (comparisons already produce i32). A wider integer
    /// condition — e.g. an `i64` enum error code from `if canRaise.fld.0` — is reduced to a correct
    /// 0/1 via `!= 0` (an i64→i32 *wrap* would drop the high word and misjudge truthiness).
    fn as_i32_cond(&mut self, v: Val) -> u32 {
        match v.ty {
            ValType::I32 => v.id,
            ValType::I64 => {
                let z = self.emit_const(ValType::I64, 0);
                let id = self.fresh();
                self.cur_buf
                    .push_str(&format!("  v{id} = i64.ne v{} v{}\n", v.id, z.id));
                id
            }
            _ => self.convert(v, ValType::I32, false).id,
        }
    }

    fn expr(&mut self, e: &Node) -> Result<Val, LengError> {
        match e {
            Node::Atom(a) => {
                if let Some(v) = self.read_local(a) {
                    return Ok(v);
                }
                if let Some(&c) = self.local_consts.get(a) {
                    return Ok(self.emit_const(ValType::I64, c));
                }
                if let Some(&c) = self.t.consts.get(a) {
                    return Ok(self.emit_const(ValType::I64, c));
                }
                // A cross-module scalar-int `const` (a sibling unit's `const`, pooled by the linker) —
                // inline its value, exactly as the same-module `consts` case above. Without this the
                // reference falls to the `data.sym` path below and fails closed at link (a scalar
                // `const` is inlined, never exported as data — `replRune.0.<unicode>` in editdistance).
                if let Some(&c) = self.t.ext_consts.get(a) {
                    return Ok(self.emit_const(ValType::I64, c));
                }
                if self.t.globals.contains_key(a)
                    || self.t.tls_vars.contains_key(a)
                    || self.t.ext_c_globals.contains_key(a)
                {
                    return self.load_lvalue(e); // load the scalar global / thread-var
                }
                if let Ok(n) = parse_int(a) {
                    return Ok(self.emit_const(ValType::I64, n));
                }
                // Float literal (2.0, 1.5, 1e3). Gated: with `float` off this parse (`dec2flt`) and
                // `emit_fconst` (`flt2dec`) are pruned, and a float literal fails closed below (§3e).
                #[cfg(feature = "float")]
                if let Ok(f) = a.parse::<f64>() {
                    return Ok(self.emit_fconst(ValType::F64, f));
                }
                if let Some(c) = char_literal(a) {
                    return Ok(self.emit_const(ValType::I32, c)); // char literal `'0'` / `'\0A'`
                }
                // A string literal as a value is a C string (`var s: cstring = ""`, `(call f "lit")`,
                // an inlined `cstring` const): the address of its NUL-terminated bytes. (A nim
                // `string` literal is an `oconstr`, and a long one's bytes a `const`, never this.)
                if is_string_literal(e) {
                    let off = self.t.intern_cstr(a)?;
                    let id = self.emit_own_data(off);
                    return Ok(Val {
                        id,
                        ty: ValType::I64,
                    });
                }
                // A bare **proc name in value position** is a *funcref* — its `i32` function index
                // (`ref.func`), not a data address. nimony passes proc addresses as arguments
                // (`setExitFlush(flushStdStreams)` registers the at-exit stdout flush, `atexit`
                // handlers, callback tables). Without this the name fell to the `data.sym` path
                // below and failed to resolve (a proc exports as a *func*, not data). Frame-needing
                // procs still fail closed inside `funcref_value` (no `$sp` to hand an indirect call).
                // A **sibling unit's** proc is a funcref too, named by `ref.sym`:
                // `sort(xs, cmpNames)` binds the comparator to a local first, and nimony keeps that
                // comparator's proctype in the one module that instantiated it.
                if self.t.procs.contains_key(a) || self.t.xmod_funcrefs.contains(a) {
                    let id = self.funcref_value(e)?;
                    return Ok(Val {
                        id,
                        ty: ValType::I32,
                    });
                }
                // A link unit: a leftover atom is a cross-module data symbol — load through `data.sym`.
                if self.t.link_mode {
                    return self.load_lvalue(e);
                }
                Err(LengError::Unsupported(format!("atom expression `{a}`")))
            }
            Node::List(_) => match e.tag() {
                Some(op @ ("add" | "sub" | "mul" | "div" | "mod")) => self.arith(op, e),
                Some(op @ ("bitand" | "bitor" | "bitxor" | "shl" | "shr" | "ashr")) => {
                    self.bitwise(op, e)
                }
                Some(op @ ("eq" | "neq" | "lt" | "le")) => self.compare(op, e),
                Some("bitnot") => {
                    // Bitwise complement `(bitnot T x)` — `x xor -1` at the type's width.
                    let a = e.args();
                    if a.len() != 2 {
                        return Err(LengError::Malformed(
                            "bitnot needs Type and one operand".into(),
                        ));
                    }
                    let (ty, _, _) = self.arith_ty(&a[0])?;
                    let x = self.expr_typed(&a[1], ty)?;
                    let ones = self.emit_const(ty, -1);
                    Ok(self.emit_bin("xor", ty, x, ones))
                }
                Some("not") => {
                    // Logical `not` on a bool (i32 0/1): `x == 0`, an i32 0/1.
                    let x = self.expr(&e.args()[0])?;
                    let zero = self.emit_const(x.ty, 0);
                    let id = self.fresh();
                    self.cur_buf.push_str(&format!(
                        "  v{id} = {}.eq v{} v{}\n",
                        prefix(x.ty),
                        x.id,
                        zero.id
                    ));
                    Ok(Val {
                        id,
                        ty: ValType::I32,
                    })
                }
                Some("neg") => {
                    let a = e.args();
                    let ty = self.t.val_ty(&a[0])?;
                    let x = self.expr_typed(&a[1], ty)?;
                    if is_float(ty) {
                        // `fN.neg` (a proper negate — handles signed zero).
                        let id = self.fresh();
                        self.cur_buf
                            .push_str(&format!("  v{id} = {}.neg v{}\n", prefix(ty), x.id));
                        Ok(Val { id, ty })
                    } else {
                        let zero = self.emit_const(ty, 0);
                        Ok(self.emit_bin("sub", ty, zero, x))
                    }
                }
                Some("conv") => {
                    // Value-preserving numeric conversion (int width, int↔float, f32↔f64).
                    let a = e.args();
                    let ty = self.t.val_ty(&a[0])?;
                    let u = self.operand_unsigned(&a[1]);
                    let x = self.expr(&a[1])?;
                    let v = self.convert(x, ty, u);
                    Ok(self.narrow_to_target(v, &a[0]))
                }
                Some("cast") => {
                    // A C-style cast — for the scalar/pointer subset, a width reinterpretation
                    // (pointer↔pointer and same-width are no-ops; i32↔i64 extend/wrap).
                    let a = e.args();
                    let ty = self.t.val_ty(&a[0])?;
                    let u = self.operand_unsigned(&a[1]);
                    let x = self.expr(&a[1])?;
                    let v = self.convert(x, ty, u);
                    Ok(self.narrow_to_target(v, &a[0]))
                }
                Some("par") => self.expr(&e.args()[0]),
                // Literals: booleans are `i32` 0/1; `nil` is a null `i64` pointer.
                Some("true") => Ok(self.emit_const(ValType::I32, 1)),
                Some("false") => Ok(self.emit_const(ValType::I32, 0)),
                Some("defined") => {
                    Ok(self.emit_const(ValType::I32, i64::from(platform_test_holds(e)?)))
                }
                Some("nil") => Ok(self.emit_const(ValType::I64, 0)),
                // The overflow flag (`(ovf)`) — always false: temen integer arithmetic wraps and we
                // don't track overflow (checks are off), so the `if (ovf)` guard never fires.
                Some("ovf") => Ok(self.emit_const(ValType::I32, 0)),
                // Float specials (gated on `float`; else these tags fall through, fail-closed).
                #[cfg(feature = "float")]
                Some("inf") => Ok(self.emit_fconst(ValType::F64, f64::INFINITY)),
                #[cfg(feature = "float")]
                Some("neginf") => Ok(self.emit_fconst(ValType::F64, f64::NEG_INFINITY)),
                #[cfg(feature = "float")]
                Some("nan") => Ok(self.emit_fconst(ValType::F64, f64::NAN)),
                // `haddr` rides with `addr`: per `leng_tags.HaddrC`, "everywhere else it lowers
                // exactly like `(addr X)`". The distinction it preserves is for a consumer that can
                // bind an `(instr …)` `inout` operand slot to a local's home instead of forcing it
                // to memory — an optimization we do not take, so both spellings mean the same
                // address here. The one thing not to get wrong is the addr-taken scan above, which
                // has to see `haddr` or there is no address to take.
                Some("addr" | "haddr") => {
                    // The address of an lvalue (a frame/aggregate local, or a `dot`/`at`/`pat`).
                    let (id, _desc) = self.lvalue_addr(&e.args()[0])?;
                    Ok(Val {
                        id,
                        ty: ValType::I64,
                    })
                }
                Some("sizeof") => {
                    // `(sizeof T)` — a compile-time constant, the byte size of the type (nimony emits
                    // it for `copyMem` lengths). Resolved from the layout registry.
                    let a = e.args();
                    let t = a
                        .first()
                        .ok_or_else(|| LengError::Malformed("sizeof needs a type".into()))?;
                    let desc = self.t.tydesc(t)?;
                    Ok(self.emit_const(ValType::I64, self.t.sizeof(&desc) as i64))
                }
                Some("suf") => {
                    // A **suffixed literal** — `255'i64`, `1.5'f32` — value then a `"type"` tag.
                    let a = e.args();
                    if a.len() < 2 {
                        return Err(LengError::Malformed(
                            "suf needs a literal and a type".into(),
                        ));
                    }
                    let ty = suf_val_ty(a[1].as_atom().unwrap_or(""));
                    if is_float(ty) {
                        #[cfg(not(feature = "float"))]
                        {
                            return Err(LengError::Unsupported(
                                "float literals disabled in this build".into(),
                            ));
                        }
                        #[cfg(feature = "float")]
                        {
                            let f = a[0]
                                .as_atom()
                                .and_then(|s| s.trim_matches('"').parse::<f64>().ok())
                                .ok_or_else(|| {
                                    LengError::Unsupported("non-float suf literal".into())
                                })?;
                            Ok(self.emit_fconst(ty, f))
                        }
                    } else {
                        let n = int_literal(&a[0])
                            .ok_or_else(|| LengError::Unsupported("non-int suf literal".into()))?;
                        Ok(self.emit_const(ty, n))
                    }
                }
                // Reading through an lvalue: load the scalar it addresses.
                Some("deref" | "dot" | "at" | "pat") => self.load_lvalue(e),
                Some("call" | "instr") => self.call(e, Some(ValType::I64)), // value wanted (default i64 hint)
                // An **aggregate literal in value position** — `(oconstr T …)` / `(aconstr T …)` with
                // an aggregate `T`. An aggregate value *is* its address in this by-address model, so
                // materialize the constructor into a scratch temp (the same lowering a call-argument
                // constructor uses) and yield the temp's address. This is the `oconstr` in expression
                // position a stdlib `result = (k, v)` / `return Obj(a: …)` hits (#990). A non-aggregate
                // constructor (shouldn't occur) fails closed.
                Some("oconstr" | "aconstr") => match self.agg_rvalue_temp(e)? {
                    Some((addr, _)) => Ok(Val {
                        id: addr,
                        ty: ValType::I64,
                    }),
                    None => Err(LengError::Unsupported(
                        "non-aggregate constructor in expression position".into(),
                    )),
                },
                // **Boolean `and`/`or` (#763).** `leng_tags` spells these `AndC`/`OrC`, and nim's
                // semantics are **short-circuiting**: the right operand must not be evaluated once
                // the left decides the answer. v0.4.0's hexer never emitted them in expression
                // position, so this fell through to the error below; v0.6.2's does, everywhere.
                //
                // Evaluating both eagerly and folding with `i32.and`/`i32.or` would give the right
                // *value* — `0 and x` is 0 and `1 or x` is 1 whatever `x` is — and it is tempting,
                // because every operand in the stdlib sample is a pure comparison. It is still
                // wrong: `(and (ne p nil) (pat p 0))` is the ordinary nil guard, and evaluating the
                // right operand eagerly dereferences a null pointer, which the #964 NULL guard
                // turns into a MemoryFault. Bounds guards (`i < len and s[i] == c`) have the same
                // shape. So this branches.
                //
                // The result travels in a reserved `$sc{depth}` slot rather than a block result:
                // every block's parameters *are* the slot set, so writing the slot in each arm
                // makes the join block's `v{k}` the phi. `Y+` operands fold left, each fold its own
                // pair of blocks.
                Some(t @ ("and" | "or")) => {
                    let a = e.args();
                    if a.len() < 2 {
                        return Err(LengError::Malformed(format!("`{t}` needs two operands")));
                    }
                    let Some(k) = self.sc_slot(self.sc_depth) else {
                        return Err(LengError::Unsupported(format!(
                            "`{t}` nested deeper than the reserved short-circuit slots"
                        )));
                    };
                    let is_or = t == "or";
                    self.sc_depth += 1;
                    let first = self.expr(&a[0])?;
                    let mut acc = self.as_bool(first);
                    for operand in &a[1..] {
                        // The decided answer is this arm's contribution; the join reads it back.
                        self.cur[k] = acc.id;
                        let rhs = self.new_block_id();
                        let join = self.new_block_id();
                        let args = self.branch_args();
                        // `or` short-circuits when true, `and` when false — only the target order
                        // differs.
                        let (t_lbl, f_lbl) = if is_or { (join, rhs) } else { (rhs, join) };
                        self.finish_block(
                            format!("br_if v{} {t_lbl}{args} {f_lbl}{args}", acc.id),
                            rhs,
                        );
                        let rv = self.expr(operand)?;
                        let rv = self.as_bool(rv);
                        self.cur[k] = rv.id;
                        let jargs = self.branch_args();
                        self.finish_block(format!("br {join}{jargs}"), join);
                        acc = Val {
                            id: k as u32,
                            ty: ValType::I32,
                        };
                    }
                    self.sc_depth -= 1;
                    Ok(acc)
                }
                other => Err(LengError::Unsupported(format!(
                    "expression `{}`",
                    other.unwrap_or("<headless>")
                ))),
            },
        }
    }

    fn expr_typed(&mut self, e: &Node, want: ValType) -> Result<Val, LengError> {
        if let Node::Atom(a) = e {
            if self.lookup(a).is_none() {
                if let Ok(n) = parse_int(a) {
                    return Ok(self.emit_const(want, n));
                }
            }
        }
        // A call in typed position hands `want` down as the return hint, so a cross-module callee's
        // import is declared returning exactly this type (not a guessed `i64`).
        let v = if is_call_tag(e.tag()) {
            self.call(e, Some(want))?
        } else {
            self.expr(e)?
        };
        Ok(if v.ty != want {
            let u = self.operand_unsigned(e);
            self.convert(v, want, u)
        } else {
            v
        })
    }

    /// The `(ValType, signed)` of an integer op's leading **type operand**. Primitive `(i N)`/`(u N)`/
    /// `(c N)`/`bool` nodes go straight through [`int_ty_signed`]; a **bare named type** — an enum or
    /// distinct int like `JsonKind.0.` — is resolved the way [`tydesc`](Translator::tydesc) classifies
    /// every named scalar (its underlying int), so enum-ordinal arithmetic (`inc`/`dec` over an enum,
    /// which nimony emits as `(add EnumT x (conv EnumT 1))`) lowers instead of fail-closing on the
    /// named type. A named type temen-leng holds as a non-integer (aggregate/pointer/funcref) still fails
    /// closed — arithmetic on it is a real type error.
    fn arith_ty(&self, node: &Node) -> Result<(ValType, bool, u32), LengError> {
        if node.tag().is_none() && node.as_atom().is_some() {
            return match self.t.tydesc(node)? {
                TyDesc::Scalar {
                    ty: vt @ (ValType::I32 | ValType::I64),
                    ..
                } => Ok((vt, false, if vt == ValType::I64 { 64 } else { 32 })),
                TyDesc::Narrow { bytes, signed } => Ok((
                    if bytes > 4 {
                        ValType::I64
                    } else {
                        ValType::I32
                    },
                    signed,
                    bytes as u32 * 8,
                )),
                other => Err(LengError::Unsupported(format!(
                    "arithmetic on non-integer named type `{}` ({other:?})",
                    node.as_atom().unwrap_or("?")
                ))),
            };
        }
        int_ty_signed(node)
    }

    /// `(add|sub|mul|div|mod Type Expr Expr)` — integer or floating-point per the carried `Type`.
    fn arith(&mut self, op: &str, e: &Node) -> Result<Val, LengError> {
        let a = e.args();
        if a.len() != 3 {
            return Err(LengError::Malformed(format!(
                "`{op}` needs Type and two operands"
            )));
        }
        // Floating-point arithmetic: `fN.{add,sub,mul,div}` (no signedness, no `mod`).
        if a[0].tag() == Some("f") {
            let ty = float_ty(&a[0])?;
            let l = self.expr_typed(&a[1], ty)?;
            let r = self.expr_typed(&a[2], ty)?;
            let name = match op {
                "add" => "add",
                "sub" => "sub",
                "mul" => "mul",
                "div" => "div",
                _ => {
                    return Err(LengError::Unsupported(format!(
                        "float `{op}` (no `mod` on floats)"
                    )))
                }
            };
            return Ok(self.emit_bin(name, ty, l, r));
        }
        let (ty, signed, bits) = self.arith_ty(&a[0])?;
        let l = self.expr_typed(&a[1], ty)?;
        let r = self.expr_typed(&a[2], ty)?;
        let name = match op {
            "add" => "add",
            "sub" => "sub",
            "mul" => "mul",
            "div" => {
                if signed {
                    "div_s"
                } else {
                    "div_u"
                }
            }
            "mod" => {
                if signed {
                    "rem_s"
                } else {
                    "rem_u"
                }
            }
            _ => unreachable!(),
        };
        let v = self.emit_bin(name, ty, l, r);
        Ok(self.narrow_result(v, bits, signed))
    }

    /// Re-canonicalize a `conv`/`cast` result to the **target** type's declared width (#1544).
    ///
    /// [`convert`] decides by machine slot, so a conversion whose target shares the operand's slot —
    /// every sub-word one — returned the operand untouched. That was load-bearing on the assumption
    /// [`narrow_result`] documents: that a sub-word integer is always already canonical, because
    /// "the other producers hold it up". They do not agree for a *signed* sub-word type. A constant
    /// `int16` is materialized zero-extended (`0x0000D83D`); the same value loaded from memory is
    /// `i32.load16_s`, so it arrives sign-extended (`0xFFFFD83D`). Both are fine for `shr_s`/`div_s`,
    /// and the difference is invisible until something converts to the *unsigned* sibling — at which
    /// point the missing mask let `0xFFFFD83D` straight through and `int(uint16(p[0]))` answered
    /// 4294957117 for a value native nim reports as 55357.
    ///
    /// So narrow on the conversion itself rather than inferring it can be skipped: the target names
    /// the width and the signedness, which is exactly what canonical means, and it holds whichever
    /// producer the operand came from. Redundant when the operand was already canonical — one `and`
    /// or one `shl`/`shr_s` pair on a cold path, and the optimizer folds the common cases.
    ///
    /// `None` for floats, pointers, aggregates, `bool` and full-width integers: nothing there needs
    /// re-canonicalizing, and `arith_ty` rejects the non-integer targets outright.
    fn narrow_to_target(&mut self, v: Val, target: &Node) -> Val {
        let Ok((vt, signed, bits)) = self.arith_ty(target) else {
            return v;
        };
        let slot = if vt == ValType::I64 { 64 } else { 32 };
        if bits >= slot {
            return v;
        }
        self.narrow_result(v, bits, signed)
    }

    /// Wrap an integer result to the **declared width** its op node carries (#1488).
    ///
    /// hexer types the operation, not just its operands: `255'u8 + 1'u8` arrives as
    /// `(add (u 8) b (suf 1u "u8"))`. `arith_ty` maps `(u 8)` onto the `i32` machine slot that holds
    /// it, and before this the width was simply dropped — so the add wrapped at 32 bits and produced
    /// 256 where nim produces 0. Narrowing **here**, at the operation, is what makes the value
    /// correct wherever it goes next: hexer feeds these straight into a `conv` or a call argument
    /// far more often than it stores them in a sub-word local, so narrowing at the assignment
    /// instead would have missed the common shape entirely.
    ///
    /// This keeps every sub-word integer **canonical** — already truncated and correctly extended —
    /// which is the invariant the rest of the lowering needs: `div_u`/`rem_u`/`shr_u` are only right
    /// on a zero-extended operand, `div_s`/`shr_s` only on a sign-extended one, and comparisons only
    /// on both.
    ///
    /// **The producers do not make that inductive on their own** — this comment used to claim they
    /// did, and #1544 is what the claim cost. They disagree for a *signed* sub-word type: a constant
    /// `int16` is materialized zero-extended (`0x0000D83D`), while the same value loaded from memory
    /// is `i32.load16_s` and arrives sign-extended (`0xFFFFD83D`). Both satisfy the signed consumers,
    /// so the difference is invisible right up until something reads the value as unsigned. Anything
    /// that changes a sub-word value's signedness therefore has to re-canonicalize rather than assume
    /// — see [`narrow_to_target`], which is where `conv`/`cast` now does it. Keep that in mind before
    /// adding a consumer that relies on the extension it is handed.
    ///
    /// A no-op at full width — 32-bit and 64-bit ops are already wrapped by the machine op, which is
    /// exactly why they were the widths that looked correct.
    fn narrow_result(&mut self, v: Val, bits: u32, signed: bool) -> Val {
        let slot = if v.ty == ValType::I64 { 64 } else { 32 };
        if bits >= slot {
            return v;
        }
        let sh = (slot - bits) as i64;
        if signed {
            // No `extend8_s`/`extend16_s` in this IR: shift the sign bit up to the top and back down
            // arithmetically, which sign-extends whatever width `bits` is.
            let k = self.emit_const(v.ty, sh);
            let up = self.emit_bin_ids("shl", v.ty, v.id, k.id);
            let out = self.emit_bin_ids("shr_s", v.ty, up, k.id);
            Val { id: out, ty: v.ty }
        } else {
            let mask = self.emit_const(v.ty, ((1u128 << bits) - 1) as i64);
            let out = self.emit_bin_ids("and", v.ty, v.id, mask.id);
            Val { id: out, ty: v.ty }
        }
    }

    /// `v = <ty>.<op> l r` over raw value ids (the [`emit_bin`] shape without the [`Val`] wrappers).
    fn emit_bin_ids(&mut self, op: &str, ty: ValType, l: u32, r: u32) -> u32 {
        let id = self.fresh();
        self.cur_buf
            .push_str(&format!("  v{id} = {}.{op} v{l} v{r}\n", prefix(ty)));
        id
    }

    /// `(bitand|bitor|bitxor|shl|shr|ashr Type Expr Expr)` — bitwise/shift, same `(Type a b)` shape
    /// as [`arith`]. `shr` is logical for unsigned types, arithmetic for signed; `ashr` is always
    /// arithmetic.
    fn bitwise(&mut self, op: &str, e: &Node) -> Result<Val, LengError> {
        let a = e.args();
        if a.len() != 3 {
            return Err(LengError::Malformed(format!(
                "`{op}` needs Type and two operands"
            )));
        }
        let (ty, signed, bits) = self.arith_ty(&a[0])?;
        let l = self.expr_typed(&a[1], ty)?;
        let r = self.expr_typed(&a[2], ty)?;
        let name = match op {
            "bitand" => "and",
            "bitor" => "or",
            "bitxor" => "xor",
            "shl" => "shl",
            "shr" if signed => "shr_s",
            "shr" => "shr_u",
            "ashr" => "shr_s",
            _ => unreachable!(),
        };
        let v = self.emit_bin(name, ty, l, r);
        Ok(self.narrow_result(v, bits, signed))
    }

    /// `(eq|neq|lt|le Expr Expr)` — no explicit type (Leng grammar); infer from the left operand.
    /// Leng ints are signed. Result is `i32` (0/1).
    fn compare(&mut self, op: &str, e: &Node) -> Result<Val, LengError> {
        let a = e.args();
        if a.len() != 2 {
            return Err(LengError::Malformed(format!("`{op}` needs two operands")));
        }
        let l = self.expr(&a[0])?;
        let r = self.expr_typed(&a[1], l.ty)?;
        // Float compares use unsigned-free names (`lt`/`le`). Int compares are signed **unless** an
        // operand is unsigned-typed (a `(u N)` slot, or a syntactically-unsigned form): an unsigned
        // value with the high bit set (`>= 2^31` / `2^63`) must order above small values, which the
        // signed op gets backwards. `eq`/`ne` are signedness-agnostic (bit-equality).
        let unsigned =
            !is_float(l.ty) && (self.operand_unsigned(&a[0]) || self.operand_unsigned(&a[1]));
        let name = if is_float(l.ty) {
            match op {
                "eq" => "eq",
                "neq" => "ne",
                "lt" => "lt",
                "le" => "le",
                _ => unreachable!(),
            }
        } else {
            match op {
                "eq" => "eq",
                "neq" => "ne",
                "lt" if unsigned => "lt_u",
                "le" if unsigned => "le_u",
                "lt" => "lt_s",
                "le" => "le_s",
                _ => unreachable!(),
            }
        };
        let id = self.fresh();
        self.cur_buf.push_str(&format!(
            "  v{id} = {}.{name} v{} v{}\n",
            prefix(l.ty),
            l.id,
            r.id
        ));
        Ok(Val {
            id,
            ty: ValType::I32,
        })
    }

    /// Whether a comparison operand has an **unsigned** integer type — so [`compare`](Self::compare)
    /// picks `lt_u`/`le_u`. Nimony type-checks both operands to one type, so either being unsigned
    /// makes the compare unsigned. Recognized: an unsigned-typed slot (a `(u N)` param/var), a
    /// `u`-suffixed literal (`65535u`), or an explicitly-typed form (`conv`/arith/bitwise) whose
    /// carried type node is `(u N)`.
    fn operand_unsigned(&self, node: &Node) -> bool {
        if let Some(sym) = node.as_atom() {
            return self.unsigned.contains(sym) || self.t.unsigned_globals.contains(sym);
        }
        // An **lvalue** — a field, an element, a deref — carries its unsignedness in its declared
        // type, not in its syntax, so ask the type. This was the #1612 hole: `a.val < b.val` on a
        // `uint64` field is syntactically none of the cases below, fell through to `false`, and
        // lowered to `lt_s`. That is right for every value under `2^63` and wrong above it, so it
        // stayed invisible until nimsem compared a literal against `high(uint64)`.
        if matches!(node.tag(), Some("dot" | "at" | "pat" | "deref")) {
            return self.lvalue_type(node).is_some_and(|d| d.is_unsigned_int());
        }
        match node.tag() {
            // `(suf <lit> "u32")` — a suffixed unsigned literal.
            Some("suf") => node
                .args()
                .get(1)
                .and_then(|n| n.as_atom())
                .is_some_and(|s| s.contains('u')),
            // Forms that carry an explicit leading type node.
            Some(
                "conv" | "add" | "sub" | "mul" | "div" | "mod" | "bitand" | "bitor" | "bitxor"
                | "shl" | "shr" | "ashr" | "bitnot",
            ) => node.args().first().is_some_and(ty_is_unsigned),
            _ => false,
        }
    }

    /// `(call Callee Expr*)` — a direct call to a module proc, or an Temen `import` for a cross-module
    /// callee. `ret_hint` is the type the result is wanted as (from the enclosing `expr_typed`), or
    /// `None` in statement position (result discarded / void) — it fixes an **import**'s declared
    /// return type, so a `bool`-returning cross-module callee (`arcDec`) is `(…) -> (i32)`, not a
    /// mis-guessed `i64` the linker would reject against the real proc.
    fn call(&mut self, e: &Node, ret_hint: Option<ValType>) -> Result<Val, LengError> {
        let a = e.args();
        if a.is_empty() {
            return Err(LengError::Malformed("call needs a callee".into()));
        }
        // An **indirect call** through a function pointer (a `proctype` field/param/global, or a
        // `(cast <proctype> …)`) — the callee is a funcref value, not a named proc.
        if let Some((idx, sig)) = self.indirect_callee(&a[0])? {
            if sig.sret {
                return Err(LengError::Unsupported(
                    "aggregate-returning indirect call must be directly assigned to an aggregate destination".into(),
                ));
            }
            return self.emit_call_indirect(idx, &sig, &a[1..]);
        }
        let callee = a[0].as_atom().ok_or_else(|| {
            LengError::Unsupported("indirect call (callee is not a symbol)".into())
        })?;
        // An **aggregate-returning** callee — local, or a linker-pooled sibling's (via
        // `ext_sret_procs`) — reached here rather than through an aggregate destination (`call_sret`).
        // In statement position (`ret_hint` None) the result is discarded: materialize a throwaway
        // temp and let the callee write there (the `$` in `writeLine(stdout, $ x)`, a discarded string
        // builder). Used as a scalar value it is a type error. This must precede the cross-module
        // `call_import` dispatch below, which is blind to a sibling's sret and would otherwise emit a
        // mismatched non-sret call (the missing-`$sret`-arg bug this closes).
        if let Some(desc) = self.callee_sret(&a[0]) {
            if ret_hint.is_some() {
                return Err(LengError::Unsupported(format!(
                    "aggregate-returning call to `{callee}` used as a scalar value"
                )));
            }
            let addr = self.alloc_temp(self.t.sizeof(&desc));
            self.call_sret(e, addr)?;
            return Ok(Val {
                id: u32::MAX,
                ty: ValType::I32,
            });
        }
        // Cross-module callee (not defined in this module) → an Temen import.
        if !self.t.procs.contains_key(callee) {
            return self.call_import(callee, &a[1..], ret_hint);
        }
        let sig = self.t.procs.get(callee).expect("checked above");
        let index = sig.index;
        let ptys = sig.params.clone();
        let ret = sig.ret;
        let callee_needs_frame = sig.needs_frame;
        if a.len() - 1 != ptys.len() {
            return Err(LengError::Malformed(format!(
                "call to `{callee}`: {} args for {} params",
                a.len() - 1,
                ptys.len()
            )));
        }
        let mut argvals = Vec::new();
        // A frame-needing callee gets a fresh frame beyond ours: `sp_callee = sp + frame_size`.
        if callee_needs_frame {
            argvals.push(self.emit_callee_sp(callee)?);
        }
        for (arg, want) in a[1..].iter().zip(ptys) {
            argvals.push(self.call_arg(arg, want)?);
        }
        let arglist = argvals
            .iter()
            .map(|id| format!("v{id}"))
            .collect::<Vec<_>>()
            .join(", ");
        match ret {
            Some(ty) => {
                let id = self.fresh();
                self.cur_buf
                    .push_str(&format!("  v{id} = call {index} ({arglist})\n"));
                Ok(Val { id, ty })
            }
            None => {
                self.cur_buf
                    .push_str(&format!("  call {index} ({arglist})\n"));
                Ok(Val {
                    id: u32::MAX,
                    ty: ValType::I32,
                })
            }
        }
    }

    /// `(call P Expr*)` where `P` returns an aggregate by sret. Emits a void call passing `dest_addr`
    /// as `P`'s hidden `$sret` pointer, so the callee writes its result straight into the
    /// destination. Arg order matches `P`'s signature: `[$sp?] [dest_addr] [params…]`.
    fn call_sret(&mut self, e: &Node, dest_addr: u32) -> Result<(), LengError> {
        let a = e.args();
        // An **indirect** aggregate-returning call — through a `proctype` funcref (a field like
        // `Continuation.fn`, or a funcref global). The sret pointer rides as the first arg.
        if let Some((idx, sig)) = self.indirect_callee(&a[0])? {
            if !sig.sret {
                return Err(LengError::Unsupported(
                    "indirect call in aggregate position does not return an aggregate".into(),
                ));
            }
            return self.emit_call_indirect_sret(idx, &sig, &a[1..], dest_addr);
        }
        let callee = a[0]
            .as_atom()
            .ok_or_else(|| LengError::Unsupported("indirect aggregate-returning call".into()))?;
        // A cross-module aggregate-returning callee (e.g. `toOpenArray`) becomes an sret import.
        if !self.t.procs.contains_key(callee) {
            return self.call_import_sret(callee, &a[1..], dest_addr);
        }
        let sig = self.t.procs.get(callee).expect("checked above");
        if sig.sret.is_none() {
            return Err(LengError::Unsupported(format!(
                "`{callee}` does not return an aggregate, but is used in aggregate position"
            )));
        }
        let index = sig.index;
        let ptys = sig.params.clone();
        let callee_needs_frame = sig.needs_frame;
        if a.len() - 1 != ptys.len() {
            return Err(LengError::Malformed(format!(
                "call to `{callee}`: {} args for {} params",
                a.len() - 1,
                ptys.len()
            )));
        }
        let mut argvals = Vec::new();
        if callee_needs_frame {
            if !self.has_sp {
                return Err(LengError::Unsupported(format!(
                    "frameless proc calls frame-needing `{callee}` (no stack pointer to hand down)"
                )));
            }
            let sp = self.cur[0];
            let fs = self.emit_const(ValType::I64, self.frame_size as i64);
            let spid = self.fresh();
            self.cur_buf
                .push_str(&format!("  v{spid} = i64.add v{sp} v{}\n", fs.id));
            argvals.push(spid);
        }
        argvals.push(dest_addr); // the `$sret` destination pointer
        for (arg, want) in a[1..].iter().zip(ptys) {
            argvals.push(self.call_arg(arg, want)?);
        }
        let arglist = argvals
            .iter()
            .map(|id| format!("v{id}"))
            .collect::<Vec<_>>()
            .join(", ");
        self.cur_buf
            .push_str(&format!("  call {index} ({arglist})\n"));
        Ok(())
    }

    /// If `a0` is a **funcref callee** — a `(cast <proctype> …)` or a `proctype`-typed value (a
    /// field/param/local/global holding a function pointer) — resolve it to `(idx value, signature)`
    /// for an indirect call; else `None` (a direct/import call). The index is the `i32` funcref:
    /// loaded from a scalar SSA binding, from memory (`i32.load`), or evaluated from the cast source.
    fn indirect_callee(&mut self, a0: &Node) -> Result<Option<(u32, FnPtrSig)>, LengError> {
        if a0.tag() == Some("cast") {
            let ca = a0.args();
            // A cast whose target is a funcref — an inline `(proctype …)` or a named proctype
            // (nimony's RTTI method-slot cast). The source is the funcref value: a `proctype`
            // field/slot is already an `i32` index; an opaque `(ptr void)` method slot is an `i64`
            // that narrows to the `i32` table index.
            if ca.len() >= 2 {
                if let Ok(TyDesc::FnPtr(sig)) = self.t.tydesc(&ca[0]) {
                    let v = self.expr(&ca[1])?;
                    let idx = self.convert(v, ValType::I32, false);
                    return Ok(Some((idx.id, *sig)));
                }
            }
        }
        let sig = match self.lvalue_type(a0) {
            Some(TyDesc::FnPtr(s)) => *s,
            _ => return Ok(None),
        };
        let id = match a0.as_atom() {
            // A scalar funcref param/local is an SSA value; a funcref global/field lives in memory.
            Some(name) if self.lookup(name).is_some() => self.lookup(name).unwrap().id,
            _ => self.load_lvalue(a0)?.id,
        };
        Ok(Some((id, sig)))
    }

    /// Emit a scalar/void **`call.dyn`** through funcref `idx` with signature `sig` and the given
    /// Leng argument nodes. Args are lowered exactly as a direct call's (aggregates by-address).
    fn emit_call_indirect(
        &mut self,
        idx: u32,
        sig: &FnPtrSig,
        args: &[Node],
    ) -> Result<Val, LengError> {
        if args.len() != sig.params.len() {
            return Err(LengError::Malformed(format!(
                "indirect call: {} args for {} params",
                args.len(),
                sig.params.len()
            )));
        }
        // Funcref ABI: every funcref target carries a leading `$sp`, so the indirect call passes
        // `sp + frame_size` as arg 0 and the call.dyn signature gains a leading `i64`.
        let sp = self.emit_indirect_sp()?;
        let mut argvals = vec![sp];
        for (arg, want) in args.iter().zip(&sig.params) {
            argvals.push(self.call_arg(arg, *want)?);
        }
        let head = self.indirect_head(idx, sig);
        let arglist = argvals
            .iter()
            .map(|id| format!("v{id}"))
            .collect::<Vec<_>>()
            .join(", ");
        match sig.results.first() {
            Some(rt) => {
                let id = self.fresh();
                self.cur_buf
                    .push_str(&format!("  v{id} = {head} ({arglist})\n"));
                Ok(Val { id, ty: *rt })
            }
            None => {
                self.cur_buf.push_str(&format!("  {head} ({arglist})\n"));
                Ok(Val {
                    id: u32::MAX,
                    ty: ValType::I32,
                })
            }
        }
    }

    /// The head of an indirect call through funcref `idx` of type `sig`: `call.dyn <type> v<idx>`.
    fn indirect_head(&self, idx: u32, sig: &FnPtrSig) -> String {
        let plist = std::iter::once("i64")
            .chain(sig.params.iter().map(|t| prefix(*t)))
            .collect::<Vec<_>>()
            .join(", ");
        let rlist = sig
            .results
            .iter()
            .map(|t| prefix(*t))
            .collect::<Vec<_>>()
            .join(", ");
        format!("call.dyn ({plist}) -> ({rlist}) v{idx}")
    }

    /// Emit an aggregate-returning **`call.dyn`** through funcref `idx`: the `sret` pointer
    /// `dest_addr` rides as the first arg (matching `sig.params[0]`, the lowered sret slot), then the
    /// Leng args. `sig.params[1..]` are the visible param types.
    fn emit_call_indirect_sret(
        &mut self,
        idx: u32,
        sig: &FnPtrSig,
        args: &[Node],
        dest_addr: u32,
    ) -> Result<(), LengError> {
        let visible = &sig.params[1..]; // params[0] is the sret pointer
        if args.len() != visible.len() {
            return Err(LengError::Malformed(format!(
                "indirect sret call: {} args for {} params",
                args.len(),
                visible.len()
            )));
        }
        // Funcref ABI: prepend `$sp` (slot order `[$sp] [$sret] [visible]`), matching the frame-needing
        // sret target's signature and the leading `i64` added to the call.dyn type.
        let sp = self.emit_indirect_sp()?;
        let mut argvals = vec![sp, dest_addr];
        for (arg, want) in args.iter().zip(visible) {
            argvals.push(self.call_arg(arg, *want)?);
        }
        let head = self.indirect_head(idx, sig);
        let arglist = argvals
            .iter()
            .map(|id| format!("v{id}"))
            .collect::<Vec<_>>()
            .join(", ");
        self.cur_buf.push_str(&format!("  {head} ({arglist})\n"));
        Ok(())
    }

    /// Allocate `size` bytes of aggregate-rvalue scratch (`sp + temp_next`) and bump the pointer, a
    /// [`frame_slot`] at a time, as [`Translator::agg_temp_bytes`] reserved them.
    fn alloc_temp(&mut self, size: u64) -> u32 {
        let off = self.temp_next;
        self.temp_next += frame_slot(size);
        let sp = self.cur[0];
        self.add_const_off(sp, off)
    }

    /// If `node` is an **aggregate rvalue** — `(oconstr T …)`/`(aconstr T …)` with an aggregate `T` —
    /// construct it into a fresh temp slot and return `(temp address, desc)`; else `None`. This is how
    /// an aggregate literal reaches *argument* position (aggregates are passed by-address), e.g.
    /// `(call &.0. s (oconstr string …))`.
    fn agg_rvalue_temp(&mut self, node: &Node) -> Result<Option<(u32, TyDesc)>, LengError> {
        // An **aggregate-returning call** in argument position — `f($ x)`, `writeLine(stdout, $ n)`.
        // The callee returns by sret, so materialize a result temp and let it write there, then pass
        // the temp's address (aggregates go by-address). `call_sret` handles the local and the
        // cross-module (`call_import_sret`) callee alike; `callee_sret` knows the return type from the
        // local proc table or the pooled `ext_sret_procs`.
        if is_call_tag(node.tag()) {
            if let Some(desc) = node.args().first().and_then(|c| self.callee_sret(c)) {
                let addr = self.alloc_temp(self.t.sizeof(&desc));
                self.call_sret(node, addr)?;
                return Ok(Some((addr, desc)));
            }
            return Ok(None);
        }
        if !matches!(node.tag(), Some("oconstr") | Some("aconstr")) {
            return Ok(None);
        }
        let tnode = node
            .args()
            .first()
            .ok_or_else(|| LengError::Malformed("constructor needs a type".into()))?;
        let desc = self.t.tydesc(tnode)?;
        if !matches!(desc, TyDesc::Agg(_)) {
            return Ok(None);
        }
        let addr = self.alloc_temp(self.t.sizeof(&desc));
        self.assign_aggregate(addr, &desc, node)?;
        Ok(Some((addr, desc)))
    }

    /// The aggregate a call to `name` returns by sret, if any — from the local proc table (a proc
    /// defined in this module) or the linker-pooled [`ext_sret_procs`](Translator::ext_sret_procs) (a
    /// sibling module's proc, under its stem-suffixed name). `None` for a scalar/void callee.
    fn callee_sret(&self, name: &Node) -> Option<TyDesc> {
        let n = name.as_atom()?;
        self.t
            .ext_sret_procs
            .get(n)
            .cloned()
            .or_else(|| self.t.procs.get(n).and_then(|s| s.sret.clone()))
    }

    /// Copy a **by-value aggregate lvalue** argument (e.g. `(deref ptr)` or a local struct passed
    /// to `(param :x . T)`) into a fresh caller scratch slot (`mem.copy`) so the callee receives
    /// an independent copy rather than an aliasing pointer into caller storage (#3063). Matches
    /// the scratch reservation in [`Translator::agg_temp_bytes_at`].
    fn agg_lvalue_temp(&mut self, arg: &Node) -> Result<Option<u32>, LengError> {
        let Some(desc @ TyDesc::Agg(_)) = self.lvalue_type(arg) else {
            return Ok(None);
        };
        let (src, _) = self.lvalue_addr(arg)?;
        let sz = self.t.sizeof(&desc);
        let dst = self.alloc_temp(sz);
        if sz > 0 {
            let len = self.emit_const(ValType::I64, sz as i64);
            self.used_memory = true;
            self.cur_buf
                .push_str(&format!("  mem.copy v{dst} v{src} v{}\n", len.id));
        }
        Ok(Some(dst))
    }

    /// One call argument → its Temen value id. An **aggregate** argument is passed by address to a
    /// private caller-side temp: an aggregate *rvalue* (`(oconstr …)`) is constructed there, an
    /// aggregate *lvalue* is copied there so it never aliases caller storage (#3063); a scalar is
    /// evaluated and coerced to the param type.
    fn call_arg(&mut self, arg: &Node, want: ValType) -> Result<u32, LengError> {
        if let Some((addr, _)) = self.agg_rvalue_temp(arg)? {
            return Ok(addr);
        }
        if let Some(addr) = self.agg_lvalue_temp(arg)? {
            return Ok(addr);
        }
        Ok(self.expr_typed(arg, want)?.id)
    }

    /// The `$sp` a frame-needing callee receives: `sp + frame_size` — the top of *this* proc's own
    /// frame, giving the callee fresh space beyond ours. A frameless caller has no `$sp` to hand
    /// down, so calling a frame-needing proc from one fails closed.
    fn emit_callee_sp(&mut self, callee: &str) -> Result<u32, LengError> {
        if !self.has_sp {
            return Err(LengError::Unsupported(format!(
                "frameless proc calls frame-needing `{callee}` (no stack pointer to hand down)"
            )));
        }
        let sp = self.cur[0];
        let fs = self.emit_const(ValType::I64, self.frame_size as i64);
        let spid = self.fresh();
        self.cur_buf
            .push_str(&format!("  v{spid} = i64.add v{sp} v{}\n", fs.id));
        Ok(spid)
    }

    /// The `$sp` an **indirect call** hands its funcref callee: `sp + frame_size`, the top of this
    /// proc's own frame — identical to [`emit_callee_sp`], but a funcref target's name isn't known at
    /// the call site (the callee is a computed index). A proc that makes an indirect call is forced
    /// frame-needing ([`proc_needs_frame`] via [`body_has_indirect_call`]), so `has_sp` holds here.
    fn emit_indirect_sp(&mut self) -> Result<u32, LengError> {
        if !self.has_sp {
            return Err(LengError::Unsupported(
                "frameless proc makes an indirect call (no stack pointer to hand down)".into(),
            ));
        }
        let sp = self.cur[0];
        let fs = self.emit_const(ValType::I64, self.frame_size as i64);
        let spid = self.fresh();
        self.cur_buf
            .push_str(&format!("  v{spid} = i64.add v{sp} v{}\n", fs.id));
        Ok(spid)
    }

    /// Marshal one argument of a **cross-module (import) call**, shared by [`call_import`] and its
    /// sret twin [`call_import_sret`]. Returns the `(value id, type)` to pass.
    ///
    /// Aggregates go by address to a private caller temp — an aggregate **rvalue** (an
    /// `(oconstr …)`/`(aconstr …)` literal, e.g. a `string` argument) is built into a temp, and an
    /// aggregate **lvalue** is copied into a temp so it never aliases caller storage (#3063). A
    /// scalar goes by value, coerced to the callee's declared param type when the linker pooled
    /// one (`want`, from [`ext_proc_params`]) — so a narrow value passed to a wider param is
    /// widened, and a wide one passed to a narrow param is truncated, at the call site. Without that
    /// the import's signature is inferred from the *arg* types and the mismatch only surfaces
    /// post-link as a verify `TypeMismatch` (#1400/#1404).
    ///
    /// This exists as one function because it previously existed as two. #1400 added the `want`
    /// coercion to the non-sret loop and left the sret copy untouched, so every cross-module call to
    /// an **aggregate-returning** proc still inferred its signature from the call site. `std/macros`
    /// and `std/nifply` both failed to verify on exactly that (#1498): `nifreader.openFromBuffer`
    /// calls `vfs.initBlob`, whose defaulted `cleanup: proc {.nimcall.}` is an `i32` funcref, and
    /// hexer expands the default to a bare `(nil)` — lowered as a pointer-width `i64` null with
    /// nothing to narrow it. Two copies of a rule means one of them is a latent bug.
    fn marshal_import_arg(
        &mut self,
        arg: &Node,
        want: Option<ValType>,
    ) -> Result<(u32, ValType), LengError> {
        if let Some((addr, _)) = self.agg_rvalue_temp(arg)? {
            return Ok((addr, ValType::I64));
        }
        if let Some(addr) = self.agg_lvalue_temp(arg)? {
            return Ok((addr, ValType::I64));
        }
        let v = match want {
            Some(w) => self.expr_typed(arg, w)?,
            None => self.expr(arg)?,
        };
        Ok((v.id, v.ty))
    }

    /// Lower a cross-module call to a declared Temen `import` + `call.import`. Param types come from
    /// the args; the return arity from the call position (a stmt-call is treated as void). The
    /// runtime binds the import by name at instantiation — the frontend only makes it well-typed.
    ///
    /// A callee the linker pooled as **frame-needing** ([`ext_frame_procs`](Translator::ext_frame_procs))
    /// has a hidden leading `$sp` param the args don't mention; we prepend `sp + frame_size` so the
    /// import's signature and operands match the resolved proc — the cross-module twin of the
    /// direct-call frame handoff.
    fn call_import(
        &mut self,
        name: &str,
        args: &[Node],
        ret: Option<ValType>,
    ) -> Result<Val, LengError> {
        let mut argvals = Vec::new();
        let mut argtys = Vec::new();
        if self.t.ext_frame_procs.contains(name) {
            argvals.push(self.emit_callee_sp(name)?);
            argtys.push(ValType::I64);
        }
        // A **variadic import** (`c_snprintf`, `{.varargs.}`): the fixed params pass normally; the
        // trailing variadic args are marshalled into a data-stack buffer and replaced by one pointer,
        // so the import has a stable `fixed + 1` signature no matter how many variadic args a given
        // call site passes (DESIGN §"Varargs → clang-wasm-style"). A non-variadic callee keeps every
        // arg fixed (`fixed_end == args.len()`, no buffer).
        let varargs_fixed = self.t.varargs_imports.get(name).copied();
        let fixed_end = varargs_fixed.map_or(args.len(), |f| f.min(args.len()));
        // The callee's declared param types, when the linker pooled them ([`ext_proc_params`]). A
        // scalar arg is coerced to its param type (`want`), so a narrow value passed to a wider param
        // is widened at the call site — mirroring the local [`call_arg`] path, which passes the
        // callee's `params` to [`expr_typed`]. Without this the import signature is derived from the
        // arg types and a width mismatch surfaces only post-link as a verify `TypeMismatch` (#1400).
        // Cloned up front so the per-arg `expr_typed` can borrow `self` mutably.
        let param_tys = self.t.ext_proc_params.get(name).cloned();
        for (i, arg) in args[..fixed_end].iter().enumerate() {
            let want = param_tys.as_ref().and_then(|p| p.get(i)).copied();
            let (id, ty) = self.marshal_import_arg(arg, want)?;
            argvals.push(id);
            argtys.push(ty);
        }
        if varargs_fixed.is_some() {
            // Marshal the variadic tail into consecutive 8-byte slots of a fresh data-stack buffer
            // (reserved by `agg_temp_bytes`). Each arg takes one slot under C's default argument
            // promotions: an integer/pointer widened to `i64`, a float promoted to `f64` — storing the
            // value's *bits* (a float is never truncated). The buffer's base pointer is the single
            // va-list argument the import receives. Zero variadic args → a zero-size buffer whose
            // pointer is never dereferenced, still passed so every call site agrees on the arity.
            let variadic = &args[fixed_end..];
            let buf = self.alloc_temp((variadic.len() as u64) * 8);
            for (i, arg) in variadic.iter().enumerate() {
                let u = self.operand_unsigned(arg);
                let v = self.expr(arg)?;
                let (sty, sval) = match v.ty {
                    ValType::F32 | ValType::F64 => {
                        (ValType::F64, self.convert(v, ValType::F64, false))
                    }
                    _ => (ValType::I64, self.convert(v, ValType::I64, u)),
                };
                let slot = self.add_const_off(buf, (i * 8) as u64);
                self.cur_buf
                    .push_str(&format!("  {}.store v{slot} v{}\n", prefix(sty), sval.id));
            }
            self.used_memory = true;
            argvals.push(buf);
            argtys.push(ValType::I64);
        }
        // The import's declared **return** type. For a callee the linker pooled ([`ext_proc_rets`]),
        // use its *real* return — the resolved proc's actual signature — not the call site's expected
        // type: the linker binds the import to that proc by name and never reconciles the return
        // width, so declaring a wider return than the callee has left a narrow result in a wide slot
        // (#1404). The result is then converted to the caller's expected type below, exactly as the
        // local call path produces `sig.ret` and lets `expr_typed` coerce it. A non-pooled callee (a
        // libc import) keeps call-site typing (`ret`).
        let real_ret = self.t.ext_proc_rets.get(name).copied();
        let decl_ret = real_ret.unwrap_or(ret);
        let slot = self.t.register_import(name, &argtys, decl_ret)?;
        let arglist = argvals
            .iter()
            .map(|id| format!("v{id}"))
            .collect::<Vec<_>>()
            .join(", ");
        match decl_ret {
            Some(rty) => {
                let id = self.fresh();
                self.cur_buf
                    .push_str(&format!("  v{id} = call.import {slot} ({arglist})\n"));
                let v = Val { id, ty: rty };
                // Coerce the callee's real return to the call site's expected type (a `bool`→`i32`
                // result used in an `i64` context, say). A statement-position call (`ret` None)
                // leaves the produced value unused.
                match ret {
                    Some(want) if want != rty => Ok(self.convert(v, want, false)),
                    _ => Ok(v),
                }
            }
            None => {
                self.cur_buf
                    .push_str(&format!("  call.import {slot} ({arglist})\n"));
                Ok(Val {
                    id: u32::MAX,
                    ty: ValType::I32,
                })
            }
        }
    }

    /// An aggregate-returning cross-module call (e.g. `toOpenArray`): the import takes a leading
    /// `$sret` pointer (`dest_addr`) and returns void, so the runtime writes the aggregate straight
    /// into the destination. Aggregate args pass by address, scalars by value.
    fn call_import_sret(
        &mut self,
        name: &str,
        args: &[Node],
        dest_addr: u32,
    ) -> Result<(), LengError> {
        // Slot order for a frame-needing sret callee is `[$sp] [$sret] [params]` (proc_body): a proc
        // pooled as frame-needing ([`ext_frame_procs`]) gets `sp + frame_size` prepended **before** the
        // sret pointer, exactly as `call_import` prepends it for a non-sret frame-needing callee.
        // Without this a cross-module callee that is *both* sret and frame-needing (`$`(int)→string
        // building its result in a frame) is called with the `$sret` but no `$sp` — an arity mismatch.
        let mut argvals = Vec::new();
        let mut argtys = Vec::new();
        if self.t.ext_frame_procs.contains(name) {
            argvals.push(self.emit_callee_sp(name)?);
            argtys.push(ValType::I64);
        }
        argvals.push(dest_addr);
        argtys.push(ValType::I64); // the sret pointer
                                   // The callee's declared param types index the **source** args — `$sp`/`$sret` are prepended
                                   // above and are not among them — so `args[i]` pairs with `param_tys[i]` directly.
        let param_tys = self.t.ext_proc_params.get(name).cloned();
        for (i, arg) in args.iter().enumerate() {
            let want = param_tys.as_ref().and_then(|p| p.get(i)).copied();
            let (id, ty) = self.marshal_import_arg(arg, want)?;
            argvals.push(id);
            argtys.push(ty);
        }
        let slot = self.t.register_import(name, &argtys, None)?; // void: writes via the sret pointer
        let arglist = argvals
            .iter()
            .map(|id| format!("v{id}"))
            .collect::<Vec<_>>()
            .join(", ");
        self.cur_buf
            .push_str(&format!("  call.import {slot} ({arglist})\n"));
        Ok(())
    }

    fn emit_const(&mut self, ty: ValType, n: i64) -> Val {
        let id = self.fresh();
        self.cur_buf
            .push_str(&format!("  v{id} = {}.const {n}\n", prefix(ty)));
        Val { id, ty }
    }

    /// Emit a relational compare `v = <ty>.<op> l r` (result an `i32` bool). Used by the case
    /// comparison-chain fallback; `op` ∈ {`eq`, `le_s`, …}.
    /// The slot reserved for short-circuit nesting level `depth` (see [`max_and_or_depth`]).
    fn sc_slot(&self, depth: usize) -> Option<usize> {
        let want = format!("$sc{depth}");
        self.slots.iter().position(|(n, _)| *n == want)
    }

    /// Normalize a condition to a canonical i32 0/1. Leng bools already are one; an `i64`-slotted
    /// operand (a pointer-typed truth test) becomes `!= 0` so `br_if` and the fold see 0/1.
    fn as_bool(&mut self, v: Val) -> Val {
        if v.ty == ValType::I32 {
            return v;
        }
        let z = self.emit_const(v.ty, 0);
        let id = self.emit_rel("ne", v.ty, v.id, z.id);
        Val {
            id,
            ty: ValType::I32,
        }
    }

    fn emit_rel(&mut self, op: &str, ty: ValType, l: u32, r: u32) -> u32 {
        let id = self.fresh();
        self.cur_buf
            .push_str(&format!("  v{id} = {}.{op} v{l} v{r}\n", prefix(ty)));
        id
    }

    /// Emit an `i32` combine `v = i32.<op> l r` (`or`/`and`) of two bool conditions (each 0/1).
    fn emit_i32bin(&mut self, op: &str, l: u32, r: u32) -> u32 {
        let id = self.fresh();
        self.cur_buf
            .push_str(&format!("  v{id} = i32.{op} v{l} v{r}\n"));
        id
    }

    /// The address of this unit's own data at `off` (a global, a C string literal): a fixed absolute
    /// offset in a runnable module, or a relocatable `data.self <off>` in a link unit, which the
    /// linker rewrites on placement. Touching the window, so it forces the `memory` declaration.
    fn emit_own_data(&mut self, off: u64) -> u32 {
        self.used_memory = true;
        if !self.t.link_mode {
            return self.emit_const(ValType::I64, off as i64).id;
        }
        let id = self.fresh();
        self.cur_buf
            .push_str(&format!("  v{id} = data.self {off}\n"));
        id
    }

    /// A relocatable address of a **cross-module data symbol** (`data.sym`) — a `gvar` defined and
    /// exported by another unit. `link` binds it to that unit's `data_export`; an unresolved name is
    /// a fail-closed link error.
    fn emit_data_sym(&mut self, name: &str, addend: i64) -> u32 {
        let id = self.fresh();
        self.used_memory = true;
        self.cur_buf.push_str(&format!(
            "  v{id} = data.sym \"{}\" {addend}\n",
            escape_str(name)
        ));
        id
    }

    /// Whether `name` is a function-local (an SSA slot or a frame slot) — as opposed to a module
    /// global, a const, or a cross-module data symbol.
    fn is_local(&self, name: &str) -> bool {
        self.slot_of.contains_key(name) || self.mem.contains_key(name)
    }

    /// A float constant (`{:?}` round-trips through temen-text's `parse_float`). Gated on `float`: the
    /// `{f:?}` decimal formatter is `core::num::flt2dec` (dragon4, u128/vector), which `temen-llvm`
    /// doesn't lower yet — a guest build (`float` off) has no `emit_fconst` caller, so this and its
    /// formatter are pruned (W5 §3e).
    #[cfg(feature = "float")]
    fn emit_fconst(&mut self, ty: ValType, f: f64) -> Val {
        let id = self.fresh();
        self.cur_buf
            .push_str(&format!("  v{id} = {}.const {f:?}\n", prefix(ty)));
        Val { id, ty }
    }

    fn emit_bin(&mut self, op: &str, ty: ValType, l: Val, r: Val) -> Val {
        let id = self.fresh();
        self.cur_buf.push_str(&format!(
            "  v{id} = {}.{op} v{} v{}\n",
            prefix(ty),
            l.id,
            r.id
        ));
        Val { id, ty }
    }

    /// Scalar numeric conversion: integer widths, int↔float (signed trunc/convert), and f32↔f64.
    ///
    /// `src_unsigned` is the **source**'s signedness, and matters for exactly one pair — widening
    /// `i32` → `i64`, where it picks zero- over sign-extension (#1472). Narrowing and the float
    /// conversions are signedness-free, so the call sites that only ever narrow, or that coerce a
    /// value their producer already widened correctly, pass `false`. Callers with the source
    /// *expression* in hand (`conv`/`cast`, `expr_typed`, varargs marshalling) pass
    /// [`operand_unsigned`](Self::operand_unsigned) — the same predicate `compare` uses to choose
    /// `lt_u`/`le_u`, for the same underlying reason.
    fn convert(&mut self, v: Val, to: ValType, src_unsigned: bool) -> Val {
        use ValType::{F32, F64, I32, I64};
        if v.ty == to {
            return v;
        }
        let id = self.fresh();
        let insn = match (v.ty, to) {
            // **Widening is the one case signedness decides** (#1472). A `(u 32)` with bit 31 set is
            // `>= 2^31`; sign-extending it into 64 bits turns it negative, and every later operation
            // inherits that. `src_unsigned` comes from [`operand_unsigned`] — the same predicate
            // comparisons already use to pick `lt_u`/`le_u`, for the same reason.
            (I32, I64) if src_unsigned => format!("i64.extend_i32_u v{}", v.id),
            (I32, I64) => format!("i64.extend_i32_s v{}", v.id),
            (I64, I32) => format!("i32.wrap_i64 v{}", v.id),
            // int → float (value-preserving, signed).
            (I32, F32) => format!("f32.convert_i32_s v{}", v.id),
            (I32, F64) => format!("f64.convert_i32_s v{}", v.id),
            (I64, F32) => format!("f32.convert_i64_s v{}", v.id),
            (I64, F64) => format!("f64.convert_i64_s v{}", v.id),
            // float → int (truncate toward zero, signed — matches Nim `int(x)`).
            (F32, I32) => format!("i32.trunc_f32_s v{}", v.id),
            (F32, I64) => format!("i64.trunc_f32_s v{}", v.id),
            (F64, I32) => format!("i32.trunc_f64_s v{}", v.id),
            (F64, I64) => format!("i64.trunc_f64_s v{}", v.id),
            // float ↔ float.
            (F32, F64) => format!("f64.promote_f32 v{}", v.id),
            (F64, F32) => format!("f32.demote_f64 v{}", v.id),
            _ => format!("i64.extend_i32_s v{}", v.id), // unreachable in this subset
        };
        self.cur_buf.push_str(&format!("  v{id} = {insn}\n"));
        Val { id, ty: to }
    }
}

// ---------------------------------------------------------------------------
// Pre-scan + type/atom helpers.
// ---------------------------------------------------------------------------

/// Temen value type of a Leng type: pointers (`ptr`/`aptr`) and named aggregates (held by address)
/// are `i64`; floats are `f32`/`f64`; else an integer scalar.
fn val_ty(node: &Node) -> Result<ValType, LengError> {
    match node.tag() {
        Some("ptr") | Some("aptr") => Ok(ValType::I64),
        Some("f") => float_ty(node),
        Some(_) => int_ty(node),
        None => match node.as_atom() {
            Some(_) => Ok(ValType::I64),
            None => Err(LengError::Malformed("expected a type".into())),
        },
    }
}

/// `(f N)` → `f32` (N ≤ 32) or `f64`.
fn float_ty(node: &Node) -> Result<ValType, LengError> {
    let bits = node
        .args()
        .first()
        .and_then(|n| n.as_atom())
        .ok_or_else(|| LengError::Malformed("`f` type needs a bit width".into()))?;
    Ok(if int_bits(bits)? <= 32 {
        ValType::F32
    } else {
        ValType::F64
    })
}

fn is_float(t: ValType) -> bool {
    matches!(t, ValType::F32 | ValType::F64)
}

/// True if `body` contains a `(call callee …)` to a proc that itself needs a frame — so this proc
/// must own an `$sp` to hand down. Used to propagate framing transitively across the call graph.
fn body_calls_framed(node: &Node, procs: &HashMap<String, Sig>, ext: &HashSet<String>) -> bool {
    if is_call_tag(node.tag()) {
        if let Some(callee) = node.args().first().and_then(|n| n.as_atom()) {
            // A **local** frame-needing callee (bare `foo.0.`) or a **cross-module** one (`foo.0.<stem>`
            // the linker pooled as frame-needing) both force this proc to own an `$sp` to hand down.
            if procs.get(callee).is_some_and(|s| s.needs_frame) || ext.contains(callee) {
                return true;
            }
        }
    }
    matches!(node, Node::List(items) if items.iter().any(|c| body_calls_framed(c, procs, ext)))
}

/// Collect every direct **call callee** name in a proc body (bare `foo.0.` for a local proc,
/// `foo.0.<stem>` for a cross-module one). Feeds the linker's whole-program frame fixpoint.
fn collect_calls(node: &Node, out: &mut HashSet<String>) {
    if is_call_tag(node.tag()) {
        if let Some(callee) = node.args().first().and_then(|n| n.as_atom()) {
            out.insert(callee.to_string());
        }
    }
    if let Node::List(items) = node {
        for c in items {
            collect_calls(c, out);
        }
    }
}

/// Collect proc names taken as a **funcref** — a proc-name atom (in `procs`) that appears anywhere
/// except a `call`'s head position (a direct call *to* it). A call argument, a `gvar`/field
/// initializer, an `(addr …)` operand, etc. — all funcref uses that lower to `ref.func`. The head of
/// a *direct* call is skipped (not a funcref of the proc); a computed/indirect head (a non-atom) is
/// recursed into. See [`Translator::funcref_targets`].
/// Peel `(cast T x)` wrappers, returning the innermost non-`cast` node. A const materializer treats a
/// cast to a pointer type as transparent — a vtable stores its method entries and display-info pointer
/// as `(cast (ptr void) proc)` / `(cast (ptr u32) Type.dy)` (#979).
fn peel_cast(n: &Node) -> &Node {
    let mut cur = n;
    while cur.tag() == Some("cast") {
        // `(cast T x)` — the value is the second arg.
        match cur.args().get(1) {
            Some(inner) => cur = inner,
            None => break,
        }
    }
    cur
}

/// Peel `(conv T x)` wrappers around an expression, matching [`FuncGen::assign_aggregate`].
fn peel_conv(mut n: &Node) -> &Node {
    while n.tag() == Some("conv") {
        match n.args().get(1) {
            Some(inner) => n = inner,
            None => break,
        }
    }
    n
}

/// Extract the root symbol of an lvalue if it is a direct local/global access (`x`, `x.f`, `x[i]`,
/// `(baseobj ... x)`). Returns `None` when the lvalue writes through a pointer (`deref`, `pat`) or
/// an arbitrary expression — in which case any memory read in the RHS could alias it.
fn lvalue_root_sym(mut n: &Node) -> Option<&str> {
    loop {
        if let Some(atom) = n.as_atom() {
            return Some(atom);
        }
        match n.tag() {
            Some("dot" | "at") => n = n.args().first()?,
            Some("baseobj") => n = n.args().get(2)?,
            _ => return None,
        }
    }
}

/// True if `expr` may read memory that aliases the destination lvalue (`lhs_root = Some(sym)` for a
/// direct local/global lvalue, or `None` for a pointer dereference / `$sret`).
fn expr_may_alias_dest(expr: &Node, lhs_root: Option<&str>) -> bool {
    if let Some(atom) = expr.as_atom() {
        return match lhs_root {
            Some(root) => atom == root,
            None => false,
        };
    }
    match expr.tag() {
        Some("deref" | "pat" | "call" | "instr" | "calli") => return true,
        Some("dot" | "at") if lhs_root.is_none() => return true,
        _ => {}
    }
    if let Node::List(items) = expr {
        let tag = expr.tag();
        for (i, c) in items.iter().enumerate().skip(1) {
            if matches!(tag, Some("kv" | "oconstr" | "aconstr" | "conv" | "cast")) && i == 1 {
                continue;
            }
            if tag == Some("dot") && i == 2 {
                continue;
            }
            if expr_may_alias_dest(c, lhs_root) {
                return true;
            }
        }
    }
    false
}

/// True when assigning/returning aggregate constructor `rhs` into `lhs` (`None` for `$sret`) must
/// construct into a scratch temporary and `mem.copy` over the destination so earlier field stores
/// cannot clobber values read by later elements (`#3009`, e.g. `x = T(a: x.b, b: x.a)`).
fn agg_ctor_needs_scratch(lhs: Option<&Node>, rhs: &Node) -> bool {
    let ctor = peel_conv(rhs);
    if !matches!(ctor.tag(), Some("oconstr") | Some("aconstr")) {
        return false;
    }
    let lhs_root = lhs.and_then(lvalue_root_sym);
    let elems = &ctor.args()[1..];
    for (idx, elem) in elems.iter().enumerate() {
        let val = if ctor.tag() == Some("oconstr") && elem.tag() == Some("kv") {
            match elem.args().get(1) {
                Some(v) => v,
                None => continue,
            }
        } else {
            elem
        };
        if idx > 0 {
            if expr_may_alias_dest(val, lhs_root) {
                return true;
            }
        } else if matches!(peel_conv(val).tag(), Some("oconstr" | "aconstr"))
            && expr_may_alias_dest(val, lhs_root)
        {
            return true;
        }
    }
    false
}

fn collect_funcref_targets(node: &Node, procs: &HashSet<String>, out: &mut HashSet<String>) {
    if is_call_tag(node.tag()) {
        let args = node.args();
        // The head: recurse *unless* it is a bare proc-name atom (a direct call, not a funcref use).
        // `map_or` not `is_none_or` — temen-leng compiles under the rustc 1.81 W5 guest toolchain floor.
        #[allow(clippy::unnecessary_map_or)]
        if let Some(head) = args.first() {
            if head.as_atom().map_or(true, |a| !procs.contains(a)) {
                collect_funcref_targets(head, procs, out);
            }
        }
        for arg in args.iter().skip(1) {
            collect_funcref_targets(arg, procs, out);
        }
        return;
    }
    if let Some(a) = node.as_atom() {
        if procs.contains(a) {
            out.insert(a.to_string());
        }
        return;
    }
    if let Node::List(items) = node {
        for c in items {
            collect_funcref_targets(c, procs, out);
        }
    }
}

/// True if any `(var …)` in the tree has a bare-symbol (named aggregate) type.
/// Collect `(lab :L)` label names in document order (recursing through scopes, loops, and `if`s).
/// Recursively rewrite the aggregate **type names** in a field/element [`TyDesc`] to their
/// stem-suffixed global form — a local name (in `local`) gets `+stem`, an already-global cross-module
/// name passes through. Recurses through `Ptr`/`FlexArray` pointees so a field like `vt: ptr Rtti`
/// exports `Ptr(Agg("Rtti.0.<stem>"))`, not the unsuffixed `Ptr(Agg("Rtti.0."))` that left the pointee
/// unresolvable in the importing unit. (`FnPtr` carries only `ValType`s — no nested aggregate name.)
fn rewrite_agg_names(d: &TyDesc, local: &HashSet<&String>, stem: &str) -> TyDesc {
    match d {
        TyDesc::Agg(n) => TyDesc::Agg(if local.contains(n) {
            format!("{n}{stem}")
        } else {
            n.clone()
        }),
        TyDesc::Ptr(inner) => TyDesc::Ptr(Box::new(rewrite_agg_names(inner, local, stem))),
        TyDesc::FlexArray(inner) => {
            TyDesc::FlexArray(Box::new(rewrite_agg_names(inner, local, stem)))
        }
        other => other.clone(),
    }
}

fn collect_labels(node: &Node, out: &mut Vec<String>) {
    if let Node::List(_) = node {
        if node.tag() == Some("lab") {
            if let Some(name) = node.args().first().and_then(|n| n.as_atom()) {
                out.push(name.strip_prefix(':').unwrap_or(name).to_string());
            }
        }
        for child in node.args() {
            collect_labels(child, out);
        }
    }
}

/// Collect the names of locals whose address is taken (`(addr name)`).
/// Deepest nesting of a boolean `and`/`or` in this subtree, i.e. how many short-circuit results can
/// be live at once. Each level needs its own `$sc*` slot: lowering `(or A (and B C))` still holds the
/// outer `or`'s partial result while the inner `and` computes its own.
///
/// Counted up front because the slot set **is** every block's parameter list ([`block_params`]), and
/// blocks render as they are finished — appending a slot mid-translation would leave already-rendered
/// blocks with a shorter signature than their predecessors pass arguments for.
fn max_and_or_depth(n: &Node) -> usize {
    let here = usize::from(matches!(n.tag(), Some("and" | "or")));
    let deepest = n.args().iter().map(max_and_or_depth).max().unwrap_or(0);
    here + deepest
}

fn collect_addr_taken(node: &Node, out: &mut HashSet<String>) {
    if let Node::List(_) = node {
        // `haddr` counts as address-taken exactly like `addr` (#763). It is hexer's *hidden*
        // address — inserted by `derefs.nim` where a `var`/`out` parameter needs the argument's
        // location — and we lower it as a plain address-of, so the local has to live in the frame
        // for `lvalue_addr` to have an address to give. Scanning only `addr` left it in an SSA slot
        // and the lowering then failed with "is not an addressable lvalue".
        if matches!(node.tag(), Some("addr" | "haddr")) {
            if let Some(name) = node.args().first().and_then(|n| n.as_atom()) {
                out.insert(name.to_string());
            }
        }
        for child in node.args() {
            collect_addr_taken(child, out);
        }
    }
}

/// Parse an integer Leng type `(i N)`/`(u N)`/`(c N)`/`(bool)` to a ValType; error on non-int.
/// The window bytes a module global (or thread-local) of `size` bytes takes: at least a word, in
/// whole words, so every global starts 8-aligned, as each scalar's alignment and an atomic need.
fn global_slot(size: u64) -> u64 {
    size.max(8).next_multiple_of(8)
}

/// A data-stack frame's alignment, and each aggregate temp's: the 16 of C's stack, which covers a
/// vector and an `{.align: 16.}` field, so everything a frame holds can sit aligned.
const FRAME_ALIGN: u64 = 16;

/// The frame bytes an aggregate temp of `size` bytes takes: whole [`FRAME_ALIGN`] units, so the next
/// one starts aligned.
fn frame_slot(size: u64) -> u64 {
    size.next_multiple_of(FRAME_ALIGN)
}

fn int_ty(node: &Node) -> Result<ValType, LengError> {
    int_ty_signed(node).map(|(t, _, _)| t)
}

/// As [`int_ty`], also returning whether the type is signed (`i`/`c`) vs unsigned (`u`/`bool`).
/// True if `node` is an **unsigned** integer type (`(u N)`), whose comparisons must lower to the
/// unsigned Temen ops (`lt_u`/`le_u`), not the signed ones — a `uint32` bitmap word with bit 31 set
/// (the TLSF allocator's second-level bitmap) is `>= 2^31`, which a signed compare mis-orders. `i`
/// (signed), `bool` (0/1), and `char` (0..255) all compare correctly signed, so only `u` matters.
fn ty_is_unsigned(node: &Node) -> bool {
    node.tag() == Some("u")
}

fn int_ty_signed(node: &Node) -> Result<(ValType, bool, u32), LengError> {
    match node.tag() {
        Some(k @ ("i" | "u" | "c")) => {
            let bits = node
                .args()
                .first()
                .and_then(|n| n.as_atom())
                .ok_or_else(|| LengError::Malformed(format!("`{k}` type needs a bit width")))?;
            let width = int_bits(bits)?;
            let vt = if width > 32 {
                ValType::I64
            } else {
                ValType::I32
            };
            // `c` is nim's `char`: an **unsigned** 0..255 byte, like `u`, not a signed `i`. Getting
            // this wrong sign-extends every byte with the high bit set, so `ord(s[i])` on a UTF-8
            // continuation byte read -61 instead of 195 and every `>= 0x80` lead-byte test in
            // `std/unicode` went false — `runeLen` counted bytes, `toUpper` skipped multi-byte runes,
            // `validateUtf8` rejected valid input. A *masking* test still passed (`-61 and 0xC0` is
            // `0xC0`), which is why this survived: only the comparisons were wrong.
            Ok((vt, k == "i", width))
        }
        // `bool` is already canonical 0/1 and is not an arithmetic width — report the slot width so
        // nothing tries to narrow it.
        Some("bool") => Ok((ValType::I32, false, 32)),
        Some(other) => Err(LengError::Unsupported(format!(
            "type `{other}` (only integer/bool types are supported)"
        ))),
        None => match node.as_atom() {
            Some(sym) => Err(LengError::Unsupported(format!("named type `{sym}`"))),
            None => Err(LengError::Malformed("expected a type".into())),
        },
    }
}

/// `IntBits ::= ('+'|'-') [0-9]+`, where `-1` means machine word size (→ 64). Real hexer emits a
/// concrete width (`64`) with no sign.
fn int_bits(s: &str) -> Result<u32, LengError> {
    let stripped = s.strip_prefix('+').unwrap_or(s);
    if stripped == "-1" {
        return Ok(64);
    }
    stripped
        .parse::<u32>()
        .map_err(|_| LengError::Malformed(format!("bad IntBits `{s}`")))
}

/// A `:symbol-definition` atom → the bare mangled name (leading `:` stripped).
fn sym_def(node: &Node) -> Result<String, LengError> {
    match node.as_atom() {
        Some(a) => Ok(a.strip_prefix(':').unwrap_or(a).to_string()),
        None => Err(LengError::Malformed("expected a symbol definition".into())),
    }
}

/// Parse a Leng integer literal (decimal, optional sign).
fn parse_int(s: &str) -> Result<i64, ()> {
    // A trailing `u` marks an unsigned literal (nimony emits e.g. an SSO string's packed bytes as
    // `122511465736197u`); keep the bit pattern, and allow values above i64::MAX via u64.
    let t = s.strip_suffix('u').unwrap_or(s);
    if let Ok(n) = t.parse::<i64>() {
        return Ok(n);
    }
    t.parse::<u64>().map(|n| n as i64).map_err(|_| ())
}

/// Evaluate Leng's `(defined "fact1" "fact2" ...)` platform test against Temen's x86-64 Linux
/// POSIX target ABI (`DESIGN.md` §3d).
fn platform_test_holds(n: &Node) -> Result<bool, LengError> {
    const FACTS: &[&str] = &["linux", "amd64", "x8664", "posix", "unix"];
    for arg in n.args() {
        let Some(raw) = arg.as_atom() else {
            continue;
        };
        let bytes = if raw.starts_with('"') {
            nif_str_bytes(raw)?
        } else {
            raw.as_bytes().to_vec()
        };
        if let Ok(s) = core::str::from_utf8(&bytes) {
            if FACTS.contains(&s) {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The integer value of an atom literal node, if it is one.
fn int_literal(node: &Node) -> Option<i64> {
    match node.tag() {
        // A suffixed integer literal `N'iXX` in constant position — value is the first son.
        Some("suf") => return node.args().first().and_then(int_literal),
        // Boolean literals are integer-valued (`case` over a bool branches on `(true)`/`(false)`).
        Some("true") => return Some(1),
        Some("false") => return Some(0),
        Some("defined") => return platform_test_holds(node).ok().map(i64::from),
        Some("nil") => return Some(0), // a null pointer literal (a `string`'s `more` in an SSO const)
        _ => {}
    }
    node.as_atom()
        .and_then(|s| parse_int(s).ok().or_else(|| char_literal(s)))
}

/// The float value of a constant initializer node, if foldable. Handles a bare float literal
/// (`1.5`, `3.0`), a suffixed literal (`(suf 2.25 "f32")`), and an int→float conversion
/// (`(conv (f 64) 123)` — nimony's lowering of a `float`-typed `let x = 123`). Gated on `float`:
/// with the feature off there is no float path at all (`emit_fconst` and its formatter are pruned),
/// so a float global fails closed in [`const_float_bytes`].
#[cfg(feature = "float")]
fn const_float(node: &Node) -> Option<f64> {
    match node.tag() {
        // `(suf 2.25 "f32")` — the value is the first son.
        Some("suf") => node.args().first().and_then(const_float),
        // `(conv (f T) operand)` — fold the operand; an int operand becomes its float value.
        Some("conv") => {
            let operand = node.args().get(1)?;
            const_float(operand).or_else(|| int_literal(operand).map(|n| n as f64))
        }
        // A bare float literal atom.
        _ => node.as_atom().and_then(|s| s.parse::<f64>().ok()),
    }
}

/// Fold a **constant integer** scalar global initializer to its value. Sees through a
/// `(conv T operand)` **or** `(cast T operand)` wrapper — nimony lowers a typed/distinct int literal
/// as `conv` (`let x = 4` at a `distinct int` becomes `(conv (i 64) 4)`), and a C-style reinterpret
/// as `cast` (`MAP_FAILED = cast[pointer](-1)` → `(cast pointer -1)`; a `pointer` is an `i64` scalar,
/// so the sentinel folds to eight `0xFF` bytes) — both spell the operand as the second son. Also
/// folds a compound arithmetic tree over constant operands (`(op Type L R)`, `(neg Type X)` — the
/// shape nimony emits for a top-level `let r = 2*3+36`, an un-folded arith tree in the gvar's data
/// initializer, #760). Suffixed literals (`(suf 3u "u8")`) are folded by [`int_literal`]. Any
/// non-constant operand (a call, a global) → `None` (the caller then fails closed). `i64` wrapping
/// matches the guest's wrapping integer arithmetic; a `div`/`mod` by zero doesn't fold (it would trap
/// at runtime, not produce a constant).
fn const_scalar_int(node: &Node) -> Option<i64> {
    match node.tag() {
        Some("conv") | Some("cast") => node.args().get(1).and_then(const_scalar_int),
        // `(neg Type X)` — arithmetic negation of a constant.
        Some("neg") => node
            .args()
            .get(1)
            .and_then(const_scalar_int)
            .map(i64::wrapping_neg),
        // Binary integer arithmetic `(op Type L R)`. Both operands must fold.
        Some(op @ ("add" | "sub" | "mul" | "div" | "mod")) => {
            let a = node.args();
            if a.len() != 3 {
                return None;
            }
            let l = const_scalar_int(&a[1])?;
            let r = const_scalar_int(&a[2])?;
            match op {
                "add" => Some(l.wrapping_add(r)),
                "sub" => Some(l.wrapping_sub(r)),
                "mul" => Some(l.wrapping_mul(r)),
                "div" => (r != 0).then(|| l.wrapping_div(r)),
                "mod" => (r != 0).then(|| l.wrapping_rem(r)),
                _ => None,
            }
        }
        _ => int_literal(node),
    }
}

/// The little-endian store width of an **integer-shaped** scalar type — full-width `i32`/`i64` or a
/// `Narrow` sub-word (`u8`/`i8`/`u16`/`i16`, e.g. `char`). `None` for floats, pointers, and
/// aggregates, so a float/aggregate global falls through to its own materialization path.
fn int_store_width(desc: &TyDesc) -> Option<usize> {
    match desc {
        TyDesc::Scalar {
            ty: ValType::I32, ..
        } => Some(4),
        TyDesc::Scalar {
            ty: ValType::I64, ..
        } => Some(8),
        TyDesc::Narrow { bytes, .. } => Some(*bytes as usize),
        _ => None,
    }
}

/// The little-endian bytes of a **float scalar global** initializer — F32 → 4-byte `f32` bits,
/// F64 → 8-byte `f64` bits. Fails closed if the initializer isn't a foldable float constant, or if
/// the `float` feature is off (a guest build has no float emission path — W5 §3e).
fn const_float_bytes(init: &Node, desc: &TyDesc) -> Result<Vec<u8>, LengError> {
    #[cfg(feature = "float")]
    if let Some(f) = const_float(init) {
        return Ok(match desc {
            TyDesc::Scalar {
                ty: ValType::F32, ..
            } => (f as f32).to_bits().to_le_bytes().to_vec(),
            _ => f.to_bits().to_le_bytes().to_vec(),
        });
    }
    #[cfg(not(feature = "float"))]
    let _ = (init, desc);
    Err(LengError::Unsupported(
        "unfoldable float global initializer (or float feature off)".into(),
    ))
}

/// A NIF **character literal** — `'0'` (the byte 48), `'\0A'` (a `\HH` hex escape) — to its byte
/// value. `None` if `s` isn't a `'…'`-delimited char.
fn char_literal(s: &str) -> Option<i64> {
    let inner = s.strip_prefix('\'')?.strip_suffix('\'')?;
    if let Some(hex) = inner.strip_prefix('\\') {
        // `\HH` — the same hex-byte escape NIF strings use.
        return i64::from_str_radix(hex, 16).ok();
    }
    let mut chars = inner.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => Some(c as i64),
        _ => None,
    }
}

/// The pointee type node of a `(ptr T)` / `(aptr T)` type, if `node` is one (else `None` — e.g. a
/// non-pointer cast target). Used to type a `(deref (cast (ptr T) …))`.
fn ptr_pointee(node: &Node) -> Option<&Node> {
    match node.tag() {
        Some("ptr") | Some("aptr") => node.args().first(),
        _ => None,
    }
}

/// The value type of a NIF literal **suffix** (`"i64"`, `"u8"`, `"f32"`, …): floats map to
/// `f32`/`f64`; a `64`-wide integer to `i64`; everything else (narrower ints, `char`) to `i32`.
fn suf_val_ty(s: &str) -> ValType {
    match s.trim_matches('"') {
        "f32" => ValType::F32,
        "f64" => ValType::F64,
        t if t.ends_with("64") => ValType::I64,
        _ => ValType::I32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #2201: a unit's objects are laid out as C lays them out, so as native nimony's are. Each
    /// expectation is what native nimony prints for the same types (`tests/nim_diff/objects_layout.nim`,
    /// which checks them end to end against a native build where the toolchain is installed).
    #[test]
    fn objects_are_laid_out_as_c_lays_them_out() {
        let src = "\
(stmts
 (type :Kind.0. . (enum (u 8) (efld :kA.0. 0) (efld :kB.0. 1)))
 (type :Padded.0. . (object . (fld :a.0 . (u 8)) (fld :b.0 . (i 32)) (fld :c.0 . (i 64))))
 (type :Nested.0. . (object . (fld :x.0 . (u 8)) (fld :p.0 . Padded.0.) (fld :y.0 . (u 16))))
 (type :Scalars.0. . (object . (fld :b.0 . (bool)) (fld :c.0 . (c 8)) (fld :k.0 . Kind.0.)
   (fld :s.0 . (u 16)) (fld :i.0 . (i 32))))
 (type :Arr.0. . (array (u 16) 3))
 (type :U.0. . (union (fld :a.0 . (u 8)) (fld :b.0 . (i 64)) (fld :c.0 . Arr.0.)))
 (type :Variant.0. . (object . (fld :tag.0 . (u 8)) (fld :kind.0 . Kind.0.)
   (union (of (ranges 0) (object . (fld :x.0 . (u 8))))
          (of (ranges 1) (object . (fld :y.0 . (i 64)))))))
 (type :Packed.0. (pragmas (packed)) (object . (fld :a.0 . (u 8)) (fld :b.0 . (i 32))
   (fld :c.0 . (i 64))))
 (type :Aligned.0. . (object . (fld :a.0 . (u 8)) (fld :b.0 (pragmas (align 16)) (i 32))))
 (type :Base.0. . (object RootObj.0.sys (fld :a.0 . (u 8))))
 (type :Derived.0. . (object Base.0. (fld :b.0 . (u 8))))
 (type :Tail.0. . (object . (fld :n.0 . (i 32)) (fld :data.0 . (uarray (i 64))))))";
        let mut t = Translator::new();
        t.collect_types(&crate::nif::parse(src).expect("parses"))
            .expect("lays out");
        let layout = |name: &str| match &t.types[name] {
            Layout::Object {
                fields,
                size,
                align,
            } => (
                *size,
                *align,
                fields
                    .iter()
                    .map(|(f, off, _)| (f.trim_end_matches(".0").to_string(), *off))
                    .collect::<Vec<_>>(),
            ),
            other => panic!("{name} is {other:?}"),
        };
        let fields = |l: &[(&str, u64)]| -> Vec<(String, u64)> {
            l.iter().map(|(f, o)| (f.to_string(), *o)).collect()
        };
        assert_eq!(
            layout("Padded.0."),
            (16, 8, fields(&[("a", 0), ("b", 4), ("c", 8)]))
        );
        assert_eq!(
            layout("Nested.0."),
            (32, 8, fields(&[("x", 0), ("p", 8), ("y", 24)]))
        );
        // An enum is its base's width, and a `bool` a byte.
        assert_eq!(
            layout("Scalars.0."),
            (
                12,
                4,
                fields(&[("b", 0), ("c", 1), ("k", 2), ("s", 4), ("i", 8)])
            )
        );
        assert_eq!(
            layout("U.0."),
            (8, 8, fields(&[("a", 0), ("b", 0), ("c", 0)]))
        );
        // The discriminant, then the union of the branches at the union's alignment.
        assert_eq!(
            layout("Variant.0."),
            (
                16,
                8,
                fields(&[("tag", 0), ("kind", 1), ("x", 8), ("y", 8)])
            )
        );
        assert_eq!(
            layout("Packed.0."),
            (13, 1, fields(&[("a", 0), ("b", 1), ("c", 5)]))
        );
        assert_eq!(
            layout("Aligned.0."),
            (32, 16, fields(&[("a", 0), ("b", 16)]))
        );
        // A base from another unit is the RTTI header; the derived fields follow its padded size.
        assert_eq!(layout("Base.0.").0, 16);
        assert_eq!(layout("Derived.0.").2.last(), Some(&("b".to_string(), 16)));
        assert_eq!(layout("Derived.0.").0, 24);
        // A flexible tail starts at its element's alignment and adds nothing to the size.
        assert_eq!(layout("Tail.0."), (8, 8, fields(&[("n", 0), ("data", 8)])));
    }
}
