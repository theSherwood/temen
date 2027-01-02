//! Stage 4 (`#3192`): Compile-once position-independent (PIC) shared libraries.
//!
//! Compiles each [`LinkUnit`] **once** into a domain-independent [`CompiledLibrary`] (on either
//! `Engine::Bytecode` or `Engine::Cranelift`) and links a set of pre-compiled libraries into an
//! immutable [`LinkedProgram`] blueprint in microseconds without touching or recompiling any code.
//!
//! Each domain instantiated from a [`LinkedProgram`] receives its own isolated linear-memory
//! window, its own relocated initial data + TLS image, its own `Powerbox`, and its own per-domain
//! `KernelFnTable` / `BytecodeFnTable` holding immutable per-library Global Offset Tables (GOTs).
//! Calling [`crate::run_linked`] across N concurrent domains shares the exact same validated
//! machine code / bytecode pages with zero recompilation.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

use temen_bytecode::{BytecodeFnTable, BytecodeGot, BytecodeGotCall, Code};
use temen_encode::{decode_unit, digest256, encode_unit, link_unit_wire_digest};
use temen_ir::{
    lookup_data_sym, relocate_pic_data, resolve_import_shape_from_types, Data, DataExport,
    DataFuncref, DataPtr, DataPtrTarget, IfaceOp, ImplExport, Import, ImportMode, ImportShape,
    LinkError, LinkUnit, PicLayout, ResolvedShape, TypeEntry, HEAP_BASE_SYM, POWERBOX_STACK_ALIGN,
    POWERBOX_STACK_RESERVE, TLS_END_SYM, TLS_IMAGE_SYM, TLS_ROOT_SYM,
};
use temen_kernel::TypeId;

use crate::{BuildError, Engine};

/// Prebuilt encoded `.temeno` link unit for `libtemen_alloc` (`#3271`), the standard compile-once
/// Stage 4 PIC guest allocator library over `AddressSpace` (`vm_map` / `vm_unmap` / `vm_page_size`).
///
/// Built from `crates/temen-llvm/dlmalloc/libtemen_alloc.c` (sharing `temen_alloc_core.h` with
/// `browser/web/assets/pg_heap.temeno`) via `scripts/rebuild-assets.sh` (`ONLY=libtemen_alloc`).
pub const LIBTEMEN_ALLOC_BYTES: &[u8] = include_bytes!("../assets/libtemen_alloc.temeno");

/// Prebuilt encoded `.temeno` link unit for `libtemen_gc` (`#3427`), the standard compile-once
/// Stage 4 PIC non-moving guest GC library over `AddressSpace` (`vm_map` / `vm_unmap` /
/// `vm_page_size`).
///
/// Built from `crates/temen-llvm/gc/libtemen_gc.c` via `scripts/rebuild-assets.sh`
/// (`ONLY=libtemen_gc`).
pub const LIBTEMEN_GC_BYTES: &[u8] = include_bytes!("../assets/libtemen_gc.temeno");

fn decode_embedded_library_unit(bytes: &[u8], asset_name: &str) -> LinkUnit {
    let module = decode_unit(bytes).unwrap_or_else(|e| {
        panic!("decode embedded {asset_name} — stale asset? run scripts/rebuild-assets.sh: {e:?}")
    });
    let exports = module
        .exports
        .iter()
        .map(|e| (e.name.clone(), e.func))
        .collect();
    let data_exports = module.data_exports.clone();
    LinkUnit {
        module,
        exports,
        data_exports,
    }
}

/// Decoded [`LinkUnit`] for the standard Stage 4 PIC guest allocator (`libtemen_alloc`, `#3271`).
///
/// Exports strictly mechanism-level C allocation entry points (`malloc`, `free`, `calloc`,
/// `realloc`, `aligned_alloc`, `malloc_trim`, `malloc_usable_size`, `temen_alloc_init`) and imports
/// only `vm_map`, `vm_unmap`, and `vm_page_size`. Decoded once per process and cached for reuse
/// across [`compile_library_bytecode`], [`compile_library_cranelift`], and [`crate::CodeCache`].
pub fn alloc_library_unit() -> &'static LinkUnit {
    static UNIT: OnceLock<LinkUnit> = OnceLock::new();
    UNIT.get_or_init(|| decode_embedded_library_unit(LIBTEMEN_ALLOC_BYTES, "libtemen_alloc.temeno"))
}

/// Decoded [`LinkUnit`] for the standard Stage 4 PIC non-moving guest GC (`libtemen_gc`, `#3427`).
///
/// Companion to [`alloc_library_unit`]: runs entirely in guest space with zero host TCB cost
/// (INVARIANTS #1), importing only `vm_map`, `vm_unmap`, and `vm_page_size` and exporting
/// language-agnostic non-moving mark-sweep allocation, shadow-root, pin, hook, and STW quiesce
/// entry points (`temen_gc_*`). Decoded once per process and cached for reuse.
pub fn gc_library_unit() -> &'static LinkUnit {
    static UNIT: OnceLock<LinkUnit> = OnceLock::new();
    UNIT.get_or_init(|| decode_embedded_library_unit(LIBTEMEN_GC_BYTES, "libtemen_gc.temeno"))
}

/// Canonical 32-byte content digest of a [`LinkUnit`] (module + function/data export surfaces),
/// used by [`crate::CodeCache`] to deduplicate PIC library compilations.
pub fn link_unit_digest(unit: &LinkUnit) -> [u8; 32] {
    let mod_bytes = encode_unit(&unit.module);
    link_unit_wire_digest(
        &mod_bytes,
        unit.exports.iter().map(|(n, i)| (n.as_str(), *i)),
        &unit.data_exports,
    )
}

/// Compile-once, domain-independent PIC shared library artifact (`#3192`).
///
/// Immutable and `Send + Sync`; cheaply cloned (`Arc`) and shared across arbitrarily many domains
/// with zero recompilation.
#[derive(Clone)]
pub enum CompiledLibrary {
    Bytecode(Arc<Code>),
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    Cranelift(Arc<temen_jit::kernel_engine::CompiledKernelModule>),
}

impl CompiledLibrary {
    /// True if this library targets `Engine::Bytecode`.
    pub fn is_bytecode(&self) -> bool {
        matches!(self, CompiledLibrary::Bytecode(_))
    }

    /// True if this library targets `Engine::Cranelift`.
    pub fn is_cranelift(&self) -> bool {
        match self {
            CompiledLibrary::Bytecode(_) => false,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledLibrary::Cranelift(_) => true,
        }
    }

    /// Number of functions defined in this library.
    pub fn func_count(&self) -> usize {
        match self {
            CompiledLibrary::Bytecode(c) => c.funcs.len(),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledLibrary::Cranelift(c) => c.own_records.len(),
        }
    }

    /// Look up a locally exported function index by symbol name.
    pub fn export_func(&self, name: &str) -> Option<u32> {
        let exports: &[(String, u32)] = match self {
            CompiledLibrary::Bytecode(c) => c
                .pic_meta
                .as_deref()
                .map_or(c.exports.as_slice(), |p| p.unit_exports.as_slice()),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledLibrary::Cranelift(c) => c
                .pic_meta
                .as_deref()
                .map_or(c.exports.as_slice(), |p| p.unit_exports.as_slice()),
        };
        exports.iter().find(|(n, _)| n == name).map(|(_, idx)| *idx)
    }

    /// True if `self` and `other` share the exact same underlying compiled code allocation (`Arc::ptr_eq`).
    pub fn shares_code(&self, other: &Self) -> bool {
        match (self, other) {
            (CompiledLibrary::Bytecode(a), CompiledLibrary::Bytecode(b)) => Arc::ptr_eq(a, b),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            (CompiledLibrary::Cranelift(a), CompiledLibrary::Cranelift(b)) => Arc::ptr_eq(a, b),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            _ => false,
        }
    }

    /// Canonical [`PicLayout`] of this compiled library, if compiled via `compile_library_*`.
    pub fn pic_layout(&self) -> Option<&PicLayout> {
        match self {
            CompiledLibrary::Bytecode(c) => c.pic_meta.as_deref().map(|p| &p.layout),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledLibrary::Cranelift(c) => c.pic_meta.as_deref().map(|p| &p.layout),
        }
    }

    /// Declared window `size_log2` of this compiled library, if any.
    pub fn memory_size_log2(&self) -> Option<u8> {
        match self {
            CompiledLibrary::Bytecode(c) => c.memory_size_log2,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledLibrary::Cranelift(c) => c.memory_size_log2,
        }
    }

    /// Engine-independent view of this library's PIC metadata (`#3273`).
    pub(crate) fn pic_view(&self) -> Option<PicLibView<'_>> {
        PicLibView::from_lib(0, self).ok()
    }

    /// Canonical 32-byte [`link_unit_digest`] of the underlying [`LinkUnit`], identical across
    /// Bytecode and Cranelift compilations (`#3345`).
    pub fn digest(&self) -> [u8; 32] {
        match self {
            CompiledLibrary::Bytecode(c) => {
                c.pic_meta.as_deref().map_or([0u8; 32], |p| p.unit_digest)
            }
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledLibrary::Cranelift(c) => {
                c.pic_meta.as_deref().map_or([0u8; 32], |p| p.unit_digest)
            }
        }
    }

    /// Canonical encoded object-dialect `LinkUnit` IR bytes shared across all domains (`#3345`).
    pub(crate) fn raw_unit_ir(&self) -> &[u8] {
        match self {
            CompiledLibrary::Bytecode(c) => c.pic_meta.as_deref().map_or(&[], |p| &p.raw_unit_ir),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledLibrary::Cranelift(c) => c.pic_meta.as_deref().map_or(&[], |p| &p.raw_unit_ir),
        }
    }

    /// True if this library compiles Cranelift guest functions lazily on first call (`#3458`).
    pub fn is_lazy(&self) -> bool {
        match self {
            CompiledLibrary::Bytecode(_) => false,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledLibrary::Cranelift(c) => c.is_lazy(),
        }
    }

    /// Number of Cranelift guest functions compiled by Cranelift so far (`func_count()` for eager
    /// Cranelift libraries; `0` for bytecode).
    pub fn lazy_compiled_count(&self) -> usize {
        match self {
            CompiledLibrary::Bytecode(_) => 0,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledLibrary::Cranelift(c) => c.lazy_compiled_count(),
        }
    }

    /// Number of Cranelift guest functions replayed on demand from an on-disk `CodeDir` (`#3458`).
    pub fn lazy_disk_replays(&self) -> usize {
        match self {
            CompiledLibrary::Bytecode(_) => 0,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledLibrary::Cranelift(c) => c.lazy_disk_replays(),
        }
    }

    /// Flush any newly lazily compiled Cranelift functions in this library to its on-disk
    /// `CodeDir` (`#3458`). No-op for eager or bytecode libraries.
    pub fn flush_code_dir(&self) {
        match self {
            CompiledLibrary::Bytecode(_) => {}
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledLibrary::Cranelift(c) => c.flush_code_dir(),
        }
    }

    /// True if this Cranelift library was replayed from an on-disk `CodeDir` (`#3470`).
    pub fn replayed_from_code_dir(&self) -> bool {
        match self {
            CompiledLibrary::Bytecode(_) => false,
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledLibrary::Cranelift(c) => c.replayed_from_disk,
        }
    }

    /// Deduplicated `(exported_symbols, needed_symbols)` sets for Stage 4 PIC dependency
    /// resolution (`#3470`), read directly from compiled PIC metadata without decoding the unit IR.
    pub fn symbol_summary(&self) -> (BTreeSet<String>, BTreeSet<String>) {
        let mut exports = BTreeSet::new();
        let mut needed = BTreeSet::new();
        let Some(v) = self.pic_view() else {
            return (exports, needed);
        };
        for (name, _) in v.unit_exports {
            exports.insert(name.clone());
        }
        for de in v.data_exports {
            exports.insert(de.name.clone());
        }
        for imp in v.imports {
            if matches!(imp.shape, ImportShape::Func(_)) {
                needed.insert(imp.name.clone());
            }
        }
        for r in v.data_funcrefs {
            needed.insert(r.name.clone());
        }
        for p in v.data_ptrs {
            if let DataPtrTarget::Sym { name, .. } = &p.target {
                needed.insert(name.clone());
            }
        }
        for (name, _) in &v.layout.data_syms {
            needed.insert(name.clone());
        }
        for name in &v.layout.ref_syms {
            needed.insert(name.clone());
        }
        (exports, needed)
    }
}

/// Verify `unit` as an object-dialect link unit and compile it once to a PIC `Engine::Bytecode`
/// [`CompiledLibrary`].
pub fn compile_library_bytecode(unit: &LinkUnit) -> Result<CompiledLibrary, BuildError> {
    temen_verify::verify_link_unit_module(&unit.module).map_err(BuildError::Verify)?;
    let mut code = temen_bytecode::compile_library(unit).map_err(BuildError::Compile)?;
    if let Some(ref mut pm) = code.pic_meta {
        let raw_unit_ir: Arc<[u8]> = Arc::from(encode_unit(&unit.module));
        pm.unit_digest = link_unit_wire_digest(
            &raw_unit_ir,
            unit.exports.iter().map(|(n, i)| (n.as_str(), *i)),
            &unit.data_exports,
        );
        pm.raw_unit_ir = raw_unit_ir;
    }
    Ok(CompiledLibrary::Bytecode(Arc::new(code)))
}

/// Decode, verify, and compile a wire-encoded link unit (`.temeno` or PIC `.temen`) to a PIC
/// `Engine::Bytecode` [`CompiledLibrary`] without re-encoding `raw_unit_ir` (`#3470`).
pub fn compile_library_from_wire_bytecode(wire: Arc<[u8]>) -> Result<CompiledLibrary, BuildError> {
    let module = decode_unit(&wire).map_err(BuildError::Decode)?;
    let exports = module
        .exports
        .iter()
        .map(|e| (e.name.clone(), e.func))
        .collect();
    let data_exports = module.data_exports.clone();
    let unit = LinkUnit {
        module,
        exports,
        data_exports,
    };
    temen_verify::verify_link_unit_module(&unit.module).map_err(BuildError::Verify)?;
    let mut code = temen_bytecode::compile_library(&unit).map_err(BuildError::Compile)?;
    if let Some(ref mut pm) = code.pic_meta {
        pm.unit_digest = link_unit_wire_digest(
            &wire,
            unit.exports.iter().map(|(n, i)| (n.as_str(), *i)),
            &unit.data_exports,
        );
        pm.raw_unit_ir = wire;
    }
    Ok(CompiledLibrary::Bytecode(Arc::new(code)))
}

/// Verify `unit` as an object-dialect link unit and compile it once to a PIC `Engine::Cranelift`
/// [`CompiledLibrary`] (validated fail-closed with `BoundMode::DynamicVmCtx` + GOT contracts).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub fn compile_library_cranelift(unit: &LinkUnit) -> Result<CompiledLibrary, BuildError> {
    compile_library_cranelift_cached(unit, None)
}

/// Options for compiling a Stage 4 PIC [`LinkUnit`] with Cranelift (`#3467`, Invariant 15).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
#[derive(Clone, Copy)]
pub struct LibraryCompileOpts<'a> {
    /// Compile and persist only called guest functions on demand (D76 lazy PIC + sparse `CodeDir`).
    pub lazy: bool,
    /// Emit §12 cooperative freeze stubs at safepoints (default `true`; set `false` for hosts that
    /// never freeze vats to cut machine code & `CodeDir` size ~3×).
    pub freezable: bool,
    /// Optional on-disk [`temen_jit::CodeDir`] for cross-process validated machine-code replay.
    pub code_dir: Option<&'a temen_jit::CodeDir>,
}

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
impl Default for LibraryCompileOpts<'_> {
    fn default() -> Self {
        Self {
            lazy: false,
            freezable: true,
            code_dir: None,
        }
    }
}

/// Like [`compile_library_cranelift`], additionally consulting an on-disk [`temen_jit::CodeDir`]
/// so a later process replays validated PIC machine code without running Cranelift (`#3450`).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub fn compile_library_cranelift_cached(
    unit: &LinkUnit,
    code_dir: Option<&temen_jit::CodeDir>,
) -> Result<CompiledLibrary, BuildError> {
    compile_library_cranelift_with_opts(
        unit,
        LibraryCompileOpts {
            code_dir,
            ..Default::default()
        },
    )
}

/// Like [`compile_library_cranelift_cached`], deferring compilation of uncalled guest functions
/// until first invocation and batch-replaying populated `CodeDir` slots (`#3458`, `#3467`).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub fn compile_library_cranelift_lazy_cached(
    unit: &LinkUnit,
    code_dir: Option<&temen_jit::CodeDir>,
) -> Result<CompiledLibrary, BuildError> {
    compile_library_cranelift_with_opts(
        unit,
        LibraryCompileOpts {
            lazy: true,
            code_dir,
            ..Default::default()
        },
    )
}

/// Verify `unit` and compile it to a PIC `Engine::Cranelift` [`CompiledLibrary`] with explicit
/// [`LibraryCompileOpts`] (`lazy`, `freezable`, `code_dir`; `#3467`, Invariant 15).
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub fn compile_library_cranelift_with_opts(
    unit: &LinkUnit,
    opts: LibraryCompileOpts<'_>,
) -> Result<CompiledLibrary, BuildError> {
    temen_verify::verify_link_unit_module(&unit.module).map_err(BuildError::Verify)?;
    let raw_unit_ir: Arc<[u8]> = Arc::from(encode_unit(&unit.module));
    let digest = link_unit_wire_digest(
        &raw_unit_ir,
        unit.exports.iter().map(|(n, i)| (n.as_str(), *i)),
        &unit.data_exports,
    );
    let mut compiled = temen_jit::kernel_engine::compile_kernel_library_with_opts(
        unit,
        temen_jit::kernel_engine::KernelCompileOpts {
            lazy: opts.lazy,
            freezable: opts.freezable,
            code_dir: opts.code_dir,
            precomputed_digest: Some(digest),
            ..Default::default()
        },
    )
    .map_err(BuildError::Cranelift)?;
    if let Some(ref mut pm) = compiled.pic_meta {
        pm.unit_digest = digest;
        pm.raw_unit_ir = raw_unit_ir;
    }
    Ok(CompiledLibrary::Cranelift(Arc::new(compiled)))
}

/// Scan and compile a wire-encoded Stage 4 PIC unit (`.temeno` or PIC `.temen`) directly to a
/// PIC `Engine::Cranelift` [`CompiledLibrary`] without upfront AST decoding or IR re-encoding
/// (`#3470`).
///
/// On a warm `CodeDir` hit, skips upfront full-module verification and `scan_pic_facts` completely
/// while preserving fail-closed machine-code validation and metadata verification.
#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
pub fn compile_library_from_wire_cranelift_with_opts(
    wire: Arc<[u8]>,
    opts: LibraryCompileOpts<'_>,
) -> Result<CompiledLibrary, BuildError> {
    let compiled = temen_jit::kernel_engine::compile_kernel_library_from_wire(
        wire,
        temen_jit::kernel_engine::KernelCompileOpts {
            lazy: opts.lazy,
            freezable: opts.freezable,
            code_dir: opts.code_dir,
            ..Default::default()
        },
    )
    .map_err(BuildError::Cranelift)?;
    Ok(CompiledLibrary::Cranelift(Arc::new(compiled)))
}

/// Fail-closed link errors produced by [`link_libraries`] / [`link_libraries_closed`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LibraryLinkError {
    /// No libraries were provided to link.
    Empty,
    /// Libraries in the link set were compiled for different execution engines.
    EngineMismatch,
    /// Library at the given index was not compiled as a PIC library.
    NotPicLibrary(usize),
    /// A library exported a function index out of range for its own function table.
    BadExport { symbol: String, index: u32 },
    /// Two libraries exported the same symbol name across functions, data, TLS, or offers.
    DuplicateSymbol(String),
    /// A required function, data, TLS, or entry symbol could not be resolved.
    Unresolved(String),
    /// Cross-library `CallSym` import signature did not match the callee's canonical [`TypeId`].
    SignatureMismatch {
        symbol: String,
        expected: TypeId,
        actual: TypeId,
    },
    /// Retained manifest imports disagreed structurally or a resolved function conflicted with an
    /// interface / rebindable import.
    ImportShapeMismatch(String),
    /// A `data.sym` reference's `tls` flag disagreed with the target symbol's kind.
    TlsMismatch(String),
    /// A `data.ptr` or `data.funcref` relocation pointed outside any data segment.
    BadDataPtr { at: u64 },
    /// Entry `(lib_idx, func_idx)` is out of bounds.
    InvalidEntry { lib_idx: usize, func_idx: u32 },
}

impl std::fmt::Display for LibraryLinkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LibraryLinkError::Empty => write!(f, "cannot link empty library list"),
            LibraryLinkError::EngineMismatch => {
                write!(f, "all linked libraries must use the same execution engine")
            }
            LibraryLinkError::NotPicLibrary(i) => {
                write!(f, "library {i} was not compiled as a PIC library")
            }
            LibraryLinkError::BadExport { symbol, index } => {
                write!(f, "export `{symbol}` references out-of-range func {index}")
            }
            LibraryLinkError::DuplicateSymbol(s) => write!(f, "duplicate symbol `{s}`"),
            LibraryLinkError::Unresolved(s) => write!(f, "unresolved symbol `{s}`"),
            LibraryLinkError::SignatureMismatch {
                symbol,
                expected,
                actual,
            } => write!(
                f,
                "signature mismatch for `{symbol}`: caller expects {:?}, callee exports {:?}",
                expected, actual
            ),
            LibraryLinkError::ImportShapeMismatch(msg) => {
                write!(f, "import shape mismatch: {msg}")
            }
            LibraryLinkError::TlsMismatch(symbol) => {
                write!(f, "TLS mismatch for `{symbol}`")
            }
            LibraryLinkError::BadDataPtr { at } => {
                write!(f, "invalid data relocation at offset {at}")
            }
            LibraryLinkError::InvalidEntry { lib_idx, func_idx } => {
                write!(f, "invalid entry ({lib_idx}, {func_idx})")
            }
        }
    }
}

impl std::error::Error for LibraryLinkError {}

impl From<LinkError> for LibraryLinkError {
    fn from(e: LinkError) -> Self {
        match e {
            LinkError::DuplicateSymbol(s) => LibraryLinkError::DuplicateSymbol(s),
            LinkError::Unresolved(s) => LibraryLinkError::Unresolved(s),
            LinkError::BadExport { symbol, index } => LibraryLinkError::BadExport { symbol, index },
            LinkError::ImportShapeMismatch(msg) => LibraryLinkError::ImportShapeMismatch(msg),
            LinkError::TlsMismatch(symbol) => LibraryLinkError::TlsMismatch(symbol),
            LinkError::BadDataPtr { at } => LibraryLinkError::BadDataPtr { at },
            LinkError::AttachResolved(s) => LibraryLinkError::ImportShapeMismatch(format!(
                "cannot attach rebindable import `{s}` already resolved to a library function"
            )),
            LinkError::BadImportIndex(i) => {
                LibraryLinkError::ImportShapeMismatch(format!("bad import index {i}"))
            }
            LinkError::NotLoadable(reason) => {
                LibraryLinkError::ImportShapeMismatch(reason.to_string())
            }
        }
    }
}

/// Uniform read-only view of one compiled PIC library across engines (Invariant 15: one linker).
pub(crate) struct PicLibView<'a> {
    pub(crate) lib: &'a CompiledLibrary,
    pub(crate) layout: &'a PicLayout,
    pub(crate) unit_exports: &'a [(String, u32)],
    pub(crate) data_exports: &'a [DataExport],
    pub(crate) raw_data: &'a [Data],
    pub(crate) raw_tls: &'a [Data],
    pub(crate) data_ptrs: &'a [DataPtr],
    pub(crate) data_funcrefs: &'a [DataFuncref],
    pub(crate) data_funcref_slots: &'a [u64],
    pub(crate) data_span: u64,
    pub(crate) tls_span: u64,
    pub(crate) imports: &'a [Import],
    pub(crate) types: &'a [TypeEntry],
    pub(crate) impl_exports: &'a [ImplExport],
    pub(crate) memory_size_log2: Option<u8>,
    pub(crate) entry_params: &'a [temen_ir::ValType],
    pub(crate) entry_results: &'a [temen_ir::ValType],
    pub(crate) unit_flags: u8,
}

impl<'a> PicLibView<'a> {
    fn from_lib(idx: usize, lib: &'a CompiledLibrary) -> Result<Self, LibraryLinkError> {
        match lib {
            CompiledLibrary::Bytecode(c) => {
                let pic = c
                    .pic_meta
                    .as_deref()
                    .ok_or(LibraryLinkError::NotPicLibrary(idx))?;
                Ok(Self {
                    lib,
                    layout: &pic.layout,
                    unit_exports: &pic.unit_exports,
                    data_exports: &pic.data_exports,
                    raw_data: &pic.raw_data,
                    raw_tls: &pic.raw_tls,
                    data_ptrs: &pic.data_ptrs,
                    data_funcrefs: &pic.data_funcrefs,
                    data_funcref_slots: &pic.data_funcref_slots,
                    data_span: pic.data_span,
                    tls_span: pic.tls_span,
                    imports: &c.imports,
                    types: &c.types,
                    impl_exports: &c.impl_exports,
                    memory_size_log2: c.memory_size_log2,
                    entry_params: &pic.entry_params,
                    entry_results: &pic.entry_results,
                    unit_flags: pic.unit_flags,
                })
            }
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledLibrary::Cranelift(c) => {
                let pic = c
                    .pic_meta
                    .as_deref()
                    .ok_or(LibraryLinkError::NotPicLibrary(idx))?;
                Ok(Self {
                    lib,
                    layout: &pic.layout,
                    unit_exports: &pic.unit_exports,
                    data_exports: &pic.data_exports,
                    raw_data: &pic.raw_data,
                    raw_tls: &pic.raw_tls,
                    data_ptrs: &pic.data_ptrs,
                    data_funcrefs: &pic.data_funcrefs,
                    data_funcref_slots: &pic.data_funcref_slots,
                    data_span: pic.data_span,
                    tls_span: pic.tls_span,
                    imports: &c.imports,
                    types: &c.types,
                    impl_exports: &c.impl_exports,
                    memory_size_log2: c.memory_size_log2,
                    entry_params: &pic.entry_params,
                    entry_results: &pic.entry_results,
                    unit_flags: pic.unit_flags,
                })
            }
        }
    }

    fn func_count(&self) -> usize {
        self.lib.func_count()
    }

    fn func_type_id(&self, local: u32) -> Option<TypeId> {
        match self.lib {
            CompiledLibrary::Bytecode(c) => c.func_type_ids.get(local as usize).copied(),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            CompiledLibrary::Cranelift(c) => c.func_type_id(local),
        }
    }
}

#[derive(Clone)]
enum LinkedBackend {
    Bytecode {
        libs: Vec<Arc<Code>>,
        gots: Vec<BytecodeGot>,
    },
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    Cranelift {
        libs: Vec<Arc<temen_jit::kernel_engine::CompiledKernelModule>>,
        got_words: Vec<Vec<u64>>,
        call_targets: Vec<Vec<temen_jit::kernel_engine::LinkedCallTarget>>,
    },
}

/// Immutable, shareable blueprint produced by linking compile-once PIC [`CompiledLibrary`]
/// artifacts (`#3192`).
///
/// Instantiate into any number of isolated domains via [`crate::run_linked`],
/// [`crate::run_linked_entry`], [`crate::run_linked_with_ctl`], or
/// [`crate::DomainWorld::new_linked`] without recompiling any library code.
#[derive(Clone)]
pub struct LinkedProgram {
    backend: LinkedBackend,
    entry_lib: usize,
    entry_func: u32,
    child_entry_ok: bool,
    exports: BTreeMap<String, (usize, u32)>,
    memory_size_log2: Option<u8>,
    initial_data: Arc<[Data]>,
    merged_imports: Arc<[Import]>,
    merged_types: Arc<[TypeEntry]>,
    fbases: Vec<u32>,
    dbases: Vec<u64>,
    tls_bases: Vec<u64>,
    entry_sp: u64,
    program_digest: [u8; 32],
}

impl LinkedProgram {
    /// Canonical 32-byte digest of this linked program (`entry_lib`, `entry_func`, and ordered
    /// library `link_unit_digest`s), identical across Bytecode and Cranelift (`#3345`).
    pub fn digest(&self) -> [u8; 32] {
        self.program_digest
    }

    /// Default entry `(lib_idx, func_idx)` resolved at link time.
    pub fn entry(&self) -> (usize, u32) {
        (self.entry_lib, self.entry_func)
    }

    /// Entry function `(num_params, first_result_ty)` for bytecode linked programs (`#3515`).
    pub fn entry_arity(&self) -> Option<(usize, Option<temen_ir::ValType>)> {
        match &self.backend {
            LinkedBackend::Bytecode { libs, .. } => {
                let f = libs
                    .get(self.entry_lib)?
                    .funcs
                    .get(self.entry_func as usize)?;
                Some((f.num_params as usize, f.result_types.first().copied()))
            }
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            LinkedBackend::Cranelift { .. } => None,
        }
    }

    /// True if the linked program's default entry satisfies [`temen_ir::child_entry_ok`]
    /// for §14 child-domain spawn (`#3331`).
    pub fn child_entry_ok(&self) -> bool {
        self.child_entry_ok
    }

    /// True if this linked program targets the Bytecode backend.
    pub fn is_bytecode(&self) -> bool {
        matches!(self.backend, LinkedBackend::Bytecode { .. })
    }

    /// The ordered bytecode [`temen_bytecode::Code`] units backing this Stage 4 PIC program
    /// (`lib 0` is the program unit, followed by its linked shared libraries; `#3589`).
    pub fn bytecode_libs(&self) -> Option<&[Arc<temen_bytecode::Code>]> {
        match &self.backend {
            LinkedBackend::Bytecode { libs, .. } => Some(libs.as_slice()),
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            LinkedBackend::Cranelift { .. } => None,
        }
    }

    /// True if this linked program targets the Cranelift JIT backend.
    pub fn is_cranelift(&self) -> bool {
        !self.is_bytecode()
    }

    /// Look up an exported symbol across all linked libraries, returning `(lib_idx, local_func)`.
    pub fn export_func(&self, name: &str) -> Option<(usize, u32)> {
        self.exports.get(name).copied()
    }

    /// Merged powerbox manifest imports retained across all linked libraries.
    pub fn merged_imports(&self) -> &[Import] {
        &self.merged_imports
    }

    /// Merged type section across all linked libraries.
    pub fn merged_types(&self) -> &[TypeEntry] {
        &self.merged_types
    }

    /// Linked linear-memory window size (`log2` bytes), if any library declared memory.
    pub fn memory_size_log2(&self) -> Option<u8> {
        self.memory_size_log2
    }

    /// Per-library assigned function dispatch-table base slots.
    pub fn func_bases(&self) -> &[u32] {
        &self.fbases
    }

    /// Per-library assigned 64 KiB-aligned linear-memory data bases.
    pub fn data_bases(&self) -> &[u64] {
        &self.dbases
    }

    /// Per-library assigned 16-byte-aligned TLS block offsets.
    pub fn tls_bases(&self) -> &[u64] {
        &self.tls_bases
    }

    /// Program-wide `data.top` stack base above all linked libraries' data and TLS.
    pub fn entry_sp(&self) -> u64 {
        self.entry_sp
    }

    /// Materialize a fresh per-domain [`LinkedDomainSeed`] targeting `(entry_lib, entry_func)`.
    /// Allocates fresh per-domain GOTs / dispatch tables while sharing immutable code `Arc`s.
    pub(crate) fn materialize_domain_seed(
        &self,
        entry_lib: usize,
        entry_func: u32,
        table_log2: u8,
    ) -> Result<LinkedDomainSeed, LibraryLinkError> {
        match &self.backend {
            LinkedBackend::Bytecode { libs, gots } => {
                let lib = libs.get(entry_lib).ok_or(LibraryLinkError::InvalidEntry {
                    lib_idx: entry_lib,
                    func_idx: entry_func,
                })?;
                if (entry_func as usize) >= lib.funcs.len() {
                    return Err(LibraryLinkError::InvalidEntry {
                        lib_idx: entry_lib,
                        func_idx: entry_func,
                    });
                }
                let (fn_table, _) =
                    BytecodeFnTable::new_linked(libs.clone(), gots.clone(), entry_lib, table_log2);
                Ok(LinkedDomainSeed {
                    engine: Engine::Bytecode(Arc::clone(lib)),
                    memory_size_log2: self.memory_size_log2,
                    initial_data: Arc::clone(&self.initial_data),
                    merged_imports: Arc::clone(&self.merged_imports),
                    merged_types: Arc::clone(&self.merged_types),
                    bytecode_fn_table: Some(fn_table),
                    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                    kernel_fn_table: None,
                })
            }
            #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
            LinkedBackend::Cranelift {
                libs,
                got_words,
                call_targets,
            } => {
                let lib = libs.get(entry_lib).ok_or(LibraryLinkError::InvalidEntry {
                    lib_idx: entry_lib,
                    func_idx: entry_func,
                })?;
                if (entry_func as usize) >= lib.own_records.len() {
                    return Err(LibraryLinkError::InvalidEntry {
                        lib_idx: entry_lib,
                        func_idx: entry_func,
                    });
                }
                let (fn_table, _) = temen_jit::kernel_engine::KernelFnTable::new_linked(
                    libs.clone(),
                    got_words.clone(),
                    call_targets.clone(),
                    entry_lib,
                    table_log2,
                );
                Ok(LinkedDomainSeed {
                    engine: Engine::Cranelift(Arc::clone(lib)),
                    memory_size_log2: self.memory_size_log2,
                    initial_data: Arc::clone(&self.initial_data),
                    merged_imports: Arc::clone(&self.merged_imports),
                    merged_types: Arc::clone(&self.merged_types),
                    bytecode_fn_table: None,
                    kernel_fn_table: Some(fn_table),
                })
            }
        }
    }
}

/// Per-domain instantiation seed built from a [`LinkedProgram`] and passed into
/// `DomainWorld::new_in_runtime_inner` (one code path, zero duplicated domain setup).
pub(crate) struct LinkedDomainSeed {
    pub(crate) engine: Engine,
    pub(crate) memory_size_log2: Option<u8>,
    pub(crate) initial_data: Arc<[Data]>,
    pub(crate) merged_imports: Arc<[Import]>,
    pub(crate) merged_types: Arc<[TypeEntry]>,
    pub(crate) bytecode_fn_table: Option<Arc<BytecodeFnTable>>,
    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    pub(crate) kernel_fn_table: Option<Arc<temen_jit::kernel_engine::KernelFnTable>>,
}

/// Link pre-compiled PIC [`CompiledLibrary`] artifacts into a [`LinkedProgram`], retaining any
/// unresolved imports as merged host/powerbox manifest slots (matching
/// [`temen_ir::link_with_manifest`]).
///
/// When `entry_symbol` is `Some(name)`, the default entry is resolved from the combined export
/// table; when `None`, it defaults to library `0`, function `0`.
pub fn link_libraries(
    libs: &[CompiledLibrary],
    entry_symbol: Option<&str>,
) -> Result<LinkedProgram, LibraryLinkError> {
    link_libraries_impl(libs, entry_symbol, true)
}

/// Link pre-compiled PIC [`CompiledLibrary`] artifacts into a closed [`LinkedProgram`] where any
/// unresolved symbol fails closed with [`LibraryLinkError::Unresolved`] (matching
/// [`temen_ir::link`]).
pub fn link_libraries_closed(
    libs: &[CompiledLibrary],
    entry_symbol: Option<&str>,
) -> Result<LinkedProgram, LibraryLinkError> {
    link_libraries_impl(libs, entry_symbol, false)
}

#[derive(Clone, Copy)]
enum PicImportDisp {
    LibFunc { lib_idx: usize, func_idx: u32 },
    Keep(u32),
}

fn link_libraries_impl(
    libs: &[CompiledLibrary],
    entry_symbol: Option<&str>,
    retain_manifest: bool,
) -> Result<LinkedProgram, LibraryLinkError> {
    if libs.is_empty() {
        return Err(LibraryLinkError::Empty);
    }
    let is_bc = libs[0].is_bytecode();
    if libs.iter().any(|l| l.is_bytecode() != is_bc) {
        return Err(LibraryLinkError::EngineMismatch);
    }

    let views: Vec<PicLibView<'_>> = libs
        .iter()
        .enumerate()
        .map(|(i, l)| PicLibView::from_lib(i, l))
        .collect::<Result<_, _>>()?;

    // 1. Function, data (64 KiB page-aligned), and TLS (16-byte aligned) placement — identical
    //    geometry to `temen_ir::link_with_manifest`.
    let page_align = |x: u64| (x + (POWERBOX_STACK_ALIGN - 1)) & !(POWERBOX_STACK_ALIGN - 1);
    let mut fbases: Vec<u32> = Vec::with_capacity(views.len());
    let mut dbases: Vec<u64> = Vec::with_capacity(views.len());
    let mut ftotal: u32 = 0;
    let mut dtotal: u64 = 0;
    for v in &views {
        fbases.push(ftotal);
        ftotal = ftotal.saturating_add(v.func_count() as u32);
        let dbase = page_align(dtotal);
        dbases.push(dbase);
        dtotal = dbase + v.data_span;
    }

    let mut tls_bases: Vec<u64> = Vec::with_capacity(views.len());
    let mut tls_acc: u64 = 0;
    for v in &views {
        let base = (tls_acc + 15) & !15;
        tls_bases.push(base);
        tls_acc = base + v.tls_span;
    }
    let tls_size = views
        .iter()
        .zip(&tls_bases)
        .map(|(v, &b)| b + v.tls_span)
        .max()
        .unwrap_or(0);
    let (tls_image, tls_root) = if tls_size == 0 {
        (dtotal, dtotal)
    } else {
        let image = page_align(dtotal);
        let root = page_align(image + tls_size);
        dtotal = root + tls_size;
        (image, root)
    };
    let entry_sp = dtotal
        .max(POWERBOX_STACK_ALIGN)
        .div_ceil(POWERBOX_STACK_ALIGN)
        * POWERBOX_STACK_ALIGN;

    // 2. Unified symbol namespace: exported functions, plain data, TLS, and synthetic TLS bounds.
    let mut funcs_tab: BTreeMap<String, (usize, u32, u32)> = BTreeMap::new();
    let mut funcs_global_tab: BTreeMap<String, u32> = BTreeMap::new();
    let mut data_tab: BTreeMap<String, u64> = BTreeMap::new();
    let mut tls_tab: BTreeMap<String, u64> = BTreeMap::new();
    let mut exports_map: BTreeMap<String, (usize, u32)> = BTreeMap::new();

    for (lib_idx, v) in views.iter().enumerate() {
        let fbase = fbases[lib_idx];
        let dbase = dbases[lib_idx];
        let tbase = tls_bases[lib_idx];
        for (name, local) in v.unit_exports {
            let local = *local;
            if (local as usize) >= v.func_count() {
                return Err(LibraryLinkError::BadExport {
                    symbol: name.clone(),
                    index: local,
                });
            }
            let global = fbase + local;
            if funcs_tab
                .insert(name.clone(), (lib_idx, local, global))
                .is_some()
                || data_tab.contains_key(name)
                || tls_tab.contains_key(name)
            {
                return Err(LibraryLinkError::DuplicateSymbol(name.clone()));
            }
            funcs_global_tab.insert(name.clone(), global);
            exports_map.insert(name.clone(), (lib_idx, local));
        }
        for e in v.data_exports {
            let (tab, addr) = if e.tls {
                (&mut tls_tab, tbase + e.offset)
            } else {
                (&mut data_tab, dbase + e.offset)
            };
            if tab.insert(e.name.clone(), addr).is_some() {
                return Err(LibraryLinkError::DuplicateSymbol(e.name.clone()));
            }
        }
    }
    let has_data_top = views.iter().any(|v| v.layout.uses_data_top);
    let memory_size_log2 = views
        .iter()
        .filter_map(|v| v.memory_size_log2)
        .max()
        .map(|declared| {
            let cover = if has_data_top {
                entry_sp + POWERBOX_STACK_RESERVE
            } else {
                dtotal
            };
            let need = if cover <= 1 {
                0
            } else {
                (64 - (cover - 1).leading_zeros()) as u8
            };
            declared.max(need)
        });
    let heap_base = memory_size_log2.map_or(entry_sp, |l| 1u64 << l);
    for (name, addr) in [
        (TLS_IMAGE_SYM, tls_image),
        (TLS_END_SYM, tls_image + tls_size),
        (TLS_ROOT_SYM, tls_root),
        (HEAP_BASE_SYM, heap_base),
    ] {
        if data_tab.insert(name.into(), addr).is_some() {
            return Err(LibraryLinkError::DuplicateSymbol(name.into()));
        }
    }
    if let Some(name) = data_tab
        .keys()
        .chain(tls_tab.keys())
        .find(|n| funcs_tab.contains_key(*n))
        .or_else(|| tls_tab.keys().find(|n| data_tab.contains_key(*n)))
    {
        return Err(LibraryLinkError::DuplicateSymbol(name.clone()));
    }

    // 3. Merge type sections (concatenated with per-library `tbase`) and check impl_export names.
    let mut tbases: Vec<u32> = Vec::with_capacity(views.len());
    let mut merged_types: Vec<TypeEntry> = Vec::new();
    let mut seen_impls: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    for v in &views {
        let tbase = merged_types.len() as u32;
        tbases.push(tbase);
        merged_types.extend(v.types.iter().map(|t| {
            match t {
                TypeEntry::Func(ft) => TypeEntry::Func(ft.clone()),
                TypeEntry::Interface(ops) => TypeEntry::Interface(
                    ops.iter()
                        .map(|op| IfaceOp {
                            name: op.name.clone(),
                            ty: tbase + op.ty,
                        })
                        .collect(),
                ),
            }
        }));
        for e in v.impl_exports {
            if funcs_tab.contains_key(&e.name)
                || data_tab.contains_key(&e.name)
                || !seen_impls.insert(&e.name)
            {
                return Err(LibraryLinkError::DuplicateSymbol(e.name.clone()));
            }
        }
    }

    // 4. Partition every library's imports into cross-library direct calls (with canonical 64-bit
    //    `TypeId` verification!) vs retained powerbox manifest imports (structurally deduped).
    let mut merged_imports: Vec<Import> = Vec::new();
    let mut merged_shapes: Vec<ResolvedShape> = Vec::new();
    let mut merged_by_name: BTreeMap<String, u32> = BTreeMap::new();
    let mut disps: Vec<Vec<PicImportDisp>> = Vec::with_capacity(views.len());

    for (lib_idx, v) in views.iter().enumerate() {
        let tbase = tbases[lib_idx];
        let mut d = Vec::with_capacity(v.imports.len());
        for imp in v.imports {
            if let Some(&(dst_lib, dst_local, _)) = funcs_tab.get(&imp.name) {
                if imp.mode == ImportMode::Rebindable {
                    return Err(LibraryLinkError::ImportShapeMismatch(format!(
                        "rebindable import `{}` cannot resolve to exported library function",
                        imp.name
                    )));
                }
                let ImportShape::Func(ty_idx) = imp.shape else {
                    return Err(LibraryLinkError::ImportShapeMismatch(format!(
                        "interface import `{}` cannot resolve to exported library function",
                        imp.name
                    )));
                };
                let Some(TypeEntry::Func(ft)) = v.types.get(ty_idx as usize) else {
                    return Err(LibraryLinkError::ImportShapeMismatch(format!(
                        "import `{}` has a malformed function type reference",
                        imp.name
                    )));
                };
                let expected = TypeId::of_func_type(ft);
                let actual =
                    views[dst_lib]
                        .func_type_id(dst_local)
                        .ok_or(LibraryLinkError::BadExport {
                            symbol: imp.name.clone(),
                            index: dst_local,
                        })?;
                if expected != actual {
                    return Err(LibraryLinkError::SignatureMismatch {
                        symbol: imp.name.clone(),
                        expected,
                        actual,
                    });
                }
                d.push(PicImportDisp::LibFunc {
                    lib_idx: dst_lib,
                    func_idx: dst_local,
                });
                continue;
            }
            if !retain_manifest {
                return Err(LibraryLinkError::Unresolved(imp.name.clone()));
            }
            let shape = resolve_import_shape_from_types(v.types, imp.shape).ok_or_else(|| {
                LibraryLinkError::ImportShapeMismatch(format!(
                    "import `{}` has a malformed type-section reference",
                    imp.name
                ))
            })?;
            if let Some(&j) = merged_by_name.get(&imp.name) {
                let prev = &merged_imports[j as usize];
                if prev.mode != imp.mode || merged_shapes[j as usize] != shape {
                    return Err(LibraryLinkError::ImportShapeMismatch(format!(
                        "libraries disagree on import `{}` (structural shape or mode)",
                        imp.name
                    )));
                }
                d.push(PicImportDisp::Keep(j));
            } else {
                let j = merged_imports.len() as u32;
                merged_imports.push(Import {
                    name: imp.name.clone(),
                    shape: match imp.shape {
                        ImportShape::Func(t) => ImportShape::Func(tbase + t),
                        ImportShape::Interface(t) => ImportShape::Interface(tbase + t),
                    },
                    mode: imp.mode,
                });
                merged_shapes.push(shape);
                merged_by_name.insert(imp.name.clone(), j);
                d.push(PicImportDisp::Keep(j));
            }
        }
        disps.push(d);
    }

    // 5. Relocate each library's static data and TLS segments without touching any code.
    let mut initial_data: Vec<Data> = Vec::new();
    for (lib_idx, v) in views.iter().enumerate() {
        let (relocated_data, relocated_tls) = relocate_pic_data(
            v.raw_data,
            v.raw_tls,
            v.data_ptrs,
            v.data_funcrefs,
            v.data_funcref_slots,
            dbases[lib_idx],
            fbases[lib_idx],
            &data_tab,
            &tls_tab,
            &funcs_global_tab,
        )?;
        initial_data.extend(relocated_data);
        let tbase = tls_bases[lib_idx];
        for t in relocated_tls {
            let at = tbase + t.offset;
            initial_data.push(Data {
                offset: tls_root + at,
                readonly: false,
                bytes: t.bytes.clone(),
            });
            initial_data.push(Data {
                offset: tls_image + at,
                readonly: true,
                bytes: t.bytes,
            });
        }
    }

    // 6. Resolve entry `(entry_lib, entry_func)`.
    let (entry_lib, entry_func) = match entry_symbol {
        Some(sym) => {
            let &(li, fi, _) = funcs_tab
                .get(sym)
                .ok_or_else(|| LibraryLinkError::Unresolved(sym.to_string()))?;
            (li, fi)
        }
        None => {
            if views[0].func_count() == 0 {
                return Err(LibraryLinkError::InvalidEntry {
                    lib_idx: 0,
                    func_idx: 0,
                });
            }
            (0, 0)
        }
    };

    // 7. Build engine-specific immutable GOT templates from the single resolved symbol tables.
    let backend = if is_bc {
        let mut bc_libs: Vec<Arc<Code>> = Vec::with_capacity(views.len());
        let mut bc_gots: Vec<BytecodeGot> = Vec::with_capacity(views.len());
        for (lib_idx, v) in views.iter().enumerate() {
            let c = match v.lib {
                CompiledLibrary::Bytecode(c) => c,
                #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                CompiledLibrary::Cranelift(_) => unreachable!(),
            };
            bc_libs.push(Arc::clone(c));
            let mut data_syms = Vec::with_capacity(v.layout.data_syms.len());
            for (name, is_tls) in &v.layout.data_syms {
                data_syms.push(lookup_data_sym(name, *is_tls, &data_tab, &tls_tab)?);
            }
            let mut ref_syms = Vec::with_capacity(v.layout.ref_syms.len());
            for name in &v.layout.ref_syms {
                let &(_, _, global) = funcs_tab
                    .get(name)
                    .ok_or_else(|| LibraryLinkError::Unresolved(name.clone()))?;
                ref_syms.push(global);
            }
            let mut call_syms = Vec::with_capacity(v.layout.call_syms.len());
            for &imp_idx in &v.layout.call_syms {
                let disp = disps[lib_idx][imp_idx as usize];
                call_syms.push(match disp {
                    PicImportDisp::LibFunc { lib_idx, func_idx } => BytecodeGotCall::LibFunc {
                        lib_idx: lib_idx as u32,
                        func_idx,
                    },
                    PicImportDisp::Keep(slot) => BytecodeGotCall::Import {
                        domain_import_slot: slot,
                    },
                });
            }
            let import_slots: Vec<u32> = disps[lib_idx]
                .iter()
                .map(|d| match *d {
                    PicImportDisp::Keep(slot) => slot,
                    PicImportDisp::LibFunc { .. } => u32::MAX,
                })
                .collect();
            bc_gots.push(BytecodeGot {
                data_base: dbases[lib_idx],
                tls_base: tls_bases[lib_idx],
                data_top: entry_sp,
                ref_func_base: fbases[lib_idx],
                type_base: tbases[lib_idx],
                data_syms: data_syms.into_boxed_slice(),
                ref_syms: ref_syms.into_boxed_slice(),
                call_syms: call_syms.into_boxed_slice(),
                import_slots: import_slots.into_boxed_slice(),
            });
        }
        LinkedBackend::Bytecode {
            libs: bc_libs,
            gots: bc_gots,
        }
    } else {
        #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
        {
            use temen_jit::kernel_engine::{CompiledKernelModule, LinkedCallTarget};
            let mut k_libs: Vec<Arc<CompiledKernelModule>> = Vec::with_capacity(views.len());
            let mut got_words_all: Vec<Vec<u64>> = Vec::with_capacity(views.len());
            let mut call_targets_all: Vec<Vec<LinkedCallTarget>> = Vec::with_capacity(views.len());
            for (lib_idx, v) in views.iter().enumerate() {
                let CompiledLibrary::Cranelift(c) = v.lib else {
                    unreachable!()
                };
                k_libs.push(Arc::clone(c));
                let mut words = vec![0u64; v.layout.total_words()];
                words[0] = dbases[lib_idx];
                words[1] = tls_bases[lib_idx];
                words[2] = entry_sp;
                words[3] = u64::from(fbases[lib_idx]);
                words[4] = u64::from(tbases[lib_idx]);
                words[5] = lib_idx as u64;
                for (i, (name, is_tls)) in v.layout.data_syms.iter().enumerate() {
                    words[v.layout.data_sym_word(i)] =
                        lookup_data_sym(name, *is_tls, &data_tab, &tls_tab)?;
                }
                for (i, name) in v.layout.ref_syms.iter().enumerate() {
                    let &(_, _, global) = funcs_tab
                        .get(name)
                        .ok_or_else(|| LibraryLinkError::Unresolved(name.clone()))?;
                    words[v.layout.ref_sym_word(i)] = u64::from(global);
                }
                let mut targets = Vec::with_capacity(v.layout.call_syms.len());
                for (ci, &imp_idx) in v.layout.call_syms.iter().enumerate() {
                    let disp = disps[lib_idx][imp_idx as usize];
                    targets.push(match disp {
                        PicImportDisp::LibFunc { lib_idx, func_idx } => {
                            LinkedCallTarget::LibFunc { lib_idx, func_idx }
                        }
                        PicImportDisp::Keep(_) => LinkedCallTarget::CapThunk { call_sym_idx: ci },
                    });
                }
                for (imp_idx, disp) in disps[lib_idx].iter().enumerate() {
                    let slot = match *disp {
                        PicImportDisp::Keep(slot) => slot,
                        PicImportDisp::LibFunc { .. } => u32::MAX,
                    };
                    words[v.layout.import_slot_word(imp_idx as u32)] = u64::from(slot);
                }
                got_words_all.push(words);
                call_targets_all.push(targets);
            }
            LinkedBackend::Cranelift {
                libs: k_libs,
                got_words: got_words_all,
                call_targets: call_targets_all,
            }
        }
        #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
        {
            return Err(LibraryLinkError::EngineMismatch);
        }
    };

    let child_entry_ok = views[entry_lib]
        .func_type_id(entry_func)
        .is_some_and(|tid| {
            use temen_ir::{FuncType, ValType};
            const CANDIDATES: &[(&[ValType], &[ValType])] = &[
                (&[], &[]),
                (&[], &[ValType::I32]),
                (&[], &[ValType::I64]),
                (&[ValType::I64], &[ValType::I64]),
                (&[ValType::I64, ValType::I64], &[ValType::I64]),
            ];
            CANDIDATES.iter().any(|(p, r)| {
                temen_ir::child_entry_ok(p, r)
                    && TypeId::of_func_type(&FuncType {
                        params: p.to_vec(),
                        results: r.to_vec(),
                    }) == tid
            })
        });

    let mut digest_buf = Vec::with_capacity(32 + views.len() * 32);
    digest_buf.extend_from_slice(b"temen-pic-prog-v1");
    digest_buf.extend_from_slice(&(entry_lib as u32).to_le_bytes());
    digest_buf.extend_from_slice(&entry_func.to_le_bytes());
    digest_buf.extend_from_slice(&(views.len() as u32).to_le_bytes());
    for v in &views {
        digest_buf.extend_from_slice(&v.lib.digest());
    }
    let program_digest = digest256(&digest_buf);

    Ok(LinkedProgram {
        backend,
        entry_lib,
        entry_func,
        child_entry_ok,
        exports: exports_map,
        memory_size_log2,
        initial_data: initial_data.into(),
        merged_imports: merged_imports.into(),
        merged_types: merged_types.into(),
        fbases,
        dbases,
        tls_bases,
        entry_sp,
        program_digest,
    })
}
