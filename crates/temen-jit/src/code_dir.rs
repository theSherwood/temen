//! temen#2452 — compiled code kept on disk ([`CodeDir`]), so a later process's compile of the same
//! image defines the code an earlier one emitted instead of compiling it.
//!
//! The code a compile emits names no address in its process (D70): each host function it calls is
//! a symbol, bound when the code is linked. So each function's bytes and relocations, the targets
//! by name ([`EmittedCode`]), link into any later process through the same relocation step
//! `JITModule` runs on code it just compiled. A [`CodeDir`] keeps them in a directory only its owner
//! can write, one file per compile, named by what the code depends on ([`root_key`],
//! [`child_key`]). A file that fails its checksum, or was kept by another build of temen or for
//! another CPU, is a miss, and the compile that follows overwrites it.

use crate::JitError;
use cranelift_codegen::binemit::Reloc;
use cranelift_codegen::ir::LibCall;
use cranelift_jit::JITModule;
use cranelift_module::{FuncId, Linkage, Module, ModuleReloc, ModuleRelocTarget};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The code a compile emitted for the module's functions, in definition order: what a
/// [`CodeDir`] keeps.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct EmittedCode {
    funcs: Vec<EmittedFn>,
    tramps: Vec<EmittedFn>,
}

#[derive(Clone, Debug, PartialEq)]
struct EmittedFn {
    align: u64,
    bytes: Vec<u8>,
    relocs: Vec<EmittedReloc>,
}

#[derive(Clone, Debug, PartialEq)]
struct EmittedReloc {
    offset: u32,
    kind: Reloc,
    addend: i64,
    target: Target,
}

/// What a relocation names, by what a later process can bind it by.
#[derive(Clone, Debug, PartialEq)]
enum Target {
    /// Function `i` of the module, in declaration order.
    Func(u32),
    /// A host function, by its symbol name.
    Import(String),
    /// A Cranelift libcall, by name.
    LibCall(String),
}

/// The relocations kept code may carry: those the JIT's code uses on the targets it runs on. Code
/// with any other is not kept.
const KINDS: [Reloc; 7] = [
    Reloc::Abs4,
    Reloc::Abs8,
    Reloc::X86PCRel4,
    Reloc::X86CallPCRel4,
    Reloc::Arm64Call,
    Reloc::Aarch64AdrPrelPgHi21,
    Reloc::Aarch64AddAbsLo12Nc,
];

impl EmittedCode {
    pub(crate) fn func_lens(&self) -> impl Iterator<Item = usize> + '_ {
        self.funcs.iter().map(|f| f.bytes.len())
    }

    pub(crate) fn tramp_lens(&self) -> impl Iterator<Item = usize> + '_ {
        self.tramps.iter().map(|f| f.bytes.len())
    }

    fn capture_fn(
        module: &JITModule,
        ids: &[FuncId],
        align: u64,
        bytes: &[u8],
        relocs: &[ModuleReloc],
    ) -> Option<EmittedFn> {
        let relocs: Option<Vec<EmittedReloc>> = relocs
            .iter()
            .map(|r| {
                let target = match &r.name {
                    ModuleRelocTarget::User {
                        namespace: 0,
                        index,
                    } => {
                        let decl = module
                            .declarations()
                            .get_function_decl(FuncId::from_u32(*index));
                        if decl.linkage == Linkage::Import {
                            Target::Import(decl.name.clone()?)
                        } else if let Ok(pos) = ids.binary_search_by_key(index, |id| id.as_u32()) {
                            Target::Func(pos as u32)
                        } else {
                            return None;
                        }
                    }
                    ModuleRelocTarget::LibCall(lc) => Target::LibCall(lc.to_string()),
                    _ => return None,
                };
                KINDS.contains(&r.kind).then_some(EmittedReloc {
                    offset: r.offset,
                    kind: r.kind,
                    addend: r.addend,
                    target,
                })
            })
            .collect();
        Some(EmittedFn {
            align,
            bytes: bytes.to_vec(),
            relocs: relocs?,
        })
    }

    /// Keep the function `module` defined from `bytes` (aligned to `align`) and `relocs`, whose
    /// module declared its functions as `ids`. `false` when the code names something a later
    /// process could not bind by name: then the compile's code is not kept.
    pub(crate) fn push(
        &mut self,
        module: &JITModule,
        ids: &[FuncId],
        align: u64,
        bytes: &[u8],
        relocs: &[ModuleReloc],
    ) -> bool {
        match Self::capture_fn(module, ids, align, bytes, relocs) {
            Some(f) => {
                self.funcs.push(f);
                true
            }
            None => false,
        }
    }

    /// Keep a signature-deduplicated C-ABI entry trampoline (`Entry::Host`, `#3415`).
    pub(crate) fn push_tramp(
        &mut self,
        module: &JITModule,
        ids: &[FuncId],
        align: u64,
        bytes: &[u8],
        relocs: &[ModuleReloc],
    ) -> bool {
        match Self::capture_fn(module, ids, align, bytes, relocs) {
            Some(f) => {
                self.tramps.push(f);
                true
            }
            None => false,
        }
    }

    /// Whether this code can be defined in a module whose functions are `ids`, signature trampolines
    /// are `tramp_ids`, and whose host imports are resolved by `resolve_import`.
    pub(crate) fn fits_with(
        &self,
        ids: &[FuncId],
        tramp_ids: &[FuncId],
        resolve_import: &dyn Fn(&str) -> Option<cranelift_codegen::ir::Signature>,
    ) -> bool {
        self.funcs.len() == ids.len()
            && self.tramps.len() == tramp_ids.len()
            && self
                .funcs
                .iter()
                .chain(self.tramps.iter())
                .flat_map(|f| &f.relocs)
                .all(|r| match &r.target {
                    Target::Func(i) => (*i as usize) < ids.len(),
                    Target::Import(name) => resolve_import(name).is_some(),
                    Target::LibCall(name) => name.parse::<LibCall>().is_ok(),
                })
    }

    /// Validate and define the module's guest functions and signature trampolines from kept code,
    /// resolving host imports through `resolve_import`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn replay_with(
        &self,
        module: &mut JITModule,
        ids: &[FuncId],
        tramp_ids: &[FuncId],
        resolve_import: &dyn Fn(&str) -> Option<cranelift_codegen::ir::Signature>,
        guest: &crate::validate::Guest,
        callee: &(dyn Fn(u32) -> Option<crate::validate::Contract> + Sync),
        sret: &(dyn Fn(usize) -> Option<u32> + Sync),
    ) -> Result<Option<usize>, JitError> {
        let backend = |e: cranelift_module::ModuleError| JitError::Backend(e.to_string());
        let cc = module.isa().default_call_conv();
        let n_funcs = self.funcs.len().min(ids.len());
        let n_tramps = self.tramps.len().min(tramp_ids.len());
        let mut import_ids: std::collections::HashMap<&str, FuncId> =
            std::collections::HashMap::new();
        for f in self.funcs[..n_funcs].iter().chain(&self.tramps[..n_tramps]) {
            for r in &f.relocs {
                if let Target::Import(name) = &r.target {
                    if !import_ids.contains_key(name.as_str()) {
                        let sig = resolve_import(name).ok_or_else(|| {
                            JitError::Backend(format!("kept code names {name}, which is not bound"))
                        })?;
                        let id = module
                            .declare_function(name, Linkage::Import, &sig)
                            .map_err(backend)?;
                        import_ids.insert(name.as_str(), id);
                    }
                }
            }
        }
        let build_relocs = |f: &EmittedFn| -> Result<Vec<ModuleReloc>, JitError> {
            let mut relocs = Vec::with_capacity(f.relocs.len());
            for r in &f.relocs {
                let name = match &r.target {
                    Target::Func(idx) => ModuleRelocTarget::user(0, ids[*idx as usize].as_u32()),
                    Target::Import(name) => {
                        let id = import_ids[name.as_str()];
                        ModuleRelocTarget::user(0, id.as_u32())
                    }
                    Target::LibCall(name) => {
                        ModuleRelocTarget::LibCall(name.parse().map_err(|()| {
                            JitError::Backend(format!("kept code names libcall {name}"))
                        })?)
                    }
                };
                relocs.push(ModuleReloc {
                    offset: r.offset,
                    kind: r.kind,
                    name,
                    addend: r.addend,
                });
            }
            Ok(relocs)
        };
        let check_one = |i: usize| -> Result<Option<crate::validate::CheckedCode<'_>>, JitError> {
            if i < n_funcs {
                let f = &self.funcs[i];
                let id = ids[i];
                let relocs = build_relocs(f)?;
                let frame = crate::validate::Frame {
                    stack_args: callee(id.as_u32()).and_then(|c| c.pops),
                    sret_results: sret(i),
                };
                Ok(crate::validate::check_bytes(
                    f.align,
                    &f.bytes,
                    relocs,
                    crate::validate::Entry::Guest(guest),
                    callee,
                    cc,
                    frame,
                )
                .ok())
            } else {
                let f = &self.tramps[i - n_funcs];
                let relocs = build_relocs(f)?;
                Ok(crate::validate::check_bytes(
                    f.align,
                    &f.bytes,
                    relocs,
                    crate::validate::Entry::Host,
                    callee,
                    cc,
                    crate::validate::Frame::UNKNOWN,
                )
                .ok())
            }
        };

        enum ReplayErr {
            Fatal(JitError),
            Rejected,
        }
        let checked = match crate::par_try_map(
            n_funcs + n_tramps,
            || (),
            |i, _| match check_one(i) {
                Ok(Some(code)) => Ok(code),
                Ok(None) => Err(ReplayErr::Rejected),
                Err(e) => Err(ReplayErr::Fatal(e)),
            },
        ) {
            Ok(v) => v,
            Err(ReplayErr::Rejected) => return Ok(None),
            Err(ReplayErr::Fatal(e)) => return Err(e),
        };

        let mut bytes = 0;
        for (i, code) in checked.iter().enumerate() {
            if i < n_funcs {
                bytes += self.funcs[i].bytes.len();
                crate::validate::define_checked(module, ids[i], code)?;
            } else {
                let ti = i - n_funcs;
                bytes += self.tramps[ti].bytes.len();
                crate::validate::define_checked(module, tramp_ids[ti], code)?;
            }
        }
        Ok(Some(bytes))
    }

    fn encode_list(out: &mut Vec<u8>, list: &[EmittedFn]) {
        fn str(out: &mut Vec<u8>, s: &str) {
            out.extend((s.len() as u32).to_le_bytes());
            out.extend(s.as_bytes());
        }
        out.extend((list.len() as u32).to_le_bytes());
        for f in list {
            out.extend(f.align.to_le_bytes());
            out.extend((f.bytes.len() as u32).to_le_bytes());
            out.extend(&f.bytes);
            out.extend((f.relocs.len() as u32).to_le_bytes());
            for r in &f.relocs {
                out.extend(r.offset.to_le_bytes());
                out.push(KINDS.iter().position(|k| *k == r.kind).unwrap_or(0) as u8);
                out.extend(r.addend.to_le_bytes());
                match &r.target {
                    Target::Func(i) => {
                        out.push(0);
                        out.extend(i.to_le_bytes());
                    }
                    Target::Import(name) => {
                        out.push(1);
                        str(out, name);
                    }
                    Target::LibCall(name) => {
                        out.push(2);
                        str(out, name);
                    }
                }
            }
        }
    }

    fn decode_list(r: &mut Reader<'_>) -> Option<Vec<EmittedFn>> {
        let mut list = Vec::new();
        for _ in 0..r.u32()? {
            let align = r.u64()?;
            let len = r.u32()? as usize;
            let code = r.take(len)?.to_vec();
            let mut relocs = Vec::new();
            for _ in 0..r.u32()? {
                let offset = r.u32()?;
                let kind = *KINDS.get(r.u8()? as usize)?;
                let addend = r.u64()? as i64;
                let target = match r.u8()? {
                    0 => Target::Func(r.u32()?),
                    1 => Target::Import(r.str()?),
                    2 => Target::LibCall(r.str()?),
                    _ => return None,
                };
                relocs.push(EmittedReloc {
                    offset,
                    kind,
                    addend,
                    target,
                });
            }
            list.push(EmittedFn {
                align,
                bytes: code,
                relocs,
            });
        }
        Some(list)
    }

    fn encode(&self, out: &mut Vec<u8>) {
        Self::encode_list(out, &self.funcs);
        Self::encode_list(out, &self.tramps);
    }

    /// The code `bytes` encodes, all of it; `None` for anything else.
    fn decode(bytes: &[u8]) -> Option<EmittedCode> {
        let mut r = Reader(bytes);
        let funcs = Self::decode_list(&mut r)?;
        let tramps = Self::decode_list(&mut r)?;
        r.0.is_empty().then_some(EmittedCode { funcs, tramps })
    }
}

/// Reads an encoding front to back; each read is `None` past its end.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.0.len() < n {
            return None;
        }
        let (head, rest) = self.0.split_at(n);
        self.0 = rest;
        Some(head)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn u64(&mut self) -> Option<u64> {
        Some(u64::from_le_bytes(self.take(8)?.try_into().ok()?))
    }
    fn str(&mut self) -> Option<String> {
        let len = self.u32()? as usize;
        String::from_utf8(self.take(len)?.to_vec()).ok()
    }
}

/// The key a `temen-runtime` [`crate::kernel_engine::CompiledKernelModule`] is kept under:
/// canonical module `digest`, confinement `bound_mode`, and §2.2 `demand_paged` + host `page_size`.
#[cfg(not(loom))]
pub(crate) fn kernel_key(
    digest: &[u8; 32],
    bound_mode: u8,
    demand_paged: bool,
    page_size: u64,
    trailing_guard: u64,
    min_reserved: u64,
) -> [u8; 32] {
    let mut k = b"temen-jit kernel\0".to_vec();
    k.extend(digest);
    k.push(bound_mode);
    k.push(u8::from(demand_paged));
    k.extend(page_size.to_le_bytes());
    k.extend(trailing_guard.to_le_bytes());
    k.extend(min_reserved.to_le_bytes());
    temen_encode::digest256(&k)
}

/// A directory of compiled code (temen#2452). A compile handed one keeps its code there, and a later
/// compile of the same image, in this process or another, defines that code instead of compiling
/// it.
///
/// The code is input to the escape-TCB, so it is kept only where its owner alone can write: the
/// directory must be this user's and writable by no one else, and so must each file read from it.
/// A file whose checksum fails, or that was kept by another build of temen or for another CPU, is a
/// miss. temen's build is the executable it runs in, by device, inode, size and modification time:
/// a temen linked into a shared library must not keep code. The directory holds one file per image
/// and compile shape, which a later build overwrites; what else it holds is its owner's to clear.
#[derive(Clone)]
pub struct CodeDir(Arc<DirInner>);

struct DirInner {
    path: PathBuf,
    /// What kept code must have been kept for: this build of temen on this CPU ([`stamp`]).
    stamp: [u8; 32],
}

/// The bytes a kept file starts with, its format's version after them.
const MAGIC: &[u8; 8] = b"temenjit";
const VERSION: u32 = 2;

impl CodeDir {
    /// The directory at `path`, made (only its owner can enter it) if it does not exist. Fails
    /// unless it is a directory owned by this user and writable by no one else, and on a target
    /// with no such permissions (only unix keeps code).
    pub fn open(path: impl Into<PathBuf>) -> std::io::Result<CodeDir> {
        let path = path.into();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            std::fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(&path)?;
            let meta = std::fs::metadata(&path)?;
            if !meta.is_dir() || !owner_only(&meta) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::PermissionDenied,
                    format!(
                        "{}: compiled code is kept only in a directory its owner alone can write",
                        path.display()
                    ),
                ));
            }
            Ok(CodeDir(Arc::new(DirInner {
                path,
                stamp: stamp()?,
            })))
        }
        #[cfg(not(unix))]
        {
            let _ = path;
            Err(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "compiled code is kept on unix only",
            ))
        }
    }

    /// Where it is.
    pub fn path(&self) -> &Path {
        &self.0.path
    }

    fn file(&self, key: &[u8; 32]) -> PathBuf {
        let name: String = key.iter().map(|b| format!("{b:02x}")).collect();
        self.0.path.join(name)
    }

    /// The code kept under `key`, if a file holds it intact, its owner's alone, for this build on
    /// this CPU.
    pub(crate) fn load(&self, key: &[u8; 32]) -> Option<EmittedCode> {
        use std::io::Read;
        let mut bytes = Vec::new();
        open_owned(&self.file(key))?.read_to_end(&mut bytes).ok()?;
        let body = bytes.len().checked_sub(32)?;
        let (body, sum) = bytes.split_at(body);
        if temen_encode::digest256(body) != *sum {
            return None;
        }
        let mut r = Reader(body);
        (r.take(8)? == MAGIC
            && r.u32()? == VERSION
            && r.take(32)? == key
            && r.take(32)? == self.0.stamp.as_slice())
        .then(|| EmittedCode::decode(r.0))?
    }

    /// Keep `code` under `key`, replacing what the directory held under it: written aside, then
    /// renamed into place, so a reader sees one file or the other whole. A failure keeps nothing:
    /// a later compile compiles.
    pub(crate) fn keep(&self, key: &[u8; 32], code: &EmittedCode) {
        use std::io::Write;
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let mut bytes = MAGIC.to_vec();
        bytes.extend(VERSION.to_le_bytes());
        bytes.extend(key);
        bytes.extend(self.0.stamp);
        code.encode(&mut bytes);
        let sum = temen_encode::digest256(&bytes);
        bytes.extend(sum);
        let file = self.file(key);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let aside = file.with_extension(format!("{}.{n}.tmp", std::process::id()));
        let kept = create_owned(&aside)
            .and_then(|mut f| f.write_all(&bytes))
            .and_then(|()| std::fs::rename(&aside, &file));
        if kept.is_err() {
            let _ = std::fs::remove_file(&aside);
        }
    }
}

/// The regular file at `path`, not through a symlink, if it is this user's and writable by no one
/// else.
#[cfg(unix)]
fn open_owned(path: &Path) -> Option<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .ok()?;
    let meta = file.metadata().ok()?;
    (meta.is_file() && owner_only(&meta)).then_some(file)
}

/// A new file at `path`, not through a symlink, that only this user can read or write.
#[cfg(unix)]
fn create_owned(path: &Path) -> std::io::Result<std::fs::File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
}

/// Whether `meta` is this user's and writable by no one else.
#[cfg(unix)]
fn owner_only(meta: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::MetadataExt;
    // SAFETY: `geteuid` reads the process's effective user id; it cannot fail.
    meta.uid() == unsafe { libc::geteuid() } && meta.mode() & 0o022 == 0
}

/// Off unix no file is owned in that sense, so none is read and none kept ([`CodeDir::open`]
/// refuses there).
#[cfg(not(unix))]
fn open_owned(_: &Path) -> Option<std::fs::File> {
    None
}

#[cfg(not(unix))]
fn create_owned(_: &Path) -> std::io::Result<std::fs::File> {
    Err(std::io::ErrorKind::Unsupported.into())
}

/// What code this process keeps is valid for: this build of temen (the executable it runs in) on
/// this CPU (the ISA the JIT compiles for, with its flags) and this host page size, which a window's
/// guard offset and a demand-paged child's page check bake in (#2164).
#[cfg(unix)]
fn stamp() -> std::io::Result<[u8; 32]> {
    use std::os::unix::fs::MetadataExt;
    let exe = std::fs::metadata(std::env::current_exe()?)?;
    let isa = crate::jit_isa().map_err(|e| std::io::Error::other(format!("{e:?}")))?;
    let mut s = Vec::new();
    for n in [exe.dev(), exe.ino(), exe.size()] {
        s.extend(n.to_le_bytes());
    }
    s.extend(exe.mtime().to_le_bytes());
    s.extend(exe.mtime_nsec().to_le_bytes());
    s.extend((crate::mem::page_size() as u64).to_le_bytes());
    s.extend(format!("{}\n{}\n", isa.triple(), isa.flags()).as_bytes());
    for flag in isa.isa_flags() {
        s.extend(format!("{flag}\n").as_bytes());
    }
    Ok(temen_encode::digest256(&s))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Code of two functions, the first naming each kind of target.
    fn sample() -> EmittedCode {
        let reloc = |offset, kind, addend, target| EmittedReloc {
            offset,
            kind,
            addend,
            target,
        };
        EmittedCode {
            funcs: vec![
                EmittedFn {
                    align: 16,
                    bytes: (0..40).collect(),
                    relocs: vec![
                        reloc(2, Reloc::Abs8, 0, Target::Import("temen.cap_thunk".into())),
                        reloc(13, Reloc::X86CallPCRel4, -4, Target::Func(1)),
                        reloc(30, Reloc::Abs8, 0, Target::LibCall("CeilF64".into())),
                    ],
                },
                EmittedFn {
                    align: 1,
                    bytes: vec![0xc3],
                    relocs: vec![],
                },
            ],
            tramps: vec![EmittedFn {
                align: 16,
                bytes: vec![0x90, 0xc3],
                relocs: vec![],
            }],
        }
    }

    #[test]
    fn kept_code_decodes_to_what_was_encoded_and_nothing_else() {
        let mut bytes = Vec::new();
        sample().encode(&mut bytes);
        assert_eq!(EmittedCode::decode(&bytes), Some(sample()));
        for n in 0..bytes.len() {
            assert_eq!(
                EmittedCode::decode(&bytes[..n]),
                None,
                "its first {n} bytes"
            );
        }
        bytes.push(0);
        assert_eq!(EmittedCode::decode(&bytes), None, "a byte past its end");
    }

    #[test]
    fn code_fits_only_a_link_that_binds_all_it_names() {
        let sig = cranelift_codegen::ir::Signature::new(cranelift_codegen::isa::CallConv::Fast);
        let ids: Vec<FuncId> = (0..2).map(FuncId::from_u32).collect();
        let tramps: Vec<FuncId> = vec![FuncId::from_u32(10)];
        let bound = |name: &str| (name == "temen.cap_thunk").then(|| sig.clone());
        let unbound = |_: &str| None;
        assert!(sample().fits_with(&ids, &tramps, &bound));
        assert!(
            !sample().fits_with(&ids, &tramps, &unbound),
            "no `call.cap` thunk is bound"
        );
        assert!(
            !sample().fits_with(&ids[..1], &tramps, &bound),
            "code of more functions than the module's"
        );
        assert!(
            !sample().fits_with(&ids, &[], &bound),
            "code of more trampolines than the module's"
        );
        for name in ["temen.nothing", "temen.fast_cap.3.8.1.1"] {
            let mut code = sample();
            code.funcs[0].relocs[0].target = Target::Import(name.into());
            assert!(
                !code.fits_with(&ids, &tramps, &bound),
                "{name}, which nothing binds"
            );
        }
        let mut code = sample();
        code.funcs[0].relocs[2].target = Target::LibCall("Nothing".into());
        assert!(!code.fits_with(&ids, &tramps, &bound), "no such libcall");
    }

    #[cfg(unix)]
    #[test]
    fn code_is_read_back_only_under_its_key_for_its_build() {
        let path = std::env::temp_dir().join(format!("temen-jit-keys-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        let dir = CodeDir::open(&path).expect("open");
        let (key, other) = ([7; 32], [8; 32]);
        dir.keep(&key, &sample());
        assert_eq!(dir.load(&key), Some(sample()));
        assert_eq!(dir.load(&other), None, "nothing is kept under another key");
        std::fs::rename(dir.file(&key), dir.file(&other)).expect("rename");
        assert_eq!(
            dir.load(&other),
            None,
            "a file names the key its code was kept under"
        );
        std::fs::rename(dir.file(&other), dir.file(&key)).expect("rename");
        let elsewhere = CodeDir(Arc::new(DirInner {
            path: path.clone(),
            stamp: [0; 32],
        }));
        assert_eq!(
            elsewhere.load(&key),
            None,
            "code kept by another build of temen, or for another CPU"
        );
        let _ = std::fs::remove_dir_all(&path);
    }

    #[cfg(all(unix, target_arch = "x86_64", not(loom)))]
    #[test]
    fn poisoned_code_dir_replay_falls_back_to_fresh_compile_and_heals_cache() {
        use crate::kernel_engine::{compile_kernel_module_cached, BoundMode, KernelMemory};
        let path =
            std::env::temp_dir().join(format!("temen-jit-poisoned-replay-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        let dir = CodeDir::open(&path).expect("open");

        let m = temen_text::parse_module(
            "func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = i64.const 1\n  \
             v2 = i64.add v0 v1\n  return v2\n  }\n}\n",
        )
        .expect("parse");
        let digest = temen_encode::digest256(&temen_encode::encode_module(&m));
        // `compile_kernel_module_cached` compiles with `freezable = true` (`mode_tag = 0 | 2`).
        let key = kernel_key(
            &digest,
            2,
            false,
            crate::mem::page_size() as u64,
            crate::mem::trailing_guard() as u64,
            0,
        );

        let compile =
            || compile_kernel_module_cached(&m, BoundMode::DynamicVmCtx, false, Some(&dir));
        let run41 = |km: &crate::kernel_engine::CompiledKernelModule| {
            let mem = KernelMemory::empty();
            let poll = std::sync::atomic::AtomicU64::new(0);
            let mut fuel = temen_kernel::FuelCell::unlimited();
            let mut tls = 0i64;
            let br: Arc<dyn crate::kernel_engine::KernelBridge> =
                Arc::new(crate::LeafBridge::default());
            let out = km
                .run_entry(0, &[41], &mem, &poll, &mut fuel, &mut tls, br)
                .expect("run");
            assert_eq!(out, vec![42]);
        };

        // 1. Cold compile populates the cache with valid, validated machine code.
        let km1 = compile().expect("cold compile");
        assert!(!km1.replayed_from_code_dir());
        run41(&km1);
        let good = dir.load(&key).expect("cold compile kept code");

        // 2. Tamper with the cached file: valid checksum/stamp/key/fits, but injects `syscall`.
        let mut poisoned = good.clone();
        poisoned.funcs[0].bytes = vec![0x0f, 0x05, 0xc3];
        poisoned.funcs[0].relocs.clear();
        dir.keep(&key, &poisoned);
        assert_eq!(dir.load(&key), Some(poisoned.clone()));

        // 3. Re-compiling against the poisoned dir rejects poisoned code as a cache miss,
        //    falls back to a fresh compile, runs cleanly, and overwrites the poisoned entry.
        let km2 = compile().expect("fallback compile after poisoned replay");
        assert!(!km2.replayed_from_code_dir());
        run41(&km2);
        let healed = dir.load(&key).expect("healed cache entry");
        assert_ne!(healed, poisoned, "poisoned cache entry must be overwritten");
        assert_eq!(healed.funcs[0].bytes, good.funcs[0].bytes);

        // 4. Subsequent compile replays the healed cache cleanly.
        let km3 = compile().expect("healed replay compile");
        assert!(km3.replayed_from_code_dir());
        run41(&km3);

        let _ = std::fs::remove_dir_all(&path);
    }
}
