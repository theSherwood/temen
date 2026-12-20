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
///
/// Host import and libcall symbol names are interned once per module (`#3458`) so relocations stay
/// fixed-size `Copy` records with zero per-relocation heap allocations or repeated strings on disk.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct EmittedCode {
    imports: Vec<String>,
    libcalls: Vec<String>,
    funcs: Vec<EmittedFn>,
    tramps: Vec<EmittedFn>,
    /// Cached Stage 4 PIC layout + `pic_unit_flags` bitmask (`#3470`), populated for PIC
    /// libraries so warm `CodeDir` hits skip scanning function bodies altogether.
    pub(crate) pic_facts: Option<(temen_ir::PicLayout, u8)>,
}

#[derive(Clone, Debug, PartialEq)]
struct EmittedFn {
    align: u64,
    bytes: Vec<u8>,
    relocs: Vec<EmittedReloc>,
    /// Compact untrusted proof-carrying validator witness (`#3475`), empty for trampolines or
    /// functions without join/loop-header blocks.
    witness: Vec<u8>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EmittedReloc {
    offset: u32,
    kind: Reloc,
    addend: i64,
    target: Target,
}

/// What a relocation names, by what a later process can bind it by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Target {
    /// Function `i` of the module, in declaration order.
    Func(u32),
    /// Host function symbol index into [`EmittedCode::imports`].
    Import(u32),
    /// Cranelift libcall index into [`EmittedCode::libcalls`].
    LibCall(u32),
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

fn intern_sym(table: &mut Vec<String>, name: &str) -> u32 {
    if let Some(pos) = table.iter().position(|s| s == name) {
        return pos as u32;
    }
    let idx = table.len() as u32;
    table.push(name.to_owned());
    idx
}

/// Summary of a batch-parallel lazy [`CodeDir`] replay (`#3467`, `#2825`): every valid populated
/// signature entry trampoline and guest function in the cached sparse `EmittedCode`.
pub(crate) struct LazyReplayBatch {
    pub(crate) tramp_bytes: usize,
    pub(crate) func_bytes: usize,
    pub(crate) replayed_tramps: Vec<(usize, usize)>,
    pub(crate) replayed_funcs: Vec<(usize, usize)>,
}

impl EmittedCode {
    /// Allocate a sparse [`EmittedCode`] with `n_funcs` empty function slots and `n_tramps` empty
    /// signature-trampoline slots (for lazy per-function and per-signature population into
    /// [`CodeDir`], `#3458`, `#2825`).
    pub(crate) fn with_empty_slots(n_funcs: usize, n_tramps: usize) -> Self {
        let empty = || EmittedFn {
            align: 0,
            bytes: Vec::new(),
            relocs: Vec::new(),
            witness: Vec::new(),
        };
        Self {
            imports: Vec::new(),
            libcalls: Vec::new(),
            funcs: vec![empty(); n_funcs],
            tramps: vec![empty(); n_tramps],
            pic_facts: None,
        }
    }

    pub(crate) fn func_count(&self) -> usize {
        self.funcs.len()
    }

    pub(crate) fn func_lens(&self) -> impl Iterator<Item = usize> + '_ {
        self.funcs.iter().map(|f| f.bytes.len())
    }

    pub(crate) fn tramp_lens(&self) -> impl Iterator<Item = usize> + '_ {
        self.tramps.iter().map(|f| f.bytes.len())
    }

    /// True if function slot `idx` holds cached machine code (non-empty bytes).
    #[cfg(test)]
    pub(crate) fn has_func(&self, idx: usize) -> bool {
        self.funcs.get(idx).is_some_and(|f| !f.bytes.is_empty())
    }

    /// True if signature trampoline slot `idx` holds cached machine code (non-empty bytes).
    #[cfg(test)]
    pub(crate) fn has_tramp(&self, idx: usize) -> bool {
        self.tramps.get(idx).is_some_and(|f| !f.bytes.is_empty())
    }

    /// Store one lazily compiled function into slot `idx` (`#3458`, `#3475`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn set_func(
        &mut self,
        idx: usize,
        module: &JITModule,
        ids: &[FuncId],
        align: u64,
        bytes: &[u8],
        relocs: &[ModuleReloc],
        witness: &[u8],
    ) -> bool {
        if idx >= self.funcs.len() || bytes.is_empty() {
            return false;
        }
        match self.capture_fn(module, ids, align, bytes, relocs, witness) {
            Some(f) => {
                self.funcs[idx] = f;
                true
            }
            None => false,
        }
    }

    /// Store one lazily compiled signature entry trampoline into slot `idx` (`#2825`).
    pub(crate) fn set_tramp(
        &mut self,
        idx: usize,
        module: &JITModule,
        ids: &[FuncId],
        align: u64,
        bytes: &[u8],
        relocs: &[ModuleReloc],
    ) -> bool {
        if idx >= self.tramps.len() || bytes.is_empty() {
            return false;
        }
        match self.capture_fn(module, ids, align, bytes, relocs, &[]) {
            Some(f) => {
                self.tramps[idx] = f;
                true
            }
            None => false,
        }
    }

    fn merge_fn_list(
        dst_list: &mut [EmittedFn],
        src_list: &[EmittedFn],
        imp_map: &[u32],
        lc_map: &[u32],
    ) {
        for (dst, src) in dst_list.iter_mut().zip(src_list) {
            if !dst.bytes.is_empty() || src.bytes.is_empty() {
                continue;
            }
            let mut relocs = Vec::with_capacity(src.relocs.len());
            let mut valid = true;
            for r in &src.relocs {
                let target = match r.target {
                    Target::Func(i) => Target::Func(i),
                    Target::Import(i) => match imp_map.get(i as usize).copied() {
                        Some(mapped) => Target::Import(mapped),
                        None => {
                            valid = false;
                            break;
                        }
                    },
                    Target::LibCall(i) => match lc_map.get(i as usize).copied() {
                        Some(mapped) => Target::LibCall(mapped),
                        None => {
                            valid = false;
                            break;
                        }
                    },
                };
                relocs.push(EmittedReloc {
                    offset: r.offset,
                    kind: r.kind,
                    addend: r.addend,
                    target,
                });
            }
            if valid {
                *dst = EmittedFn {
                    align: src.align,
                    bytes: src.bytes.clone(),
                    relocs,
                    witness: src.witness.clone(),
                };
            }
        }
    }

    /// Merge populated function and trampoline slots from `other` into empty slots of `self`
    /// (used before writing a lazy `CodeDir` entry back to disk so sequential/concurrent runs
    /// union their compiled functions and signature trampolines, `#3458`, `#2825`). Requires
    /// matching function and trampoline counts.
    pub(crate) fn merge_from(&mut self, other: &EmittedCode) {
        if other.funcs.len() != self.funcs.len() || other.tramps.len() != self.tramps.len() {
            return;
        }
        if self.pic_facts.is_none() {
            self.pic_facts = other.pic_facts.clone();
        }
        let imp_map: Vec<u32> = other
            .imports
            .iter()
            .map(|s| intern_sym(&mut self.imports, s))
            .collect();
        let lc_map: Vec<u32> = other
            .libcalls
            .iter()
            .map(|s| intern_sym(&mut self.libcalls, s))
            .collect();
        Self::merge_fn_list(&mut self.funcs, &other.funcs, &imp_map, &lc_map);
        Self::merge_fn_list(&mut self.tramps, &other.tramps, &imp_map, &lc_map);
    }

    fn capture_fn(
        &mut self,
        module: &JITModule,
        ids: &[FuncId],
        align: u64,
        bytes: &[u8],
        relocs: &[ModuleReloc],
        witness: &[u8],
    ) -> Option<EmittedFn> {
        let mut out = Vec::with_capacity(relocs.len());
        for r in relocs {
            let target = match &r.name {
                ModuleRelocTarget::User {
                    namespace: 0,
                    index,
                } => {
                    let decl = module
                        .declarations()
                        .get_function_decl(FuncId::from_u32(*index));
                    if decl.linkage == Linkage::Import {
                        Target::Import(intern_sym(&mut self.imports, decl.name.as_deref()?))
                    } else if let Ok(pos) = ids.binary_search_by_key(index, |id| id.as_u32()) {
                        Target::Func(pos as u32)
                    } else {
                        return None;
                    }
                }
                ModuleRelocTarget::LibCall(lc) => {
                    let name = lc.to_string();
                    Target::LibCall(intern_sym(&mut self.libcalls, &name))
                }
                _ => return None,
            };
            if !KINDS.contains(&r.kind) {
                return None;
            }
            out.push(EmittedReloc {
                offset: r.offset,
                kind: r.kind,
                addend: r.addend,
                target,
            });
        }
        Some(EmittedFn {
            align,
            bytes: bytes.to_vec(),
            relocs: out,
            witness: witness.to_vec(),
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
        witness: &[u8],
    ) -> bool {
        match self.capture_fn(module, ids, align, bytes, relocs, witness) {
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
        match self.capture_fn(module, ids, align, bytes, relocs, &[]) {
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
                .imports
                .iter()
                .all(|name| resolve_import(name).is_some())
            && self
                .libcalls
                .iter()
                .all(|name| name.parse::<LibCall>().is_ok())
            && self
                .funcs
                .iter()
                .chain(self.tramps.iter())
                .flat_map(|f| &f.relocs)
                .all(|r| match r.target {
                    Target::Func(i) => (i as usize) < ids.len(),
                    Target::Import(i) => (i as usize) < self.imports.len(),
                    Target::LibCall(i) => (i as usize) < self.libcalls.len(),
                })
    }

    fn resolve_tables(
        &self,
        module: &mut JITModule,
        resolve_import: &dyn Fn(&str) -> Option<cranelift_codegen::ir::Signature>,
    ) -> Result<(Vec<FuncId>, Vec<LibCall>), JitError> {
        let backend = |e: cranelift_module::ModuleError| JitError::Backend(e.to_string());
        let mut import_ids: Vec<FuncId> = Vec::with_capacity(self.imports.len());
        for name in &self.imports {
            let sig = resolve_import(name).ok_or_else(|| {
                JitError::Backend(format!("kept code names {name}, which is not bound"))
            })?;
            let id = module
                .declare_function(name, Linkage::Import, &sig)
                .map_err(backend)?;
            import_ids.push(id);
        }
        let mut parsed_libcalls: Vec<LibCall> = Vec::with_capacity(self.libcalls.len());
        for name in &self.libcalls {
            let lc = name
                .parse()
                .map_err(|()| JitError::Backend(format!("kept code names libcall {name}")))?;
            parsed_libcalls.push(lc);
        }
        Ok((import_ids, parsed_libcalls))
    }

    fn build_relocs(
        f: &EmittedFn,
        ids: &[FuncId],
        import_ids: &[FuncId],
        parsed_libcalls: &[LibCall],
    ) -> Vec<ModuleReloc> {
        let mut relocs = Vec::with_capacity(f.relocs.len());
        for r in &f.relocs {
            let name = match r.target {
                Target::Func(idx) => ModuleRelocTarget::user(0, ids[idx as usize].as_u32()),
                Target::Import(idx) => {
                    ModuleRelocTarget::user(0, import_ids[idx as usize].as_u32())
                }
                Target::LibCall(idx) => ModuleRelocTarget::LibCall(parsed_libcalls[idx as usize]),
            };
            relocs.push(ModuleReloc {
                offset: r.offset,
                kind: r.kind,
                name,
                addend: r.addend,
            });
        }
        relocs
    }

    /// Validate and define every valid populated signature entry trampoline and guest function
    /// in a sparse lazy `CodeDir` entry in ONE parallel pass (`#3467`, `#2825`).
    ///
    /// - Empty trampoline and guest function slots are skipped and remain lazy (compiled on
    ///   demand).
    /// - Populated trampolines and guest functions are validated in parallel via
    ///   [`crate::par_try_map`]. Any single poisoned slot is skipped (left undefined so its slot
    ///   stays null and self-heals via Cranelift on first invocation) rather than discarding valid
    ///   siblings.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn replay_lazy_populated(
        &self,
        module: &mut JITModule,
        ids: &[FuncId],
        tramp_ids: &[FuncId],
        resolve_import: &dyn Fn(&str) -> Option<cranelift_codegen::ir::Signature>,
        guest: &crate::validate::Guest,
        callee: &(dyn Fn(u32) -> Option<crate::validate::Contract> + Sync),
        sret: &(dyn Fn(usize) -> Option<u32> + Sync),
    ) -> Result<Option<LazyReplayBatch>, JitError> {
        let cc = module.isa().default_call_conv();
        let n_funcs = self.funcs.len().min(ids.len());
        let n_tramps = self.tramps.len().min(tramp_ids.len());
        let (import_ids, parsed_libcalls) = self.resolve_tables(module, resolve_import)?;

        let populated_tramps: Vec<usize> = (0..n_tramps)
            .filter(|&i| !self.tramps[i].bytes.is_empty())
            .collect();
        let populated_funcs: Vec<usize> = (0..n_funcs)
            .filter(|&i| !self.funcs[i].bytes.is_empty())
            .collect();

        enum Item<'a> {
            Tramp(Option<crate::validate::CheckedCode<'a>>),
            Func(Option<crate::validate::CheckedCode<'a>>),
        }

        let n_pt = populated_tramps.len();
        let total_items = n_pt + populated_funcs.len();
        let checked: Vec<Item<'_>> = crate::par_try_map(
            total_items,
            crate::validate::CheckScratch::default,
            |i, scratch| -> Result<Item<'_>, ()> {
                if i < n_pt {
                    let ti = populated_tramps[i];
                    let f = &self.tramps[ti];
                    let relocs = Self::build_relocs(f, ids, &import_ids, &parsed_libcalls);
                    let ok_code = crate::validate::check_bytes(
                        f.align,
                        &f.bytes,
                        relocs,
                        crate::validate::Entry::Host,
                        callee,
                        cc,
                        crate::validate::Frame::UNKNOWN,
                        &f.witness,
                        Some(scratch),
                    )
                    .ok();
                    Ok(Item::Tramp(ok_code))
                } else {
                    let fi = populated_funcs[i - n_pt];
                    let f = &self.funcs[fi];
                    let id = ids[fi];
                    let relocs = Self::build_relocs(f, ids, &import_ids, &parsed_libcalls);
                    let frame = crate::validate::Frame {
                        stack_args: callee(id.as_u32()).and_then(|c| c.pops),
                        sret_results: sret(fi),
                    };
                    let ok_code = crate::validate::check_bytes(
                        f.align,
                        &f.bytes,
                        relocs,
                        crate::validate::Entry::Guest(guest),
                        callee,
                        cc,
                        frame,
                        &f.witness,
                        Some(scratch),
                    )
                    .ok();
                    Ok(Item::Func(ok_code))
                }
            },
        )
        .expect("lazy replay closures are infallible");

        let mut tramp_bytes = 0usize;
        let mut func_bytes = 0usize;
        let mut replayed_tramps = Vec::with_capacity(n_pt);
        let mut replayed_funcs = Vec::with_capacity(populated_funcs.len());
        for (i, item) in checked.iter().enumerate() {
            match item {
                Item::Tramp(Some(code)) => {
                    let ti = populated_tramps[i];
                    let len = self.tramps[ti].bytes.len();
                    tramp_bytes = tramp_bytes.saturating_add(len);
                    crate::validate::define_checked(module, tramp_ids[ti], code)?;
                    replayed_tramps.push((ti, len));
                }
                Item::Func(Some(code)) => {
                    let fi = populated_funcs[i - n_pt];
                    let len = self.funcs[fi].bytes.len();
                    func_bytes = func_bytes.saturating_add(len);
                    crate::validate::define_checked(module, ids[fi], code)?;
                    replayed_funcs.push((fi, len));
                }
                Item::Tramp(None) | Item::Func(None) => {
                    // Poisoned slot: leave undefined so `ensure_trampoline_compiled` /
                    // `ensure_func_compiled` self-heals via Cranelift on first invocation and
                    // overwrites on flush.
                }
            }
        }
        Ok(Some(LazyReplayBatch {
            tramp_bytes,
            func_bytes,
            replayed_tramps,
            replayed_funcs,
        }))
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
        let cc = module.isa().default_call_conv();
        let n_funcs = self.funcs.len().min(ids.len());
        let n_tramps = self.tramps.len().min(tramp_ids.len());
        let (import_ids, parsed_libcalls) = self.resolve_tables(module, resolve_import)?;
        let check_one = |i: usize,
                         scratch: &mut crate::validate::CheckScratch|
         -> Result<Option<crate::validate::CheckedCode<'_>>, JitError> {
            if i < n_funcs {
                let f = &self.funcs[i];
                if f.bytes.is_empty() {
                    return Ok(None);
                }
                let id = ids[i];
                let relocs = Self::build_relocs(f, ids, &import_ids, &parsed_libcalls);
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
                    &f.witness,
                    Some(scratch),
                )
                .ok())
            } else {
                let f = &self.tramps[i - n_funcs];
                if f.bytes.is_empty() {
                    return Ok(None);
                }
                let relocs = Self::build_relocs(f, ids, &import_ids, &parsed_libcalls);
                Ok(crate::validate::check_bytes(
                    f.align,
                    &f.bytes,
                    relocs,
                    crate::validate::Entry::Host,
                    callee,
                    cc,
                    crate::validate::Frame::UNKNOWN,
                    &f.witness,
                    Some(scratch),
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
            crate::validate::CheckScratch::default,
            |i, scratch| match check_one(i, scratch) {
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

    fn encode_syms(out: &mut Vec<u8>, syms: &[String]) {
        out.extend((syms.len() as u32).to_le_bytes());
        for s in syms {
            out.extend((s.len() as u32).to_le_bytes());
            out.extend(s.as_bytes());
        }
    }

    fn decode_syms(r: &mut Reader<'_>) -> Option<Vec<String>> {
        let count = r.u32()? as usize;
        let mut syms = Vec::with_capacity(count.min(r.0.len() / 4));
        for _ in 0..count {
            syms.push(r.str()?);
        }
        Some(syms)
    }

    fn encode_list(out: &mut Vec<u8>, list: &[EmittedFn]) {
        out.extend((list.len() as u32).to_le_bytes());
        for f in list {
            out.extend(f.align.to_le_bytes());
            out.extend((f.bytes.len() as u32).to_le_bytes());
            out.extend(&f.bytes);
            out.extend((f.relocs.len() as u32).to_le_bytes());
            for r in &f.relocs {
                let kind_bits = (KINDS.iter().position(|k| *k == r.kind).unwrap_or(0) as u8) & 0x07;
                let (tag_bits, idx) = match r.target {
                    Target::Func(i) => (0u8, i),
                    Target::Import(i) => (1u8, i),
                    Target::LibCall(i) => (2u8, i),
                };
                let addend_bits = if r.addend == 0 {
                    0u8
                } else if r.addend == -4 {
                    1u8
                } else if i32::try_from(r.addend).is_ok() {
                    2u8
                } else {
                    3u8
                };
                let flags = kind_bits | (tag_bits << 3) | (addend_bits << 5);
                out.extend(r.offset.to_le_bytes());
                out.push(flags);
                out.extend(idx.to_le_bytes());
                match addend_bits {
                    0 | 1 => {}
                    2 => out.extend((r.addend as i32).to_le_bytes()),
                    _ => out.extend(r.addend.to_le_bytes()),
                }
            }
            out.extend((f.witness.len() as u32).to_le_bytes());
            out.extend(&f.witness);
        }
    }

    fn decode_list(r: &mut Reader<'_>) -> Option<Vec<EmittedFn>> {
        let count = r.u32()? as usize;
        let mut list = Vec::with_capacity(count.min(r.0.len() / 20));
        for _ in 0..count {
            let align = r.u64()?;
            let len = r.u32()? as usize;
            let code = r.take(len)?.to_vec();
            let rcount = r.u32()? as usize;
            let mut relocs = Vec::with_capacity(rcount.min(r.0.len() / 9));
            for _ in 0..rcount {
                let offset = r.u32()?;
                let flags = r.u8()?;
                if flags & 0x80 != 0 {
                    return None;
                }
                let kind = *KINDS.get((flags & 0x07) as usize)?;
                let target_tag = (flags >> 3) & 0x03;
                let addend_bits = (flags >> 5) & 0x03;
                let idx = r.u32()?;
                let target = match target_tag {
                    0 => Target::Func(idx),
                    1 => Target::Import(idx),
                    2 => Target::LibCall(idx),
                    _ => return None,
                };
                let addend = match addend_bits {
                    0 => 0,
                    1 => -4,
                    2 => i64::from(r.u32()? as i32),
                    3 => r.u64()? as i64,
                    _ => unreachable!(),
                };
                relocs.push(EmittedReloc {
                    offset,
                    kind,
                    addend,
                    target,
                });
            }
            let wlen = r.u32()? as usize;
            let witness = r.take(wlen)?.to_vec();
            list.push(EmittedFn {
                align,
                bytes: code,
                relocs,
                witness,
            });
        }
        Some(list)
    }

    fn encode_pic_facts(out: &mut Vec<u8>, pic_facts: Option<&(temen_ir::PicLayout, u8)>) {
        match pic_facts {
            None => out.push(0),
            Some((layout, flags)) => {
                out.push(1);
                out.push(*flags);
                out.push(u8::from(layout.uses_data_top));
                out.extend(layout.num_imports.to_le_bytes());
                out.extend((layout.data_syms.len() as u32).to_le_bytes());
                for (name, tls) in &layout.data_syms {
                    out.extend((name.len() as u32).to_le_bytes());
                    out.extend(name.as_bytes());
                    out.push(u8::from(*tls));
                }
                Self::encode_syms(out, &layout.ref_syms);
                out.extend((layout.call_syms.len() as u32).to_le_bytes());
                for &idx in &layout.call_syms {
                    out.extend(idx.to_le_bytes());
                }
            }
        }
    }

    fn decode_pic_facts(r: &mut Reader<'_>) -> Option<Option<(temen_ir::PicLayout, u8)>> {
        match r.u8()? {
            0 => Some(None),
            1 => {
                let flags = r.u8()?;
                let uses_data_top = match r.u8()? {
                    0 => false,
                    1 => true,
                    _ => return None,
                };
                let num_imports = r.u32()?;
                let n_data = r.u32()? as usize;
                let mut data_syms = Vec::with_capacity(n_data.min(256));
                for _ in 0..n_data {
                    let name = r.str()?;
                    let tls = match r.u8()? {
                        0 => false,
                        1 => true,
                        _ => return None,
                    };
                    data_syms.push((name, tls));
                }
                let ref_syms = Self::decode_syms(r)?;
                let n_calls = r.u32()? as usize;
                let mut call_syms = Vec::with_capacity(n_calls.min(256));
                for _ in 0..n_calls {
                    call_syms.push(r.u32()?);
                }
                Some(Some((
                    temen_ir::PicLayout {
                        data_syms,
                        ref_syms,
                        call_syms,
                        num_imports,
                        uses_data_top,
                    },
                    flags,
                )))
            }
            _ => None,
        }
    }

    fn encode(&self, out: &mut Vec<u8>) {
        Self::encode_syms(out, &self.imports);
        Self::encode_syms(out, &self.libcalls);
        Self::encode_list(out, &self.funcs);
        Self::encode_list(out, &self.tramps);
        Self::encode_pic_facts(out, self.pic_facts.as_ref());
    }

    /// The code `bytes` encodes, all of it; `None` for anything else.
    fn decode(bytes: &[u8]) -> Option<EmittedCode> {
        let mut r = Reader(bytes);
        let imports = Self::decode_syms(&mut r)?;
        let libcalls = Self::decode_syms(&mut r)?;
        let funcs = Self::decode_list(&mut r)?;
        let tramps = Self::decode_list(&mut r)?;
        let pic_facts = Self::decode_pic_facts(&mut r)?;
        r.0.is_empty().then_some(EmittedCode {
            imports,
            libcalls,
            funcs,
            tramps,
            pic_facts,
        })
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
const VERSION: u32 = 5;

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
        let (mut file, size) = open_owned(&self.file(key))?;
        let mut bytes = Vec::with_capacity(usize::try_from(size).ok()?.saturating_add(1));
        file.read_to_end(&mut bytes).ok()?;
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
/// else, together with its byte length for pre-sized reads.
#[cfg(unix)]
fn open_owned(path: &Path) -> Option<(std::fs::File, u64)> {
    use std::os::unix::fs::OpenOptionsExt;
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_NOFOLLOW)
        .open(path)
        .ok()?;
    let meta = file.metadata().ok()?;
    let len = meta.len();
    (meta.is_file() && owner_only(&meta)).then_some((file, len))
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
fn open_owned(_: &Path) -> Option<(std::fs::File, u64)> {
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

    /// Code of two functions, the first naming each kind of target and all addend encodings.
    fn sample() -> EmittedCode {
        let reloc = |offset, kind, addend, target| EmittedReloc {
            offset,
            kind,
            addend,
            target,
        };
        EmittedCode {
            imports: vec!["temen.cap_thunk".into()],
            libcalls: vec!["CeilF64".into()],
            funcs: vec![
                EmittedFn {
                    align: 16,
                    bytes: (0..40).collect(),
                    relocs: vec![
                        reloc(2, Reloc::Abs8, 0, Target::Import(0)),
                        reloc(13, Reloc::X86CallPCRel4, -4, Target::Func(1)),
                        reloc(22, Reloc::Abs8, 1234, Target::Import(0)),
                        reloc(30, Reloc::Abs8, 1_i64 << 40, Target::LibCall(0)),
                    ],
                    witness: vec![1, 2, 3],
                },
                EmittedFn {
                    align: 1,
                    bytes: vec![0xc3],
                    relocs: vec![],
                    witness: vec![],
                },
            ],
            tramps: vec![EmittedFn {
                align: 16,
                bytes: vec![0x90, 0xc3],
                relocs: vec![],
                witness: vec![],
            }],
            pic_facts: None,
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
            code.imports[0] = name.into();
            assert!(
                !code.fits_with(&ids, &tramps, &bound),
                "{name}, which nothing binds"
            );
        }
        let mut code = sample();
        code.libcalls[0] = "Nothing".into();
        assert!(!code.fits_with(&ids, &tramps, &bound), "no such libcall");

        // Out-of-range table indices are rejected fail-closed.
        let mut bad_imp = sample();
        bad_imp.funcs[0].relocs[0].target = Target::Import(9);
        assert!(!bad_imp.fits_with(&ids, &tramps, &bound));
        let mut bad_lc = sample();
        bad_lc.funcs[0].relocs[3].target = Target::LibCall(9);
        assert!(!bad_lc.fits_with(&ids, &tramps, &bound));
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

    #[test]
    fn sparse_emitted_code_round_trip_and_merge_from() {
        let mut a = EmittedCode::with_empty_slots(3, 2);
        a.imports.push("krt_fuel_refill".into());
        a.libcalls.push("FloorF64".into());
        a.funcs[0] = EmittedFn {
            align: 16,
            bytes: vec![0x90, 0xc3],
            relocs: vec![EmittedReloc {
                offset: 0,
                kind: Reloc::Abs8,
                addend: 0,
                target: Target::Import(0),
            }],
            witness: vec![1, 0, 0],
        };
        a.tramps[0] = EmittedFn {
            align: 16,
            bytes: vec![0xc3],
            relocs: vec![],
            witness: vec![],
        };

        let mut b = EmittedCode::with_empty_slots(3, 2);
        b.imports.push("krt_cap_call".into());
        b.imports.push("krt_fuel_refill".into());
        b.libcalls.push("CeilF64".into());
        // Slot 0 differs from `a` (receiver must win on conflict).
        b.funcs[0] = EmittedFn {
            align: 16,
            bytes: vec![0xcc],
            relocs: vec![],
            witness: vec![9, 9],
        };
        // Slot 2 is populated only in `b` (must merge and remap Import(0) -> "krt_cap_call").
        b.funcs[2] = EmittedFn {
            align: 16,
            bytes: vec![0x48, 0x31, 0xc0, 0xc3],
            relocs: vec![
                EmittedReloc {
                    offset: 0,
                    kind: Reloc::X86CallPCRel4,
                    addend: -4,
                    target: Target::Import(0),
                },
                EmittedReloc {
                    offset: 2,
                    kind: Reloc::X86CallPCRel4,
                    addend: -4,
                    target: Target::LibCall(0),
                },
            ],
            witness: vec![1, 7, 8],
        };
        b.tramps[1] = EmittedFn {
            align: 16,
            bytes: vec![0x90, 0xc3],
            relocs: vec![],
            witness: vec![],
        };

        a.merge_from(&b);
        assert!(a.has_func(0));
        assert!(!a.has_func(1));
        assert!(a.has_func(2));
        assert!(a.has_tramp(0));
        assert!(a.has_tramp(1));
        assert_eq!(a.tramps[0].bytes, vec![0xc3]);
        assert_eq!(a.tramps[1].bytes, vec![0x90, 0xc3]);
        assert_eq!(a.funcs[0].bytes, vec![0x90, 0xc3], "receiver slot must win");
        assert_eq!(a.funcs[2].bytes, vec![0x48, 0x31, 0xc0, 0xc3]);
        assert_eq!(
            a.funcs[2].relocs[0].target,
            Target::Import(1),
            "merged import must be remapped into receiver's table"
        );
        assert_eq!(a.imports[1], "krt_cap_call");
        assert_eq!(a.funcs[2].relocs[1].target, Target::LibCall(1));
        assert_eq!(a.libcalls[1], "CeilF64");

        // Round-trip through binary wire encoding preserves sparse empty slot 1.
        let mut raw = Vec::new();
        a.encode(&mut raw);
        let decoded = EmittedCode::decode(&raw).expect("decode sparse");
        assert_eq!(decoded, a);
        assert!(!decoded.has_func(1));
    }

    #[cfg(all(unix, target_arch = "x86_64", not(loom)))]
    #[test]
    fn poisoned_lazy_code_dir_heals_only_tampered_function() {
        use crate::kernel_engine::{
            compile_kernel_module_with_opts, BoundMode, KernelCompileOpts, KernelMemory,
        };
        let path = std::env::temp_dir().join(format!(
            "temen-jit-poisoned-lazy-replay-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        let dir = CodeDir::open(&path).expect("open");

        let m = temen_text::parse_module(
            "func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = call 1 (v0)\n  return v1\n  }\n}\n\
             func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = i64.const 1\n  v2 = i64.add v0 v1\n  return v2\n  }\n}\n",
        )
        .expect("parse");
        let digest = temen_encode::digest256(&temen_encode::encode_module(&m));
        // `freezable = true (2) | lazy = true (8) => mode_tag = 10`.
        let key = kernel_key(
            &digest,
            10,
            false,
            crate::mem::page_size() as u64,
            crate::mem::trailing_guard() as u64,
            0,
        );
        let compile = || {
            compile_kernel_module_with_opts(
                &m,
                KernelCompileOpts {
                    bound_mode: BoundMode::DynamicVmCtx,
                    freezable: true,
                    lazy: true,
                    code_dir: Some(&dir),
                    ..Default::default()
                },
            )
        };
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

        // 1. Cold lazy run populates both funcs 0 and 1.
        let km1 = compile().expect("cold");
        run41(&km1);
        km1.flush_code_dir();
        drop(km1);

        // 2. Poison ONLY func 1 with `syscall`; leave func 0 intact.
        let mut poisoned = dir.load(&key).expect("cold kept");
        poisoned.funcs[1].bytes = vec![0x0f, 0x05, 0xc3];
        poisoned.funcs[1].relocs.clear();
        dir.keep(&key, &poisoned);

        // 3. Warm lazy run replays intact func 0 from disk (disk_replays == 1) and compiles ONLY
        //    poisoned func 1 fresh (compiled_count == 1), healing the cache on drop.
        let km2 = compile().expect("warm with poisoned slot");
        assert!(km2.replayed_from_code_dir());
        run41(&km2);
        assert_eq!(km2.lazy_disk_replays(), 1);
        assert_eq!(km2.lazy_compiled_count(), 1);
        drop(km2);

        // 4. Subsequent warm run replays BOTH funcs from disk with 0 compiles.
        let km3 = compile().expect("healed warm");
        assert!(km3.replayed_from_code_dir());
        run41(&km3);
        assert_eq!(km3.lazy_disk_replays(), 2);
        assert_eq!(km3.lazy_compiled_count(), 0);

        let _ = std::fs::remove_dir_all(&path);
    }

    /// #3470: `CodeDir` v4 persists and reloads `EmittedCode::pic_facts` (`PicLayout` +
    /// `pic_unit_flags`) and preserves it across sparse `merge_from`.
    #[test]
    fn code_dir_v4_round_trips_and_merges_pic_facts() {
        let mut emitted = sample();
        let facts = (
            temen_ir::PicLayout {
                data_syms: vec![("g_a".into(), false), ("t_b".into(), true)],
                ref_syms: vec!["fn_c".into()],
                call_syms: vec![0, 2],
                num_imports: 3,
                uses_data_top: true,
            },
            temen_ir::pic_flag::USES_DATA_SELF | temen_ir::pic_flag::USES_REF_FUNC,
        );
        emitted.pic_facts = Some(facts.clone());

        let mut buf = Vec::new();
        emitted.encode(&mut buf);
        let decoded = EmittedCode::decode(&buf).expect("decode v4 with pic_facts");
        assert_eq!(decoded, emitted);
        assert_eq!(decoded.pic_facts.as_ref(), Some(&facts));

        // Merging into an entry without `pic_facts` preserves the cached facts.
        let mut without = sample();
        without.pic_facts = None;
        without.merge_from(&decoded);
        assert_eq!(without.pic_facts.as_ref(), Some(&facts));
    }

    /// #3475: `CodeDir` v5 persists compact untrusted validator witnesses for functions with
    /// join/loop blocks, replays cleanly using the witness, falls back fail-closed if the witness
    /// bytes are corrupted, and rejects poisoned machine code even when paired with an old witness.
    #[cfg(all(unix, target_arch = "x86_64", not(loom)))]
    #[test]
    fn code_dir_v5_pcc_witness_replays_and_rejects_poisoned_code() {
        use crate::kernel_engine::{compile_kernel_module_cached, BoundMode, KernelMemory};
        let path =
            std::env::temp_dir().join(format!("temen-jit-pcc-witness-v5-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        let dir = CodeDir::open(&path).expect("open");

        // Loop summing `0..n` in linear memory so Cranelift emits loop-header & join blocks.
        let m = temen_text::parse_module(
            "memory 16\n\
             func (i64) -> (i64) {\n\
             block 0 (v0: i64) {\n\
               v1 = i64.const 0\n\
               v2 = i64.const 0\n\
               br 1 (v1, v2)\n\
             }\n\
             block 1 (v0: i64, v1: i64) {\n\
               v2 = i64.const 10\n\
               v3 = i64.lt_s v0 v2\n\
               br_if v3 2 (v0, v1) 3 (v1)\n\
             }\n\
             block 2 (v0: i64, v1: i64) {\n\
               v2 = i64.add v1 v0\n\
               v3 = i64.const 1\n\
               v4 = i64.add v0 v3\n\
               br 1 (v4, v2)\n\
             }\n\
             block 3 (v0: i64) {\n\
               return v0\n\
             }\n\
             }\n",
        )
        .expect("parse loop module");
        let digest = temen_encode::digest256(&temen_encode::encode_module(&m));
        let key = kernel_key(
            &digest,
            2,
            false,
            crate::mem::page_size() as u64,
            crate::mem::trailing_guard() as u64,
            1u64 << 16,
        );
        let compile =
            || compile_kernel_module_cached(&m, BoundMode::DynamicVmCtx, false, Some(&dir));
        let run_sum = |km: &crate::kernel_engine::CompiledKernelModule| {
            let mem = KernelMemory::try_new(16, &[]).expect("mem");
            let poll = std::sync::atomic::AtomicU64::new(0);
            let mut fuel = temen_kernel::FuelCell::unlimited();
            let mut tls = 0i64;
            let br: Arc<dyn crate::kernel_engine::KernelBridge> =
                Arc::new(crate::LeafBridge::default());
            let out = km
                .run_entry(0, &[0], &mem, &poll, &mut fuel, &mut tls, br)
                .expect("run");
            assert_eq!(out, vec![45]);
        };

        // 1. Cold compile populates `CodeDir` v5 with a non-empty PCC witness on the loop func.
        let km1 = compile().expect("cold compile");
        assert!(!km1.replayed_from_code_dir());
        run_sum(&km1);
        let good = dir.load(&key).expect("cold compile kept code");
        assert!(
            !good.funcs[0].witness.is_empty(),
            "loop function must persist a non-empty PCC witness in CodeDir v5"
        );

        // 2. Warm replay using the witness succeeds without recompiling.
        let km2 = compile().expect("warm PCC replay");
        assert!(km2.replayed_from_code_dir());
        run_sum(&km2);

        // 3. Corrupting ONLY the witness bytes falls back fail-closed to `propose` + `verify_rpo`
        //    and still replays the intact machine code cleanly.
        let mut bad_witness = good.clone();
        bad_witness.funcs[0].witness = vec![0xff, 0x01, 0x02];
        dir.keep(&key, &bad_witness);
        let km3 = compile().expect("corrupt witness fallback replay");
        assert!(km3.replayed_from_code_dir());
        run_sum(&km3);

        // 4. Poisoning machine code while keeping the old witness MUST fail closed and recompile.
        let mut poisoned = good.clone();
        poisoned.funcs[0].bytes = vec![0x0f, 0x05, 0xc3];
        poisoned.funcs[0].relocs.clear();
        dir.keep(&key, &poisoned);
        let km4 = compile().expect("poisoned code with old witness must recompile");
        assert!(!km4.replayed_from_code_dir());
        run_sum(&km4);

        let _ = std::fs::remove_dir_all(&path);
    }

    #[cfg(all(unix, target_arch = "x86_64", not(loom)))]
    #[test]
    fn lazy_pic_cap_thunks_compile_on_demand_3478() {
        use crate::kernel_engine::{compile_kernel_library_from_wire, KernelCompileOpts};
        use std::sync::atomic::Ordering;
        use temen_ir::{
            Block, CallSym, Export, Func, FuncType, Import, ImportMode, ImportShape, Inst, Module,
            Terminator, TypeEntry, ValType,
        };

        let mut u = Module::default();
        u.funcs.push(Func {
            params: vec![ValType::I64],
            results: vec![ValType::I64],
            blocks: vec![Block {
                parent: 0,
                params: vec![ValType::I64],
                captures: vec![],
                insts: vec![
                    Inst::ConstI32(0),
                    Inst::CallSym(Box::new(CallSym {
                        import: 0,
                        sig: 0,
                        handle: 1,
                        args: vec![0].into_boxed_slice(),
                    })),
                    Inst::CallSym(Box::new(CallSym {
                        import: 1,
                        sig: 0,
                        handle: 1,
                        args: vec![2].into_boxed_slice(),
                    })),
                ],
                term: Terminator::Return(vec![3]),
            }],
        });
        u.types.push(TypeEntry::Func(FuncType {
            params: vec![ValType::I64],
            results: vec![ValType::I64],
        }));
        u.imports.push(Import {
            name: String::from("ext_a"),
            shape: ImportShape::Func(0),
            mode: ImportMode::Required,
        });
        u.imports.push(Import {
            name: String::from("ext_b"),
            shape: ImportShape::Func(0),
            mode: ImportMode::Required,
        });
        u.exports.push(Export {
            name: String::from("entry"),
            func: 0,
        });
        let wire: Arc<[u8]> = Arc::from(temen_encode::encode_unit(&u));

        let km = compile_kernel_library_from_wire(
            wire,
            KernelCompileOpts {
                freezable: false,
                lazy: true,
                ..Default::default()
            },
        )
        .expect("compile lazy pic unit");
        let pm = km.pic_meta.as_ref().expect("PIC unit has pic metadata");
        assert_eq!(pm.call_sym_cap_thunks.len(), 2);
        // Under `lazy: true`, `kpic_cap_{ci}` thunks must not be compiled eagerly.
        assert!(pm.call_sym_cap_thunks[0].load(Ordering::Acquire).is_null());
        assert!(pm.call_sym_cap_thunks[1].load(Ordering::Acquire).is_null());

        // Compiling slot 1 compiles only slot 1 and is idempotent on repeat calls.
        let p1a = km.ensure_cap_thunk_compiled(1).expect("compile thunk 1");
        assert!(!p1a.is_null());
        assert!(pm.call_sym_cap_thunks[0].load(Ordering::Acquire).is_null());
        assert_eq!(
            pm.call_sym_cap_thunks[1].load(Ordering::Acquire),
            p1a as *mut u8
        );
        let p1b = km.ensure_cap_thunk_compiled(1).expect("cached thunk 1");
        assert_eq!(p1a, p1b);
    }

    #[cfg(all(unix, target_arch = "x86_64", not(loom)))]
    #[test]
    fn wire_compile_memory_size_log2_override_keys_and_replays_3478() {
        use crate::kernel_engine::{
            compile_kernel_module_from_wire, KernelCompileOpts, KernelMemory,
        };

        let path =
            std::env::temp_dir().join(format!("temen-jit-mem-override-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        let dir = CodeDir::open(&path).expect("open");

        let m = temen_text::parse_module(
            "memory 16\n\
             func (i64) -> (i64) {\n\
             block 0 (v0: i64) {\n\
               v1 = i64.const 100000\n\
               i64.store v1 v0\n\
               v2 = i64.load v1\n\
               return v2\n\
             }\n\
             }\n",
        )
        .expect("parse");
        let wire: Arc<[u8]> = Arc::from(temen_encode::encode_module(&m));

        // 1. Default window (`1 << 16`): offset 100_000 is out of bounds.
        let km16 = compile_kernel_module_from_wire(
            Arc::clone(&wire),
            KernelCompileOpts {
                freezable: false,
                code_dir: Some(&dir),
                ..Default::default()
            },
        )
        .expect("compile default 16");
        assert_eq!(km16.memory_size_log2, Some(16));
        assert_eq!(km16.min_reserved, 1u64 << 16);

        // 2. Overridden window (`1 << 20`): gets a distinct CodeDir entry, does NOT collide with
        //    the 16-bit entry, and accesses offset 100_000 cleanly.
        let km20_cold = compile_kernel_module_from_wire(
            Arc::clone(&wire),
            KernelCompileOpts {
                freezable: false,
                code_dir: Some(&dir),
                memory_size_log2: Some(20),
                ..Default::default()
            },
        )
        .expect("compile override 20");
        assert!(!km20_cold.replayed_from_code_dir());
        assert_eq!(km20_cold.memory_size_log2, Some(20));
        assert_eq!(km20_cold.min_reserved, 1u64 << 20);

        // 3. Second compile with override 20 replays from CodeDir with the overridden metadata.
        let km20_warm = compile_kernel_module_from_wire(
            wire,
            KernelCompileOpts {
                freezable: false,
                code_dir: Some(&dir),
                memory_size_log2: Some(20),
                ..Default::default()
            },
        )
        .expect("replay override 20");
        assert!(km20_warm.replayed_from_code_dir());
        assert_eq!(km20_warm.memory_size_log2, Some(20));
        assert_eq!(km20_warm.min_reserved, 1u64 << 20);

        let mem = KernelMemory::try_new(20, &[]).expect("mem 20");
        let poll = std::sync::atomic::AtomicU64::new(0);
        let mut fuel = temen_kernel::FuelCell::unlimited();
        let mut tls = 0i64;
        let br: Arc<dyn crate::kernel_engine::KernelBridge> =
            Arc::new(crate::LeafBridge::default());
        let out = km20_warm
            .run_entry(0, &[12345], &mem, &poll, &mut fuel, &mut tls, br)
            .expect("run 20");
        assert_eq!(out, vec![12345]);

        let _ = std::fs::remove_dir_all(&path);
    }
}
