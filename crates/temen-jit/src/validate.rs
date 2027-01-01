//! #2481 / #2536 — a fail-closed validator over the **machine code** the Cranelift backend emits,
//! the layer nothing else checks (`temen-verify` checks the IR; Cranelift's verifier checks CLIF;
//! neither sees instruction selection, register allocation, or encoding — where Cranelift's
//! published sandbox escapes came from). It decodes the bytes itself and never trusts Cranelift's
//! view of them.
//!
//! **x86-64 (SysV + Win64) and aarch64 (AAPCS64 + AppleAarch64), fail-closed.** Hand-rolled
//! default-deny decoders (owned in-tree so a codegen surprise is patched here, not upstream) walk
//! each emitted or replayed function. The validator rejects anything outside an allowlist,
//! recovers the machine CFG and checks every relocation, and runs an abstract interpretation over
//! the CFG that gives every call its callee's contract and re-proves every memory access lands in
//! a known region, within its extent — a window access through a D63-confined or bounded index
//! stays within the reservation. Only a linear check of the state proposed for each block is
//! trusted (`x86::check`, `aarch64::check`); the claim it carries, and why it holds, are in
//! DESIGN §2a.
//!
//! Every `JITModule::define_function_bytes` call goes through [`define_checked`], which accepts
//! only a [`CheckedCode`] produced by [`check_compiled`] or [`check_bytes`]. On x86-64 (Linux,
//! macOS, and Windows, `#2820`) and aarch64 (`#2642`), a validation failure rejects the compile
//! (`JitError::Rejected`) or turns a [`CodeDir`](crate::CodeDir) replay into a cache miss. The
//! x86-64 decoder is cross-checked against iced-x86 (a dev-dependency, never in the product) on
//! real compiled modules — see `x86::tests` below; the aarch64 decoder and policy are tested
//! against real Cranelift `aarch64-unknown-linux-gnu` and `aarch64-apple-darwin` codegen in
//! `aarch64::tests`.

/// Whether the machine-code validator is enforced on this target: fail-closed on x86-64 (SysV and
/// Win64, #2536 / #2603 D6 / #2820) and aarch64 (AAPCS64 and AppleAarch64, #2642).
pub const fn enforced() -> bool {
    cfg!(any(target_arch = "x86_64", target_arch = "aarch64"))
}

/// Whether a compile gathers what the validator checks code against, each callee's contract: when
/// the validator is enforced, and when a test or the mutation test (#2799) captures the code to
/// check it.
pub(crate) const fn gathers_facts() -> bool {
    enforced() || cfg!(any(test, feature = "validator-mutants"))
}

/// The module's §4 window geometry (a per-compile hint, #2603): the confinement mask
/// (`reserved − 1`) and the guard-page offset (`round_up(reserved, page)`, the D63 redirect target).
/// `None` for a memoryless module. The window-access policy re-proves every access's physical offset
/// stays within the reservation `[0, guard_offset + page)` against these — everything there is mapped
/// or `PROT_NONE` guard, so an access that stays inside it can fault but never escape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WindowLayout {
    pub mask: u64,
    pub guard_offset: u64,
    /// Guaranteed minimum runtime reservation (`1 << size_log2` for non-PIC base modules, `0` for
    /// PIC libraries and guest-JIT units whose runtime window size is unknown at compile time).
    /// Enforced fail-closed at every `KernelVmCtx` entry; lets `DynamicVmCtx` re-prove `in_window`
    /// elided accesses strictly inside `[0, min_reserved)` and D74 `CheckedBases` guard-page reach
    /// when `min_reserved >= page_size` (#3285).
    pub min_reserved: u64,
    /// #2164 — a demand-paged child's access table has one byte per declared window page; its code
    /// reads `table[off >> page_shift]` before each access (`emit_page_check`). This is that page
    /// count, so the validator bounds the table read to the table's `pages + 1` bytes. `0` when the
    /// compile is not demand-paged (no access table exists, and its code emits no such read).
    pub pages: u64,
}

/// Target ISA modeled by a validator pass (`#2642`).
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Arch {
    X86_64,
    Aarch64,
}

impl Arch {
    #[cfg(target_arch = "x86_64")]
    pub(crate) const HOST: Arch = Arch::X86_64;
    #[cfg(target_arch = "aarch64")]
    pub(crate) const HOST: Arch = Arch::Aarch64;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    pub(crate) const HOST: Arch = Arch::X86_64;
}

/// The GP registers (x86-64 numbering, a bit each) a SysV-family call clobbers: Cranelift's
/// `SYSV_CLOBBERS`, shared by a Tail-CC callee, a host function and a libcall — rax, rcx, rdx, rsi,
/// rdi and r8–r11. rbx, rbp and r12–r15 are callee-saved (#2603 hole 1).
pub(crate) const SYSV_CLOBBERS: u32 = 0b0000_1111_1100_0111;

/// The GP registers (x86-64 numbering, a bit each) a Win64 (`WindowsFastcall`) call clobbers:
/// Cranelift's `WINDOWS_CLOBBERS` — rax, rcx, rdx and r8–r11. Unlike SysV, rsi and rdi are
/// callee-saved alongside rbx, rbp and r12–r15 (#2820).
pub(crate) const WIN64_CLOBBERS: u32 = 0b0000_1111_0000_0111;

/// Bit for `x30` (`lr`), clobbered by every `bl`/`blr` call instruction on aarch64 (#2642).
#[cfg_attr(not(any(target_arch = "aarch64", test)), allow(dead_code))]
pub(crate) const AARCH64_LR_BIT: u32 = 1u32 << 30;

/// The GP registers (aarch64 numbering, a bit each) an AAPCS64 / Tail-CC call clobbers:
/// `x0..=x17` (Cranelift's `DEFAULT_AAPCS_CLOBBERS`) plus `x30` (`lr`, overwritten by `bl`/`blr`).
/// `x19..=x28` and `x29` (`fp`) are callee-saved (#2642).
#[cfg_attr(not(any(target_arch = "aarch64", test)), allow(dead_code))]
pub(crate) const AARCH64_CLOBBERS: u32 = 0x0003_FFFF | AARCH64_LR_BIT;

/// The argument-passing convention a [`Contract`] describes (#2820, #2642).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) enum CallAbi {
    /// x86-64 SysV / Tail / PreserveAll integer argument registers (`rdi, rsi, rdx, rcx, r8, r9`).
    #[default]
    SysV,
    /// x86-64 Win64 (`WindowsFastcall`): first four integer arguments in `rcx, rdx, r8, r9`,
    /// remaining arguments on the stack at `[rsp + 32 + (i - 4) * 8]` above the 32-byte shadow
    /// space.
    Win64,
    /// aarch64 AAPCS64 / AppleAarch64 / PreserveAll integer argument registers (`x0..=x7`).
    Aapcs64,
    /// aarch64 Cranelift `CallConv::Tail` integer argument registers (`x2..=x7`; `x0`/`x1` are
    /// reserved by Cranelift for sret / indirect call target).
    Aarch64Tail,
}

/// What a call does to its caller, as far as the validator models it (#2603): the GP registers the
/// callee may leave changed, the bytes of stack arguments it pops on return (`None` when that isn't
/// known, so the caller's stack pointer is unknown after the call), its calling-convention argument
/// layout ([`CallAbi`]), and what each argument must be (#2534).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Contract {
    pub clobbers: u32,
    pub pops: Option<u32>,
    /// Argument-passing convention (`SysV`, `Win64`, `Aapcs64`, or `Aarch64Tail`).
    pub abi: CallAbi,
    /// The tag each argument must satisfy (#2534): a host function takes some of its arguments as
    /// the window's own and confines guest pointers with them, so a wrong register or stack slot —
    /// a backend bug — would move the window the host trusts or hand it a forged pointer. Positional
    /// in the callee's [`CallAbi`] order; `&[]` = no argument is constrained.
    pub args: &'static [ArgTag],
    /// A **safepoint** call, exempt from the I5 stack-check-domination rule: a bounded call the
    /// prologue or a trap path emits before (or independent of) the overflow check, riding the same
    /// `RED_ZONE` margin as the pre-check register spills (`STACK_GUARD.md`). The fuel refill and the
    /// `-g` `trap_capture` backtrace call are the two; every other call must be dominated.
    pub safepoint: bool,
    /// What the callee leaves in the primary return register (`rax` / `x0`) (#2534).
    pub ret: Ret,
}

impl Contract {
    /// Integer argument registers for this callee's calling convention.
    #[cfg_attr(
        not(any(target_arch = "x86_64", target_arch = "aarch64", test)),
        allow(dead_code)
    )]
    pub(crate) const fn arg_regs(&self) -> &'static [u8] {
        match self.abi {
            CallAbi::SysV => &[7, 6, 2, 1, 8, 9],
            CallAbi::Win64 => &[1, 2, 8, 9],
            CallAbi::Aapcs64 => &[0, 1, 2, 3, 4, 5, 6, 7],
            CallAbi::Aarch64Tail => &[2, 3, 4, 5, 6, 7],
        }
    }
}

/// What a call returns, as far as the validator models it (#2534).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Ret {
    /// Nothing known: a guest value, a count, a handle.
    Unknown,
    /// The host `jmp_buf` `rt_setjmp_slot` returns: host storage the code hands only to an inline
    /// `_setjmp` ([`ArgTag::JmpBuf`]), which saves the frame's registers into it. A `_setjmp` handed
    /// anything else would write them wherever the code said.
    JmpBuf,
    /// `_setjmp`'s: it returns once, and again each time a `_longjmp` re-enters it, with `rsp` and
    /// the callee-saved registers restored from the `jmp_buf` but each frame slot holding its latest
    /// write, which may be any later one (#2801).
    Twice,
}

/// What one call argument must be, for the validator to accept the call (#2534). The host confines
/// guest pointers against the window values the code hands it, so these are the ones a wrong
/// register would subvert; everything else is [`ArgTag::Any`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ArgTag {
    /// Unconstrained — a guest value, a count, a handle: nothing the host confines with.
    Any,
    /// The `vmctx` pointer: the host's own context, never a guest value.
    Vmctx,
    /// A pointer to a buffer in the caller's own frame, at most `len` bytes, that the host reads
    /// and, when `write`, writes (#2534): a `call.cap` marshalling buffer, a fiber's status word.
    /// The argument must be a known frame slot (never a guest value — else the host would write
    /// through a forged pointer), and a `write` buffer's slots are dropped across the call since the
    /// host may change them, while every other slot (the context-pointer spills) survives.
    StackSlot { len: u32, write: bool },
    /// What a call [`Ret::JmpBuf`] returned: the host `jmp_buf` an inline `_setjmp` saves into.
    JmpBuf,
    /// The context's fuel cell (`Cell::Fuel`, read from `vmctx`), which the refill and `remaining`
    /// functions read and write. Only the x86-64 validator's contracts for them name it.
    #[cfg_attr(not(all(test, target_arch = "x86_64")), allow(dead_code))]
    FuelCell,
    /// This function's frame pointer, the address of its saved `rbp`/`fp` frame record, which the
    /// `-g` trap capture walks the frame chain from.
    FramePointer,
}

/// What the validator knows of a function's own frame at entry (#2603 PR 3): the bytes of incoming
/// stack arguments it may read above the return address / entry SP (its own `Contract::pops`,
/// `None` when the convention doesn't pin them), and, when it returns more than `MAX_REG_RESULTS`
/// results, the number of result slots it writes through the caller's `sret` pointer. A
/// trampoline's is `Frame::UNKNOWN`: no stack extent (trampolines stay `Entry::Host`; see DESIGN §2a).
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64", test)),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Frame {
    pub stack_args: Option<u32>,
    pub sret_results: Option<u32>,
}

impl Frame {
    /// A trampoline's frame, or a test's: no known incoming stack args, no sret.
    #[cfg_attr(
        not(all(test, any(target_arch = "x86_64", target_arch = "aarch64"))),
        allow(dead_code)
    )]
    pub(crate) const UNKNOWN: Frame = Frame {
        stack_args: None,
        sret_results: None,
    };
}

/// The contract of a callee with signature `sig` on `arch` (#2820, #2642).
pub(crate) fn contract_for(arch: Arch, sig: &cranelift_codegen::ir::Signature) -> Option<Contract> {
    use cranelift_codegen::isa::CallConv;
    let (clobbers, pops, abi) = match arch {
        Arch::X86_64 => match sig.call_conv {
            CallConv::Tail => (SYSV_CLOBBERS, tail_stack_args(sig), CallAbi::SysV),
            CallConv::SystemV => (SYSV_CLOBBERS, Some(0), CallAbi::SysV),
            CallConv::WindowsFastcall => (WIN64_CLOBBERS, Some(0), CallAbi::Win64),
            CallConv::PreserveAll if sig.returns.is_empty() => (0, Some(0), CallAbi::SysV),
            CallConv::PreserveAll => (0b0101, Some(0), CallAbi::SysV), // rax, rdx
            _ => return None,
        },
        Arch::Aarch64 => match sig.call_conv {
            CallConv::Tail => (AARCH64_CLOBBERS, tail_stack_args(sig), CallAbi::Aarch64Tail),
            CallConv::SystemV | CallConv::AppleAarch64 => {
                (AARCH64_CLOBBERS, Some(0), CallAbi::Aapcs64)
            }
            CallConv::PreserveAll if sig.returns.is_empty() => {
                (AARCH64_LR_BIT, Some(0), CallAbi::Aapcs64)
            }
            CallConv::PreserveAll => (AARCH64_LR_BIT | 0b11, Some(0), CallAbi::Aapcs64), // x0, x1, lr
            _ => return None,
        },
    };
    // From the signature alone the callee is unidentified, so no argument is constrained; the host
    // functions get their argument tags attached by name in `kernel_engine.rs`.
    Some(Contract {
        clobbers,
        pops,
        abi,
        args: &[],
        // Identified-by-name in `kernel_engine.rs`; the signature alone never marks one.
        safepoint: false,
        ret: Ret::Unknown,
    })
}

/// The contract of a callee with signature `sig` on the host architecture.
#[cfg(all(test, target_arch = "x86_64"))]
pub(crate) fn contract(sig: &cranelift_codegen::ir::Signature) -> Option<Contract> {
    contract_for(Arch::HOST, sig)
}

/// The bytes of stack arguments a `Tail` callee with signature `sig` receives, and so pops: Cranelift
/// x64's argument layout, which passes the first six integer arguments in registers and the first
/// eight float and vector ones in xmm registers, the rest in stack slots of at least 8 bytes aligned
/// to their size, the area rounded up to 16. `None` for a parameter this rule doesn't cover (an
/// `i128`, a struct argument), so the caller's `rsp` is left unknown rather than guessed.
fn tail_stack_args(sig: &cranelift_codegen::ir::Signature) -> Option<u32> {
    use cranelift_codegen::ir::ArgumentPurpose;
    let (mut ints, mut vecs, mut stack) = (0u32, 0u32, 0u32);
    for p in &sig.params {
        let ty = p.value_type;
        if matches!(p.purpose, ArgumentPurpose::StructArgument(_)) || ty.bits() > 128 {
            return None;
        }
        let (used, max) = if ty.is_vector() || ty.is_float() {
            (&mut vecs, 8)
        } else if ty.bits() <= 64 {
            (&mut ints, 6)
        } else {
            return None; // i128
        };
        if *used < max {
            *used += 1;
        } else {
            let size = ty.bytes().max(8);
            stack = stack.next_multiple_of(size) + size;
        }
    }
    Some(stack.next_multiple_of(16))
}

/// One relocation in a function's code: the bytes the linker rewrites at `at` (their width is
/// `kind`'s) and the contract of the callee it names, `None` for anything the module doesn't allow
/// code to name. What runs at patched bytes is not what the validator reads, so no fact is ever
/// taken from them (#2603).
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64", test)),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Reloc {
    pub at: u32,
    pub kind: cranelift_codegen::binemit::Reloc,
    pub addend: i64,
    pub callee: Option<Contract>,
}

impl Reloc {
    /// How many bytes it patches. A kind this table doesn't size is taken as 8, the widest
    /// relocation field: over-covering is sound.
    #[cfg_attr(
        not(any(target_arch = "x86_64", target_arch = "aarch64", test)),
        allow(dead_code)
    )]
    pub(crate) fn len(&self) -> usize {
        use cranelift_codegen::binemit::Reloc as R;
        match self.kind {
            R::Abs4
            | R::X86PCRel4
            | R::X86CallPCRel4
            | R::X86CallPLTRel4
            | R::X86GOTPCRel4
            | R::X86SecRel
            | R::Arm64Call
            | R::Aarch64AdrPrelPgHi21
            | R::Aarch64AddAbsLo12Nc
            | R::Aarch64AdrGotPage21
            | R::Aarch64Ld64GotLo12Nc => 4,
            _ => 8,
        }
    }
}

/// The validator's view of a function's relocations: each one's patched bytes, and the contract of
/// what it names — `callee(id)` for a function the module declares, a libcall's from its signature
/// under `cc` (one that takes guest pointers has none, [`libcall_contract`]), and `None` for anything
/// else (data, a linker symbol, an offset in a function).
#[cfg_attr(not(any(test, feature = "validator-mutants")), allow(dead_code))]
pub(crate) fn relocs(
    relocs: &[cranelift_module::ModuleReloc],
    callee: &dyn Fn(u32) -> Option<Contract>,
    cc: cranelift_codegen::isa::CallConv,
) -> Vec<Reloc> {
    relocs_for(relocs, callee, cc, Arch::HOST)
}

#[cfg_attr(not(any(test, feature = "validator-mutants")), allow(dead_code))]
pub(crate) fn relocs_for(
    relocs: &[cranelift_module::ModuleReloc],
    callee: &dyn Fn(u32) -> Option<Contract>,
    cc: cranelift_codegen::isa::CallConv,
    arch: Arch,
) -> Vec<Reloc> {
    let mut out = Vec::new();
    fill_relocs_for(relocs, callee, cc, arch, &mut out);
    out
}

/// A libcall's contract. The C runtime's memory functions (`memcpy`, `memmove`, `memset`,
/// `memcmp`) take raw pointers no tag can prove are the window's, so they have none, and a call to
/// one is a finding: compiled code reaches guest memory in bulk only through the host helpers,
/// which confine the spans themselves (#2534). The rest take values only.
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64", test)),
    allow(dead_code)
)]
fn libcall_contract_for(
    lc: cranelift_codegen::ir::LibCall,
    cc: cranelift_codegen::isa::CallConv,
    arch: Arch,
) -> Option<Contract> {
    use cranelift_codegen::ir::LibCall as L;
    match lc {
        L::Memcpy | L::Memmove | L::Memset | L::Memcmp => None,
        _ => contract_for(arch, &lc.signature(cc, cranelift_codegen::ir::types::I64)),
    }
}

/// What temen knows of a guest function's module, which its machine code is checked against: the
/// window's geometry (`None` for a memoryless module), how many entries the fn table holds, the
/// contract of a function of each type id, which a `call.dyn` whose type check matched reaches, and
/// the type id of each own function, whose record slot `i` holds for the table's life (#2594).
/// Guest entry ABI checked by the machine-code validator.
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64", test)),
    allow(dead_code)
)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Abi {
    /// Legacy 4-register Tail-CC ABI (`rdi = mem_base`, `rsi = fn_table`, `rdx = vmctx`,
    /// `rcx = stack_limit`), retained strictly for hand-assembled x86-64 unit tests.
    #[cfg(all(test, target_arch = "x86_64"))]
    Legacy,
    /// `kernel_engine.rs` single-register `KernelVmCtx` Tail-CC ABI (`rdi = vmctx` on x86-64,
    /// `x2 = vmctx` on aarch64).
    /// When `dynamic_window` is true (`BoundMode::DynamicVmCtx`), window accesses must be proven
    /// against runtime `mem_reserved` (`DynConfined` / `DynWinPtr` / `MemGuard`) rather than a
    /// compile-time baked `WindowLayout`.
    Kernel { dynamic_window: bool },
}

/// Read-only per-library Global Offset Table layout for Stage 4 PIC shared libraries (`#3192`).
#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64", test)),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct GotLayout<'a> {
    /// Total valid byte extent of `LibraryGot` (`total_words * 8`).
    pub total_bytes: u64,
    /// Byte offset where the `call_syms: [(code_ptr, callee_got)]` array starts.
    pub call_start: u64,
    /// For each `call_syms[i]`, the index into `Guest::types` matching its compile-time signature.
    pub call_sigs: &'a [u32],
}

#[cfg_attr(
    not(any(target_arch = "x86_64", target_arch = "aarch64", test)),
    allow(dead_code)
)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct Guest<'a> {
    pub abi: Abi,
    pub window: Option<WindowLayout>,
    pub table: u64,
    pub types: &'a [Option<Contract>],
    pub own: &'a [u32],
    /// Canonical 64-bit structural `TypeId` hashes aligned with `types` for [`Abi::Kernel`].
    pub type_hashes: &'a [u64],
    /// Optional Stage 4 PIC GOT layout (`Some` only for compiled PIC shared libraries).
    pub got: Option<GotLayout<'a>>,
}

/// What the validator knows of a function's entry (#2603). A guest function enters with its context
/// params in `sig_from`'s registers, in its module's [`Guest`] facts. A trampoline is called by the
/// host, under the host's ABI with its own arguments; it stays `Entry::Host` under fail-closed
/// (decode + allowlist + CFG + relocations, without the guest memory policy; see DESIGN §2a).
#[derive(Clone, Copy, Debug)]
pub(crate) enum Entry<'a> {
    #[cfg_attr(
        not(any(target_arch = "x86_64", target_arch = "aarch64", test)),
        allow(dead_code)
    )]
    Guest(&'a Guest<'a>),
    Host,
}

/// Backing bytes of a validated function ([`CheckedCode`]).
enum CheckedBytes<'a> {
    Compiled(Box<cranelift_codegen::CompiledCode>),
    Borrowed(&'a [u8]),
}

/// Reusable per-worker scratch buffers for machine-code validation (`#3475`), eliminating
/// per-function heap allocations across `CodeDir` parallel replay and cold compilation.
#[derive(Default)]
pub(crate) struct CheckScratch {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    relocs: Vec<Reloc>,
    #[cfg(target_arch = "x86_64")]
    x86: x86::CheckScratch,
}

/// Machine code and relocations that have passed the validator gate (`#2536`), or on targets where
/// validation is not yet enforced ([`enforced`] is `false`), passed through the same single gate.
///
/// Fields are private to `validate`, so [`check_compiled`] and [`check_bytes`] are the sole
/// constructors and [`define_checked`] is the sole caller of
/// [`JITModule::define_function_bytes`](cranelift_jit::JITModule::define_function_bytes).
pub(crate) struct CheckedCode<'a> {
    align: u64,
    bytes: CheckedBytes<'a>,
    relocs: Vec<cranelift_module::ModuleReloc>,
    /// Compact untrusted proof-carrying witness (`#3475`) for `CodeDir` v5 persistence so warm
    /// replays skip `propose()` and run only the trusted `verify_rpo` pass. Empty on trampolines
    /// and targets without a witness codec.
    witness: Vec<u8>,
}

impl<'a> CheckedCode<'a> {
    pub(crate) fn align(&self) -> u64 {
        self.align
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        match &self.bytes {
            CheckedBytes::Compiled(c) => c.code_buffer(),
            CheckedBytes::Borrowed(b) => b,
        }
    }

    pub(crate) fn relocs(&self) -> &[cranelift_module::ModuleReloc] {
        &self.relocs
    }

    /// Compact untrusted validator witness produced for `CodeDir` caching (`#3475`).
    pub(crate) fn witness(&self) -> &[u8] {
        &self.witness
    }

    /// The underlying [`CompiledCode`] when this value came from [`check_compiled`].
    pub(crate) fn compiled(&self) -> Option<&cranelift_codegen::CompiledCode> {
        match &self.bytes {
            CheckedBytes::Compiled(c) => Some(c),
            CheckedBytes::Borrowed(_) => None,
        }
    }
}

/// Fill `out` with converted [`Reloc`]s, reusing `out`'s allocation across functions.
#[cfg(any(
    target_arch = "x86_64",
    target_arch = "aarch64",
    test,
    feature = "validator-mutants"
))]
fn fill_relocs_for(
    relocs: &[cranelift_module::ModuleReloc],
    callee: &dyn Fn(u32) -> Option<Contract>,
    cc: cranelift_codegen::isa::CallConv,
    arch: Arch,
    out: &mut Vec<Reloc>,
) {
    use cranelift_module::ModuleRelocTarget as T;
    out.clear();
    out.reserve(relocs.len());
    for r in relocs {
        out.push(Reloc {
            at: r.offset,
            kind: r.kind,
            addend: r.addend,
            callee: match &r.name {
                T::User {
                    namespace: 0,
                    index,
                } => callee(*index),
                T::LibCall(lc) => libcall_contract_for(*lc, cc, arch),
                _ => None,
            },
        });
    }
}

/// Run the host-ISA machine-code validator when [`enforced`] is true; format findings into a
/// rejection message on any violation. When `witness` is provided (`CodeDir` replay), feeds it as
/// an untrusted proposal directly into the trusted checker (falling back fail-closed to `propose`
/// on mismatch). When `produce_witness` is true, returns the serialized untrusted witness.
#[allow(clippy::too_many_arguments)]
fn verify_inner(
    bytes: &[u8],
    relocs: &[cranelift_module::ModuleReloc],
    entry: Entry,
    callee: &dyn Fn(u32) -> Option<Contract>,
    cc: cranelift_codegen::isa::CallConv,
    frame: Frame,
    witness: Option<&[u8]>,
    produce_witness: bool,
    scratch: Option<&mut CheckScratch>,
) -> Result<Vec<u8>, String> {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let mut local_scratch;
        let scratch = match scratch {
            Some(s) => s,
            None => {
                local_scratch = CheckScratch::default();
                &mut local_scratch
            }
        };
        fill_relocs_for(relocs, callee, cc, Arch::HOST, &mut scratch.relocs);
        #[cfg(target_arch = "x86_64")]
        let (findings, out_witness) = x86::check_with_options(
            bytes,
            &scratch.relocs,
            entry,
            frame,
            witness,
            produce_witness,
            &mut scratch.x86,
        );
        #[cfg(target_arch = "aarch64")]
        let (findings, out_witness) = {
            let _ = (witness, produce_witness);
            (
                aarch64::check(bytes, &scratch.relocs, entry, frame),
                Vec::new(),
            )
        };
        if !findings.is_empty() {
            let mut msg = String::from("machine-code validator rejected function:");
            for f in findings.iter().take(8) {
                use std::fmt::Write;
                let _ = write!(msg, " {} at +0x{:x};", f.why, f.at);
            }
            if findings.len() > 8 {
                use std::fmt::Write;
                let _ = write!(msg, " (+{} more)", findings.len() - 8);
            }
            return Err(msg);
        }
        Ok(out_witness)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let _ = (
            bytes,
            relocs,
            entry,
            callee,
            cc,
            frame,
            witness,
            produce_witness,
            scratch,
        );
        Ok(Vec::new())
    }
}

/// Validate a freshly compiled function and wrap it in [`CheckedCode`] (#2536), producing an
/// untrusted proof-carrying witness for guest functions (`#3475`).
pub(crate) fn check_compiled(
    code: cranelift_codegen::CompiledCode,
    relocs: Vec<cranelift_module::ModuleReloc>,
    entry: Entry,
    callee: &dyn Fn(u32) -> Option<Contract>,
    cc: cranelift_codegen::isa::CallConv,
    frame: Frame,
) -> Result<CheckedCode<'static>, String> {
    let produce_witness = matches!(entry, Entry::Guest(_));
    let witness = verify_inner(
        code.code_buffer(),
        &relocs,
        entry,
        callee,
        cc,
        frame,
        None,
        produce_witness,
        None,
    )?;
    Ok(CheckedCode {
        align: code.buffer.alignment as u64,
        bytes: CheckedBytes::Compiled(Box::new(code)),
        relocs,
        witness,
    })
}

/// Validate borrowed machine-code bytes (e.g. replayed from a [`CodeDir`](crate::CodeDir) or a
/// relocated lazy-entry copy) and wrap them in [`CheckedCode`] (#2536), optionally feeding an
/// untrusted [`CodeDir`](crate::CodeDir) proof witness and reusable per-worker [`CheckScratch`]
/// (`#3475`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn check_bytes<'a>(
    align: u64,
    bytes: &'a [u8],
    relocs: Vec<cranelift_module::ModuleReloc>,
    entry: Entry,
    callee: &dyn Fn(u32) -> Option<Contract>,
    cc: cranelift_codegen::isa::CallConv,
    frame: Frame,
    witness: &[u8],
    scratch: Option<&mut CheckScratch>,
) -> Result<CheckedCode<'a>, String> {
    let w = (!witness.is_empty()).then_some(witness);
    verify_inner(bytes, &relocs, entry, callee, cc, frame, w, false, scratch)?;
    Ok(CheckedCode {
        align,
        bytes: CheckedBytes::Borrowed(bytes),
        relocs,
        witness: Vec::new(),
    })
}

/// Compile CLIF via `isa` (running Cranelift's per-pass CLIF verifier when `enable_verifier` is
/// set by [`crate::jit_isa`] — debug and fuzz builds — and skipping redundant CLIF verification in
/// release builds where [`check_compiled`] independently verifies the emitted machine code),
/// collect relocations, and run [`check_compiled`] (#2536). Shared by both `lib.rs` and
/// `kernel_engine.rs` so every JIT compilation path goes through the same single gate.
pub(crate) fn compile_verified(
    isa: &dyn cranelift_codegen::isa::TargetIsa,
    ctx: &mut cranelift_codegen::Context,
    id: cranelift_module::FuncId,
    entry: Entry,
    callee: &(dyn Fn(u32) -> Option<Contract> + Sync),
    sret_results: Option<u32>,
) -> Result<CheckedCode<'static>, crate::JitError> {
    compile_verified_timed(isa, ctx, id, entry, callee, sret_results, None, None)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn compile_verified_timed(
    isa: &dyn cranelift_codegen::isa::TargetIsa,
    ctx: &mut cranelift_codegen::Context,
    id: cranelift_module::FuncId,
    entry: Entry,
    callee: &(dyn Fn(u32) -> Option<Contract> + Sync),
    sret_results: Option<u32>,
    cranelift_ns: Option<&std::sync::atomic::AtomicU64>,
    validate_ns: Option<&std::sync::atomic::AtomicU64>,
) -> Result<CheckedCode<'static>, crate::JitError> {
    let t_cl = cranelift_ns.map(|_| std::time::Instant::now());
    let mut ctrl = cranelift_codegen::control::ControlPlane::default();
    ctx.compile(isa, &mut ctrl).map_err(|e| {
        crate::JitError::Backend(cranelift_module::ModuleError::from(e.inner).to_string())
    })?;
    let code = ctx
        .take_compiled_code()
        .ok_or_else(|| crate::JitError::Backend("Cranelift produced no compiled code".into()))?;
    let relocs: Vec<cranelift_module::ModuleReloc> = code
        .buffer
        .relocs()
        .iter()
        .map(|r| cranelift_module::ModuleReloc::from_mach_reloc(r, &ctx.func, id))
        .collect();
    if let (Some(acc), Some(t0)) = (cranelift_ns, t_cl) {
        acc.fetch_add(
            t0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    let frame = Frame {
        stack_args: callee(id.as_u32()).and_then(|c| c.pops),
        sret_results,
    };
    let t_val = validate_ns.map(|_| std::time::Instant::now());
    let res = check_compiled(code, relocs, entry, callee, isa.default_call_conv(), frame)
        .map_err(crate::JitError::Rejected);
    if let (Some(acc), Some(t0)) = (validate_ns, t_val) {
        acc.fetch_add(
            t0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
    res
}

/// The sole caller of `JITModule::define_function_bytes` (#2536): only a [`CheckedCode`] produced
/// by [`check_compiled`] or [`check_bytes`] can be installed into a JIT module.
pub(crate) fn define_checked(
    module: &mut cranelift_jit::JITModule,
    id: cranelift_module::FuncId,
    code: &CheckedCode<'_>,
) -> Result<(), crate::JitError> {
    use cranelift_module::Module;
    module
        .define_function_bytes(id, code.align(), code.bytes(), code.relocs())
        .map_err(|e| crate::JitError::Backend(e.to_string()))
}

// --- test-only capture of real compiled code ---
//
// The subsystem exists for the decoder cross-checks (`x86::tests`, `aarch64::tests`) and the
// accept-direction mutation tests (`x86::mutants`, `aarch64::mutants`, #2799 / #3459), and its
// callers in `lib.rs` / `kernel_engine.rs` are gated to match so non-JIT targets never see dead
// code under `-D warnings`.

/// One captured function: its machine code, relocations, its module's [`Guest`] facts (the type
/// contracts owned), and its own contract (what a caller expects its `ret` to pop).
#[cfg(all(
    any(test, feature = "validator-mutants"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) struct CapturedFn {
    pub code: Vec<u8>,
    pub relocs: Vec<Reloc>,
    pub sret_results: Option<u32>,
    pub abi: Abi,
    pub window: Option<WindowLayout>,
    pub table: u64,
    pub types: Vec<Option<Contract>>,
    pub own: Vec<u32>,
    pub type_hashes: Vec<u64>,
    pub contract: Option<Contract>,
    /// Optional owned Stage-4 PIC GOT layout (`total_bytes`, `call_start`, `call_sigs`).
    pub got: Option<(u64, u64, Vec<u32>)>,
}

#[cfg(all(
    any(test, feature = "validator-mutants"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
impl CapturedFn {
    /// The module facts it was compiled against.
    pub fn guest(&self) -> Guest<'_> {
        Guest {
            abi: self.abi,
            window: self.window,
            table: self.table,
            types: &self.types,
            own: &self.own,
            type_hashes: &self.type_hashes,
            got: self.got.as_ref().map(|(total, start, sigs)| GotLayout {
                total_bytes: *total,
                call_start: *start,
                call_sigs: sigs,
            }),
        }
    }
}

#[cfg(all(
    any(test, feature = "validator-mutants"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
thread_local! {
    /// When armed, each function the compile defines appends its capture here, so a test can decode
    /// real Cranelift output and compare our decoder / run the mutation policy.
    static CAPTURE: std::cell::RefCell<Option<Vec<CapturedFn>>> =
        const { std::cell::RefCell::new(None) };
}

/// Record one defined function, if a test armed the capture. `f` builds the record only then, so
/// a compile nothing captures copies nothing.
#[cfg(all(
    any(test, feature = "validator-mutants"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub(crate) fn capture_code(f: impl FnOnce() -> CapturedFn) {
    CAPTURE.with(|c| {
        if let Some(v) = c.borrow_mut().as_mut() {
            v.push(f());
        }
    });
}

/// Arm capture, clearing anything held.
#[cfg(any(
    all(test, target_arch = "x86_64"),
    all(
        feature = "validator-mutants",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
pub(crate) fn arm_capture() {
    CAPTURE.with(|c| *c.borrow_mut() = Some(Vec::new()));
}

/// Take the captured functions.
#[cfg(any(
    all(test, target_arch = "x86_64"),
    all(
        feature = "validator-mutants",
        any(target_arch = "x86_64", target_arch = "aarch64")
    )
))]
pub(crate) fn take_capture() -> Vec<CapturedFn> {
    CAPTURE.with(|c| c.borrow_mut().take().unwrap_or_default())
}

/// ISA-independent validator lattice, frame-slot model, and host region tables shared by `x86` and
/// `aarch64` (`INVARIANTS.md` #15).
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64", test))]
pub(crate) mod common {
    use super::{Abi, Contract, Guest};

    /// What the accept-direction mutation test made of one module's functions
    /// ([`crate::validator_mutants`], shared by `x86::mutants` and `aarch64::mutants`).
    #[cfg(any(test, feature = "validator-mutants"))]
    #[derive(Debug, Default)]
    pub struct MutantsReport {
        /// How many mutants each operator made.
        pub made: std::collections::BTreeMap<&'static str, usize>,
        /// Each mutant the validator accepted: a soundness bug, unless the operator's precondition
        /// is wrong.
        pub survivors: Vec<String>,
        /// Each finding the validator raised on unmutated code. Such a function gets no mutants.
        pub unclean: Vec<String>,
    }

    /// A machine-code policy disagreement: `why`, at byte offset `at` in the function.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub(crate) struct Finding {
        pub at: usize,
        pub why: String,
    }

    /// The headroom (bytes) the prologue's overflow check reserves below the stack limit
    /// ([`crate::stack_check::RED_ZONE`], the single source of truth so the two cannot drift). A
    /// guest frame must stay within it (I5): the check proves `sp − RED_ZONE ≥ limit`, so any
    /// `sp` no deeper than `RED_ZONE` below entry addresses memory at or above the limit.
    pub(crate) const RED_ZONE: i64 = crate::stack_check::RED_ZONE as i64;

    /// What a GP register holds, for the #2535 window-access policy. A finite lattice: [`Fact::meet`]
    /// is the fact true on *both* predecessors (`Unknown` when they disagree). `Bounded`'s upper
    /// bound widens under meet and is dropped to `Unknown` at a loop header, bounding the fixpoint.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Fact {
        /// The window base `mem_base` — the base of a confined window access.
        MemBase,
        /// `fn_table_base` — the base of a `call.dyn` table access.
        FnTableBase,
        /// The `vmctx`/trap-out pointer.
        Vmctx,
        /// `stack_limit`.
        StackLimit,
        /// A known constant (e.g. the guard-offset materialization).
        Const(i64),
        /// In `[0, bound) ∪ {guard}` (unsigned): what a `cmov`/`csel` leaves when it keeps a
        /// compared value only while it is below `bound` and otherwise takes the constant `guard`.
        /// D63's redirect and br_table's index clamp are both this shape (#2603).
        Confined { bound: u64, guard: u64 },
        /// Proven in `[0, ub)` (e.g. `and r, (2^k − 1)`).
        Bounded(u64),
        /// A pointer into the stack, at entry-relative offset `Some(off)` (`sp` is `Stack(Some(0))`
        /// at entry), or somewhere in it at an unknown offset (`None`).
        Stack(Option<i64>),
        /// The address of function offset `.0` (constant pool or jump table).
        RipRel(i64),
        /// One entry of the `n`-entry jump table at function offset `at`, sign-extended.
        TableEntry { at: u32, n: u32 },
        /// The jump table's address plus one of its entries: one of the `n` targets listed at `at`.
        TableTarget { at: u32, n: u32 },
        /// The address of a callee whose contract is known: named by a relocation or fuel cell.
        FnAddr(Contract),
        /// The address of an immutable fn-table record, what a slot holds: one of type `ty` when
        /// `Some(ty)`, because the code compared its type id equal to `ty` or because the slot is an
        /// own function's, which names that function's record for the table's life (#2594).
        Record(Option<u32>),
        /// The code pointer of a record whose type id is `ty`: a function of type `ty`.
        FnPtr(u32),
        /// A pointer to one of the host cells compiled code reads and writes at fixed offsets.
        Cell(Cell),
        /// #2164 — a demand-paged child's access table (`vmctx::PAGES`), `pages + 1` read-only bytes.
        PageTable,
        /// A pointer into the window, `mem_base + o` with `o ≤ .0`.
        WinPtr(u64),
        /// Materialized pointer `pages + o` into the demand-paged access table with `o ≤ .0`
        /// (needed on AArch64 where `ldarb` only accepts a base register `[xn]`, `#2642`).
        #[cfg_attr(not(any(target_arch = "aarch64", test)), allow(dead_code))]
        PagePtr(u64),
        /// The entry value of a callee-saved register `.0`. At every exit the register must hold
        /// this again, so the caller's value is preserved (claim item 4).
        Saved(u8),
        /// A register whose low byte is below `.0` (2 to 255), its other bits unknown.
        #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
        LowByte(u16),
        /// A register whose low 32 bits are below `.0` (unsigned), its upper 32 bits unknown
        /// (produced on AArch64 by a 32-bit `cmp w_r, #k` branch when the upper 32 bits of `x_r`
        /// are not known zero; zero-extending via `uxtw` recovers `Bounded(.0)` while 64-bit
        /// `uxtx` stays unconfined, `#2642`).
        #[cfg_attr(not(any(target_arch = "aarch64", test)), allow(dead_code))]
        Low32(u32),
        /// The caller's result-area pointer (`sret`) of a function that returns more than
        /// `MAX_REG_RESULTS` results: `[0, .0·8)` is writable host memory the caller granted.
        ReturnArea(u32),
        /// #2534 — the host `jmp_buf` a [`super::Ret::JmpBuf`] call returned. Code may only hand it
        /// to `_setjmp` ([`super::ArgTag::JmpBuf`]); it addresses nothing the code itself may access.
        JmpBuf,
        /// The function's entry return address (at `[0, 8)` on x86-64 entry, or in `x30`/`lr` on
        /// aarch64 entry). Checked intact at every exit so no return or tail call can run with a
        /// forged return address.
        RetAddr,
        /// Exact runtime `KernelVmCtx.mem_reserved` (`R`), loaded under `Abi::Kernel`.
        MemReserved,
        /// Exact runtime `guard_offset = max(R, page_size)` (`umax(MemReserved, page_size)`):
        /// `[mem_base + guard_offset, mem_base + guard_offset + trailing_guard)` is always inside
        /// the trailing `PROT_NONE` guard region.
        MemGuard,
        /// Dynamic exclusive upper bound `L <= R.saturating_sub(sub)` (`sub = .0`), computed from
        /// `MemReserved` by saturating subtraction for `BoundMode::DynamicVmCtx`.
        DynLimit(u64),
        /// Dynamic D63-confined window byte index with `margin >= 1`: either `v + margin <= R`
        /// (without wrapping) or `v == guard_offset`. Optional `bound` records a dominating
        /// unsigned `< bound` branch refinement (e.g. `off < declared` in §2.2 demand paging)
        /// without losing `margin` across the post-check merge.
        DynConfined { margin: u64, bound: Option<u64> },
        /// Dynamic window pointer `mem_base + v` where `v` is `DynConfined { margin, .. }`
        /// (`margin = .0 >= 1`).
        DynWinPtr(u64),
        /// Exact runtime `KernelVmCtx.fn_table_mask` (`fn_table.len() - 1`, power of two minus 1).
        FnTableMask,
        /// A slot index masked with [`Fact::FnTableMask`], proven strictly `< fn_table.len()`.
        FnTableIdx,
        /// Byte offset `FnTableIdx * 8`, proven 8-byte aligned and `< fn_table.len() * 8`.
        FnTableOff,
        /// Materialized pointer to a proven-in-bounds 8-byte `fn_table` slot.
        FnTableSlot,
        /// Stage 4 PIC Global Offset Table pointer (`KernelVmCtx.got`, `KernelFnRecord.got`, or
        /// `GotCallEntry.callee_got`): read-only within `Guest::got` bounds, and the sole value
        /// provenance permitted when writing `KernelVmCtx.got`.
        Got,
        /// No information.
        Unknown,
    }

    impl Fact {
        /// The fact true on both incoming paths. It is also the order the checker relies on: `a`
        /// implies `b` exactly when `a.meet(b) == b`.
        pub(crate) fn meet(self, other: Fact) -> Fact {
            match (self, other) {
                (a, b) if a == b => a,
                (Fact::Bounded(a), Fact::Bounded(b)) => Fact::Bounded(a.max(b)),
                (Fact::Const(a), Fact::Const(b)) if a >= 0 && b >= 0 => (a as u64)
                    .max(b as u64)
                    .checked_add(1)
                    .map_or(Fact::Unknown, Fact::Bounded),
                (Fact::Const(c), Fact::Bounded(b)) | (Fact::Bounded(b), Fact::Const(c))
                    if c >= 0 =>
                {
                    (c as u64)
                        .checked_add(1)
                        .map_or(Fact::Unknown, |u| Fact::Bounded(b.max(u)))
                }
                (Fact::Confined { bound: a, guard: g }, Fact::Confined { bound: b, guard: h })
                    if g == h =>
                {
                    Fact::Confined {
                        bound: a.max(b),
                        guard: g,
                    }
                }
                (Fact::Bounded(a), Fact::Confined { bound: b, guard: g })
                | (Fact::Confined { bound: b, guard: g }, Fact::Bounded(a)) => Fact::Confined {
                    bound: a.max(b),
                    guard: g,
                },
                (Fact::Const(c), Fact::Confined { bound: b, guard: g })
                | (Fact::Confined { bound: b, guard: g }, Fact::Const(c))
                    if c >= 0 =>
                {
                    (c as u64)
                        .checked_add(1)
                        .map_or(Fact::Unknown, |u| Fact::Confined {
                            bound: b.max(u),
                            guard: g,
                        })
                }
                (Fact::MemReserved, Fact::DynLimit(_)) | (Fact::DynLimit(_), Fact::MemReserved) => {
                    Fact::DynLimit(0)
                }
                (Fact::DynLimit(a), Fact::DynLimit(b)) => Fact::DynLimit(a.min(b)),
                (
                    Fact::DynConfined {
                        margin: a,
                        bound: ba,
                    },
                    Fact::DynConfined {
                        margin: b,
                        bound: bb,
                    },
                ) => Fact::DynConfined {
                    margin: a.min(b),
                    bound: match (ba, bb) {
                        (Some(x), Some(y)) => Some(x.max(y)),
                        _ => None,
                    },
                },
                (Fact::DynWinPtr(a), Fact::DynWinPtr(b)) => Fact::DynWinPtr(a.min(b)),
                (Fact::Stack(_), Fact::Stack(_)) => Fact::Stack(None),
                (Fact::LowByte(a), b) | (b, Fact::LowByte(a)) => match a.max(low_byte(b)) {
                    256 => Fact::Unknown,
                    k => Fact::LowByte(k),
                },
                (Fact::Low32(a), b) | (b, Fact::Low32(a)) => match low32(b) {
                    Some(k) => Fact::Low32(a.max(k)),
                    None => Fact::Unknown,
                },
                (Fact::Record(_), Fact::Record(_)) => Fact::Record(None),
                (Fact::WinPtr(a), Fact::WinPtr(b)) => Fact::WinPtr(a.max(b)),
                (Fact::PagePtr(a), Fact::PagePtr(b)) => Fact::PagePtr(a.max(b)),
                _ => Fact::Unknown,
            }
        }
    }

    /// The bound below which the low byte of a register holding `f` lies: the byte is at most the
    /// whole value, and below 256. `256` when nothing bounds it.
    pub(crate) fn low_byte(f: Fact) -> u16 {
        match f {
            Fact::LowByte(k) => k,
            Fact::Low32(k) => k.min(256) as u16,
            _ => max_value(f).map_or(256, |m| m.saturating_add(1).min(256) as u16),
        }
    }

    /// The exclusive `u32` upper bound of the low 32 bits of a register holding `f`, if known.
    fn low32(f: Fact) -> Option<u32> {
        match f {
            Fact::Low32(k) => Some(k),
            _ => max_value(f)
                .and_then(|m| m.checked_add(1))
                .and_then(|u| u32::try_from(u).ok()),
        }
    }

    /// The largest value a register holding `f` can have, when `f` bounds it.
    pub(crate) fn max_value(f: Fact) -> Option<u64> {
        match f {
            Fact::Confined { bound, guard } => Some(bound.saturating_sub(1).max(guard)),
            Fact::DynConfined {
                bound: Some(ub), ..
            }
            | Fact::Bounded(ub) => ub.checked_sub(1),
            Fact::Const(c) => u64::try_from(c).ok(),
            _ => None,
        }
    }

    /// The host cells a `vmctx` points to that compiled code reads and writes itself (#2603).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    #[cfg_attr(not(all(test, target_arch = "x86_64")), allow(dead_code))]
    pub(crate) enum Cell {
        Fuel,
        Epoch,
        SigArmed,
        End,
        Poll,
        KernelFuel,
        CarrierTls,
    }

    /// One tracked spill slot: the 8-byte value at entry-relative stack offset `off`.
    #[derive(Clone, Copy, PartialEq, Eq)]
    pub(crate) struct Slot {
        pub off: i64,
        pub fact: Fact,
    }

    /// A write to the frame: the bytes `[lo, hi)` of entry-relative offsets, with the fact of the
    /// value when it fills exactly one 8-byte slot (`Unknown` otherwise), or anywhere at all, or
    /// any data slot.
    #[derive(Clone, Copy)]
    pub(crate) enum FrameWrite {
        At { lo: i64, hi: i64, fact: Fact },
        Anywhere,
        DataAnywhere,
    }

    /// Whether `w` keeps every fact `reentry` promises a slot holds across a `_setjmp`'s second
    /// return (#2801).
    pub(crate) fn keeps(reentry: &[Slot], w: FrameWrite) -> bool {
        reentry.iter().all(|s| match w {
            FrameWrite::At { lo, hi, fact } => {
                let touches = lo < s.off.saturating_add(8) && s.off < hi;
                !touches || (lo == s.off && hi == lo + 8 && fact.meet(s.fact) == s.fact)
            }
            FrameWrite::Anywhere => false,
            FrameWrite::DataAnywhere => matches!(s.fact, Fact::Saved(_) | Fact::RetAddr),
        })
    }

    /// The slots a `_setjmp`'s second return can keep, given every write the function makes to its
    /// frame.
    pub(crate) fn reentry_facts(writes: &[FrameWrite]) -> Vec<Slot> {
        let mut slots: Vec<Slot> = Vec::new();
        for &w in writes {
            if let FrameWrite::At { lo, hi, fact } = w {
                if hi == lo + 8 && fact != Fact::Unknown && slots.iter().all(|s| s.off != lo) {
                    slots.push(Slot { off: lo, fact });
                }
            }
        }
        for &w in writes {
            for s in &mut slots {
                if !keeps(&[*s], w) {
                    s.fact = match w {
                        FrameWrite::At { lo, hi, fact } if lo == s.off && hi == lo + 8 => {
                            s.fact.meet(fact)
                        }
                        _ => Fact::Unknown,
                    };
                }
            }
        }
        slots.retain(|s| s.fact != Fact::Unknown);
        slots
    }

    #[cfg(all(test, target_arch = "x86_64"))]
    pub(crate) const LEGACY_VMCTX_EPOCH: i32 = 0x10;
    #[cfg(all(test, target_arch = "x86_64"))]
    pub(crate) const LEGACY_VMCTX_FUEL: i32 = 0x18;
    #[cfg(all(test, target_arch = "x86_64"))]
    pub(crate) const LEGACY_VMCTX_SIG_ARMED: i32 = 0x20;
    #[cfg(all(test, target_arch = "x86_64"))]
    pub(crate) const LEGACY_VMCTX_PAGES: i32 = 0x50;
    #[cfg(all(test, target_arch = "x86_64"))]
    pub(crate) const LEGACY_VMCTX_END: i32 = 0x58;
    #[cfg(all(test, target_arch = "x86_64"))]
    pub(crate) const LEGACY_FUEL_REFILL_OFF: i32 = 8;
    #[cfg(all(test, target_arch = "x86_64"))]
    pub(crate) const LEGACY_FUEL_REMAINING_OFF: i32 = 16;
    #[cfg(all(test, target_arch = "x86_64"))]
    pub(crate) const LEGACY_FUEL_GRANTED_OFF: i32 = 24;

    /// A vmctx field compiled code may access at offset `disp`: whether it may write it, and what
    /// an 8-byte load of it yields. `None` for any other offset: host-internal fields (the
    /// powerbox, `runtime_ctx`, `trampolines`, …) are read only by host functions (#2534).
    pub(crate) fn vmctx_field(
        #[cfg_attr(loom, allow(unused_variables))] disp: i64,
        guest: &Guest,
    ) -> Option<(bool, Fact)> {
        match guest.abi {
            #[cfg(all(test, target_arch = "x86_64"))]
            Abi::Legacy => Some(match disp {
                0 => (true, Fact::Unknown),
                d if d == i64::from(LEGACY_VMCTX_FUEL) => (false, Fact::Cell(Cell::Fuel)),
                d if d == i64::from(LEGACY_VMCTX_EPOCH) => (false, Fact::Cell(Cell::Epoch)),
                d if d == i64::from(LEGACY_VMCTX_SIG_ARMED) => (false, Fact::Cell(Cell::SigArmed)),
                d if d == i64::from(LEGACY_VMCTX_END) => (false, Fact::Cell(Cell::End)),
                d if d == i64::from(LEGACY_VMCTX_PAGES) => (false, Fact::PageTable),
                _ => return None,
            }),
            #[cfg(not(loom))]
            Abi::Kernel { .. } => {
                use crate::kernel_engine as k;
                Some(match disp {
                    d if d == i64::from(k::OFF_DOMAIN_POLL) => (false, Fact::Cell(Cell::Poll)),
                    d if d == i64::from(k::OFF_FUEL) => (false, Fact::Cell(Cell::KernelFuel)),
                    d if d == i64::from(k::OFF_MEM_BASE) => (false, Fact::MemBase),
                    d if d == i64::from(k::OFF_MEM_RESERVED) => (false, Fact::MemReserved),
                    d if d == i64::from(k::OFF_FN_TABLE) => (false, Fact::FnTableBase),
                    d if d == i64::from(k::OFF_FN_TABLE_MASK) => (false, Fact::FnTableMask),
                    d if d == i64::from(k::OFF_PAGES) => (false, Fact::PageTable),
                    d if d == i64::from(k::OFF_GOT) => (true, Fact::Got),
                    d if d == i64::from(k::OFF_TRAP_CODE) => (true, Fact::Unknown),
                    d if d == i64::from(k::OFF_CARRIER_TLS) => {
                        (false, Fact::Cell(Cell::CarrierTls))
                    }
                    d if d == i64::from(k::OFF_STACK_LIMIT) => (false, Fact::StackLimit),
                    _ => return None,
                })
            }
            #[cfg(loom)]
            Abi::Kernel { .. } => None,
        }
    }

    /// The fields of a host cell compiled code may access: `(offset, width, writable)`.
    pub(crate) fn cell_fields(c: Cell) -> &'static [(i64, u8, bool)] {
        match c {
            #[cfg(all(test, target_arch = "x86_64"))]
            Cell::Fuel => &[
                (0, 8, true),
                (LEGACY_FUEL_REFILL_OFF as i64, 8, false),
                (LEGACY_FUEL_REMAINING_OFF as i64, 8, false),
                (LEGACY_FUEL_GRANTED_OFF as i64, 8, false),
            ],
            #[cfg(not(all(test, target_arch = "x86_64")))]
            Cell::Fuel => &[],
            Cell::Epoch => &[(0, 8, false)],
            Cell::SigArmed => &[(0, 1, false)],
            Cell::End => &[(0, 8, true)],
            Cell::Poll => &[(0, 8, false)],
            Cell::KernelFuel => &[(0, 8, true)],
            Cell::CarrierTls => &[(0, 8, true)],
        }
    }

    /// Resolve a constant compared against a fn-table record's type word into a `Guest::types`
    /// index (`u32::MAX` for an unmatched hash under `Abi::Kernel`).
    pub(crate) fn resolve_type_id(k: u64, guest: &Guest) -> Option<u32> {
        match guest.abi {
            #[cfg(all(test, target_arch = "x86_64"))]
            Abi::Legacy => u32::try_from(k).ok(),
            Abi::Kernel { .. } => Some(
                guest
                    .type_hashes
                    .iter()
                    .position(|&h| h == k)
                    .map_or(u32::MAX, |i| i as u32),
            ),
        }
    }

    /// DFS loop-header classification + Reverse Postorder (RPO) over a CFG rooted at block `0`,
    /// shared by `x86` and `aarch64` (`INVARIANTS.md` #15).
    ///
    /// Using true DFS back-edges instead of `pred >= self` avoids spuriously widening acyclic
    /// cold-block rejoins placed after their rejoin in byte order.
    #[derive(Default)]
    pub(crate) struct RpoOrder {
        pub is_header: Vec<bool>,
        pub rpo_to_blk: Vec<usize>,
        pub rpo: Vec<usize>,
        color: Vec<u8>,
        stack: Vec<(usize, usize)>,
        postorder: Vec<usize>,
    }

    impl RpoOrder {
        pub fn compute_into<'a>(&mut self, nb: usize, succs: impl Fn(usize) -> &'a [usize]) {
            self.is_header.clear();
            self.is_header.resize(nb, false);
            self.postorder.clear();
            self.postorder.reserve(nb);
            if nb > 0 {
                self.color.clear();
                self.color.resize(nb, 0); // 0 = unvisited, 1 = on stack, 2 = done
                self.stack.clear();
                self.stack.push((0, 0));
                self.color[0] = 1;
                while let Some((u, next_si)) = self.stack.last_mut() {
                    let u = *u;
                    let su = succs(u);
                    if *next_si < su.len() {
                        let v = su[*next_si];
                        *next_si += 1;
                        match self.color[v] {
                            0 => {
                                self.color[v] = 1;
                                self.stack.push((v, 0));
                            }
                            1 => self.is_header[v] = true,
                            _ => {}
                        }
                    } else {
                        self.color[u] = 2;
                        self.postorder.push(u);
                        self.stack.pop();
                    }
                }
            }
            self.rpo_to_blk.clear();
            self.rpo_to_blk.extend(self.postorder.iter().rev().copied());
            self.rpo.clear();
            self.rpo.resize(nb, usize::MAX);
            for (idx, &u) in self.rpo_to_blk.iter().enumerate() {
                self.rpo[u] = idx;
            }
        }
    }

    /// Two-pass RPO bitset worklist (`cur` for forward edges `to_rpo > from_rpo`, `next` for RPO
    /// back-edges `to_rpo <= from_rpo`). Shared by `x86::propose` and `aarch64::propose` (#3400,
    /// #3460) so large multi-case loops meet all back-edges at the header in one pass instead of
    /// cascading O(K^2) re-propagations.
    pub(crate) struct RpoWorklist {
        cur: Vec<u64>,
        next: Vec<u64>,
        any_next: bool,
    }

    impl RpoWorklist {
        pub fn new(nr: usize) -> Self {
            let words = nr.div_ceil(64);
            let mut cur = vec![0u64; words];
            if nr > 0 {
                cur[0] = 1;
            }
            Self {
                cur,
                next: vec![0u64; words],
                any_next: false,
            }
        }

        #[inline]
        pub fn push(&mut self, from_rpo: usize, to_rpo: usize) {
            if to_rpo == usize::MAX {
                return;
            }
            if to_rpo > from_rpo {
                self.cur[to_rpo / 64] |= 1u64 << (to_rpo % 64);
            } else {
                self.next[to_rpo / 64] |= 1u64 << (to_rpo % 64);
                self.any_next = true;
            }
        }

        #[inline]
        pub fn words(&self) -> usize {
            self.cur.len()
        }

        #[inline]
        pub fn pop_word(&mut self, w: usize) -> Option<usize> {
            let word = self.cur[w];
            if word == 0 {
                return None;
            }
            let tz = word.trailing_zeros() as usize;
            self.cur[w] = word & !(1u64 << tz);
            Some(w * 64 + tz)
        }

        #[inline]
        pub fn advance_pass(&mut self) -> bool {
            if !self.any_next {
                return false;
            }
            std::mem::swap(&mut self.cur, &mut self.next);
            self.any_next = false;
            true
        }
    }
}

#[cfg(any(target_arch = "aarch64", all(test, not(loom))))]
pub(crate) mod aarch64;

#[cfg(target_arch = "x86_64")]
pub(crate) mod x86 {
    //! The x86-64 instruction decoder (length + operands + control-transfer + allowlist
    //! classification), the machine-CFG recovery and abstract dataflow (#2535), and the
    //! memory-access confinement policy (#2535/#2603) they feed.

    use super::common::{
        cell_fields, keeps, low_byte, max_value, reentry_facts, resolve_type_id, vmctx_field, Cell,
        Fact, Finding, FrameWrite, Slot, RED_ZONE,
    };
    #[cfg(test)]
    use super::common::{LEGACY_FUEL_REFILL_OFF, LEGACY_FUEL_REMAINING_OFF};
    #[cfg(all(test, not(loom)))]
    use super::common::{LEGACY_VMCTX_END, LEGACY_VMCTX_PAGES};
    use super::{
        Abi, ArgTag, CallAbi, Contract, Entry, Frame, Guest, Reloc, Ret, WindowLayout,
        SYSV_CLOBBERS,
    };

    /// x86-64 GP register numbers the entry ABI and the policy refer to by name (Tail CC, §3b).
    #[cfg_attr(not(test), allow(dead_code))]
    mod reg {
        pub const RAX: u8 = 0; // a call's result
        pub const RCX: u8 = 1; // stack_limit (arg 3)
        pub const RDX: u8 = 2; // vmctx / trap_out (arg 2)
        pub const RSP: u8 = 4; // stack pointer
        pub const RSI: u8 = 6; // fn_table_base (arg 1)
        pub const RDI: u8 = 7; // mem_base (arg 0)
        pub const R8: u8 = 8; // sret return-area pointer (arg 4, when present)
        /// The callee-saved GP registers (SysV): rbx, rbp, r12–r15. A function must leave each as it
        /// found it (claim item 4); every other GP register a call may clobber.
        pub const CALLEE_SAVED: [u8; 6] = [3, 5, 12, 13, 14, 15];
    }

    /// The largest machine access width (AVX-512 zmm) — used as a sound over-estimate when checking
    /// that a confined access's displacement rides within the guard slack. (Decoding the exact width
    /// is a precision refinement; over-estimating only ever rejects, never admits, so it is sound.)
    const MAX_ACCESS_WIDTH: u64 = 64;

    /// The abstract state at a program point: a fact per GP register, the tracked spill slots, and
    /// whether the prologue's stack-overflow check (`emit_stack_check`, I5) has run on every path
    /// here. `checked` starts false, is set on the safe edge of the recognized check, and meets by
    /// AND, so it holds only where the check dominates — the condition a `call` is required to meet.
    /// A live location at a block boundary that a cross-block affine identity can refer to.
    #[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
    enum Atom {
        Slot(i16),
        Reg(u8),
    }

    /// A cross-block symbolic identity carried in [`State::copies`]:
    /// - `Slot(off, disp)`: `slot[off] + disp`
    /// - `Reg(base, disp)`: `reg[base] + disp` (`base < r` so ties are acyclic)
    /// - `Lin { base, index, scale, disp }`: `base + index * scale + disp` (`scale` in `{1, 2, 4, 8}`,
    ///   with `base` and `index` non-`Lin` live locations; for `scale == 1`, `base <= index`
    ///   canonically), so a hoisted `[b + i*s]` compared by D63 stays tied across block splits to a
    ///   later rematerialized `[b + i*s + d]`.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    enum CopyOf {
        Slot(i16, i32),
        Reg(u8, i32),
        Lin {
            base: Option<Atom>,
            index: Atom,
            scale: u8,
            disp: i32,
        },
    }

    /// `copies[r]` records a cross-block affine identity for register `r` — `slot[off] + disp`,
    /// `reg[base] + disp` (`base < r`), or `base + index * scale + disp` — so D63's `cmp` and
    /// `cmov` still see they share a base value when Cranelift splits the address computation or
    /// reload across a block boundary (#2788).
    #[derive(Clone, PartialEq, Eq)]
    struct State {
        regs: [Fact; 16],
        slots: Vec<Slot>,
        copies: [Option<CopyOf>; 16],
        /// Bitmask of registers `r` where `copies[r].is_some()`. Lets hot paths skip scanning or
        /// copying the 256-byte `copies` array whenever no register carries a tie (the common case).
        copies_mask: u16,
        /// Cross-block affine slot-to-slot ties `(dst, src, disp)` (`src < dst`), meaning
        /// `slot[dst] == slot[src] + disp` (when Cranelift spills both a base and an offset index
        /// across a block boundary). Sorted by `dst` so `src` is always resolved first.
        slot_copies: Vec<(i16, i16, i32)>,
        /// Cross-block linear slot ties `(dst, CopyOf::Lin { base, index, scale, disp })` where
        /// `base` and `index` are strictly `Atom::Slot`s (leaf slots not in `slot_lin`), recording
        /// spilled sums/scaled-sums `slot[dst] == base + index * scale + disp`.
        slot_lin: Vec<(i16, CopyOf)>,
        checked: bool,
    }

    #[inline]
    fn compute_copies_mask(copies: &[Option<CopyOf>; 16]) -> u16 {
        let mut mask = 0u16;
        for (r, c) in copies.iter().enumerate() {
            if c.is_some() {
                mask |= 1u16 << r;
            }
        }
        mask
    }

    /// Borrowed view of an out-edge's abstract state: a refining `jcc` can only differ from `fall`
    /// in `regs` and `checked`, while `slots`, `copies`, `slot_copies`, and `slot_lin` are shared
    /// with `base`. Eliminates cloning `State`'s heap `Vec`s at block exit and on every edge query.
    #[derive(Clone, Copy)]
    struct EdgeView<'a> {
        regs: &'a [Fact; 16],
        checked: bool,
        base: &'a State,
    }

    impl<'a> EdgeView<'a> {
        fn to_state(self) -> State {
            State {
                regs: *self.regs,
                slots: self.base.slots.clone(),
                copies: self.base.copies,
                copies_mask: self.base.copies_mask,
                slot_copies: self.base.slot_copies.clone(),
                slot_lin: self.base.slot_lin.clone(),
                checked: self.checked,
            }
        }
    }

    /// Compact return metadata from in-place [`transfer_block`]: avoids copying the 848-byte
    /// `State` and 528-byte `Option<([Fact; 16], bool)>` by value across every basic block.
    /// When `has_taken_override` is true, the taken branch's refined registers live in
    /// `TransferScratch::taken_regs`.
    #[derive(Clone, Copy)]
    struct OutMeta {
        decided: Option<bool>,
        has_taken_override: bool,
        taken_checked: bool,
    }

    /// Borrowed view of a block's out-states (unified over [`Out`] and in-place `verify_rpo`).
    #[derive(Clone, Copy)]
    struct OutView<'a> {
        fall: &'a State,
        taken_regs: &'a [Fact; 16],
        meta: OutMeta,
    }

    impl<'a> OutView<'a> {
        #[inline]
        fn fall_view(self) -> EdgeView<'a> {
            EdgeView {
                regs: &self.fall.regs,
                checked: self.fall.checked,
                base: self.fall,
            }
        }

        #[inline]
        fn taken_view(self) -> EdgeView<'a> {
            if self.meta.has_taken_override {
                EdgeView {
                    regs: self.taken_regs,
                    checked: self.meta.taken_checked,
                    base: self.fall,
                }
            } else {
                self.fall_view()
            }
        }
    }

    /// Reusable pool of [`State`] buffers for `verify_rpo`'s single-predecessor forward states,
    /// preserving `slots`/`slot_copies`/`slot_lin` heap capacities across functions (`#3478`).
    #[derive(Default)]
    struct StatePool {
        states: Vec<State>,
        free: Vec<u32>,
    }

    impl StatePool {
        #[inline]
        fn reset_all(&mut self) {
            self.free.clear();
            self.free.extend(0..self.states.len() as u32);
        }

        #[inline]
        fn alloc_copy(&mut self, v: EdgeView<'_>) -> u32 {
            if let Some(idx) = self.free.pop() {
                self.states[idx as usize].copy_from_edge_view(v);
                idx
            } else {
                let idx = self.states.len() as u32;
                let mut st = State::top();
                st.copy_from_edge_view(v);
                self.states.push(st);
                idx
            }
        }

        #[inline]
        fn alloc_swap(&mut self, st: &mut State) -> u32 {
            if let Some(idx) = self.free.pop() {
                std::mem::swap(&mut self.states[idx as usize], st);
                idx
            } else {
                let idx = self.states.len() as u32;
                let mut fresh = State::top();
                std::mem::swap(&mut fresh, st);
                self.states.push(fresh);
                idx
            }
        }

        #[inline]
        fn take_swap(&mut self, idx: u32, dst: &mut State) {
            std::mem::swap(&mut self.states[idx as usize], dst);
            self.free.push(idx);
        }
    }

    /// Reusable witness-state storage for [`decode_witness`] and [`verify_rpo`] (`#3478`):
    /// preserves `State` `Vec` capacities across functions, and aliases `tag == 2`
    /// (`SAME_AS_PREV`) entries directly to the prior pool slot with zero cloning.
    #[derive(Default)]
    struct WitnessStore {
        pool: Vec<State>,
        used: usize,
        slots: Vec<u32>,
    }

    impl WitnessStore {
        #[inline]
        fn clear(&mut self) {
            self.used = 0;
            self.slots.clear();
        }

        #[inline]
        fn len(&self) -> usize {
            self.slots.len()
        }

        #[inline]
        fn get(&self, wi: usize) -> Option<&State> {
            let idx = *self.slots.get(wi)?;
            if idx == u32::MAX {
                None
            } else {
                Some(&self.pool[idx as usize])
            }
        }

        #[inline]
        fn alloc_slot(&mut self) -> (u32, &mut State) {
            let idx = self.used;
            self.used += 1;
            if idx == self.pool.len() {
                self.pool.push(State::top());
            }
            (idx as u32, &mut self.pool[idx])
        }

        #[inline]
        fn push_none(&mut self) {
            self.slots.push(u32::MAX);
        }

        #[inline]
        fn push_idx(&mut self, idx: u32) {
            self.slots.push(idx);
        }

        #[cfg(test)]
        fn populate_from_slice(&mut self, states: &[Option<State>]) {
            self.clear();
            self.slots.reserve(states.len());
            for st in states {
                if let Some(s) = st {
                    let (idx, dst) = self.alloc_slot();
                    dst.copy_from(s);
                    self.slots.push(idx);
                } else {
                    self.slots.push(u32::MAX);
                }
            }
        }

        fn populate_from_blocks(&mut self, witness_blocks: &[usize], states: &[Option<State>]) {
            self.clear();
            self.slots.reserve(witness_blocks.len());
            for &b in witness_blocks {
                if let Some(s) = &states[b] {
                    let (idx, dst) = self.alloc_slot();
                    dst.copy_from(s);
                    self.slots.push(idx);
                } else {
                    self.slots.push(u32::MAX);
                }
            }
        }
    }

    /// Result of `Cfg::edge`: either a zero-copy borrow of `Out`'s `fall`/`taken` edge, or a
    /// boxed merged `(regs, checked)` for the rare case where a `jcc` targets the same block on
    /// both edges with a taken override (keeps `Edge` compact at 32 bytes).
    enum Edge<'a> {
        View(EdgeView<'a>),
        Merged {
            regs: Box<[Fact; 16]>,
            checked: bool,
            base: &'a State,
        },
    }

    impl<'a> Edge<'a> {
        fn as_view(&self) -> EdgeView<'_> {
            match self {
                Edge::View(v) => *v,
                Edge::Merged {
                    regs,
                    checked,
                    base,
                } => EdgeView {
                    regs,
                    checked: *checked,
                    base,
                },
            }
        }
    }

    /// Reusable scratch buffers for `State::meet_assign` across a function's `propose` fixpoint.
    #[derive(Default)]
    struct MeetScratch {
        touched: Vec<i16>,
        keyed: Vec<((i16, i16, i64), i16, i32)>,
        slot_lin_out: Vec<(i16, CopyOf)>,
    }

    /// Reusable scratch buffers for `transfer_block` across all blocks in a function.
    struct TransferScratch {
        slot_vals: Vec<(i64, Sym)>,
        vn: Vec<(Vn, u32)>,
        pending_lin: Vec<(i16, CopyOf)>,
        next_pending: Vec<(i16, CopyOf)>,
        /// `(sym_id, slot_off, sym_off)` buffer for `O(n log n)` `slot_copies` export.
        slot_id_buf: Vec<(u32, i64, i64)>,
        /// Refined register array for a `jcc` taken branch (only written when
        /// `OutMeta::has_taken_override` is true).
        taken_regs: [Fact; 16],
        /// Scratch copy of incoming `State::copies` (only written when `in_copies_mask != 0`).
        in_copies: [Option<CopyOf>; 16],
    }

    impl Default for TransferScratch {
        fn default() -> Self {
            Self {
                slot_vals: Vec::new(),
                vn: Vec::new(),
                pending_lin: Vec::new(),
                next_pending: Vec::new(),
                slot_id_buf: Vec::new(),
                taken_regs: [Fact::Unknown; 16],
                in_copies: [None; 16],
            }
        }
    }

    impl State {
        /// Nothing known: the state a block-local derivation starts from, which therefore holds of
        /// every execution that reaches the block.
        fn top() -> State {
            State {
                regs: [Fact::Unknown; 16],
                slots: Vec::new(),
                copies: [None; 16],
                copies_mask: 0,
                slot_copies: Vec::new(),
                slot_lin: Vec::new(),
                checked: false,
            }
        }
        #[inline]
        fn clear_copies(&mut self) {
            if self.copies_mask != 0 {
                self.copies = [None; 16];
                self.copies_mask = 0;
            }
        }
        #[cfg(test)]
        fn set_copy(&mut self, r: usize, c: Option<CopyOf>) {
            self.copies[r] = c;
            if c.is_some() {
                self.copies_mask |= 1u16 << r;
            } else {
                self.copies_mask &= !(1u16 << r);
            }
        }
        /// Legacy entry ABI helper (used by tests); production uses [`Self::entry_abi`].
        #[cfg(test)]
        fn entry(frame: Frame) -> State {
            Self::entry_abi(frame, Abi::Legacy)
        }
        /// Populate `self` in place with the entry ABI, reusing existing `Vec` capacities.
        fn reset_entry_abi(
            &mut self,
            #[cfg_attr(not(test), allow(unused_variables))] frame: Frame,
            abi: Abi,
        ) {
            self.regs = [Fact::Unknown; 16];
            match abi {
                #[cfg(test)]
                Abi::Legacy => {
                    self.regs[reg::RDI as usize] = Fact::MemBase;
                    self.regs[reg::RSI as usize] = Fact::FnTableBase;
                    self.regs[reg::RDX as usize] = Fact::Vmctx;
                    self.regs[reg::RCX as usize] = Fact::StackLimit;
                    if let Some(n) = frame.sret_results {
                        self.regs[reg::R8 as usize] = Fact::ReturnArea(n);
                    }
                }
                Abi::Kernel { .. } => {
                    self.regs[reg::RDI as usize] = Fact::Vmctx;
                    if let Some(n) = frame.sret_results {
                        self.regs[reg::RSI as usize] = Fact::ReturnArea(n);
                    }
                }
            }
            self.regs[reg::RSP as usize] = Fact::Stack(Some(0));
            for r in reg::CALLEE_SAVED {
                self.regs[r as usize] = Fact::Saved(r);
            }
            self.slots.clear();
            self.slots.push(Slot {
                off: 0,
                fact: Fact::RetAddr,
            });
            self.clear_copies();
            self.slot_copies.clear();
            self.slot_lin.clear();
            self.checked = false;
        }
        /// The entry ABI: for `Abi::Legacy`, the four context params in their argument registers
        /// plus optional `sret` in `r8`; for `Abi::Kernel`, `KernelVmCtx` in `rdi` (from which
        /// `mem_base`, `fn_table`, `stack_limit`, etc. are loaded). In both ABIs, each callee-saved
        /// register holds its own entry value, `rsp` is at the return address, and slot `0` holds
        /// `Fact::RetAddr`.
        fn entry_abi(
            #[cfg_attr(not(test), allow(unused_variables))] frame: Frame,
            abi: Abi,
        ) -> State {
            let mut s = State::top();
            s.reset_entry_abi(frame, abi);
            s
        }
        /// Copy `src` into `self`, reusing the backing `Vec` allocations and skipping empty tie
        /// structures.
        #[inline]
        fn copy_from(&mut self, src: &State) {
            self.regs = src.regs;
            self.slots.clear();
            self.slots.extend_from_slice(&src.slots);
            if src.copies_mask != 0 {
                self.copies = src.copies;
                self.copies_mask = src.copies_mask;
            } else if self.copies_mask != 0 {
                self.copies = [None; 16];
                self.copies_mask = 0;
            }
            if !src.slot_copies.is_empty() || !self.slot_copies.is_empty() {
                self.slot_copies.clear();
                self.slot_copies.extend_from_slice(&src.slot_copies);
            }
            if !src.slot_lin.is_empty() || !self.slot_lin.is_empty() {
                self.slot_lin.clear();
                self.slot_lin.extend_from_slice(&src.slot_lin);
            }
            self.checked = src.checked;
        }
        /// Copy an [`EdgeView`] into `self`, reusing the backing `Vec` allocations.
        #[inline]
        fn copy_from_edge_view(&mut self, v: EdgeView<'_>) {
            let src = v.base;
            self.regs = *v.regs;
            self.slots.clear();
            self.slots.extend_from_slice(&src.slots);
            if src.copies_mask != 0 {
                self.copies = src.copies;
                self.copies_mask = src.copies_mask;
            } else if self.copies_mask != 0 {
                self.copies = [None; 16];
                self.copies_mask = 0;
            }
            if !src.slot_copies.is_empty() || !self.slot_copies.is_empty() {
                self.slot_copies.clear();
                self.slot_copies.extend_from_slice(&src.slot_copies);
            }
            if !src.slot_lin.is_empty() || !self.slot_lin.is_empty() {
                self.slot_lin.clear();
                self.slot_lin.extend_from_slice(&src.slot_lin);
            }
            self.checked = v.checked;
        }
        fn meet_assign(&mut self, other: EdgeView<'_>, scratch: &mut MeetScratch) {
            let other_st = other.base;
            // Compute `copies` and `slot_lin` before mutating `self.regs`, `self.slots`, or
            // `self.slot_copies` so `implies_lin_with_regs` / `implies_slot_lin` see `self`'s
            // exact pre-meet facts and roots.
            let copies_changed = self.copies_mask != 0 && other_st.copies_mask != 0;
            let copies = if !copies_changed {
                None
            } else {
                Some(std::array::from_fn(|r| {
                    match (self.copies[r], other_st.copies[r]) {
                        (a, b) if a == b => a,
                        (Some(CopyOf::Reg(b, d)), _) if other_st.reg_reg_disp(r, b) == Some(d) => {
                            Some(CopyOf::Reg(b, d))
                        }
                        (_, Some(CopyOf::Reg(b, d))) if self.reg_reg_disp(r, b) == Some(d) => {
                            Some(CopyOf::Reg(b, d))
                        }
                        (Some(CopyOf::Slot(o, d)), _)
                            if other_st.reg_slot_disp(r, o) == Some(d) =>
                        {
                            Some(CopyOf::Slot(o, d))
                        }
                        (_, Some(CopyOf::Slot(o, d))) if self.reg_slot_disp(r, o) == Some(d) => {
                            Some(CopyOf::Slot(o, d))
                        }
                        (
                            Some(
                                c @ CopyOf::Lin {
                                    base,
                                    index,
                                    scale,
                                    disp,
                                },
                            ),
                            _,
                        ) if other_st
                            .implies_lin_with_regs(other.regs, r, base, index, scale, disp) =>
                        {
                            Some(c)
                        }
                        (
                            _,
                            Some(
                                c @ CopyOf::Lin {
                                    base,
                                    index,
                                    scale,
                                    disp,
                                },
                            ),
                        ) if self
                            .implies_lin_with_regs(&self.regs, r, base, index, scale, disp) =>
                        {
                            Some(c)
                        }
                        // Both `reg_slot_disp(r, _)` and `reg_reg_disp(r, b < r)` require `copies[r]` to
                        // be `Some`, so when either side has `None` the fallback is guaranteed `None`.
                        (None, _) | (_, None) => None,
                        // Two paths may tie `r` via different slot roots that still share a common
                        // intermediate slot, or both prove `r == reg[b] + d` for a lower register `b < r`.
                        _ => self
                            .slot_copies
                            .iter()
                            .chain(&other_st.slot_copies)
                            .flat_map(|&(d, s, _)| [d, s])
                            .find_map(|o| {
                                let d = self.reg_slot_disp(r, o)?;
                                (other_st.reg_slot_disp(r, o) == Some(d))
                                    .then_some(CopyOf::Slot(o, d))
                            })
                            .or_else(|| {
                                (0..r).find_map(|b| {
                                    let d = self.reg_reg_disp(r, b as u8)?;
                                    (other_st.reg_reg_disp(r, b as u8) == Some(d))
                                        .then_some(CopyOf::Reg(b as u8, d))
                                })
                            }),
                    }
                }))
            };
            let mut update_slot_lin = false;
            if (!self.slot_lin.is_empty() || !other_st.slot_lin.is_empty())
                && self.slot_lin != other_st.slot_lin
            {
                update_slot_lin = true;
                scratch.slot_lin_out.clear();
                for &(dst, tie) in &self.slot_lin {
                    if other_st.implies_slot_lin(dst, tie) {
                        scratch.slot_lin_out.push((dst, tie));
                    }
                }
                for &(dst, tie) in &other_st.slot_lin {
                    if !scratch.slot_lin_out.iter().any(|&(d, _)| d == dst)
                        && self.implies_slot_lin(dst, tie)
                    {
                        scratch.slot_lin_out.push((dst, tie));
                    }
                }
                scratch.slot_lin_out.sort_by_key(|&(dst, _)| dst);
            }
            // Exact meet of affine slot-to-slot equivalence classes (fast-pathed when equal/empty).
            if self.slot_copies.is_empty() || other_st.slot_copies.is_empty() {
                self.slot_copies.clear();
            } else if self.slot_copies != other_st.slot_copies {
                scratch.touched.clear();
                for &(d, s, _) in &self.slot_copies {
                    scratch.touched.push(d);
                    scratch.touched.push(s);
                }
                scratch.touched.sort_unstable();
                scratch.touched.dedup();
                scratch.keyed.clear();
                for &o in &scratch.touched {
                    let (rs, ds) = self.slot_root(o);
                    let (ro, do_) = other_st.slot_root(o);
                    scratch
                        .keyed
                        .push(((rs, ro, i64::from(ds) - i64::from(do_)), o, ds));
                }
                scratch.keyed.sort_unstable();
                self.slot_copies.clear();
                let mut i = 0;
                while i < scratch.keyed.len() {
                    let key = scratch.keyed[i].0;
                    let (_, root_o, root_d) = scratch.keyed[i];
                    let mut j = i + 1;
                    while j < scratch.keyed.len() && scratch.keyed[j].0 == key {
                        let (_, o, d) = scratch.keyed[j];
                        if let Some(disp) = d.checked_sub(root_d) {
                            self.slot_copies.push((o, root_o, disp));
                        }
                        j += 1;
                    }
                    i = j;
                }
                self.slot_copies.sort_unstable_by_key(|&(dst, _, _)| dst);
            }
            if let Some(copies) = copies {
                self.copies = copies;
                self.copies_mask = compute_copies_mask(&copies);
            } else {
                self.clear_copies();
            }
            if update_slot_lin {
                self.slot_lin.clear();
                self.slot_lin.extend_from_slice(&scratch.slot_lin_out);
            }
            for (r, &o) in self.regs.iter_mut().zip(other.regs.iter()) {
                *r = r.meet(o);
            }
            // Sorted two-pointer merge over `self.slots` and `other.base.slots` (`O(N + M)`):
            // a slot survives only with a fact both paths imply.
            {
                let mut wi = 0usize;
                let mut j = 0usize;
                let oslots = &other_st.slots;
                for i in 0..self.slots.len() {
                    let s = self.slots[i];
                    while j < oslots.len() && oslots[j].off < s.off {
                        j += 1;
                    }
                    if j < oslots.len() && oslots[j].off == s.off {
                        let fact = s.fact.meet(oslots[j].fact);
                        if fact != Fact::Unknown {
                            self.slots[wi] = Slot { off: s.off, fact };
                            wi += 1;
                        }
                        j += 1;
                    }
                }
                self.slots.truncate(wi);
            }
            // The check dominates a point only if it dominates on both incoming paths.
            self.checked = self.checked && other.checked;
        }
        #[cfg(test)]
        fn meet(&self, other: &State) -> State {
            let mut out = self.clone();
            let mut scratch = MeetScratch::default();
            out.meet_assign(
                EdgeView {
                    regs: &other.regs,
                    checked: other.checked,
                    base: other,
                },
                &mut scratch,
            );
            out
        }
        /// Whether `self` proves `slot[dst] == base + index * scale + disp`: either directly via
        /// `self.slot_lin`, or because one slot operand is a known `Fact::Const` in `self` and the
        /// remaining single-slot affine identity holds via `slot_copies`.
        fn implies_slot_lin(&self, dst: i16, tie: CopyOf) -> bool {
            if self.slot_lin.contains(&(dst, tie)) {
                return true;
            }
            let CopyOf::Lin {
                base,
                index: Atom::Slot(i_off),
                scale,
                disp,
            } = tie
            else {
                return false;
            };
            let slot_const = |o: i16| match self.slot_get(i64::from(o)) {
                Fact::Const(k) => Some(k),
                _ => None,
            };
            let slot_matches = |src: i16, d: i64| -> bool {
                let (r1, d1) = self.slot_root(dst);
                let (r2, d2) = self.slot_root(src);
                r1 == r2 && i64::from(d1).checked_sub(i64::from(d2)) == Some(d)
            };
            if let Some(k) = slot_const(i_off) {
                let total = k
                    .wrapping_mul(i64::from(scale))
                    .wrapping_add(i64::from(disp));
                match base {
                    Some(Atom::Slot(b_off)) if slot_matches(b_off, total) => return true,
                    None if self.slot_get(i64::from(dst)) == Fact::Const(total) => return true,
                    _ => {}
                }
            }
            if scale == 1 {
                if let Some(Atom::Slot(b_off)) = base {
                    if let Some(k) = slot_const(b_off) {
                        let total = k.wrapping_add(i64::from(disp));
                        if slot_matches(i_off, total) {
                            return true;
                        }
                    }
                }
            }
            false
        }
        /// Canonical `(root_slot, offset)` for `o` under `self.slot_copies`, such that
        /// `slot[o] == slot[root_slot] + offset`.
        fn slot_root(&self, o: i16) -> (i16, i32) {
            match self
                .slot_copies
                .binary_search_by_key(&o, |&(dst, _, _)| dst)
            {
                Ok(idx) => {
                    let (_, src, disp) = self.slot_copies[idx];
                    if src < o {
                        (src, disp)
                    } else {
                        (o, 0)
                    }
                }
                Err(_) => (o, 0),
            }
        }
        /// If `self` proves `slot[dst] == slot[src] + disp`, return `Some(disp)`.
        fn slot_slot_disp(&self, dst: i16, src: i16) -> Option<i32> {
            if dst == src {
                return Some(0);
            }
            let (r1, d1) = self.slot_root(dst);
            let (r2, d2) = self.slot_root(src);
            (r1 == r2).then(|| d1.checked_sub(d2)).flatten()
        }
        /// If `self` proves `reg[r] == slot[target] + disp`, return `Some(disp)`.
        fn reg_slot_disp(&self, r: usize, target: i16) -> Option<i32> {
            let CopyOf::Slot(o, d) = self.copies[r]? else {
                return None;
            };
            if o == target {
                return Some(d);
            }
            let (r1, d1) = self.slot_root(o);
            let (r2, d2) = self.slot_root(target);
            (r1 == r2)
                .then(|| d.checked_add(d1)?.checked_sub(d2))
                .flatten()
        }
        /// If `self` proves `reg[r] == reg[target] + disp`, return `Some(disp)`.
        /// Covers direct `CopyOf::Reg` ties, two registers sharing a common `CopyOf::Reg` root
        /// (e.g. before a call clobbers a lower-numbered scratch root), and two registers tied to
        /// equivalent frame slots.
        fn reg_reg_disp(&self, r: usize, target: u8) -> Option<i32> {
            let t = usize::from(target);
            if r == t {
                return Some(0);
            }
            let reg_root = |x: usize| match self.copies[x] {
                Some(CopyOf::Reg(b, d)) => (b, d),
                _ => (x as u8, 0),
            };
            let (b1, d1) = reg_root(r);
            let (b2, d2) = reg_root(t);
            if b1 == b2 {
                return d1.checked_sub(d2);
            }
            if let (Some(CopyOf::Slot(o1, d1)), Some(CopyOf::Slot(o2, d2))) =
                (self.copies[r], self.copies[t])
            {
                let (s1, sd1) = self.slot_root(o1);
                let (s2, sd2) = self.slot_root(o2);
                if s1 == s2 {
                    return d1.checked_add(sd1)?.checked_sub(d2)?.checked_sub(sd2);
                }
            }
            None
        }
        /// If `self` proves `a1 == a2 + k`, return `Some(k)`.
        fn atom_diff(&self, a1: Atom, a2: Atom) -> Option<i64> {
            if a1 == a2 {
                return Some(0);
            }
            match (a1, a2) {
                (Atom::Reg(r1), Atom::Reg(r2)) => {
                    self.reg_reg_disp(usize::from(r1), r2).map(i64::from)
                }
                (Atom::Reg(r1), Atom::Slot(o2)) => {
                    self.reg_slot_disp(usize::from(r1), o2).map(i64::from)
                }
                (Atom::Slot(o1), Atom::Reg(r2)) => self
                    .reg_slot_disp(usize::from(r2), o1)
                    .and_then(|d| i64::from(d).checked_neg()),
                (Atom::Slot(o1), Atom::Slot(o2)) => {
                    let (s1, d1) = self.slot_root(o1);
                    let (s2, d2) = self.slot_root(o2);
                    (s1 == s2)
                        .then(|| i64::from(d1).checked_sub(i64::from(d2)))
                        .flatten()
                }
            }
        }
        /// Whether `self` proves `reg[r] == base + index * scale + disp` (mod 2^64): either
        /// directly via `self.copies[r]` (allowing equivalent `Reg`/`Slot` atom substitution), or
        /// because one operand is a known `Fact::Const` in `self` and the remaining single-atom
        /// identity holds.
        fn implies_lin_with_regs(
            &self,
            regs: &[Fact; 16],
            r: usize,
            base: Option<Atom>,
            index: Atom,
            scale: u8,
            disp: i32,
        ) -> bool {
            if let Some(CopyOf::Lin {
                base: b1,
                index: i1,
                scale: s1,
                disp: d1,
            }) = self.copies[r]
            {
                if s1 == scale {
                    if b1 == base && i1 == index && d1 == disp {
                        return true;
                    }
                    let d1 = i64::from(d1);
                    let d2 = i64::from(disp);
                    if scale == 1 {
                        if let (Some(b1), Some(b2)) = (b1, base) {
                            let pair = |x1, x2, y1, y2| {
                                let kx = self.atom_diff(x1, x2)?;
                                let ky = self.atom_diff(y1, y2)?;
                                Some(d1.checked_add(kx)?.checked_add(ky)? == d2)
                            };
                            if pair(b1, b2, i1, index) == Some(true)
                                || pair(b1, index, i1, b2) == Some(true)
                            {
                                return true;
                            }
                        }
                    } else if let Some(ki) = self.atom_diff(i1, index) {
                        let kb = match (b1, base) {
                            (None, None) => Some(0),
                            (Some(b1), Some(b2)) => self.atom_diff(b1, b2),
                            _ => None,
                        };
                        if let Some(kb) = kb {
                            if ki
                                .checked_mul(i64::from(scale))
                                .and_then(|s| d1.checked_add(kb)?.checked_add(s))
                                == Some(d2)
                            {
                                return true;
                            }
                        }
                    }
                }
            }
            let atom_const = |a: Atom| -> Option<i64> {
                let f = match a {
                    Atom::Reg(reg) => regs[usize::from(reg)],
                    Atom::Slot(o) => self.slot_get(i64::from(o)),
                };
                match f {
                    Fact::Const(k) => Some(k),
                    _ => None,
                }
            };
            let matches_atom_disp = |a: Atom, d: i64| -> bool {
                let Ok(d32) = i32::try_from(d) else {
                    return false;
                };
                match a {
                    Atom::Slot(o) => self.reg_slot_disp(r, o) == Some(d32),
                    Atom::Reg(reg) => {
                        (usize::from(reg) == r && d32 == 0)
                            || self.copies[r] == Some(CopyOf::Reg(reg, d32))
                            || d32.checked_neg().is_some_and(|nd| {
                                self.copies[usize::from(reg)] == Some(CopyOf::Reg(r as u8, nd))
                            })
                    }
                }
            };
            if let Some(k) = atom_const(index) {
                let total = k
                    .wrapping_mul(i64::from(scale))
                    .wrapping_add(i64::from(disp));
                match base {
                    Some(b) => {
                        if matches_atom_disp(b, total) {
                            return true;
                        }
                    }
                    None => {
                        if regs[r] == Fact::Const(total) {
                            return true;
                        }
                    }
                }
            }
            if scale == 1 {
                if let Some(k) = base.and_then(atom_const) {
                    let total = k.wrapping_add(i64::from(disp));
                    if matches_atom_disp(index, total) {
                        return true;
                    }
                }
            }
            false
        }
        /// The fact spilled to the 8-byte slot at `off`, or `Unknown` if no slot is tracked there.
        /// `self.slots` is strictly sorted by `off`.
        fn slot_get(&self, off: i64) -> Fact {
            match self.slots.binary_search_by_key(&off, |s| s.off) {
                Ok(i) => self.slots[i].fact,
                Err(_) => Fact::Unknown,
            }
        }
        /// Forget every slot that overlaps the bytes `[lo, hi)`. `self.slots` is strictly sorted
        /// by `off`, so overlapping slots form one contiguous slice.
        fn clobber(&mut self, lo: i64, hi: i64) {
            if self.slots.is_empty() || lo >= hi {
                return;
            }
            let start = self
                .slots
                .partition_point(|e| e.off.saturating_add(8) <= lo);
            let end = start + self.slots[start..].partition_point(|e| e.off < hi);
            if start < end {
                self.slots.drain(start..end);
            }
        }
        /// Clobber `[lo, lo + 8)` and set slot `lo` to `fact` in one binary search, overwriting
        /// an existing aligned slot in place without shifting the sorted vector.
        fn slot_write_8(&mut self, lo: i64, fact: Fact) {
            let hi = lo.saturating_add(8);
            let start = self
                .slots
                .partition_point(|e| e.off.saturating_add(8) <= lo);
            let end = start + self.slots[start..].partition_point(|e| e.off < hi);
            if end == start + 1 && self.slots[start].off == lo {
                if fact != Fact::Unknown {
                    self.slots[start].fact = fact;
                } else {
                    self.slots.remove(start);
                }
            } else {
                if start < end {
                    self.slots.drain(start..end);
                }
                if fact != Fact::Unknown {
                    self.slots.insert(start, Slot { off: lo, fact });
                }
            }
        }
        fn clear_slots(&mut self) {
            self.slots.clear();
        }
        /// Drop the data spill slots but keep the callee-saved save slots (`Saved(r)`) and the
        /// return address (`RetAddr`). A call that is passed a frame pointer may have the host
        /// write through it, so a spilled pointer no longer holds; but the callee-saved save area
        /// and return address are the function's own prologue/epilogue real estate, never handed
        /// to a callee, so those slots survive every call (#2603 PR 3).
        fn clear_data_slots(&mut self) {
            self.slots
                .retain(|e| matches!(e.fact, Fact::Saved(_) | Fact::RetAddr));
        }
        /// Loop-header widening (#2535): the standard widening operator, `prev ∇ self`, with `prev`
        /// the header's in-state from the previous round. Any numeric fact whose bound/offset grew
        /// strictly since `prev` is widened so the fixpoint terminates in a finite number of steps
        /// while invariant facts survive: `WinPtr`, `Confined`, and `LowByte` drop to `Unknown`,
        /// and a growing `Bounded` widens first to `W32` (preserving 32-bit window-index bounds
        /// across loops) and then to `Unknown`.
        fn widen_against(&mut self, prev: Option<&State>) {
            let widen = |new: Fact, old: Option<Fact>| match (new, old) {
                (Fact::WinPtr(a), Some(Fact::WinPtr(b))) if a > b => Fact::Unknown,
                (Fact::Bounded(a), Some(Fact::Bounded(b))) if a > b => {
                    if a <= W32 && b < W32 {
                        Fact::Bounded(W32)
                    } else {
                        Fact::Unknown
                    }
                }
                (Fact::Confined { bound: a, .. }, Some(Fact::Confined { bound: b, .. }))
                    if a > b =>
                {
                    Fact::Unknown
                }
                (Fact::DynLimit(a), Some(Fact::DynLimit(b))) if a < b => Fact::Unknown,
                (
                    Fact::DynConfined {
                        margin: a,
                        bound: ba,
                    },
                    Some(Fact::DynConfined {
                        margin: b,
                        bound: bb,
                    }),
                ) => {
                    if a < b {
                        Fact::Unknown
                    } else if ba != bb {
                        Fact::DynConfined {
                            margin: a,
                            bound: None,
                        }
                    } else {
                        Fact::DynConfined {
                            margin: a,
                            bound: ba,
                        }
                    }
                }
                (Fact::DynWinPtr(a), Some(Fact::DynWinPtr(b))) if a < b => Fact::Unknown,
                (Fact::LowByte(a), Some(Fact::LowByte(b))) if a > b => Fact::Unknown,
                _ => new,
            };
            for (r, f) in self.regs.iter_mut().enumerate() {
                *f = widen(*f, prev.map(|p| p.regs[r]));
            }
            for e in &mut self.slots {
                e.fact = widen(e.fact, prev.map(|p| p.slot_get(e.off)));
            }
            self.slots.retain(|e| e.fact != Fact::Unknown);
        }
    }

    /// The edge condition the checker requires of the proposed states (`out ⊑ inn`): every fact
    /// `inn` asserts is implied by `out`, in the registers and the slots alike. Operates directly on
    /// a borrowed [`EdgeView`] with zero `State` cloning and an `O(N + M)` two-pointer walk over
    /// sorted `slots`.
    fn implies_view(out: EdgeView<'_>, inn: &State) -> bool {
        let out_st = out.base;
        (!inn.checked || out.checked)
            && out
                .regs
                .iter()
                .zip(&inn.regs)
                .all(|(&o, &i)| i == Fact::Unknown || o == i || o.meet(i) == i)
            && (inn.slots.is_empty() || {
                // Two-pointer walk over strictly sorted `out_st.slots` and `inn.slots`.
                let oslots = &out_st.slots;
                let olen = oslots.len();
                let mut oi = 0usize;
                let mut ok = true;
                for s in &inn.slots {
                    if s.fact == Fact::Unknown {
                        continue;
                    }
                    while oi < olen && oslots[oi].off < s.off {
                        oi += 1;
                    }
                    if oi < olen && oslots[oi].off == s.off {
                        let of = oslots[oi].fact;
                        if of != s.fact && of.meet(s.fact) != s.fact {
                            ok = false;
                            break;
                        }
                        oi += 1;
                    } else {
                        ok = false;
                        break;
                    }
                }
                ok
            })
            // A register tie, like `checked`, may be asserted only where the out-state implies it.
            && (inn.copies_mask == 0
                || out_st.copies == inn.copies
                || inn
                    .copies
                    .iter()
                    .enumerate()
                    .all(|(r, i)| match *i {
                        None => true,
                        Some(c) if out_st.copies[r] == Some(c) => true,
                        Some(CopyOf::Reg(b, d)) => out_st.reg_reg_disp(r, b) == Some(d),
                        Some(CopyOf::Slot(o, d)) => out_st.reg_slot_disp(r, o) == Some(d),
                        Some(CopyOf::Lin {
                            base,
                            index,
                            scale,
                            disp,
                        }) => out_st.implies_lin_with_regs(out.regs, r, base, index, scale, disp),
                    }))
            && (inn.slot_copies.is_empty()
                || out_st.slot_copies == inn.slot_copies
                || inn
                    .slot_copies
                    .iter()
                    .all(|&(dst, src, disp)| out_st.slot_slot_disp(dst, src) == Some(disp)))
            && (inn.slot_lin.is_empty()
                || out_st.slot_lin == inn.slot_lin
                || inn
                    .slot_lin
                    .iter()
                    .all(|&(dst, tie)| out_st.implies_slot_lin(dst, tie)))
    }

    fn implies(out: &State, inn: &State) -> bool {
        implies_view(
            EdgeView {
                regs: &out.regs,
                checked: out.checked,
                base: out,
            },
            inn,
        )
    }

    /// What the transfer reads besides the instruction: the function's bytes (a compare bound sits
    /// in its own constant pool), its relocations, and its module's facts.
    #[derive(Clone, Copy)]
    struct Ctx<'a> {
        bytes: &'a [u8],
        relocs: &'a [Reloc],
        guest: Guest<'a>,
        frame: Frame,
        /// The slot facts a `_setjmp`'s second return keeps ([`reentry_facts`]), which verify
        /// checks against every frame write. `None` keeps every slot: only propose's first round
        /// runs so, and [`verify`] never does.
        reentry: Option<&'a [Slot]>,
    }

    /// The facts of no module: what the decode and control-flow layers run under for a trampoline,
    /// which the memory policy doesn't check yet.
    const NO_GUEST: Guest<'static> = Guest {
        abi: Abi::Kernel {
            dynamic_window: false,
        },
        window: None,
        table: 0,
        types: &[],
        own: &[],
        type_hashes: &[],
        got: None,
    };

    impl Ctx<'_> {
        /// Whether a relocation patches any of the bytes `[at, at + len)`. Requires `self.relocs`
        /// sorted by `r.at` (guaranteed by [`check`]; `Reloc::len()` is at most 8).
        fn patched(&self, at: usize, len: usize) -> bool {
            if len == 0 || self.relocs.is_empty() {
                return false;
            }
            let end = at.saturating_add(len);
            let first = self
                .relocs
                .partition_point(|r| (r.at as usize).saturating_add(8) <= at);
            for r in &self.relocs[first..] {
                let start = r.at as usize;
                if start >= end {
                    break;
                }
                if at < start + r.len() {
                    return true;
                }
            }
            false
        }
        /// The relocation on the `rel32` of the 5-byte `call`/`jmp` `d` at `pos`, if it is the one
        /// a call or tail call carries (PC-relative to the field's end, addend −4).
        fn call_reloc(&self, pos: usize, d: &Decoded) -> Option<&Reloc> {
            use cranelift_codegen::binemit::Reloc as R;
            (d.len == 5).then_some(())?;
            let want = pos + 1;
            let i = self.relocs.partition_point(|r| (r.at as usize) < want);
            self.relocs[i..]
                .iter()
                .take_while(|r| r.at as usize == want)
                .find(|r| matches!(r.kind, R::X86CallPCRel4 | R::X86CallPLTRel4) && r.addend == -4)
        }
        /// The relocation on the `imm64` of the `movabs` `d` at `pos`, if it is the absolute address
        /// of a symbol (`Abs8`, addend 0).
        fn abs_reloc(&self, pos: usize, d: &Decoded) -> Option<&Reloc> {
            use cranelift_codegen::binemit::Reloc as R;
            (matches!(d.eff, Eff::MovImm { .. }) && d.imm_len == 8).then_some(())?;
            let want = pos + d.len - 8;
            let i = self.relocs.partition_point(|r| (r.at as usize) < want);
            self.relocs[i..]
                .iter()
                .take_while(|r| r.at as usize == want)
                .find(|r| r.kind == R::Abs8 && r.addend == 0)
        }
        /// The relocation on an instruction's operand field the validator recognizes: a call's or tail
        /// call's `rel32`, or a `movabs`'s `imm64`.
        fn field_reloc(&self, pos: usize, d: &Decoded) -> Option<&Reloc> {
            match d.kind {
                Kind::DirectCall | Kind::DirectJmp { .. } => self.call_reloc(pos, d),
                _ => self.abs_reloc(pos, d),
            }
        }
        /// The `w`-byte little-endian constant at function offset `at`, if the function holds all of
        /// it and no relocation patches any of it.
        fn constant(&self, at: i64, w: usize) -> Option<u64> {
            let at = usize::try_from(at).ok()?;
            let b = self.bytes.get(at..at.checked_add(w)?)?;
            if self.patched(at, w) {
                return None;
            }
            let mut v = [0u8; 8];
            v[..w].copy_from_slice(b);
            Some(u64::from_le_bytes(v))
        }
        /// The function offset an instruction's rip-relative operand points at — unless the linker
        /// patches its displacement, which then names a symbol rather than the function's own bytes.
        fn rip_target(&self, d: &Decoded, end: usize) -> Option<i64> {
            let m = d.operands.mem.filter(|m| m.rip)?;
            let disp_at = end.checked_sub(usize::from(d.imm_len) + 4)?;
            (!self.patched(disp_at, 4)).then(|| end as i64 + m.disp)
        }
    }

    /// Whether the direct `jmp` `d` at `pos` is a tail call: a `jmp rel32` that carries a call
    /// relocation leaves the function for the symbol it names, so it has no successor here.
    fn tail_call(d: &Decoded, pos: usize, ctx: Ctx) -> bool {
        matches!(d.kind, Kind::DirectJmp { .. }) && ctx.call_reloc(pos, d).is_some()
    }

    /// Reusable buffers for [`recover_leaders_and_decode_into`] and [`classify_relocs`], avoiding
    /// per-function heap allocations across parallel `CodeDir` replay (`#3475`).
    #[derive(Default)]
    struct DecodeScratch {
        leader_bits: Vec<u64>,
        seen_bits: Vec<u64>,
        work: Vec<usize>,
        runs: Vec<(usize, u32, u32)>,
        indirect_jmps: Vec<usize>,
        blk_buf: Vec<(usize, Decoded)>,
        claimed: Vec<bool>,
        transfer: TransferScratch,
    }

    /// A function's machine CFG in flat CSR layout: all decoded instructions in one contiguous
    /// `insns` buffer, all successor indices in one contiguous `succ_buf`, and pre-sliced block
    /// relocation spans (`reloc_spans`) so `transfer_block` avoids binary-searching `ctx.relocs`
    /// on every immediate operand.
    #[derive(Default)]
    struct Cfg {
        leaders: Vec<usize>,
        insns: Vec<(usize, Decoded)>,
        block_spans: Vec<(u32, u32)>,
        succ_buf: Vec<usize>,
        succ_spans: Vec<(u32, u32)>,
        reloc_spans: Vec<(u32, u32)>,
        /// For a block that ends in a `jcc`: the blocks its taken and fall-through edges reach.
        jcc: Vec<Option<(Option<usize>, Option<usize>)>>,
        /// For a block that ends in an indirect `jmp` without a jump table: why, should its target
        /// prove not to be a callee (a tail call) either.
        exits: Vec<Option<String>>,
    }

    impl Cfg {
        #[inline]
        fn block(&self, i: usize) -> &[(usize, Decoded)] {
            let (s, e) = self.block_spans[i];
            &self.insns[s as usize..e as usize]
        }

        #[inline]
        fn succs(&self, i: usize) -> &[usize] {
            let (s, e) = self.succ_spans[i];
            &self.succ_buf[s as usize..e as usize]
        }

        #[inline]
        fn block_relocs<'a>(&self, ctx: Ctx<'a>, i: usize) -> &'a [Reloc] {
            let (s, e) = self.reloc_spans[i];
            &ctx.relocs[s as usize..e as usize]
        }

        #[cfg(any(test, feature = "validator-mutants"))]
        fn build(ctx: Ctx, findings: &mut Vec<Finding>) -> Cfg {
            let mut cfg = Cfg::default();
            let mut scratch = DecodeScratch::default();
            cfg.build_into(ctx, findings, &mut scratch);
            cfg
        }

        /// Layers 1–2: recover the machine basic blocks in a single decode pass straight into
        /// `self.insns`, slice contiguous decoded runs in place with zero copying (`#3478`), emit
        /// layer-1 findings, and collect flat CSR successors (including indirect-`jmp` jump
        /// tables), reusing `self` and `scratch` allocations across functions (`#3475`).
        fn build_into(
            &mut self,
            ctx: Ctx,
            findings: &mut Vec<Finding>,
            scratch: &mut DecodeScratch,
        ) {
            let bytes = ctx.bytes;
            recover_leaders_and_decode_into(ctx, &mut self.leaders, &mut self.insns, scratch);
            let nb = self.leaders.len();
            let limit_of = |i: usize| self.leaders.get(i + 1).copied().unwrap_or(bytes.len());
            self.block_spans.clear();
            self.block_spans.reserve(nb);
            self.succ_buf.clear();
            self.succ_buf.reserve(nb.saturating_mul(2));
            self.succ_spans.clear();
            self.succ_spans.reserve(nb);
            self.reloc_spans.clear();
            self.reloc_spans.reserve(nb);
            self.jcc.clear();
            self.jcc.resize(nb, None);
            self.exits.clear();
            self.exits.resize(nb, None);
            let mut run_i = 0usize;
            let mut run_cur = scratch.runs.first().map_or(0, |&(_, s, _)| s as usize);
            let mut ri = 0usize;
            let nrel = ctx.relocs.len();
            for i in 0..nb {
                let start_off = self.leaders[i];
                let limit = limit_of(i);
                // Advance `(run_i, run_cur)` to the first cached run that may contain `start_off`.
                while run_i < scratch.runs.len() {
                    let (_, s, e) = scratch.runs[run_i];
                    let (s, e) = (s as usize, e as usize);
                    if run_cur < s {
                        run_cur = s;
                    }
                    if run_cur >= e || self.insns[e - 1].0 < start_off {
                        run_i += 1;
                        if run_i < scratch.runs.len() {
                            run_cur = scratch.runs[run_i].1 as usize;
                        }
                        continue;
                    }
                    while run_cur < e && self.insns[run_cur].0 < start_off {
                        run_cur += 1;
                    }
                    break;
                }
                // Zero-copy fast path: validate the contiguous run slice in `self.insns` directly.
                let mut fast_res = None;
                if run_i < scratch.runs.len() {
                    let run_end = scratch.runs[run_i].2 as usize;
                    if run_cur < run_end && self.insns[run_cur].0 == start_off {
                        let span_start = run_cur;
                        let saved_findings = findings.len();
                        let mut cur = run_cur;
                        let mut pos = start_off;
                        let mut done: Option<[Option<usize>; 2]> = None;
                        while cur < run_end && pos < limit {
                            let (ipos, d) = self.insns[cur];
                            if ipos != pos {
                                break;
                            }
                            match d.kind {
                                Kind::Forbidden(name) => findings.push(Finding {
                                    at: pos,
                                    why: format!("forbidden instruction: {name}"),
                                }),
                                Kind::DirectJmp { target } | Kind::DirectJcc { target, .. }
                                    if target >= bytes.len() && !tail_call(&d, pos, ctx) =>
                                {
                                    findings.push(Finding {
                                        at: pos,
                                        why: format!(
                                            "direct branch to +0x{target:x} is outside the code"
                                        ),
                                    });
                                }
                                _ => {}
                            }
                            let next = pos + d.len;
                            if next > limit {
                                findings.push(Finding {
                                    at: pos,
                                    why: format!(
                                        "instruction overruns its block (ends +0x{next:x} > +0x{limit:x})"
                                    ),
                                });
                                done = Some([None, None]);
                                break;
                            }
                            cur += 1;
                            match d.kind {
                                Kind::DirectJmp { .. } if tail_call(&d, pos, ctx) => {
                                    done = Some([None, None]);
                                    break;
                                }
                                Kind::DirectJmp { target } => {
                                    done = Some([Some(target), None]);
                                    break;
                                }
                                Kind::DirectJcc { target, .. } => {
                                    if next >= bytes.len() {
                                        findings.push(Finding {
                                            at: pos,
                                            why: "control falls off the end of the function".into(),
                                        });
                                    }
                                    done = Some([Some(target), Some(next)]);
                                    break;
                                }
                                Kind::Ret | Kind::Ud2 | Kind::IndirectJmp => {
                                    done = Some([None, None]);
                                    break;
                                }
                                _ => {}
                            }
                            pos = next;
                        }
                        if let Some(direct) = done {
                            run_cur = cur;
                            fast_res = Some(((span_start as u32, cur as u32), direct));
                        } else if pos == limit {
                            if limit >= bytes.len() {
                                let at = if cur > span_start {
                                    self.insns[cur - 1].0
                                } else {
                                    start_off
                                };
                                findings.push(Finding {
                                    at,
                                    why: "control falls off the end of the function".into(),
                                });
                            }
                            run_cur = cur;
                            fast_res = Some(((span_start as u32, cur as u32), [Some(limit), None]));
                        } else {
                            findings.truncate(saved_findings);
                        }
                    }
                }
                let ((insn_start, insn_end), direct) = match fast_res {
                    Some(r) => r,
                    None => {
                        scratch.blk_buf.clear();
                        let direct = decode_block_into(
                            ctx,
                            start_off,
                            limit,
                            &self.insns,
                            &scratch.runs,
                            &mut run_i,
                            &mut run_cur,
                            &mut scratch.blk_buf,
                            findings,
                        );
                        let s = self.insns.len() as u32;
                        self.insns.extend_from_slice(&scratch.blk_buf);
                        let e = self.insns.len() as u32;
                        ((s, e), direct)
                    }
                };
                self.block_spans.push((insn_start, insn_end));
                let blk = &self.insns[insn_start as usize..insn_end as usize];
                let blk_end_off = blk.last().map_or(start_off, |&(p, d)| p + d.len);
                // Pre-slice `ctx.relocs` overlapping `[start_off, blk_end_off)`.
                while ri < nrel && (ctx.relocs[ri].at as usize).saturating_add(8) <= start_off {
                    ri += 1;
                }
                let mut re = ri;
                while re < nrel && (ctx.relocs[re].at as usize) < blk_end_off {
                    re += 1;
                }
                self.reloc_spans.push((ri as u32, re as u32));

                let next_leader = self.leaders.get(i + 1).copied();
                let lookup_leader = |off: usize| -> Option<usize> {
                    if next_leader == Some(off) {
                        Some(i + 1)
                    } else {
                        self.leaders.binary_search(&off).ok()
                    }
                };
                let succ_start = self.succ_buf.len() as u32;
                if let Some(&(pos, d)) = blk.last() {
                    if let Kind::DirectJcc { target, .. } = d.kind {
                        let t_idx = lookup_leader(target);
                        let f_idx = lookup_leader(pos + d.len);
                        self.jcc[i] = Some((t_idx, f_idx));
                        if let Some(ti) = t_idx {
                            self.succ_buf.push(ti);
                        }
                        if let Some(fi) = f_idx {
                            if t_idx != Some(fi) {
                                self.succ_buf.push(fi);
                            }
                        }
                    } else {
                        for s in direct.into_iter().flatten() {
                            if let Some(si) = lookup_leader(s) {
                                if !self.succ_buf[succ_start as usize..].contains(&si) {
                                    self.succ_buf.push(si);
                                }
                            }
                        }
                    }
                }
                if let Some(&(at, _)) = blk.last().filter(|(_, d)| d.kind == Kind::IndirectJmp) {
                    match table_targets(blk, ctx, &mut scratch.transfer) {
                        Ok(targets) => {
                            for t in targets {
                                match self.leaders.binary_search(&t) {
                                    Ok(si)
                                        if !self.succ_buf[succ_start as usize..].contains(&si) =>
                                    {
                                        self.succ_buf.push(si);
                                    }
                                    Ok(_) => {}
                                    Err(_) => findings.push(Finding {
                                        at,
                                        why: format!(
                                            "jump-table target +0x{t:x} is not a block start"
                                        ),
                                    }),
                                }
                            }
                        }
                        Err(why) => self.exits[i] = Some(why),
                    }
                }
                self.succ_spans
                    .push((succ_start, self.succ_buf.len() as u32));
            }
            classify_relocs(
                ctx,
                &self.insns,
                &self.block_spans,
                findings,
                &mut scratch.claimed,
            );
        }

        /// The state block `i`'s out-states `out` give the edge to block `j`, or `None` for an edge
        /// the branch never takes — zero-copy borrowed view (`Edge::View`) or stack-only `Edge::Merged`.
        #[inline]
        fn edge_view<'a>(&self, out: OutView<'a>, i: usize, j: usize) -> Option<Edge<'a>> {
            match self.jcc[i] {
                Some((Some(t), f)) if t == j && f == Some(j) => {
                    match (
                        out.meta.decided != Some(false),
                        out.meta.decided != Some(true),
                    ) {
                        (true, true) => {
                            if out.meta.has_taken_override {
                                let mut regs = out.fall.regs;
                                for (r, &o) in regs.iter_mut().zip(out.taken_regs.iter()) {
                                    *r = r.meet(o);
                                }
                                Some(Edge::Merged {
                                    regs: Box::new(regs),
                                    checked: out.fall.checked && out.meta.taken_checked,
                                    base: out.fall,
                                })
                            } else {
                                Some(Edge::View(out.fall_view()))
                            }
                        }
                        (true, false) => Some(Edge::View(out.taken_view())),
                        (false, true) => Some(Edge::View(out.fall_view())),
                        (false, false) => None,
                    }
                }
                Some((Some(t), _)) if t == j => {
                    (out.meta.decided != Some(false)).then(|| Edge::View(out.taken_view()))
                }
                _ => (out.meta.decided != Some(true)).then(|| Edge::View(out.fall_view())),
            }
        }

        /// Convenience wrapper over [`Self::edge_view`] for owned [`Out`] (used by `propose`).
        #[inline]
        fn edge<'a>(&self, out: &'a Out, i: usize, j: usize) -> Option<Edge<'a>> {
            self.edge_view(out.as_view(), i, j)
        }
    }

    /// Layer 1's relocation rule (#2603): every relocation must sit on an operand field the validator
    /// recognizes — a call's or tail call's `rel32`, or a `movabs`'s `imm64` — of an instruction it
    /// decodes, and name a callee the module allows. A `call rel32` must carry one: without it, the
    /// call lands at an offset of the code's own choosing.
    ///
    /// Runs in linear time `O(|insns| + |relocs|)` via a monotonic cursor over sorted `ctx.relocs`
    /// (falling back to `partition_point` only if `insns` ever moves backwards).
    fn classify_relocs(
        ctx: Ctx,
        insns: &[(usize, Decoded)],
        block_spans: &[(u32, u32)],
        findings: &mut Vec<Finding>,
        claimed: &mut Vec<bool>,
    ) {
        let relocs = ctx.relocs;
        let nrel = relocs.len();
        if nrel == 0 {
            for &(s, e) in block_spans {
                for &(pos, d) in &insns[s as usize..e as usize] {
                    if d.kind == Kind::DirectCall {
                        findings.push(Finding {
                            at: pos,
                            why: "direct call without a relocation".into(),
                        });
                    }
                }
            }
            return;
        }
        claimed.clear();
        claimed.resize(nrel, false);
        let mut cursor = 0usize;
        let mut prev_pos = 0usize;
        for &(s, e) in block_spans {
            for &(pos, d) in &insns[s as usize..e as usize] {
                let end = pos + d.len;
                if pos < prev_pos {
                    cursor = relocs.partition_point(|r| (r.at as usize).saturating_add(8) <= pos);
                } else {
                    while cursor < nrel && (relocs[cursor].at as usize).saturating_add(8) <= pos {
                        cursor += 1;
                    }
                }
                prev_pos = pos;
                let has_overlap = cursor < nrel && (relocs[cursor].at as usize) < end;
                if !has_overlap {
                    if d.kind == Kind::DirectCall {
                        findings.push(Finding {
                            at: pos,
                            why: "direct call without a relocation".into(),
                        });
                    }
                    continue;
                }
                let field = ctx.field_reloc(pos, &d).map(|r| r.at);
                for (off, r) in relocs[cursor..].iter().enumerate() {
                    let start = r.at as usize;
                    if start >= end {
                        break;
                    }
                    if pos >= start + r.len() {
                        continue;
                    }
                    claimed[cursor + off] = true;
                    let why = if field != Some(r.at) {
                        "patches this instruction outside a call target or a movabs immediate"
                    } else if r.callee.is_none() {
                        "names a target the module does not allow code to call"
                    } else {
                        continue;
                    };
                    findings.push(Finding {
                        at: pos,
                        why: format!("relocation at +0x{start:x} {why}"),
                    });
                }
                if d.kind == Kind::DirectCall && field.is_none() {
                    findings.push(Finding {
                        at: pos,
                        why: "direct call without a relocation".into(),
                    });
                }
            }
        }
        for (r, _) in relocs.iter().zip(claimed.iter()).filter(|(_, &c)| !c) {
            findings.push(Finding {
                at: r.at as usize,
                why: format!(
                    "relocation at +0x{:x} patches no instruction the code runs",
                    r.at
                ),
            });
        }
    }

    /// The targets of the indirect `jmp` that ends `insns`: the entries of the jump table its register
    /// was computed from — Cranelift's `JmpTableSeq` (`lea t, [rip + table]; movsxd e, [t + idx*4];
    /// add t, e; jmp t`) behind br_table's index clamp, which the `cmov` rule confines (#2603 hole
    /// 11). Derived in the block alone, from no assumption about its entry, so the targets hold on
    /// every execution that reaches the `jmp`. `Err` says why it is not such a jump.
    fn table_targets(
        insns: &[(usize, Decoded)],
        ctx: Ctx,
        scratch: &mut TransferScratch,
    ) -> Result<Vec<usize>, String> {
        let Some(&(_, d)) = insns.last() else {
            return Err("empty block".into());
        };
        let Some(r) = d.operands.rm_reg else {
            return Err("indirect jmp through memory".into());
        };
        // Seed `rsp` at an arbitrary block-local origin `0` so two reloads of the same spill slot
        // inside the block (e.g. Cranelift reloading a spilled `br_table` index for `cmp` and
        // `cmov`) tie as one value. Any store through an unverified base clears `slots`/`slot_vals`
        // in `slot_effect`, keeping this sound even standalone.
        let mut start = State::top();
        start.regs[reg::RSP as usize] = Fact::Stack(Some(0));
        transfer_block(
            insns, ctx.relocs, &mut start, None, ctx, false, None, false, scratch,
        );
        let Fact::TableTarget { at, n } = start.regs[r as usize & 15] else {
            return Err(format!(
                "indirect jmp through r{r}, which holds no jump-table target"
            ));
        };
        (0..i64::from(n))
            .map(|i| {
                let entry = ctx.constant(i64::from(at) + 4 * i, 4)? as u32 as i32;
                let t = i64::from(at) + i64::from(entry);
                usize::try_from(t).ok().filter(|&t| t < ctx.bytes.len())
            })
            .collect::<Option<Vec<_>>>()
            .ok_or_else(|| "a jump-table entry targets outside the function".into())
    }

    /// The fact `movsxd e, dword [m]` leaves: an entry of the function's own jump table when `m` is
    /// `[t + idx*4]`, `t` a rip-relative address and `idx` bounded, and every entry the index can
    /// select lies in the function's bytes, none of them patched by a relocation.
    fn table_entry(state: &State, m: &Mem, ctx: Ctx) -> Fact {
        let fact = |r: u8| state.regs[r as usize & 15];
        let (Some(b), Some(i)) = (m.base, m.index) else {
            return Fact::Unknown;
        };
        let (Fact::RipRel(at), Some(max)) = (fact(b), max_value(fact(i))) else {
            return Fact::Unknown;
        };
        if m.scale != 4 || m.disp != 0 {
            return Fact::Unknown;
        }
        let entries = max.checked_add(1).and_then(|n| u32::try_from(n).ok());
        let (Some(n), Ok(at)) = (entries, u32::try_from(at)) else {
            return Fact::Unknown;
        };
        let (start, len) = (at as usize, 4 * n as usize);
        let inside = start
            .checked_add(len)
            .is_some_and(|end| end <= ctx.bytes.len());
        if inside && !ctx.patched(start, len) {
            Fact::TableEntry { at, n }
        } else {
            Fact::Unknown
        }
    }

    /// The largest offset from `mem_base` the address `m` can have, when its base (or a scale-1 index)
    /// is `mem_base` or a pointer into the window and the other operand bounds what it adds: a byte
    /// index the D63 `cmov` confined (redirecting to the module's own guard), or a bounded or constant
    /// one. `Ok(None)`: not a window address; `Err`: a window address whose offset isn't bounded. A
    /// module with no window has no window address at all, so one is never taken on the code's word.
    fn window_offset(
        m: &Mem,
        state: &State,
        window: Option<WindowLayout>,
        allow_confined: bool,
    ) -> Result<Option<u64>, String> {
        let fact = |r: Option<u8>| r.map(|x| state.regs[x as usize & 15]);
        let into = |f: Option<Fact>| match f {
            Some(Fact::MemBase) => Some(0),
            Some(Fact::WinPtr(max)) => Some(max),
            _ => None,
        };
        let (base_f, index_f) = (fact(m.base), fact(m.index));
        let (start, other, scale) = match (into(base_f), into(index_f)) {
            (Some(o), _) => (o, index_f, u64::from(m.scale)),
            (None, Some(o)) if m.scale == 1 => (o, base_f, 1),
            _ => return Ok(None),
        };
        let Some(l) = window else {
            return Err("window access in a module with no window".into());
        };
        if !allow_confined && l.min_reserved == 0 {
            return Err(
                "dynamic-bound window access is not confined by DynamicVmCtx D63 sequence".into(),
            );
        }
        // A negative displacement could reach below `mem_base` — the lowering never emits one (guest
        // offsets are non-negative), so it is a violation.
        if m.disp < 0 {
            return Err(format!(
                "window access with a negative displacement -0x{:x}",
                m.disp.unsigned_abs()
            ));
        }
        let added = match other {
            None => 0,
            Some(Fact::Confined { .. }) if !allow_confined => {
                return Err(
                    "dynamic-bound window access is not confined by DynamicVmCtx D63 sequence"
                        .into(),
                );
            }
            // A confined index is a byte offset (scale 1), and the guard it redirects to must be the
            // module's real guard offset (#2603).
            Some(Fact::Confined { .. }) if scale != 1 => {
                return Err(format!(
                    "confined window index with scale {scale} (expected a byte index, scale 1)"
                ));
            }
            Some(Fact::Confined { guard, .. }) if guard != l.guard_offset => {
                return Err(format!(
                    "confined index redirects to +0x{guard:x}, not the module guard offset \
                     +0x{:x}",
                    l.guard_offset
                ));
            }
            Some(f @ (Fact::Confined { .. } | Fact::Bounded(_) | Fact::Const(_))) => {
                let Some(max) = max_value(f) else {
                    return Err("window access through a negative constant index".into());
                };
                if matches!(f, Fact::Confined { .. }) {
                    max
                } else {
                    max.saturating_mul(scale)
                }
            }
            Some(_) => {
                return Err(if allow_confined {
                    "window access [mem_base + <unconfined index>]: the index is not confined by \
                         the D63 sequence nor proven bounded"
                        .into()
                } else {
                    "dynamic-bound window access is not confined by DynamicVmCtx D63 sequence"
                        .into()
                });
            }
        };
        Ok(Some(
            start.saturating_add(added).saturating_add(m.disp as u64),
        ))
    }

    /// Remaining safe byte margin for a dynamic-bound window address (`BoundMode::DynamicVmCtx`):
    /// `[mem_base + DynConfined(m) + disp]`, `[mem_base + MemGuard + disp]`, or
    /// `[DynWinPtr(rem) + disp]`. `Ok(Some(rem))` guarantees every access of width `<= rem` lands
    /// inside `[mem_base, mem_base + R)` on the in-bounds path AND inside the trailing `PROT_NONE`
    /// guard page on the OOB path. `Ok(None)`: not a dynamic window address.
    fn dyn_window_margin(
        m: &Mem,
        state: &State,
        window: Option<WindowLayout>,
    ) -> Result<Option<u64>, String> {
        let fact = |r: Option<u8>| r.map(|x| state.regs[x as usize & 15]);
        let (base_f, index_f) = (fact(m.base), fact(m.index));
        let guard_cap = crate::mem::trailing_guard() as u64;
        let page = crate::mem::page_size() as u64;
        let reserved_is_guard =
            window.is_some_and(|w| w.min_reserved >= page && w.min_reserved.is_multiple_of(page));
        let norm_guard = |f: Option<Fact>| match f {
            Some(Fact::MemReserved) if reserved_is_guard => Some(Fact::MemGuard),
            other => other,
        };
        let cap = match (norm_guard(base_f), norm_guard(index_f), m.scale) {
            (Some(Fact::DynWinPtr(rem)), None, _) => rem,
            (Some(Fact::MemBase), Some(Fact::DynConfined { margin, .. }), 1)
            | (Some(Fact::DynConfined { margin, .. }), Some(Fact::MemBase), 1) => {
                margin.min(guard_cap)
            }
            (Some(Fact::MemBase), Some(Fact::MemGuard), 1)
            | (Some(Fact::MemGuard), Some(Fact::MemBase), 1) => guard_cap,
            (Some(Fact::DynWinPtr(_)), Some(_), _)
            | (_, Some(Fact::DynWinPtr(_)), _)
            | (Some(Fact::MemBase), Some(Fact::DynConfined { .. } | Fact::MemGuard), _)
            | (Some(Fact::DynConfined { .. } | Fact::MemGuard), Some(Fact::MemBase), _) => {
                return Err("dynamic window access with unsupported index or scale".into());
            }
            _ => return Ok(None),
        };
        if window.is_none() {
            return Err("window access in a module with no window".into());
        }
        if m.disp < 0 {
            return Err(format!(
                "window access with a negative displacement -0x{:x}",
                m.disp.unsigned_abs()
            ));
        }
        let Some(rem) = cap.checked_sub(m.disp as u64) else {
            return Err(format!(
                "dynamic window displacement +0x{:x} exceeds proven margin 0x{cap:x}",
                m.disp
            ));
        };
        Ok(Some(rem))
    }

    /// Validate one emitted function's `bytes` against its relocations and what is known of its
    /// entry, returning every policy finding. Pure, so tests assert on the findings
    /// directly. Nothing Cranelift says about the code is an input (#2603 D3).
    ///
    /// Three layers (#2481 slice 1 + #2535):
    /// 1. **Decode + allowlist**, per machine basic block, flagging any instruction outside the
    ///    allowlist, any undecodable encoding, any block overrun, any direct branch out of code, and
    ///    control falling off the end. The bytes between a non-fall-through terminator and the next
    ///    block are a constant island or jump table Cranelift placed there (data, not code), so the
    ///    walk stops at the terminator.
    /// 2. **CFG recovery** ([`recover_leaders`]): the machine basic blocks are recovered by decoding
    ///    forward from the entry, every direct-branch target, and every jump-table target, which
    ///    [`table_targets`] reads from the table the bytes compute the `jmp`'s target from.
    /// 3. **Memory-access confinement** (#2535): an abstract interpretation over the recovered CFG
    ///    tracks which register holds `mem_base` and which holds a D63-confined index across blocks
    ///    and loops, then checks every memory access goes to a known region (the window through a
    ///    confined/bounded index, the stack, vmctx, the fn-table, or rip-relative rodata).
    ///
    /// Reusable per-worker scratch buffers for [`check_with_options`] (`#3475`).
    pub(crate) struct CheckScratch {
        sorted_relocs: Vec<Reloc>,
        decode: DecodeScratch,
        cfg: Cfg,
        rpo: RpoInfo,
        single_idx: Vec<u32>,
        state_pool: StatePool,
        cur_state: State,
        witness_has_ties: Vec<bool>,
        witness_store: WitnessStore,
        reentry: Vec<Slot>,
        transfer: TransferScratch,
    }

    impl Default for CheckScratch {
        fn default() -> Self {
            Self {
                sorted_relocs: Vec::new(),
                decode: DecodeScratch::default(),
                cfg: Cfg::default(),
                rpo: RpoInfo::default(),
                single_idx: Vec::new(),
                state_pool: StatePool::default(),
                cur_state: State::top(),
                witness_has_ties: Vec::new(),
                witness_store: WitnessStore::default(),
                reentry: Vec::new(),
                transfer: TransferScratch::default(),
            }
        }
    }

    /// Precomputed reverse postorder, loop-header marks, reachable predecessor counts, and
    /// witness-block classification for one function's [`Cfg`] (`#3475`). Built once and shared
    /// between [`propose`] and [`verify_rpo`].
    #[derive(Default)]
    struct RpoInfo {
        order: super::common::RpoOrder,
        pred_count: Vec<u32>,
        single_forward: Vec<bool>,
        witness_blocks: Vec<usize>,
        witness_idx: Vec<u32>,
    }

    impl RpoInfo {
        fn build(&mut self, cfg: &Cfg) {
            let nb = cfg.leaders.len();
            self.order.compute_into(nb, |u| cfg.succs(u));
            // Count predecessors over REACHABLE blocks only so unreachable dead code never
            // inflates `pred_count` or requires witness entries.
            self.pred_count.clear();
            self.pred_count.resize(nb, 0);
            self.single_forward.clear();
            self.single_forward.resize(nb, false);
            for (ru, &u) in self.order.rpo_to_blk.iter().enumerate() {
                for &v in cfg.succs(u) {
                    let c = self.pred_count[v];
                    self.pred_count[v] = c + 1;
                    self.single_forward[v] = c == 0 && ru < self.order.rpo[v];
                }
            }
            self.witness_blocks.clear();
            self.witness_idx.clear();
            self.witness_idx.resize(nb, u32::MAX);
            for &b in &self.order.rpo_to_blk {
                let auto_entry = b == 0 && self.pred_count[0] == 0;
                let auto_single = b != 0 && self.pred_count[b] == 1 && self.single_forward[b];
                if !auto_entry && !auto_single {
                    self.witness_idx[b] = self.witness_blocks.len() as u32;
                    self.witness_blocks.push(b);
                }
            }
        }
    }

    // --- Compact untrusted proof-carrying witness codec (#3475) ---

    const WITNESS_VERSION: u8 = 1;

    #[inline]
    fn put_var_u64(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push((v as u8) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }

    #[inline]
    fn put_var_i64(out: &mut Vec<u8>, v: i64) {
        let zz = ((v << 1) ^ (v >> 63)) as u64;
        put_var_u64(out, zz);
    }

    struct WitnessReader<'a> {
        buf: &'a [u8],
        pos: usize,
    }

    impl<'a> WitnessReader<'a> {
        #[inline]
        fn remaining(&self) -> usize {
            self.buf.len().saturating_sub(self.pos)
        }
        #[inline]
        fn u8(&mut self) -> Option<u8> {
            let b = *self.buf.get(self.pos)?;
            self.pos += 1;
            Some(b)
        }
        #[inline]
        fn u16_le(&mut self) -> Option<u16> {
            let s = self.buf.get(self.pos..self.pos + 2)?;
            self.pos += 2;
            Some(u16::from_le_bytes([s[0], s[1]]))
        }
        #[inline]
        fn var_u64(&mut self) -> Option<u64> {
            let mut val = 0u64;
            let mut shift = 0u32;
            for _ in 0..10 {
                let b = self.u8()?;
                if shift == 63 && b > 1 {
                    return None;
                }
                val |= u64::from(b & 0x7f) << shift;
                if b & 0x80 == 0 {
                    return Some(val);
                }
                shift += 7;
            }
            None
        }
        #[inline]
        fn var_u32(&mut self) -> Option<u32> {
            u32::try_from(self.var_u64()?).ok()
        }
        #[inline]
        fn var_i64(&mut self) -> Option<i64> {
            let zz = self.var_u64()?;
            Some(((zz >> 1) as i64) ^ (-((zz & 1) as i64)))
        }
    }

    fn encode_cell(c: Cell) -> u8 {
        match c {
            Cell::Fuel => 0,
            Cell::Epoch => 1,
            Cell::SigArmed => 2,
            Cell::End => 3,
            Cell::Poll => 4,
            Cell::KernelFuel => 5,
            Cell::CarrierTls => 6,
        }
    }

    fn decode_cell(tag: u8) -> Option<Cell> {
        Some(match tag {
            0 => Cell::Fuel,
            1 => Cell::Epoch,
            2 => Cell::SigArmed,
            3 => Cell::End,
            4 => Cell::Poll,
            5 => Cell::KernelFuel,
            6 => Cell::CarrierTls,
            _ => return None,
        })
    }

    /// Encode one [`Fact`]. Returns `false` if the fact carries a host-side `&'static` reference
    /// (`Fact::FnAddr`), signaling the caller to omit the witness and fall back to `propose`.
    fn encode_fact(out: &mut Vec<u8>, f: Fact) -> bool {
        match f {
            Fact::Unknown => out.push(0),
            Fact::MemBase => out.push(1),
            Fact::FnTableBase => out.push(2),
            Fact::Vmctx => out.push(3),
            Fact::StackLimit => out.push(4),
            Fact::Const(c) => {
                out.push(5);
                put_var_i64(out, c);
            }
            Fact::Confined { bound, guard } => {
                out.push(6);
                put_var_u64(out, bound);
                put_var_u64(out, guard);
            }
            Fact::Bounded(b) => {
                out.push(7);
                put_var_u64(out, b);
            }
            Fact::Stack(None) => out.push(8),
            Fact::Stack(Some(off)) => {
                out.push(9);
                put_var_i64(out, off);
            }
            Fact::RipRel(off) => {
                out.push(10);
                put_var_i64(out, off);
            }
            Fact::TableEntry { at, n } => {
                out.push(11);
                put_var_u64(out, u64::from(at));
                put_var_u64(out, u64::from(n));
            }
            Fact::TableTarget { at, n } => {
                out.push(12);
                put_var_u64(out, u64::from(at));
                put_var_u64(out, u64::from(n));
            }
            Fact::FnAddr(_) => return false,
            Fact::Record(None) => out.push(13),
            Fact::Record(Some(ty)) => {
                out.push(14);
                put_var_u64(out, u64::from(ty));
            }
            Fact::FnPtr(ty) => {
                out.push(15);
                put_var_u64(out, u64::from(ty));
            }
            Fact::Cell(c) => {
                out.push(16);
                out.push(encode_cell(c));
            }
            Fact::PageTable => out.push(17),
            Fact::WinPtr(m) => {
                out.push(18);
                put_var_u64(out, m);
            }
            Fact::PagePtr(m) => {
                out.push(19);
                put_var_u64(out, m);
            }
            Fact::Saved(r) => {
                out.push(20);
                out.push(r);
            }
            Fact::LowByte(b) => {
                out.push(21);
                put_var_u64(out, u64::from(b));
            }
            Fact::Low32(b) => {
                out.push(22);
                put_var_u64(out, u64::from(b));
            }
            Fact::ReturnArea(n) => {
                out.push(23);
                put_var_u64(out, u64::from(n));
            }
            Fact::JmpBuf => out.push(24),
            Fact::RetAddr => out.push(25),
            Fact::MemReserved => out.push(26),
            Fact::MemGuard => out.push(27),
            Fact::DynLimit(sub) => {
                out.push(28);
                put_var_u64(out, sub);
            }
            Fact::DynConfined {
                margin,
                bound: None,
            } => {
                out.push(29);
                put_var_u64(out, margin);
            }
            Fact::DynConfined {
                margin,
                bound: Some(b),
            } => {
                out.push(30);
                put_var_u64(out, margin);
                put_var_u64(out, b);
            }
            Fact::DynWinPtr(m) => {
                out.push(31);
                put_var_u64(out, m);
            }
            Fact::FnTableMask => out.push(32),
            Fact::FnTableIdx => out.push(33),
            Fact::FnTableOff => out.push(34),
            Fact::FnTableSlot => out.push(35),
            Fact::Got => out.push(36),
        }
        true
    }

    fn decode_fact(r: &mut WitnessReader<'_>) -> Option<Fact> {
        Some(match r.u8()? {
            0 => Fact::Unknown,
            1 => Fact::MemBase,
            2 => Fact::FnTableBase,
            3 => Fact::Vmctx,
            4 => Fact::StackLimit,
            5 => Fact::Const(r.var_i64()?),
            6 => Fact::Confined {
                bound: r.var_u64()?,
                guard: r.var_u64()?,
            },
            7 => Fact::Bounded(r.var_u64()?),
            8 => Fact::Stack(None),
            9 => Fact::Stack(Some(r.var_i64()?)),
            10 => Fact::RipRel(r.var_i64()?),
            11 => Fact::TableEntry {
                at: r.var_u32()?,
                n: r.var_u32()?,
            },
            12 => Fact::TableTarget {
                at: r.var_u32()?,
                n: r.var_u32()?,
            },
            13 => Fact::Record(None),
            14 => Fact::Record(Some(r.var_u32()?)),
            15 => Fact::FnPtr(r.var_u32()?),
            16 => Fact::Cell(decode_cell(r.u8()?)?),
            17 => Fact::PageTable,
            18 => Fact::WinPtr(r.var_u64()?),
            19 => Fact::PagePtr(r.var_u64()?),
            20 => {
                let reg = r.u8()?;
                if reg >= 16 {
                    return None;
                }
                Fact::Saved(reg)
            }
            21 => Fact::LowByte(u16::try_from(r.var_u64()?).ok()?),
            22 => Fact::Low32(r.var_u32()?),
            23 => Fact::ReturnArea(r.var_u32()?),
            24 => Fact::JmpBuf,
            25 => Fact::RetAddr,
            26 => Fact::MemReserved,
            27 => Fact::MemGuard,
            28 => Fact::DynLimit(r.var_u64()?),
            29 => Fact::DynConfined {
                margin: r.var_u64()?,
                bound: None,
            },
            30 => Fact::DynConfined {
                margin: r.var_u64()?,
                bound: Some(r.var_u64()?),
            },
            31 => Fact::DynWinPtr(r.var_u64()?),
            32 => Fact::FnTableMask,
            33 => Fact::FnTableIdx,
            34 => Fact::FnTableOff,
            35 => Fact::FnTableSlot,
            36 => Fact::Got,
            _ => return None,
        })
    }

    fn encode_atom(out: &mut Vec<u8>, a: Atom) {
        match a {
            Atom::Slot(off) => {
                out.push(0);
                put_var_i64(out, i64::from(off));
            }
            Atom::Reg(reg) => {
                out.push(1);
                out.push(reg);
            }
        }
    }

    fn decode_atom(r: &mut WitnessReader<'_>) -> Option<Atom> {
        match r.u8()? {
            0 => Some(Atom::Slot(i16::try_from(r.var_i64()?).ok()?)),
            1 => {
                let reg = r.u8()?;
                (reg < 16).then_some(Atom::Reg(reg))
            }
            _ => None,
        }
    }

    fn encode_copy_of(out: &mut Vec<u8>, c: CopyOf) {
        match c {
            CopyOf::Slot(off, disp) => {
                out.push(0);
                put_var_i64(out, i64::from(off));
                put_var_i64(out, i64::from(disp));
            }
            CopyOf::Reg(base, disp) => {
                out.push(1);
                out.push(base);
                put_var_i64(out, i64::from(disp));
            }
            CopyOf::Lin {
                base,
                index,
                scale,
                disp,
            } => {
                out.push(if base.is_some() { 3 } else { 2 });
                if let Some(b) = base {
                    encode_atom(out, b);
                }
                encode_atom(out, index);
                out.push(scale);
                put_var_i64(out, i64::from(disp));
            }
        }
    }

    fn decode_copy_of(r: &mut WitnessReader<'_>, reg_limit: Option<usize>) -> Option<CopyOf> {
        match r.u8()? {
            0 => Some(CopyOf::Slot(
                i16::try_from(r.var_i64()?).ok()?,
                i32::try_from(r.var_i64()?).ok()?,
            )),
            1 => {
                let base = r.u8()?;
                if base >= 16 || reg_limit.is_some_and(|lim| usize::from(base) >= lim) {
                    return None;
                }
                Some(CopyOf::Reg(base, i32::try_from(r.var_i64()?).ok()?))
            }
            t @ (2 | 3) => {
                let base = if t == 3 { Some(decode_atom(r)?) } else { None };
                let index = decode_atom(r)?;
                let scale = r.u8()?;
                if !matches!(scale, 1 | 2 | 4 | 8) {
                    return None;
                }
                let disp = i32::try_from(r.var_i64()?).ok()?;
                Some(CopyOf::Lin {
                    base,
                    index,
                    scale,
                    disp,
                })
            }
            _ => None,
        }
    }

    /// Serialize the untrusted witness states (join / loop-header blocks only) and `_setjmp`
    /// `reentry` slots into a compact byte vector. Deduplicates identical consecutive states,
    /// register arrays, and spill-slot lists (common across basic blocks of one function) to keep
    /// `CodeDir` v5 witnesses small. Returns an empty `Vec` if no witness is needed (straight-line /
    /// tree functions without `_setjmp`) or if any state holds a non-serializable `Fact::FnAddr`.
    fn encode_witness_store(store: &WitnessStore, reentry: &[Slot]) -> Vec<u8> {
        let nb = store.len();
        if nb == 0 && reentry.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(nb.saturating_mul(16).saturating_add(8));
        out.push(WITNESS_VERSION);
        put_var_u64(&mut out, nb as u64);
        put_var_u64(&mut out, reentry.len() as u64);
        for s in reentry {
            put_var_i64(&mut out, s.off);
            if !encode_fact(&mut out, s.fact) {
                return Vec::new();
            }
        }
        let mut prev: Option<&State> = None;
        for wi in 0..nb {
            let Some(s) = store.get(wi) else {
                out.push(0);
                continue;
            };
            if prev.is_some_and(|p| p == s) {
                out.push(2); // SAME_AS_PREV
                continue;
            }
            let reuse_slots = prev.is_some_and(|p| p.slots == s.slots);
            let reuse_regs = prev.is_some_and(|p| p.regs == s.regs);
            let has_copies = s.copies_mask != 0;
            let has_slot_copies = !s.slot_copies.is_empty();
            let has_slot_lin = !s.slot_lin.is_empty();
            let tag = 1u8
                | (u8::from(s.checked) << 1)
                | (u8::from(has_copies) << 2)
                | (u8::from(has_slot_copies) << 3)
                | (u8::from(has_slot_lin) << 4)
                | (u8::from(reuse_slots) << 5)
                | (u8::from(reuse_regs) << 6);
            out.push(tag);
            if !reuse_regs {
                let mut regs_mask = 0u16;
                for (r, &f) in s.regs.iter().enumerate() {
                    if f != Fact::Unknown {
                        regs_mask |= 1u16 << r;
                    }
                }
                out.extend(regs_mask.to_le_bytes());
                for (r, &f) in s.regs.iter().enumerate() {
                    if (regs_mask & (1u16 << r)) != 0 && !encode_fact(&mut out, f) {
                        return Vec::new();
                    }
                }
            }
            if !reuse_slots {
                put_var_u64(&mut out, s.slots.len() as u64);
                for slot in &s.slots {
                    put_var_i64(&mut out, slot.off);
                    if !encode_fact(&mut out, slot.fact) {
                        return Vec::new();
                    }
                }
            }
            if has_copies {
                out.extend(s.copies_mask.to_le_bytes());
                for c in s.copies.iter().flatten() {
                    encode_copy_of(&mut out, *c);
                }
            }
            if has_slot_copies {
                put_var_u64(&mut out, s.slot_copies.len() as u64);
                for &(dst, src, disp) in &s.slot_copies {
                    put_var_i64(&mut out, i64::from(dst));
                    put_var_i64(&mut out, i64::from(src));
                    put_var_i64(&mut out, i64::from(disp));
                }
            }
            if has_slot_lin {
                put_var_u64(&mut out, s.slot_lin.len() as u64);
                for &(dst, tie) in &s.slot_lin {
                    put_var_i64(&mut out, i64::from(dst));
                    encode_copy_of(&mut out, tie);
                }
            }
            prev = Some(s);
        }
        out
    }

    #[cfg(test)]
    fn encode_witness(witness_states: &[Option<State>], reentry: &[Slot]) -> Vec<u8> {
        let mut store = WitnessStore::default();
        store.populate_from_slice(witness_states);
        encode_witness_store(&store, reentry)
    }

    /// Decode an untrusted witness into reusable `out_store` and `out_reentry`, checking structural
    /// invariants (exact block count, strictly sorted non-`Unknown` slots, bounded allocations,
    /// valid registers/scales, exact EOF). Returns `false` on any malformed byte.
    fn decode_witness(
        bytes: &[u8],
        expected_blocks: usize,
        allow_reentry: bool,
        out_store: &mut WitnessStore,
        out_reentry: &mut Vec<Slot>,
    ) -> bool {
        out_store.clear();
        out_reentry.clear();
        let mut r = WitnessReader { buf: bytes, pos: 0 };
        if r.u8() != Some(WITNESS_VERSION) {
            return false;
        }
        let Some(nb) = r.var_u32() else {
            return false;
        };
        if nb as usize != expected_blocks {
            return false;
        }
        let Some(nre) = r.var_u32() else {
            return false;
        };
        if !allow_reentry && nre != 0 {
            return false;
        }
        let nre = nre as usize;
        if nre > r.remaining() {
            return false;
        }
        out_reentry.reserve(nre);
        for _ in 0..nre {
            let (Some(off), Some(fact)) = (r.var_i64(), decode_fact(&mut r)) else {
                return false;
            };
            if fact == Fact::Unknown {
                return false;
            }
            out_reentry.push(Slot { off, fact });
        }
        out_store.slots.reserve(expected_blocks);
        let mut last_pool_idx: Option<u32> = None;
        for _ in 0..expected_blocks {
            let Some(tag) = r.u8() else {
                return false;
            };
            if tag == 0 {
                out_store.push_none();
                continue;
            }
            if tag == 2 {
                let Some(prev_idx) = last_pool_idx else {
                    return false;
                };
                // Alias the previous immutable pool slot with zero cloning or heap allocation.
                out_store.push_idx(prev_idx);
                continue;
            }
            if (tag & 1) == 0 || (tag & 0x80) != 0 {
                return false;
            }
            let checked = (tag & 2) != 0;
            let has_copies = (tag & 4) != 0;
            let has_slot_copies = (tag & 8) != 0;
            let has_slot_lin = (tag & 16) != 0;
            let reuse_slots = (tag & 32) != 0;
            let reuse_regs = (tag & 64) != 0;
            if (reuse_regs || reuse_slots) && last_pool_idx.is_none() {
                return false;
            }
            let new_idx = out_store.used;
            out_store.used += 1;
            if new_idx == out_store.pool.len() {
                out_store.pool.push(State::top());
            }
            let (head, tail) = out_store.pool.split_at_mut(new_idx);
            let dst = &mut tail[0];
            dst.checked = checked;
            if reuse_regs {
                let prev = &head[last_pool_idx.unwrap() as usize];
                dst.regs = prev.regs;
            } else {
                let Some(regs_mask) = r.u16_le() else {
                    return false;
                };
                dst.regs = [Fact::Unknown; 16];
                let mut m = regs_mask;
                while m != 0 {
                    let reg = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let Some(f) = decode_fact(&mut r) else {
                        return false;
                    };
                    dst.regs[reg] = f;
                }
            }
            dst.slots.clear();
            if reuse_slots {
                let prev = &head[last_pool_idx.unwrap() as usize];
                dst.slots.extend_from_slice(&prev.slots);
            } else {
                let Some(nslots) = r.var_u32() else {
                    return false;
                };
                let nslots = nslots as usize;
                if nslots > r.remaining() {
                    return false;
                }
                dst.slots.reserve(nslots);
                let mut prev_off: Option<i64> = None;
                for _ in 0..nslots {
                    let (Some(off), Some(fact)) = (r.var_i64(), decode_fact(&mut r)) else {
                        return false;
                    };
                    if fact == Fact::Unknown || prev_off.is_some_and(|p| off <= p) {
                        return false;
                    }
                    prev_off = Some(off);
                    dst.slots.push(Slot { off, fact });
                }
            }
            dst.clear_copies();
            if has_copies {
                let Some(cmask) = r.u16_le() else {
                    return false;
                };
                let mut m = cmask;
                while m != 0 {
                    let reg = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let Some(c) = decode_copy_of(&mut r, Some(reg)) else {
                        return false;
                    };
                    dst.copies[reg] = Some(c);
                    dst.copies_mask |= 1u16 << reg;
                }
            }
            dst.slot_copies.clear();
            if has_slot_copies {
                let Some(nsc) = r.var_u32() else {
                    return false;
                };
                let nsc = nsc as usize;
                if nsc > r.remaining() {
                    return false;
                }
                dst.slot_copies.reserve(nsc);
                let mut prev_dst: Option<i16> = None;
                for _ in 0..nsc {
                    let (Some(d), Some(s), Some(disp)) = (
                        r.var_i64().and_then(|v| i16::try_from(v).ok()),
                        r.var_i64().and_then(|v| i16::try_from(v).ok()),
                        r.var_i64().and_then(|v| i32::try_from(v).ok()),
                    ) else {
                        return false;
                    };
                    if s >= d || prev_dst.is_some_and(|p| d < p) {
                        return false;
                    }
                    prev_dst = Some(d);
                    dst.slot_copies.push((d, s, disp));
                }
            }
            dst.slot_lin.clear();
            if has_slot_lin {
                let Some(nsl) = r.var_u32() else {
                    return false;
                };
                let nsl = nsl as usize;
                if nsl > r.remaining() {
                    return false;
                }
                dst.slot_lin.reserve(nsl);
                for _ in 0..nsl {
                    let (Some(d), Some(tie)) = (
                        r.var_i64().and_then(|v| i16::try_from(v).ok()),
                        decode_copy_of(&mut r, None),
                    ) else {
                        return false;
                    };
                    if !matches!(tie, CopyOf::Lin { .. }) {
                        return false;
                    }
                    dst.slot_lin.push((d, tie));
                }
            }
            let pool_u32 = new_idx as u32;
            last_pool_idx = Some(pool_u32);
            out_store.push_idx(pool_u32);
        }
        r.pos == bytes.len()
    }

    /// Validate one emitted function's `bytes` against its relocations and what is known of its
    /// entry, returning every policy finding. Pure, so tests assert on the findings
    /// directly. Nothing Cranelift says about the code is an input (#2603 D3).
    ///
    /// Three layers (#2481 slice 1 + #2535):
    /// 1. **Decode + allowlist**, per machine basic block, flagging any instruction outside the
    ///    allowlist, any undecodable encoding, any block overrun, any direct branch out of code, and
    ///    control falling off the end. The bytes between a non-fall-through terminator and the next
    ///    block are a constant island or jump table Cranelift placed there (data, not code), so the
    ///    walk stops at the terminator.
    /// 2. **CFG recovery** ([`recover_leaders_and_decode_into`]): the machine basic blocks are
    ///    recovered by decoding forward from the entry, every direct-branch target, and every
    ///    jump-table target, which [`table_targets`] reads from the table the bytes compute the
    ///    `jmp`'s target from.
    /// 3. **Memory-access confinement** (#2535): an abstract interpretation over the recovered CFG
    ///    tracks which register holds `mem_base` and which holds a D63-confined index across blocks
    ///    and loops, then checks every memory access goes to a known region (the window through a
    ///    confined/bounded index, the stack, vmctx, the fn-table, or rip-relative rodata).
    ///
    /// Layer 3 is split so that only a check is trusted (#2603): [`propose`] (or an untrusted
    /// `CodeDir` witness, `#3475`) supplies states for join/loop-header blocks, and [`verify_rpo`]
    /// checks the proposal in one linear RPO pass. A wrong or unconverged guess fails the check;
    /// it never admits code. It needs the guest entry contract, so a trampoline ([`Entry::Host`])
    /// gets layers 1–2 only.
    #[cfg_attr(not(any(test, feature = "validator-mutants")), allow(dead_code))]
    pub(crate) fn check(
        bytes: &[u8],
        relocs: &[Reloc],
        entry: Entry,
        frame: Frame,
    ) -> Vec<Finding> {
        let mut scratch = CheckScratch::default();
        check_with_options(bytes, relocs, entry, frame, None, false, &mut scratch).0
    }

    /// Unified x86-64 validation entry point supporting reusable [`CheckScratch`], optional
    /// untrusted `CodeDir` proof witness verification, and witness generation (`#3475`).
    pub(crate) fn check_with_options(
        bytes: &[u8],
        relocs: &[Reloc],
        entry: Entry,
        frame: Frame,
        witness: Option<&[u8]>,
        produce_witness: bool,
        scratch: &mut CheckScratch,
    ) -> (Vec<Finding>, Vec<u8>) {
        let mut findings = Vec::new();
        if bytes.is_empty() {
            return (findings, Vec::new());
        }
        let guest = match entry {
            Entry::Guest(g) => *g,
            Entry::Host => NO_GUEST,
        };
        let relocs = if relocs.is_sorted_by_key(|r| r.at) {
            relocs
        } else {
            scratch.sorted_relocs.clear();
            scratch.sorted_relocs.extend_from_slice(relocs);
            scratch.sorted_relocs.sort_by_key(|r| r.at);
            &scratch.sorted_relocs
        };
        let ctx = Ctx {
            bytes,
            relocs,
            guest,
            frame,
            reentry: None,
        };
        scratch
            .cfg
            .build_into(ctx, &mut findings, &mut scratch.decode);
        if let Entry::Host = entry {
            // Without layer 3 nothing identifies a tail call's target, so a jump that is no table's
            // is a finding here.
            for (i, why) in scratch.cfg.exits.iter().enumerate() {
                if let (Some(why), Some(&(at, _))) = (why, scratch.cfg.block(i).last()) {
                    findings.push(Finding {
                        at,
                        why: why.clone(),
                    });
                }
            }
            return (findings, Vec::new());
        }
        scratch.rpo.build(&scratch.cfg);
        let has_setjmp = calls_setjmp(ctx);
        // Fast path for straight-line / tree functions (no joins, no loops, no `_setjmp`):
        // every reachable block's state is uniquely determined by `entry_abi` + single-pred
        // forward propagation, so `verify_rpo` validates directly in one pass with zero `propose`
        // and zero witness bytes on disk.
        if scratch.rpo.witness_blocks.is_empty() && !has_setjmp {
            scratch.witness_store.clear();
            verify_rpo(
                &scratch.cfg,
                &scratch.rpo,
                &scratch.witness_store,
                &[],
                ctx,
                &mut findings,
                &mut scratch.single_idx,
                &mut scratch.state_pool,
                &mut scratch.cur_state,
                &mut scratch.witness_has_ties,
                &mut scratch.transfer,
            );
            return (findings, Vec::new());
        }
        // Proof-Carrying `CodeDir` fast path (#3475): feed the untrusted cached witness straight
        // into the trusted `verify_rpo` checker, skipping `propose_reentry` completely. Any
        // decode failure or finding falls back fail-closed to `propose_reentry` + `verify_rpo`.
        let layer1_findings = findings.len();
        if let Some(wbytes) = witness {
            if decode_witness(
                wbytes,
                scratch.rpo.witness_blocks.len(),
                has_setjmp,
                &mut scratch.witness_store,
                &mut scratch.reentry,
            ) {
                verify_rpo(
                    &scratch.cfg,
                    &scratch.rpo,
                    &scratch.witness_store,
                    &scratch.reentry,
                    ctx,
                    &mut findings,
                    &mut scratch.single_idx,
                    &mut scratch.state_pool,
                    &mut scratch.cur_state,
                    &mut scratch.witness_has_ties,
                    &mut scratch.transfer,
                );
                if findings.len() == layer1_findings {
                    return (findings, Vec::new());
                }
                findings.truncate(layer1_findings);
            }
        }
        let (states, reentry) =
            propose_reentry(&scratch.cfg, &scratch.rpo, ctx, &mut scratch.transfer);
        scratch
            .witness_store
            .populate_from_blocks(&scratch.rpo.witness_blocks, &states);
        verify_rpo(
            &scratch.cfg,
            &scratch.rpo,
            &scratch.witness_store,
            &reentry,
            ctx,
            &mut findings,
            &mut scratch.single_idx,
            &mut scratch.state_pool,
            &mut scratch.cur_state,
            &mut scratch.witness_has_ties,
            &mut scratch.transfer,
        );
        let out_witness = if produce_witness && findings.is_empty() {
            encode_witness_store(&scratch.witness_store, &reentry)
        } else {
            Vec::new()
        };
        (findings, out_witness)
    }

    /// Whether the function calls `_setjmp`, which returns twice (#2801).
    fn calls_setjmp(ctx: Ctx) -> bool {
        ctx.relocs
            .iter()
            .any(|r| r.callee.is_some_and(|c| c.ret == Ret::Twice))
    }

    /// [`propose`], and for a function that calls `_setjmp` the slot facts its second return keeps,
    /// [`reentry_facts`] of the frame writes the proposed states imply. The first round keeps every
    /// slot across the call, and each round after it keeps only what the last round's writes imply,
    /// until that holds steady: the facts only fall, so it settles, and from above, so a save the
    /// JIT repeats each time round a loop keeps its fact. The round cap only bounds the cost:
    /// [`verify_rpo`] checks every write against what comes out.
    fn propose_reentry(
        cfg: &Cfg,
        rpo_info: &RpoInfo,
        ctx: Ctx,
        scratch: &mut TransferScratch,
    ) -> (Vec<Option<State>>, Vec<Slot>) {
        let mut states = propose_with_rpo(cfg, rpo_info, ctx, scratch);
        let mut reentry = Vec::new();
        if !calls_setjmp(ctx) {
            return (states, reentry);
        }
        let mut tmp = State::top();
        for round in 0..8 {
            let at = Ctx {
                reentry: (round > 0).then_some(&reentry[..]),
                ..ctx
            };
            if round > 0 {
                states = propose_with_rpo(cfg, rpo_info, at, scratch);
            }
            let mut writes = vec![(
                0,
                FrameWrite::At {
                    lo: 0,
                    hi: 8,
                    fact: Fact::RetAddr,
                },
            )];
            for (i, s) in states.iter().enumerate() {
                if let Some(s) = s {
                    tmp.copy_from(s);
                    transfer_block(
                        cfg.block(i),
                        cfg.block_relocs(at, i),
                        &mut tmp,
                        None,
                        at,
                        false,
                        Some(&mut writes),
                        false,
                        scratch,
                    );
                }
            }
            let next = reentry_facts(&writes.iter().map(|&(_, w)| w).collect::<Vec<_>>());
            if round > 0 && next == reentry {
                break;
            }
            reentry = next;
        }
        (states, reentry)
    }

    #[cfg(test)]
    fn propose(cfg: &Cfg, ctx: Ctx) -> Vec<Option<State>> {
        let mut rpo_info = RpoInfo::default();
        rpo_info.build(cfg);
        let mut scratch = TransferScratch::default();
        propose_with_rpo(cfg, &rpo_info, ctx, &mut scratch)
    }

    /// The untrusted half of layer 3: forward dataflow toward a fixpoint, proposing an in-state for
    /// every block the entry reaches. `in[b]` is the meet of its computed predecessors' out-states
    /// (the entry also meets the contract); `out[b]` is the block's transfer of `in[b]`. Loop headers
    /// widen `Bounded`, so this terminates; in practice the loop-carried facts are invariant and it
    /// settles in one or two rounds. The round cap only bounds the cost: [`verify_rpo`] rejects a
    /// proposal the cap cut short.
    fn propose_with_rpo(
        cfg: &Cfg,
        rpo_info: &RpoInfo,
        ctx: Ctx,
        scratch: &mut TransferScratch,
    ) -> Vec<Option<State>> {
        let nb = cfg.leaders.len();
        // Flat CSR predecessor table (2 Vecs instead of `nb` heap allocations).
        let mut pred_counts = vec![0u32; nb];
        for fi in 0..nb {
            for &ti in cfg.succs(fi) {
                pred_counts[ti] += 1;
            }
        }
        let mut pred_offs = vec![0u32; nb + 1];
        for i in 0..nb {
            pred_offs[i + 1] = pred_offs[i] + pred_counts[i];
        }
        let mut pred_buf = vec![0usize; pred_offs[nb] as usize];
        pred_counts.copy_from_slice(&pred_offs[..nb]);
        for fi in 0..nb {
            for &ti in cfg.succs(fi) {
                let slot = pred_counts[ti] as usize;
                pred_buf[slot] = fi;
                pred_counts[ti] += 1;
            }
        }
        let order = &rpo_info.order;
        let mut in_st: Vec<Option<State>> = vec![None; nb];
        let mut out_st: Vec<Option<Out>> = vec![None; nb];
        let mut wl = super::common::RpoWorklist::new(order.rpo_to_blk.len());
        let mut meet_scratch = MeetScratch::default();
        let mut budget = nb.saturating_mul(64).saturating_add(64);
        'passes: loop {
            for w in 0..wl.words() {
                while let Some(r) = wl.pop_word(w) {
                    let i = order.rpo_to_blk[r];
                    let preds = &pred_buf[pred_offs[i] as usize..pred_offs[i + 1] as usize];
                    // Fast path when `in_st[i]` already exists: if every active incoming edge
                    // already implies `prev`, the monotonic meet `prev ⊓ cur` cannot move
                    // `in_st[i]`.
                    if let Some(prev) = &in_st[i] {
                        let mut all_implied = true;
                        for &p in preds {
                            if let Some(edge) = out_st[p].as_ref().and_then(|po| cfg.edge(po, p, i))
                            {
                                if !implies_view(edge.as_view(), prev) {
                                    all_implied = false;
                                    break;
                                }
                            }
                        }
                        if all_implied {
                            if budget == 0 {
                                break 'passes;
                            }
                            budget -= 1;
                            continue;
                        }
                    }
                    // Start from `prev` (enforcing monotonicity directly in place) or the first
                    // incoming edge, meeting every remaining predecessor edge in place with zero
                    // extra `State` allocations.
                    let mut acc: Option<State> = match &in_st[i] {
                        Some(prev) => Some(prev.clone()),
                        None => (i == 0).then(|| State::entry_abi(ctx.frame, ctx.guest.abi)),
                    };
                    let mut had_input = i == 0;
                    for &p in preds {
                        if let Some(edge) = out_st[p].as_ref().and_then(|po| cfg.edge(po, p, i)) {
                            had_input = true;
                            let view = edge.as_view();
                            match &mut acc {
                                None => acc = Some(view.to_state()),
                                Some(s) => s.meet_assign(view, &mut meet_scratch),
                            }
                        }
                    }
                    if had_input {
                        if let Some(mut s) = acc {
                            if order.is_header[i] {
                                s.widen_against(in_st[i].as_ref());
                            }
                            // A block's out-state is a function of its in-state (`transfer_block`
                            // is pure), so only a block whose in-state moved is re-run and queues
                            // its successors.
                            if in_st[i].as_ref() != Some(&s) {
                                let export_ties = !cfg.succs(i).is_empty();
                                let mut fall = s.clone();
                                let meta = transfer_block(
                                    cfg.block(i),
                                    cfg.block_relocs(ctx, i),
                                    &mut fall,
                                    None,
                                    ctx,
                                    false,
                                    None,
                                    export_ties,
                                    scratch,
                                );
                                out_st[i] = Some(Out::from_meta(fall, &scratch.taken_regs, meta));
                                in_st[i] = Some(s);
                                for &succ in cfg.succs(i) {
                                    wl.push(r, order.rpo[succ]);
                                }
                            }
                        }
                    }
                    if budget == 0 {
                        break 'passes;
                    }
                    budget -= 1;
                }
            }
            if !wl.advance_pass() {
                break;
            }
        }
        in_st
    }

    /// Transform `fall` in place into the edge state for `i -> j`. Returns `true` if the edge is
    /// live, `false` if the terminating branch decided away from `j` (dead edge).
    #[inline]
    fn apply_edge_in_place(
        cfg: &Cfg,
        fall: &mut State,
        taken_regs: &[Fact; 16],
        meta: OutMeta,
        i: usize,
        j: usize,
    ) -> bool {
        match cfg.jcc[i] {
            Some((Some(t), f)) if t == j && f == Some(j) => {
                match (meta.decided != Some(false), meta.decided != Some(true)) {
                    (true, true) => {
                        if meta.has_taken_override {
                            for (r, &o) in fall.regs.iter_mut().zip(taken_regs.iter()) {
                                *r = r.meet(o);
                            }
                            fall.checked &= meta.taken_checked;
                        }
                        true
                    }
                    (true, false) => {
                        if meta.has_taken_override {
                            fall.regs = *taken_regs;
                            fall.checked = meta.taken_checked;
                        }
                        true
                    }
                    (false, true) => true,
                    (false, false) => false,
                }
            }
            Some((Some(t), _)) if t == j => {
                if meta.decided == Some(false) {
                    return false;
                }
                if meta.has_taken_override {
                    fall.regs = *taken_regs;
                    fall.checked = meta.taken_checked;
                }
                true
            }
            _ => meta.decided != Some(true),
        }
    }

    /// The single trusted half of layer 3 (`INVARIANTS.md` #2, #15): one linear RPO pass over the
    /// reachable CFG.
    ///
    /// - For every join / loop-header block (`rpo.witness_idx[b] != u32::MAX`), its assumed state
    ///   comes from `witness` (supplied either by `propose` or by an untrusted `CodeDir`
    ///   witness) and every incoming live edge must satisfy `implies_view(edge, witness)`.
    /// - For entry block `0` when it has no incoming back-edge (`pred_count[0] == 0`), its state
    ///   is `State::entry_abi` directly (entry contract holds by reflexivity).
    /// - For any block `j != 0` with exactly one reachable predecessor `p` strictly earlier in RPO
    ///   (`pred_count[j] == 1 && single_forward[j]`), `p` is verified before `j` and `j`'s state is
    ///   taken directly from `edge(out[p], p, j)` (inductiveness holds by reflexivity `x ⊑ x`,
    ///   without introducing `meet` into the TCB).
    #[allow(clippy::too_many_arguments)]
    fn verify_rpo(
        cfg: &Cfg,
        rpo: &RpoInfo,
        witness: &WitnessStore,
        reentry: &[Slot],
        ctx: Ctx,
        findings: &mut Vec<Finding>,
        single_idx: &mut Vec<u32>,
        state_pool: &mut StatePool,
        cur_state: &mut State,
        witness_has_ties: &mut Vec<bool>,
        scratch: &mut TransferScratch,
    ) {
        if rpo.order.rpo_to_blk.is_empty() {
            return;
        }
        // A `_setjmp`'s second return keeps exactly `reentry`, which every frame write must respect.
        let ctx = Ctx {
            reentry: Some(reentry),
            ..ctx
        };
        let mut writes = calls_setjmp(ctx).then(Vec::new);

        let nb = cfg.leaders.len();
        single_idx.clear();
        single_idx.resize(nb, u32::MAX);
        state_pool.reset_all();

        witness_has_ties.clear();
        witness_has_ties.reserve(witness.len());
        for wi in 0..witness.len() {
            witness_has_ties.push(witness.get(wi).is_some_and(|s| {
                s.copies_mask != 0 || !s.slot_copies.is_empty() || !s.slot_lin.is_empty()
            }));
        }

        let mut cur_blk: Option<usize> = None;
        let entry_wi = rpo.witness_idx[0];
        cur_state.reset_entry_abi(ctx.frame, ctx.guest.abi);
        if entry_wi == u32::MAX {
            cur_blk = Some(0);
        } else if !witness
            .get(entry_wi as usize)
            .is_some_and(|s| implies(cur_state, s))
        {
            findings.push(Finding {
                at: 0,
                why: "the entry block's state is not implied by the entry contract".into(),
            });
            return;
        }

        let nr = rpo.order.rpo_to_blk.len();
        for rpo_pos in 0..nr {
            let i = rpo.order.rpo_to_blk[rpo_pos];
            let wi = rpo.witness_idx[i];
            if wi != u32::MAX {
                let Some(s) = witness.get(wi as usize) else {
                    continue;
                };
                cur_state.copy_from(s);
            } else if cur_blk == Some(i) {
                cur_blk = None;
            } else {
                let idx = single_idx[i];
                if idx == u32::MAX {
                    continue;
                }
                single_idx[i] = u32::MAX;
                state_pool.take_swap(idx, cur_state);
            }
            let insns = cfg.block(i);
            // Whether this block leaves the function — a `ret`, a direct tail call, or an indirect
            // `jmp` with no jump table (a tail call). `transfer_block` then checks `rsp` and the
            // callee-saved registers at the terminator (claim item 4).
            let exit = match insns.last() {
                Some(&(at, d)) => {
                    d.kind == Kind::Ret
                        || matches!(d.kind, Kind::DirectJmp { .. }) && tail_call(&d, at, ctx)
                        || d.kind == Kind::IndirectJmp && cfg.exits[i].is_some()
                }
                None => false,
            };
            let succs = cfg.succs(i);
            let export_ties = succs.iter().any(|&j| {
                let wj = rpo.witness_idx[j];
                wj == u32::MAX || witness_has_ties[wj as usize]
            });
            let meta = transfer_block(
                insns,
                cfg.block_relocs(ctx, i),
                cur_state,
                Some(findings),
                ctx,
                exit,
                writes.as_mut(),
                export_ties,
                scratch,
            );
            // An indirect `jmp` with no jump table leaves the function: a tail call, so its target
            // must be a callee the state identifies.
            if let (Some(why), Some(&(at, d))) = (&cfg.exits[i], insns.last()) {
                if indirect_callee(cur_state, &d, ctx).is_none() {
                    findings.push(Finding {
                        at,
                        why: format!("{why}, nor a callee"),
                    });
                }
            }
            let out = OutView {
                fall: cur_state,
                taken_regs: &scratch.taken_regs,
                meta,
            };
            // First check all witness successors (borrowing `out`), counting single-pred forward
            // successors and preferring `next_rpo_blk` as `move_target` so the fallthrough block
            // keeps `cur_state` in place with zero copies or pool swaps.
            let next_rpo_blk = rpo.order.rpo_to_blk.get(rpo_pos + 1).copied();
            let mut move_target: Option<usize> = None;
            let mut single_count = 0usize;
            for &j in succs {
                let wj = rpo.witness_idx[j];
                if wj != u32::MAX {
                    let Some(e) = cfg.edge_view(out, i, j) else {
                        continue;
                    };
                    let ok = witness
                        .get(wj as usize)
                        .is_some_and(|sj| implies_view(e.as_view(), sj));
                    if !ok {
                        findings.push(Finding {
                            at: cfg.leaders[j],
                            why: format!(
                                "the state proposed for this block does not hold on the edge from \
                                 +0x{:x}",
                                cfg.leaders[i]
                            ),
                        });
                    }
                } else {
                    if Some(j) == next_rpo_blk || move_target.is_none() {
                        move_target = Some(j);
                    }
                    single_count += 1;
                }
            }
            if single_count > 0 {
                let move_target = move_target.unwrap();
                if single_count > 1 {
                    for &j in succs {
                        if rpo.witness_idx[j] == u32::MAX && j != move_target {
                            if let Some(e) = cfg.edge_view(out, i, j) {
                                single_idx[j] = state_pool.alloc_copy(e.as_view());
                            }
                        }
                    }
                }
                if apply_edge_in_place(cfg, cur_state, &scratch.taken_regs, meta, i, move_target) {
                    if Some(move_target) == next_rpo_blk {
                        cur_blk = Some(move_target);
                    } else {
                        single_idx[move_target] = state_pool.alloc_swap(cur_state);
                    }
                }
            }
        }
        // Every write to the frame keeps what a `_setjmp`'s second return assumes its slots hold.
        for (at, w) in writes.into_iter().flatten() {
            if !keeps(reentry, w) {
                findings.push(Finding {
                    at,
                    why: "a frame write breaks a slot fact a `_setjmp`'s second return keeps"
                        .into(),
                });
            }
        }
    }

    /// Test-only helper that checks an explicit per-block `states` array directly against `cfg`,
    /// forwarding to [`verify_rpo`] when `states` matches the witness-block projection or checking
    /// every block's explicit entry/edge contract when a test injects a lie on any block.
    #[cfg(test)]
    fn verify(
        cfg: &Cfg,
        states: &[Option<State>],
        reentry: &[Slot],
        ctx: Ctx,
        findings: &mut Vec<Finding>,
    ) {
        let mut rpo = RpoInfo::default();
        rpo.build(cfg);
        // Treat every reachable block as a witness block in this test helper so existing tests
        // that inject a lie on block 0 or a single-predecessor block still exercise `verify_rpo`'s
        // entry and edge checks through the single unified checker.
        rpo.witness_blocks.clear();
        rpo.witness_idx.fill(u32::MAX);
        for &b in &rpo.order.rpo_to_blk {
            rpo.witness_idx[b] = rpo.witness_blocks.len() as u32;
            rpo.witness_blocks.push(b);
        }
        let mut witness = WitnessStore::default();
        witness.slots.reserve(rpo.witness_blocks.len());
        for &b in &rpo.witness_blocks {
            if let Some(Some(s)) = states.get(b) {
                let (idx, dst) = witness.alloc_slot();
                dst.copy_from(s);
                witness.push_idx(idx);
            } else {
                witness.push_none();
            }
        }
        let mut single_idx = Vec::new();
        let mut state_pool = StatePool::default();
        let mut cur_state = State::top();
        let mut witness_has_ties = Vec::new();
        let mut scratch = TransferScratch::default();
        verify_rpo(
            cfg,
            &rpo,
            &witness,
            reentry,
            ctx,
            findings,
            &mut single_idx,
            &mut state_pool,
            &mut cur_state,
            &mut witness_has_ties,
            &mut scratch,
        );
    }

    /// The frame stays within the red zone the overflow check reserves (I5): `rsp` never descends
    /// more than `RED_ZONE` below entry. The check proves `rsp − RED_ZONE ≥ limit` at the (deepest)
    /// frame bottom, so a frame no deeper than `RED_ZONE` keeps every stack address at or above the
    /// limit; this closes `STACK_GUARD.md`'s deferred frame-size bound, which `CompiledCode` can't
    /// supply but the final `sub rsp` in the bytes can. A dynamic `sub rsp, reg` leaves `rsp`
    /// `Stack(None)`, which a stack access or a call then rejects.
    fn frame_bound(state: &State, at: usize, findings: &mut Vec<Finding>) {
        if let Fact::Stack(Some(off)) = state.regs[reg::RSP as usize] {
            if off < -RED_ZONE {
                findings.push(Finding {
                    at,
                    why: format!(
                        "the frame descends 0x{:x} below entry, past the red zone (0x{RED_ZONE:x})",
                        -off
                    ),
                });
            }
        }
    }

    /// The abstract fact for positional argument `i` of a call with contract `c` (#2820):
    /// reads from `c.arg_regs()[i]` for register arguments, and for `CallAbi::Win64` arguments
    /// `i >= 4` reads the caller's outgoing stack slot at `[rsp + 32 + (i - 4) * 8]` above the
    /// 32-byte home/shadow space. Any out-of-range or unknown-`rsp` slot fails closed as `Unknown`.
    fn call_arg_fact(state: &State, c: &Contract, i: usize) -> Fact {
        if let Some(&r) = c.arg_regs().get(i) {
            return state.regs[r as usize];
        }
        if c.abi == CallAbi::Win64 {
            if let Fact::Stack(Some(rsp)) = state.regs[reg::RSP as usize] {
                if let Some(off) = i
                    .checked_sub(4)
                    .and_then(|k| k.checked_mul(8))
                    .and_then(|d| i64::try_from(d).ok())
                    .and_then(|d| d.checked_add(32))
                    .and_then(|d| rsp.checked_add(d))
                {
                    if off.checked_add(8).is_some_and(|top| top <= 0) {
                        return state.slot_get(off);
                    }
                }
            }
        }
        Fact::Unknown
    }

    /// Check a call's arguments against its callee's contract (#2534, #2820): a host function takes
    /// from the code only the context, the frame buffers and the pointers its contract tags, and
    /// derives the rest from the context, so a wrong register or stack slot — a backend bug — would
    /// hand it a forged context or buffer. Positional in the callee's [`CallAbi`] order (`SysV`:
    /// `rdi, rsi, rdx, rcx, r8, r9`; `Win64`: `rcx, rdx, r8, r9`, then `[rsp + 32 + (i - 4) * 8]`).
    fn check_args(c: &Contract, state: &State, at: usize, findings: &mut Vec<Finding>) {
        // Win64 callees are permitted by the ABI to spill their four register arguments into the
        // caller's 32-byte shadow space `[rsp, rsp + 32)`. Verify those bytes live inside this
        // function's own allocated frame `[rsp, 0)` so a Win64 call cannot overwrite the return
        // address or caller frame.
        if c.abi == CallAbi::Win64 {
            let shadow_ok = matches!(
                state.regs[reg::RSP as usize],
                Fact::Stack(Some(cur)) if cur.checked_add(32).is_some_and(|top| top <= 0)
            );
            if !shadow_ok {
                findings.push(Finding {
                    at,
                    why: format!(
                        "Win64 call without 32-byte shadow space in frame (rsp is {:?})",
                        state.regs[reg::RSP as usize]
                    ),
                });
            }
        }
        for (i, &tag) in c.args.iter().enumerate() {
            let fact = call_arg_fact(state, c, i);
            let ok = match tag {
                ArgTag::Any => true,
                ArgTag::Vmctx => fact == Fact::Vmctx,
                // A buffer pointer must be a known frame slot, never a guest value: the host reads
                // and writes through it, so a forged pointer would escape. All `len` bytes lie in
                // this function's allocated frame, `[rsp, 0)`, as a direct access through the frame
                // must: never over the return address or a caller's frame, never below `rsp`.
                ArgTag::StackSlot { len, .. } => match (fact, state.regs[reg::RSP as usize]) {
                    (Fact::Stack(Some(off)), Fact::Stack(Some(cur))) => {
                        off >= cur && off.checked_add(i64::from(len)).is_some_and(|top| top <= 0)
                    }
                    _ => false,
                },
                ArgTag::JmpBuf => fact == Fact::JmpBuf,
                ArgTag::FuelCell => fact == Fact::Cell(Cell::Fuel),
                // The saved-`rbp` slot below the return address: what `mov rbp, rsp` after the
                // prologue's `push rbp` leaves in `rbp`, and so what `get_frame_pointer` reads.
                ArgTag::FramePointer => fact == Fact::Stack(Some(-8)),
            };
            if !ok {
                findings.push(Finding {
                    at,
                    why: format!("call argument {i} is {fact:?}, not {tag:?}"),
                });
            }
        }
    }

    /// The entry-relative `rsp` offset expected at exit terminator `d`: `self_pops - exit_pops`,
    /// where `exit_pops` is `0` for `ret` (`0xC3`), `imm16` for `ret imm16` (`0xC2`, including a
    /// Tail-CC function whose prologue pre-grew its outgoing tail-call stack area and relocated the
    /// return address), or `callee.pops` for a direct/indirect tail call. Either way, the caller's
    /// caller observes `rsp = 8 + self_pops` on return.
    fn exit_rsp(d: &Decoded, pos: usize, state: &State, ctx: Ctx) -> i64 {
        let exit_pops = match d.kind {
            Kind::Ret => {
                if d.imm_len == 2 {
                    let end = pos + d.len;
                    ctx.bytes
                        .get(end - 2..end)
                        .filter(|_| !ctx.patched(end - 2, 2))
                        .map(|b| u32::from(u16::from_le_bytes([b[0], b[1]])))
                } else {
                    Some(0)
                }
            }
            Kind::DirectJmp { .. } => ctx
                .call_reloc(pos, d)
                .and_then(|r| r.callee)
                .and_then(|c| c.pops),
            Kind::IndirectJmp => indirect_callee(state, d, ctx).and_then(|c| c.pops),
            _ => None,
        };
        match (ctx.frame.stack_args, exit_pops) {
            (Some(mine), Some(theirs)) => i64::from(mine) - i64::from(theirs),
            _ => 0,
        }
    }

    /// Check that a function exit restores `rsp` to `want_rsp` (`self_pops - exit_pops`), leaves
    /// the intact entry return address (`Fact::RetAddr`) at `[want_rsp, want_rsp + 8)`, and
    /// restores every callee-saved register to its entry value (`Saved(r)`).
    fn exit_restores(out: &State, at: usize, want_rsp: i64, findings: &mut Vec<Finding>) {
        if out.regs[reg::RSP as usize] != Fact::Stack(Some(want_rsp)) {
            findings.push(Finding {
                at,
                why: format!(
                    "exit with rsp not restored to the return address ({:?}, expected Stack(Some({want_rsp})))",
                    out.regs[reg::RSP as usize]
                ),
            });
        }
        if out.slot_get(want_rsp) != Fact::RetAddr {
            findings.push(Finding {
                at,
                why: format!(
                    "exit without intact return address at rsp offset {want_rsp} ({:?})",
                    out.slot_get(want_rsp)
                ),
            });
        }
        for r in reg::CALLEE_SAVED {
            if out.regs[r as usize] != Fact::Saved(r) {
                findings.push(Finding {
                    at,
                    why: format!(
                        "exit without restoring callee-saved r{r} ({:?})",
                        out.regs[r as usize]
                    ),
                });
            }
        }
    }

    /// Single-pass leader recovery and instruction decode: `0`, every target of a direct branch
    /// that is not a tail call (a patched `jmp` leaves the function), the fall-through of every
    /// conditional branch, and every jump-table target. Reuses `leaders` and `scratch` buffers
    /// across functions (`#3475`).
    fn recover_leaders_and_decode_into(
        ctx: Ctx,
        leaders: &mut Vec<usize>,
        decoded: &mut Vec<(usize, Decoded)>,
        scratch: &mut DecodeScratch,
    ) {
        let bytes = ctx.bytes;
        let len = bytes.len();
        let words = len.div_ceil(64).max(1);
        scratch.leader_bits.clear();
        scratch.leader_bits.resize(words, 0);
        scratch.seen_bits.clear();
        scratch.seen_bits.resize(words, 0);
        let mark = |bits: &mut [u64], o: usize| -> bool {
            let w = &mut bits[o >> 6];
            let m = 1u64 << (o & 63);
            let fresh = (*w & m) == 0;
            *w |= m;
            fresh
        };
        let is_set = |bits: &[u64], o: usize| (bits[o >> 6] & (1u64 << (o & 63))) != 0;

        leaders.clear();
        leaders.reserve((len / 24).max(8));
        scratch.work.clear();
        decoded.clear();
        decoded.reserve((len / 4).max(16));
        scratch.runs.clear();
        scratch.runs.reserve((len / 24).max(8));
        scratch.indirect_jmps.clear();

        mark(&mut scratch.leader_bits, 0);
        leaders.push(0);
        scratch.work.push(0);

        loop {
            while let Some(ld) = scratch.work.pop() {
                if is_set(&scratch.seen_bits, ld) {
                    continue;
                }
                let mut pos = ld;
                let run_start = decoded.len();
                while pos < len && !is_set(&scratch.seen_bits, pos) {
                    let d = decode(bytes, pos);
                    if d.len == 0 {
                        break; // undecodable (flagged in decode_block_into)
                    }
                    mark(&mut scratch.seen_bits, pos);
                    decoded.push((pos, d));
                    let next = pos + d.len;
                    match d.kind {
                        Kind::DirectJmp { target } => {
                            if target < len
                                && !tail_call(&d, pos, ctx)
                                && mark(&mut scratch.leader_bits, target)
                            {
                                leaders.push(target);
                                scratch.work.push(target);
                            }
                            break;
                        }
                        Kind::DirectJcc { target, .. } => {
                            if target < len && mark(&mut scratch.leader_bits, target) {
                                leaders.push(target);
                                scratch.work.push(target);
                            }
                            if next < len && mark(&mut scratch.leader_bits, next) {
                                leaders.push(next);
                                scratch.work.push(next);
                            }
                            break;
                        }
                        Kind::IndirectJmp => {
                            scratch.indirect_jmps.push(pos);
                            for t in
                                table_targets(&decoded[run_start..], ctx, &mut scratch.transfer)
                                    .unwrap_or_default()
                            {
                                if t < len && mark(&mut scratch.leader_bits, t) {
                                    leaders.push(t);
                                    scratch.work.push(t);
                                }
                            }
                            break;
                        }
                        Kind::Ret | Kind::Ud2 => break,
                        _ => {}
                    }
                    pos = next;
                }
                if decoded.len() > run_start {
                    scratch
                        .runs
                        .push((ld, run_start as u32, decoded.len() as u32));
                }
            }
            leaders.sort_unstable();
            scratch.runs.sort_unstable_by_key(|&(p, _, _)| p);
            if scratch.indirect_jmps.is_empty() {
                break;
            }
            // If an `IndirectJmp`'s block was split across runs discovered out of order, re-check
            // its exact delimited block once `leaders`/`runs` are sorted; loop only if a new
            // jump-table target is discovered.
            let mut found_new = false;
            for ji in 0..scratch.indirect_jmps.len() {
                let jmp_pos = scratch.indirect_jmps[ji];
                let blk_idx = leaders.partition_point(|&l| l <= jmp_pos).saturating_sub(1);
                let blk_start = leaders[blk_idx];
                scratch.blk_buf.clear();
                let mut pos = blk_start;
                let mut r_idx = scratch
                    .runs
                    .partition_point(|&(p, _, _)| p <= blk_start)
                    .saturating_sub(1);
                let mut r_cur = scratch.runs.get(r_idx).map_or(0, |&(_, s, _)| s as usize);
                while pos <= jmp_pos {
                    let d =
                        lookup_decoded(bytes, pos, decoded, &scratch.runs, &mut r_idx, &mut r_cur);
                    if d.len == 0 {
                        break;
                    }
                    scratch.blk_buf.push((pos, d));
                    pos += d.len;
                }
                for t in
                    table_targets(&scratch.blk_buf, ctx, &mut scratch.transfer).unwrap_or_default()
                {
                    if t < len && mark(&mut scratch.leader_bits, t) {
                        leaders.push(t);
                        scratch.work.push(t);
                        found_new = true;
                    }
                }
            }
            if !found_new {
                break;
            }
        }
    }

    /// Look up pre-decoded instruction at `pos` using monotonic `(run_i, run_cur)` over sorted
    /// `runs`, falling back to [`decode`] only if `pos` is not cached (e.g. undecodable byte or
    /// overlapping mid-instruction branch target).
    #[inline]
    fn lookup_decoded(
        bytes: &[u8],
        pos: usize,
        decoded: &[(usize, Decoded)],
        runs: &[(usize, u32, u32)],
        run_i: &mut usize,
        run_cur: &mut usize,
    ) -> Decoded {
        while *run_i < runs.len() {
            let (_, s, e) = runs[*run_i];
            let (s, e) = (s as usize, e as usize);
            if *run_cur < s {
                *run_cur = s;
            }
            if *run_cur >= e || decoded[e - 1].0 < pos {
                *run_i += 1;
                if *run_i < runs.len() {
                    *run_cur = runs[*run_i].1 as usize;
                }
                continue;
            }
            while *run_cur < e && decoded[*run_cur].0 < pos {
                *run_cur += 1;
            }
            if *run_cur < e && decoded[*run_cur].0 == pos {
                let d = decoded[*run_cur].1;
                *run_cur += 1;
                return d;
            }
            break;
        }
        decode(bytes, pos)
    }

    /// Populate block `[block, limit)` into `out_insns` (layer 1), reusing pre-decoded instructions
    /// from `(decoded, runs)` via monotonic `(run_i, run_cur)` and falling back to [`decode`] only
    /// on uncached positions. Returns at most two direct successor byte offsets with zero heap
    /// allocation.
    #[allow(clippy::too_many_arguments)]
    fn decode_block_into(
        ctx: Ctx,
        block: usize,
        limit: usize,
        decoded: &[(usize, Decoded)],
        runs: &[(usize, u32, u32)],
        run_i: &mut usize,
        run_cur: &mut usize,
        out_insns: &mut Vec<(usize, Decoded)>,
        findings: &mut Vec<Finding>,
    ) -> [Option<usize>; 2] {
        let bytes = ctx.bytes;
        let off_the_end = |at: usize| Finding {
            at,
            why: "control falls off the end of the function".into(),
        };
        let insn_start = out_insns.len();
        let mut pos = block;
        while pos < limit {
            let d = lookup_decoded(bytes, pos, decoded, runs, run_i, run_cur);
            if d.len == 0 {
                findings.push(Finding {
                    at: pos,
                    why: "undecodable instruction (decoder does not model this encoding)".into(),
                });
                return [None, None];
            }
            match d.kind {
                Kind::Forbidden(name) => findings.push(Finding {
                    at: pos,
                    why: format!("forbidden instruction: {name}"),
                }),
                Kind::DirectJmp { target } | Kind::DirectJcc { target, .. }
                    if target >= bytes.len() && !tail_call(&d, pos, ctx) =>
                {
                    findings.push(Finding {
                        at: pos,
                        why: format!("direct branch to +0x{target:x} is outside the code"),
                    });
                }
                _ => {}
            }
            let next = pos + d.len;
            if next > limit {
                findings.push(Finding {
                    at: pos,
                    why: format!(
                        "instruction overruns its block (ends +0x{next:x} > +0x{limit:x})"
                    ),
                });
                return [None, None];
            }
            out_insns.push((pos, d));
            match d.kind {
                Kind::DirectJmp { .. } if tail_call(&d, pos, ctx) => return [None, None],
                Kind::DirectJmp { target } => return [Some(target), None],
                Kind::DirectJcc { target, .. } => {
                    if next >= bytes.len() {
                        findings.push(off_the_end(pos));
                    }
                    return [Some(target), Some(next)];
                }
                // `ret`/`ud2` leave the function; an indirect `jmp`'s successors are its jump table's.
                Kind::Ret | Kind::Ud2 | Kind::IndirectJmp => return [None, None],
                _ => {}
            }
            pos = next;
        }
        if limit >= bytes.len() {
            let at = if out_insns.len() > insn_start {
                out_insns.last().unwrap().0
            } else {
                block
            };
            findings.push(off_the_end(at));
        }
        [Some(limit), None] // fell through to the next leader
    }

    #[cfg(test)]
    fn decode_block(
        ctx: Ctx,
        block: usize,
        limit: usize,
        findings: &mut Vec<Finding>,
    ) -> (Vec<(usize, Decoded)>, [Option<usize>; 2]) {
        let mut insns = Vec::new();
        let (mut ri, mut rc) = (0, 0);
        let direct = decode_block_into(
            ctx,
            block,
            limit,
            &[],
            &[],
            &mut ri,
            &mut rc,
            &mut insns,
            findings,
        );
        (insns, direct)
    }

    /// A block-local symbolic value: what a register holds, as the value some instruction produced
    /// (`id`, unique within the block) plus a constant `off`. A 64-bit copy keeps it, a constant
    /// `lea`/`add`/`sub` moves `off`, and any other write makes a fresh value — so two registers with
    /// the same `id` hold values a known constant apart (#2603).
    #[derive(Clone, Copy, PartialEq, Eq)]
    struct Sym {
        id: u32,
        off: i64,
    }

    /// An expression Cranelift rematerializes in more than one register, for the local value
    /// numbering that gives each one symbolic value so two of them are seen as equal (#2858): a
    /// two-register sum `a + b` (its operands' symbolic values, ordered canonically) and a masked
    /// value `r & k` (the input's symbolic value and the mask).
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Vn {
        Sum(u32, u32),
        Scaled {
            base: Option<u32>,
            index: u32,
            scale: u8,
        },
        Mask(Sym, i64),
    }

    /// The symbolic id for `key`, assigning a fresh one (from `next_id`) the first time each distinct
    /// expression is seen in a block, so two instructions computing it get the same value.
    fn value_number(vn: &mut Vec<(Vn, u32)>, next_id: &mut u32, key: Vn) -> u32 {
        if let Some(&(_, id)) = vn.iter().find(|(k, _)| *k == key) {
            return id;
        }
        let id = *next_id;
        *next_id += 1;
        vn.push((key, id));
        id
    }

    /// The flags a `cmp lhs, rhs` of width `w` leaves, for a `cmov` that tests them: each side as the
    /// value it compared (a register operand's [`Sym`]) and its constant (`w` bytes wide), when known.
    /// Block-local: a block starts with no compare known, and any instruction that writes the flags —
    /// or a call — forgets it (#2603 hole 3).
    #[derive(Clone, Copy)]
    struct Cmp {
        w: u8,
        lhs: Side,
        rhs: Side,
    }

    /// One side of a [`Cmp`].
    #[derive(Clone, Copy)]
    struct Side {
        sym: Option<Sym>,
        konst: Option<u64>,
        fact: Fact,
    }

    impl Cmp {
        /// Whether the `jcc` condition `cc` holds after this compare, when both compared values are
        /// known: then it holds, or doesn't, on every run, and the other edge is never taken (#2811).
        /// Only the unsigned and equality conditions (`b`/`ae`/`e`/`ne`/`be`/`a`), which compare the
        /// two values as unsigned `w`-byte integers (CF is `lhs < rhs`, ZF `lhs == rhs`). A
        /// `test r, r` sets those two flags as `cmp r, 0` does.
        fn decide(&self, cc: u8) -> Option<bool> {
            let (a, b) = (self.lhs.konst?, self.rhs.konst?);
            match cc {
                0x2 => Some(a < b),
                0x3 => Some(a >= b),
                0x4 => Some(a == b),
                0x5 => Some(a != b),
                0x6 => Some(a <= b),
                0x7 => Some(a > b),
                _ => None,
            }
        }
    }

    /// The fact `cmovcc dst, src` (width `w`, condition `cc`) leaves in `dst`, given the compare whose
    /// flags it tests (#2603 holes 2–4). The result is `dst`'s old value or `src`'s. It is `Confined`
    /// when one of the two is a constant (the guard) and the other is the compared value `v` plus a
    /// constant `c ≥ 0` — D63 compares an address and selects the address plus the access's offset —
    /// and `cc` lets it through only while `v` is below the compare's constant side `k`: `v < k` keeps
    /// it under `k + c`, `v ≤ k` under `k + c + 1`. With `cmp v, k` those conditions are `b` and `be`;
    /// with `cmp k, v`, `a` and `ae`; a `cmov` that keeps its old value tests their negations (the
    /// low bit flipped). A 32-bit `cmov` zero-extends what it selects, so the same holds of the 64-bit
    /// result while `k + c` fits in 32 bits. Under `BoundMode::DynamicVmCtx`, 64-bit `cmov` also
    /// derives `MemGuard` (`umax(MemReserved, page_size)`), `DynLimit` (`mem_reserved.saturating_sub(k)`),
    /// and `DynConfined` (dynamic D63 redirecting to `MemGuard`). Anything else is `Unknown`.
    fn cmov_fact(
        flags: Option<Cmp>,
        w: u8,
        cc: u8,
        (dst, old): (Sym, Fact),
        (src, src_fact): (Option<Sym>, Fact),
        window: Option<WindowLayout>,
    ) -> Fact {
        let Some(f) = flags.filter(|f| f.w == w) else {
            return Fact::Unknown;
        };
        let mask = if w == 8 {
            u64::MAX
        } else {
            u64::from(u32::MAX)
        };
        let konst = |x: Fact| match x {
            Fact::Const(c) => Some(c as u64 & mask),
            _ => None,
        };
        // How far `s` sits above the compared value `v`: `Some(c)` when it is `v + c`, `c ≥ 0`.
        let above = |s: Sym, v: Sym| {
            (s.id == v.id)
                .then(|| s.off.checked_sub(v.off))
                .flatten()
                .and_then(|c| u64::try_from(c).ok())
        };
        // Whether `s` equals `v - k` (`k >= 0`).
        let below = |s: Sym, v: Sym, k: u64| {
            i64::try_from(k)
                .ok()
                .is_some_and(|ki| s.id == v.id && v.off.checked_sub(s.off) == Some(ki))
        };
        // The bound of `[0, k + c)` (`[0, k + c]` when `incl`), if it fits in `w` bits.
        let limit = |k: u64, c: u64, incl: bool| {
            let b = k.checked_add(c)?.checked_add(u64::from(incl))?;
            (w == 8 || b <= 1 << 32).then_some(b)
        };
        // (the compared side, the bound side, the conditions meaning `v < bound` and `v ≤ bound`)
        for (var, bound, lt, le) in [(f.lhs, f.rhs, 0x2u8, 0x6u8), (f.rhs, f.lhs, 0x7, 0x3)] {
            let taken = [(lt, false), (le, true)];
            let (ge, gt) = (lt ^ 1, le ^ 1);
            // 1. Static D63 / br_table clamp against constant bound `k`. Skip when `var` is
            //    `MemReserved`/`DynLimit`: `min(K, MemReserved)` is DynamicVmCtx D63 confinement
            //    of constant address `K` (Rule 4 on the swapped pair), not a static clamp.
            if !matches!(var.fact, Fact::MemReserved | Fact::DynLimit(_)) {
                if let (Some(v), Some(k)) = (var.sym, bound.konst) {
                    if let (Some(c), Some(guard)) = (src.and_then(|s| above(s, v)), konst(old)) {
                        let incl = taken.iter().find(|&&(x, _)| x == cc).map(|&(_, i)| i);
                        if let Some(bound) = incl.and_then(|i| limit(k, c, i)) {
                            return Fact::Confined { bound, guard };
                        }
                    }
                    if let (Some(c), Some(guard)) = (above(dst, v), konst(src_fact)) {
                        let incl = taken.iter().find(|&&(x, _)| x ^ 1 == cc).map(|&(_, i)| i);
                        if let Some(bound) = incl.and_then(|i| limit(k, c, i)) {
                            return Fact::Confined { bound, guard };
                        }
                    }
                }
            }
            if w != 8 {
                continue;
            }
            // 2. DynamicVmCtx guard offset: `umax(MemReserved, page_size) -> MemGuard`.
            let page = crate::mem::page_size() as u64;
            if var.fact == Fact::MemReserved && bound.konst == Some(page) {
                let takes_mem = src_fact == Fact::MemReserved
                    && konst(old) == Some(page)
                    && (cc == ge || cc == gt);
                let keeps_mem = old == Fact::MemReserved
                    && konst(src_fact) == Some(page)
                    && (cc == lt || cc == le);
                if takes_mem || keeps_mem {
                    return Fact::MemGuard;
                }
            }
            // 3. DynamicVmCtx saturating subtraction: `R.saturating_sub(sub) -> DynLimit`.
            let base_sub = match var.fact {
                Fact::MemReserved => Some(0u64),
                Fact::DynLimit(s) => Some(s),
                _ => None,
            };
            if let (Some(v), Some(bsub), Some(sub)) = (var.sym, base_sub, bound.konst) {
                let takes_diff = src.is_some_and(|s| below(s, v, sub))
                    && konst(old) == Some(0)
                    && (cc == ge || cc == gt);
                let keeps_diff =
                    below(dst, v, sub) && konst(src_fact) == Some(0) && (cc == lt || cc == le);
                if takes_diff || keeps_diff {
                    if let Some(total) = bsub.checked_add(sub) {
                        return Fact::DynLimit(total);
                    }
                }
                // Cranelift lowers `R >= 1` (`usub_sat(R, 1)`) as `test R, R; cmovne (R - 1)`
                // (or `cmove 0`): `R != 0 ? R - 1 : 0` == `R.saturating_sub(1)`.
                if sub == 0 {
                    let takes_one =
                        src.is_some_and(|s| below(s, v, 1)) && konst(old) == Some(0) && cc == 0x5;
                    let keeps_one = below(dst, v, 1) && konst(src_fact) == Some(0) && cc == 0x4;
                    if takes_one || keeps_one {
                        if let Some(total) = bsub.checked_add(1) {
                            return Fact::DynLimit(total);
                        }
                    }
                }
            }
            // 4. DynamicVmCtx D63 confinement: `v < DynLimit(sub)` selects `v + c`, else `MemGuard`.
            // Handles both register addresses (`var.sym == Some(v)`) and constant addresses
            // (`cmp excl_lim, K; cmov ... Const(K + c), MemGuard`).
            let lim_sub = match bound.fact {
                Fact::MemReserved => Some(0u64),
                Fact::DynLimit(s) => Some(s),
                _ => None,
            };
            if let Some(sub) = lim_sub {
                let above_var = |cand_sym: Option<Sym>, cand_fact: Fact| -> Option<u64> {
                    if let Some(v) = var.sym {
                        if let Some(c) = cand_sym.and_then(|s| above(s, v)) {
                            return Some(c);
                        }
                    }
                    if let Some(k) = var.konst {
                        if let Some(val) = konst(cand_fact) {
                            return val.checked_sub(k);
                        }
                    }
                    None
                };
                // When runtime `mem_reserved` is guaranteed a page-aligned multiple `>= page_size`,
                // `mem_guard == mem_reserved` is immediately followed by `trailing_guard` bytes of
                // `PROT_NONE`, so `v < mem_reserved ? v : mem_guard` has full `trailing_guard`
                // reach (enabling D74 `CheckedBases` sharing under `DynamicVmCtx`, #3285), and
                // `MemReserved` itself is valid as the OOB guard target without an explicit `umax`.
                let reserved_is_guard = window
                    .is_some_and(|w| w.min_reserved >= page && w.min_reserved.is_multiple_of(page));
                let is_mem_guard =
                    |f: Fact| f == Fact::MemGuard || (reserved_is_guard && f == Fact::MemReserved);
                let guard_at_reserved = bound.fact == Fact::MemReserved && reserved_is_guard;
                let dyn_margin = |c: u64, incl: bool| -> Option<u64> {
                    if guard_at_reserved && c == 0 && !incl {
                        return Some(crate::mem::trailing_guard() as u64);
                    }
                    let m = if incl {
                        sub.checked_sub(c)?
                    } else {
                        sub.checked_sub(c)?.checked_add(1)?
                    };
                    (m >= 1).then_some(m)
                };
                if let Some(c) = above_var(src, src_fact) {
                    if is_mem_guard(old) {
                        let incl = taken
                            .iter()
                            .find(|&&(x, _)| x == cc)
                            .map(|&(_, i)| i)
                            .or_else(|| (var.konst == Some(0) && cc == 0x5).then_some(false));
                        if let Some(m) = incl.and_then(|i| dyn_margin(c, i)) {
                            return Fact::DynConfined {
                                margin: m,
                                bound: None,
                            };
                        }
                    }
                }
                if let Some(c) = above_var(Some(dst), old) {
                    if is_mem_guard(src_fact) {
                        let incl = taken
                            .iter()
                            .find(|&&(x, _)| x ^ 1 == cc)
                            .map(|&(_, i)| i)
                            .or_else(|| (var.konst == Some(0) && cc == 0x4).then_some(false));
                        if let Some(m) = incl.and_then(|i| dyn_margin(c, i)) {
                            return Fact::DynConfined {
                                margin: m,
                                bound: None,
                            };
                        }
                    }
                }
            }
        }
        Fact::Unknown
    }

    /// Run block `insns` from `state`, returning the out-state. With `findings = Some`, also apply
    /// the memory-access policy (layer 3) at each access. A compare's flags and the symbolic values
    /// are block-local, but the `Confined` fact a `cmov` derives from them flows across blocks through
    /// the lattice, so a guard Cranelift hoists out of a loop is still seen at the access. With
    /// `writes = Some`, also log each write to the frame with where it is (#2801).
    #[allow(clippy::too_many_arguments)]
    fn transfer_block(
        insns: &[(usize, Decoded)],
        block_relocs: &[Reloc],
        state: &mut State,
        mut findings: Option<&mut Vec<Finding>>,
        ctx: Ctx,
        exit: bool,
        mut writes: Option<&mut Vec<(usize, FrameWrite)>>,
        export_ties: bool,
        scratch: &mut TransferScratch,
    ) -> OutMeta {
        let mut sym: [Sym; 16] = std::array::from_fn(|r| Sym {
            id: r as u32,
            off: 0,
        });
        let mut next_id = 16u32;
        let mut flags: Option<Cmp> = None;
        // Whether the live `flags` were set by the stack-overflow check comparing `rsp − RED_ZONE`
        // against `stack_limit` (I5): `Some(false)` for `cmp guard, limit`, `Some(true)` for
        // `cmp limit, guard`.
        let mut sc_cmp: Option<bool> = None;
        // The last record type id the block loaded: the loaded value, and the record it reads (the
        // value of the register that holds the record's address).
        let mut type_id: Option<(Sym, Sym)> = None;
        // The symbolic value each 8-byte frame slot holds, by entry-relative offset, while nothing
        // writes it: two reloads of one spill are one value to the `cmov` rule.
        scratch.slot_vals.clear();
        let slot_vals = &mut scratch.slot_vals;
        // Value numbering for the computations Cranelift rematerializes in two registers for D63's
        // compared and selected values: a two-register sum `a + b` (`lea r, [a+b]` and `[a+b+c]`),
        // and a masked value `r & k` (`and rcx, k` for the bound check, `and rax, k` for the index,
        // both of one source). Each expression gets one id, so two instructions computing it share a
        // symbolic value and are a known constant apart, which the `cmov` rule then confines (#2858).
        scratch.vn.clear();
        let vn = &mut scratch.vn;
        // Cross-block slot-to-slot affine ties (`slot[dst] == slot[src] + disp`, `src < dst`):
        // seed `slot_vals` before register ties so both share the same symbolic id.
        for &(dst, src, disp) in &state.slot_copies {
            if src >= dst {
                continue;
            }
            let (dst, src, disp) = (i64::from(dst), i64::from(src), i64::from(disp));
            if slot_vals.iter().any(|&(o, _)| o == dst) {
                continue;
            }
            let base = match slot_vals.iter().find(|&&(o, _)| o == src) {
                Some(&(_, s)) => s,
                None => {
                    let s = Sym {
                        id: next_id,
                        off: 0,
                    };
                    next_id += 1;
                    slot_vals.push((src, s));
                    s
                }
            };
            if let Some(total) = base.off.checked_add(disp) {
                slot_vals.push((
                    dst,
                    Sym {
                        id: base.id,
                        off: total,
                    },
                ));
            }
        }
        // The identity the in-state carries across the edge (`State::copies`):
        // 1. `Slot(off, disp)` holds `slot[off] + disp`.
        // 2. Non-`Lin` `Reg(base, disp)` (`base < r`) holds `sym[base] + disp`.
        // 3. `Lin { base, index, scale, disp }` holds `base + index * scale + disp` via `vn`
        //    (referencing only slots and non-`Lin` registers, so seeding is acyclic).
        // 4. `Reg(base, disp)` whose `base` is `Lin` (or `Lin`-derived) follows `sym[base] + disp`.
        fn slot_sym(slot_vals: &mut Vec<(i64, Sym)>, next_id: &mut u32, off: i64) -> Sym {
            if let Some(&(_, s)) = slot_vals.iter().find(|&&(o, _)| o == off) {
                return s;
            }
            let s = Sym {
                id: *next_id,
                off: 0,
            };
            *next_id += 1;
            slot_vals.push((off, s));
            s
        }
        fn seed_lin_key(sb: Option<Sym>, si: Sym, scale: u8, disp: i32) -> Option<(Vn, i64)> {
            if scale == 1 {
                let sb = sb?;
                let off = sb.off.checked_add(si.off)?.checked_add(i64::from(disp))?;
                Some((Vn::Sum(sb.id.min(si.id), sb.id.max(si.id)), off))
            } else if matches!(scale, 2 | 4 | 8) {
                let scaled_off = si.off.checked_mul(i64::from(scale))?;
                match sb {
                    Some(sb) => {
                        let off = scaled_off
                            .checked_add(sb.off)?
                            .checked_add(i64::from(disp))?;
                        Some((
                            Vn::Scaled {
                                base: Some(sb.id),
                                index: si.id,
                                scale,
                            },
                            off,
                        ))
                    }
                    None => {
                        let off = scaled_off.checked_add(i64::from(disp))?;
                        Some((
                            Vn::Scaled {
                                base: None,
                                index: si.id,
                                scale,
                            },
                            off,
                        ))
                    }
                }
            } else {
                None
            }
        }
        // Cross-block spilled linear ties (`slot[dst] == slot_base + slot_index * scale + disp`):
        // resolve in dependency order (leaf slots first, then dependents) so multi-level sums
        // (e.g. `s3 = (s1 + s2) + s4`) seed acyclically regardless of frame offset order.
        if !state.slot_lin.is_empty() {
            scratch.pending_lin.clear();
            scratch.pending_lin.extend_from_slice(&state.slot_lin);
            loop {
                scratch.next_pending.clear();
                let mut progressed = false;
                for (dst, tie) in scratch.pending_lin.iter().copied() {
                    let CopyOf::Lin {
                        base,
                        index: Atom::Slot(i_off),
                        scale,
                        disp,
                    } = tie
                    else {
                        continue;
                    };
                    let dst64 = i64::from(dst);
                    if slot_vals.iter().any(|&(o, _)| o == dst64) || i_off == dst {
                        continue;
                    }
                    let b_off = match base {
                        None => None,
                        Some(Atom::Slot(o)) if o != dst => Some(o),
                        _ => continue,
                    };
                    let waiting = |o: i16| {
                        scratch.pending_lin.iter().any(|&(pd, _)| pd == o)
                            && !slot_vals.iter().any(|&(so, _)| so == i64::from(o))
                    };
                    if waiting(i_off) || b_off.is_some_and(waiting) {
                        scratch.next_pending.push((dst, tie));
                        continue;
                    }
                    let si = slot_sym(slot_vals, &mut next_id, i64::from(i_off));
                    let sb = b_off.map(|bo| slot_sym(slot_vals, &mut next_id, i64::from(bo)));
                    if let Some((key, off)) = seed_lin_key(sb, si, scale, disp) {
                        let id = value_number(vn, &mut next_id, key);
                        slot_vals.push((dst64, Sym { id, off }));
                        progressed = true;
                    }
                }
                if !progressed || scratch.next_pending.is_empty() {
                    break;
                }
                std::mem::swap(&mut scratch.pending_lin, &mut scratch.next_pending);
            }
        }
        if state.copies_mask != 0 {
            let mut lin_mask = 0u16;
            let mut cm = state.copies_mask;
            while cm != 0 {
                let r = cm.trailing_zeros() as usize;
                cm &= cm - 1;
                match state.copies[r] {
                    Some(CopyOf::Slot(off, disp)) => {
                        let base = slot_sym(slot_vals, &mut next_id, i64::from(off));
                        if let Some(total) = base.off.checked_add(i64::from(disp)) {
                            sym[r] = Sym {
                                id: base.id,
                                off: total,
                            };
                        }
                    }
                    Some(CopyOf::Reg(base, disp)) if usize::from(base) < r => {
                        if (lin_mask & bit(base)) != 0 {
                            lin_mask |= bit(r as u8);
                        } else {
                            let b = sym[usize::from(base)];
                            if let Some(total) = b.off.checked_add(i64::from(disp)) {
                                sym[r] = Sym {
                                    id: b.id,
                                    off: total,
                                };
                            }
                        }
                    }
                    Some(CopyOf::Lin { .. }) => {
                        lin_mask |= bit(r as u8);
                    }
                    _ => {}
                }
            }
            let mut pending = lin_mask;
            while pending != 0 {
                let mut progressed = false;
                let mut pm = pending;
                while pm != 0 {
                    let r = pm.trailing_zeros() as usize;
                    pm &= pm - 1;
                    match state.copies[r] {
                        Some(CopyOf::Reg(base, disp))
                            if usize::from(base) < r && (pending & bit(base)) == 0 =>
                        {
                            let b = sym[usize::from(base)];
                            if let Some(total) = b.off.checked_add(i64::from(disp)) {
                                sym[r] = Sym {
                                    id: b.id,
                                    off: total,
                                };
                            }
                            pending &= !bit(r as u8);
                            progressed = true;
                        }
                        Some(CopyOf::Lin {
                            base,
                            index,
                            scale,
                            disp,
                        }) => {
                            let ready = |a: Atom| match a {
                                Atom::Slot(_) => true,
                                Atom::Reg(reg) => {
                                    usize::from(reg) != r && (pending & bit(reg)) == 0
                                }
                            };
                            if !(base.is_none_or(ready) && ready(index)) {
                                continue;
                            }
                            let mut atom_sym = |a: Atom| match a {
                                Atom::Slot(off) => {
                                    slot_sym(slot_vals, &mut next_id, i64::from(off))
                                }
                                Atom::Reg(reg) => sym[usize::from(reg)],
                            };
                            let si = atom_sym(index);
                            let sb = base.map(&mut atom_sym);
                            if let Some((key, off)) = seed_lin_key(sb, si, scale, disp) {
                                let id = value_number(vn, &mut next_id, key);
                                sym[r] = Sym { id, off };
                            }
                            pending &= !bit(r as u8);
                            progressed = true;
                        }
                        _ => {}
                    }
                }
                if !progressed {
                    break;
                }
            }
        }
        let last = insns.last().map(|&(p, _)| p);
        let mut rsp_dirty = true;
        for &(pos, d) in insns {
            let mut loaded_type_id = None;
            if let Some(f) = findings.as_deref_mut() {
                if (d.operands.mem.is_some() && !matches!(d.eff, Eff::Lea { .. } | Eff::Nop))
                    || matches!(d.eff, Eff::Push { .. } | Eff::Pop { .. })
                    || matches!(d.kind, Kind::DirectCall | Kind::IndirectCall | Kind::Ret)
                {
                    mem_policy(pos, &d, state, ctx, f);
                }
                if rsp_dirty {
                    frame_bound(state, pos, f);
                    rsp_dirty = false;
                }
                // Leaving the function (a `ret` or a tail call, this block's terminator) must restore
                // `rsp` to the return address (`0` for `ret`, or `self_pops - callee_pops` for a tail
                // call adjusting outgoing stack arguments), keep the entry return address intact at
                // `[rsp, rsp + 8)`, and restore every callee-saved register (claim item 4). Checked
                // against the state *before* the terminator, since `ret` then clobbers `rsp`.
                if exit && Some(pos) == last {
                    let want_rsp = exit_rsp(&d, pos, state, ctx);
                    exit_restores(state, pos, want_rsp, f);
                }
            }
            let end = pos + d.len;
            // An immediate the linker patches is not the value that runs.
            let imm_ok = if d.imm_len == 0 || block_relocs.is_empty() {
                true
            } else {
                let imm_start = end - usize::from(d.imm_len);
                !block_relocs.iter().any(|r| {
                    let rs = r.at as usize;
                    rs < end && imm_start < rs + r.len()
                })
            };
            let mut written = writes_of(&d);
            // The registers the semantic below sets precisely; every other register the instruction
            // writes becomes `Unknown`.
            let mut defined = 0u16;
            // What a call leaves in `rax`, by its contract.
            let mut ret = Ret::Unknown;
            // The frame slot an 8-byte load reads or store writes, by entry-relative offset.
            let slot8 = match (d.eff, d.operands.mem) {
                (Eff::LoadReg { .. } | Eff::StoreReg { w: 8, .. }, Some(m)) => {
                    frame_addr(state, &m).flatten()
                }
                _ => None,
            };
            let mut frame_write = |w: FrameWrite| {
                if let Some(log) = writes.as_deref_mut() {
                    log.push((pos, w));
                }
            };
            if d.operands.mem.is_some() && !d.reads_only {
                if let Some(w) = slot_effect(state, &d) {
                    match w {
                        FrameWrite::At { lo, hi, .. } => {
                            slot_vals.retain(|&(o, _)| o >= hi || o + 8 <= lo)
                        }
                        _ => slot_vals.clear(),
                    }
                    frame_write(w);
                }
            }
            let fact = |state: &State, r: u8| state.regs[r as usize & 15];
            let sym_of = |r: u8| sym[r as usize & 15];
            // The constant operand `o` holds at width `w`: an immediate no relocation patches, a
            // register holding a constant, or the function's own unpatched rodata.
            let konst = |state: &State, o: Opnd, w: u8| {
                let mask = match w {
                    1 => 0xff,
                    2 => 0xffff,
                    4 => u64::from(u32::MAX),
                    _ => u64::MAX,
                };
                match o {
                    Opnd::Reg(r) => match fact(state, r) {
                        Fact::Const(c) => Some(c as u64 & mask),
                        _ => None,
                    },
                    Opnd::Imm(v) => imm_ok.then_some(v & mask),
                    Opnd::Mem => ctx
                        .rip_target(&d, end)
                        .and_then(|t| ctx.constant(t, usize::from(w))),
                }
            };
            // An ALU op's source and destination, as constants, read before the op writes it.
            let (alu_k, dst_k) = match d.eff {
                Eff::Alu { dst, src, imm, .. } => (
                    konst(state, src.to_opnd(imm), 8).map(|k| k as i64),
                    konst(state, Opnd::Reg(dst), 8).map(|k| k as i64),
                ),
                _ => (None, None),
            };
            // What a full `lea` computes as one register plus a constant, when its other operand is
            // a constant (`lea r, [b + k]`, `lea r, [b + i]` with `i` holding one): the symbolic
            // value it keeps.
            // The symbolic value a full `lea` computes, when it is one tracked value plus a constant
            // — so two `lea`s whose symbolic values share an id are a known constant apart, which D63
            // relies on. `[b + k]`, `[b + i·s + k]` with `i` constant, and `[i + k]` fold to one
            // register plus a constant; `[a + b + k]` with neither operand constant is a two-register
            // sum, which [`pairs`] gives one value per operand pair so two such sums are related
            // (#2858). `None` when no single tracked value plus a constant fits.
            let lea_tie: Option<Sym> = match (d.eff, d.operands.mem) {
                (Eff::Lea { w: 8, .. }, Some(m)) if !m.rip => {
                    let k = |r: u8| konst(state, Opnd::Reg(r), 8).map(|v| v as i64);
                    // `sym_of(r) + o`, when it doesn't overflow.
                    let tie = |r: u8, o: i64| {
                        let s = sym_of(r);
                        s.off.checked_add(o).map(|off| Sym { id: s.id, off })
                    };
                    match (m.base, m.index) {
                        (Some(b), None) => tie(b, m.disp),
                        (Some(b), Some(i)) => {
                            match k(i).and_then(|x| x.checked_mul(i64::from(m.scale))) {
                                Some(x) => x.checked_add(m.disp).and_then(|o| tie(b, o)),
                                // `[b + i]` (scale 1): a constant operand folds into the other; two
                                // non-constant operands form the sum `vn` ties.
                                None if m.scale == 1 => match k(b) {
                                    Some(x) => x.checked_add(m.disp).and_then(|o| tie(i, o)),
                                    None => {
                                        let (a, c) = (sym_of(b), sym_of(i));
                                        a.off
                                            .checked_add(c.off)
                                            .and_then(|o| o.checked_add(m.disp))
                                            .map(|off| {
                                                let key = Vn::Sum(a.id.min(c.id), a.id.max(c.id));
                                                let id = value_number(vn, &mut next_id, key);
                                                Sym { id, off }
                                            })
                                    }
                                },
                                // `[b + i*s + disp]` (scale 2/4/8): value-numbered so D63's
                                // `[b + i*s]` compare ties to `[b + i*s + disp]`'s index.
                                None => {
                                    let si = sym_of(i);
                                    let scaled_off = si.off.checked_mul(i64::from(m.scale));
                                    match k(b) {
                                        Some(x) => scaled_off
                                            .and_then(|o| o.checked_add(x))
                                            .and_then(|o| o.checked_add(m.disp))
                                            .map(|off| {
                                                let key = Vn::Scaled {
                                                    base: None,
                                                    index: si.id,
                                                    scale: m.scale,
                                                };
                                                let id = value_number(vn, &mut next_id, key);
                                                Sym { id, off }
                                            }),
                                        None => {
                                            let sb = sym_of(b);
                                            scaled_off
                                                .and_then(|o| o.checked_add(sb.off))
                                                .and_then(|o| o.checked_add(m.disp))
                                                .map(|off| {
                                                    let key = Vn::Scaled {
                                                        base: Some(sb.id),
                                                        index: si.id,
                                                        scale: m.scale,
                                                    };
                                                    let id = value_number(vn, &mut next_id, key);
                                                    Sym { id, off }
                                                })
                                        }
                                    }
                                }
                            }
                        }
                        (None, Some(i)) if m.scale == 1 => tie(i, m.disp),
                        (None, Some(i)) => {
                            let si = sym_of(i);
                            si.off
                                .checked_mul(i64::from(m.scale))
                                .and_then(|o| o.checked_add(m.disp))
                                .map(|off| {
                                    let key = Vn::Scaled {
                                        base: None,
                                        index: si.id,
                                        scale: m.scale,
                                    };
                                    let id = value_number(vn, &mut next_id, key);
                                    Sym { id, off }
                                })
                        }
                        _ => None,
                    }
                }
                _ => None,
            };
            let mut set = |state: &mut State, r: u8, f: Fact| {
                state.regs[r as usize & 15] = f;
                defined |= bit(r);
            };
            let mk_side = |state: &State, o: Opnd, w: u8| Side {
                sym: match o {
                    Opnd::Reg(r) if w >= 4 => Some(sym_of(r)),
                    _ => None,
                },
                konst: konst(state, o, w),
                fact: match o {
                    Opnd::Reg(r) if w == 8 => fact(state, r),
                    _ => Fact::Unknown,
                },
            };
            match d.eff {
                Eff::Cmp { w, lhs, rhs, imm } => {
                    let (lhs, rhs) = (lhs.to_opnd(imm), rhs.to_opnd(imm));
                    // A byte compare says nothing of the register beyond its low byte, so it names
                    // no value for a refinement or a `cmov` to bound; only its constants count.
                    flags = Some(Cmp {
                        w,
                        lhs: mk_side(state, lhs, w),
                        rhs: mk_side(state, rhs, w),
                    });
                    // The overflow check compares the guarded stack pointer against `stack_limit`.
                    // Under `Abi::Legacy` the guest subtracts `RED_ZONE` (`rsp - RED_ZONE`); under
                    // `Abi::Kernel` the host pre-adds `RED_ZONE` into `KernelVmCtx.stack_limit`
                    // (#3290), so direct `cmp rsp, [vmctx + OFF_STACK_LIMIT]` / `cmp rsp, r`
                    // qualifies as well.
                    sc_cmp = if w == 8 {
                        if let Fact::Stack(Some(rsp)) = fact(state, reg::RSP) {
                            let is_kernel = matches!(ctx.guest.abi, Abi::Kernel { .. });
                            let guard = |o: Opnd| {
                                matches!(o, Opnd::Reg(r)
                                    if matches!(fact(state, r), Fact::Stack(Some(s))
                                        if rsp.checked_sub(s) == Some(RED_ZONE)
                                            || (is_kernel && s == rsp)))
                            };
                            let limit = |o: Opnd| match o {
                                Opnd::Reg(r) => fact(state, r) == Fact::StackLimit,
                                Opnd::Mem => d.operands.mem.is_some_and(|m| {
                                    load_fact(state, &m, &ctx.guest) == Fact::StackLimit
                                }),
                                Opnd::Imm(_) => false,
                            };
                            if guard(lhs) && limit(rhs) {
                                Some(false)
                            } else if limit(lhs) && guard(rhs) {
                                Some(true)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                }
                Eff::TestReg { w, lhs, rhs } => {
                    // `test r1, r2` on two registers carrying the same symbolic value (e.g., two
                    // reloads of a spilled `MemReserved`) sets ZF/SF identically to `cmp r1, 0`.
                    flags = (sym_of(lhs) == sym_of(rhs)).then(|| Cmp {
                        w,
                        lhs: mk_side(state, Opnd::Reg(lhs), w),
                        rhs: mk_side(state, Opnd::Imm(0), w),
                    });
                    sc_cmp = None;
                }
                Eff::MovReg { dst, src } => {
                    let f = fact(state, src);
                    set(state, dst, f);
                }
                Eff::Mov32 { dst, src } => {
                    // `zext32(src)` is `< 2^32`, and `≤ src` when `src` is bounded below `2^32`: the
                    // move keeps the source's bound, clamped to `2^32` (#2784). An unbounded source
                    // still yields `Bounded(2^32)` — exactly what a 32-bit write guarantees.
                    let b =
                        max_value(fact(state, src)).map_or(W32, |m| m.saturating_add(1).min(W32));
                    set(state, dst, Fact::Bounded(b));
                }
                Eff::MovImm { dst, imm } => {
                    let abs = if block_relocs.is_empty() {
                        None
                    } else {
                        ctx.abs_reloc(pos, &d)
                    };
                    let f = match abs {
                        Some(r) => r.callee.map_or(Fact::Unknown, Fact::FnAddr),
                        None if imm_ok => Fact::Const(imm),
                        None => Fact::Unknown,
                    };
                    set(state, dst, f);
                }
                Eff::Alu { dst, alu, src, imm } => {
                    let src = src.to_opnd(imm);
                    // 64-bit `sub dst, src` sets CF/ZF identically to `cmp dst, src` (read before
                    // `dst` is updated), which Cranelift uses for `usub_sat(mem_reserved, k)`.
                    // For any other `sub`, clear `flags` so unrelated subtractions never feed `cmov`.
                    if alu == Alu::Sub {
                        flags = (fact(state, dst) == Fact::MemReserved).then(|| Cmp {
                            w: 8,
                            lhs: mk_side(state, Opnd::Reg(dst), 8),
                            rhs: mk_side(state, src, 8),
                        });
                        sc_cmp = None;
                    }
                    // `add`/`sub` compute the address `[dst ± src]` does.
                    let sum = |index: Option<u8>, disp: i64| {
                        let m = Mem {
                            base: Some(dst),
                            index,
                            scale: 1,
                            disp,
                            rip: false,
                        };
                        addr_fact(&m, state, ctx)
                    };
                    let f = match (alu, alu_k, src) {
                        // `r & s` is at most `r` and at most `s`, as unsigned values: a mask bounds
                        // the result, and so does a bound on `r` whatever the mask (an alignment
                        // `and r, -8` keeps it).
                        (Alu::And, ..) => {
                            let df = fact(state, dst);
                            let sf = match src {
                                Opnd::Reg(r) => fact(state, r),
                                Opnd::Mem => d
                                    .operands
                                    .mem
                                    .map_or(Fact::Unknown, |m| load_fact(state, &m, &ctx.guest)),
                                Opnd::Imm(_) => Fact::Unknown,
                            };
                            if df == Fact::FnTableMask || sf == Fact::FnTableMask {
                                let other = if df == Fact::FnTableMask { sf } else { df };
                                if max_value(other) == Some(0) {
                                    Fact::Const(0)
                                } else {
                                    Fact::FnTableIdx
                                }
                            } else {
                                let s = match (alu_k, src) {
                                    (Some(k), _) => Some(k as u64),
                                    (None, Opnd::Reg(_)) => max_value(sf),
                                    _ => None,
                                };
                                [max_value(df), s]
                                    .into_iter()
                                    .flatten()
                                    .min()
                                    .and_then(|m| m.checked_add(1))
                                    .map_or(Fact::Unknown, Fact::Bounded)
                            }
                        }
                        (Alu::Add, Some(k), _) => sum(None, k),
                        (Alu::Sub, Some(k), _) => {
                            k.checked_neg().map_or(Fact::Unknown, |k| sum(None, k))
                        }
                        (Alu::Add, None, Opnd::Reg(s)) => sum(Some(s), 0),
                        // Cranelift regalloc can split `xor r, r` into `mov s, r; xor r, s` (two
                        // registers carrying the same symbolic value), which still yields 0.
                        (Alu::Xor, _, Opnd::Reg(s)) if sym_of(dst) == sym_of(s) => Fact::Const(0),
                        _ => Fact::Unknown,
                    };
                    set(state, dst, f);
                }
                Eff::Shr { dst, by, w } => {
                    // A logical right shift of `v ≤ m` leaves at most `m >> by`. A 32-bit one shifts
                    // the low half, which is below `2^32` whatever `v` is, by the count's low five
                    // bits, and zero-extends.
                    let m = max_value(fact(state, dst)).unwrap_or(u64::MAX);
                    let (m, by) = match w {
                        4 => (m.min(W32 - 1), by & 31),
                        _ => (m, by),
                    };
                    let f = (m >> by)
                        .checked_add(1)
                        .map_or(Fact::Unknown, Fact::Bounded);
                    set(state, dst, f);
                }
                Eff::Shl { dst, by } => {
                    // A left shift that cannot carry out: `v < n ⇒ v·2^by ≤ (n−1)·2^by`.
                    // Scaling a dynamic `FnTableIdx` by 8 (`shl r, 3`) yields `FnTableOff`.
                    let f = match fact(state, dst) {
                        Fact::FnTableIdx if by == 3 => Fact::FnTableOff,
                        f @ Fact::Bounded(_) => max_value(f)
                            .and_then(|m| m.checked_mul(1 << by))
                            .and_then(|m| m.checked_add(1))
                            .map_or(Fact::Unknown, Fact::Bounded),
                        _ => Fact::Unknown,
                    };
                    set(state, dst, f);
                }
                Eff::ImulImm { dst, src, imm } => {
                    // 64-bit `imul dst, src, imm`: a non-negative immediate preserves a bound when
                    // the product cannot carry out (`v < n ⇒ v·k ≤ (n−1)·k`).
                    let f = if !imm_ok {
                        Fact::Unknown
                    } else if imm == 0 {
                        Fact::Const(0)
                    } else {
                        match fact(state, src) {
                            Fact::FnTableIdx if imm == 8 => Fact::FnTableOff,
                            Fact::Const(c) => Fact::Const(c.wrapping_mul(imm)),
                            f @ Fact::Bounded(_) if imm > 0 => max_value(f)
                                .and_then(|m| m.checked_mul(imm as u64))
                                .and_then(|m| m.checked_add(1))
                                .map_or(Fact::Unknown, Fact::Bounded),
                            _ => Fact::Unknown,
                        }
                    };
                    set(state, dst, f);
                }
                Eff::Wr32(mut mask) => {
                    while mask != 0 {
                        let r = mask.trailing_zeros() as u8;
                        mask &= mask - 1;
                        set(state, r, Fact::Bounded(W32));
                    }
                }
                Eff::Cmov { dst, cc, w } => {
                    let src = d.operands.rm_reg;
                    let f = cmov_fact(
                        flags,
                        w,
                        cc,
                        (sym_of(dst), fact(state, dst)),
                        (
                            src.map(sym_of),
                            src.map_or(Fact::Unknown, |s| fact(state, s)),
                        ),
                        ctx.guest.window,
                    );
                    set(state, dst, f);
                }
                Eff::Lea { dst, w: 4 } => set(state, dst, Fact::Bounded(W32)),
                Eff::Lea { dst, w: 8 } => {
                    let f = match d.operands.mem {
                        // A patched displacement names a symbol, not the function's rodata.
                        Some(m) if m.rip => {
                            ctx.rip_target(&d, end).map_or(Fact::Unknown, Fact::RipRel)
                        }
                        Some(m) => addr_fact(&m, state, ctx),
                        None => Fact::Unknown,
                    };
                    set(state, dst, f);
                }
                Eff::Lea { dst, .. } => set(state, dst, Fact::Unknown),
                Eff::LoadReg { dst } => {
                    let f = if let Some(off) = slot8 {
                        state.slot_get(off)
                    } else {
                        if matches!(ctx.guest.abi, Abi::Kernel { .. }) {
                            loaded_type_id = d
                                .operands
                                .mem
                                .and_then(|m| record_of_type_id(state, &m, &sym, &ctx.guest))
                                .map(|r| (dst, r));
                        }
                        d.operands
                            .mem
                            .map_or(Fact::Unknown, |m| load_fact(state, &m, &ctx.guest))
                    };
                    set(state, dst, f);
                }
                Eff::LoadZx32 { dst } => {
                    #[cfg(test)]
                    if ctx.guest.abi == Abi::Legacy {
                        loaded_type_id = d
                            .operands
                            .mem
                            .and_then(|m| record_of_type_id(state, &m, &sym, &ctx.guest))
                            .map(|r| (dst, r));
                    }
                    set(state, dst, Fact::Unknown);
                }
                Eff::Zext { dst, bound, low } => {
                    let ub = low
                        .filter(|_| d.operands.mem.is_none())
                        .map_or(bound, |r| u32::from(low_byte(fact(state, r))).min(bound));
                    set(state, dst, Fact::Bounded(u64::from(ub)));
                }
                Eff::SetByte { dst } => {
                    // `setcc` writes 0 or 1 to the low byte and keeps the rest: a register below 256
                    // is then below 2, and any other has a low byte below 2.
                    let f = match max_value(fact(state, dst)) {
                        Some(m) if m < 256 => Fact::Bounded(2),
                        _ => Fact::LowByte(2),
                    };
                    set(state, dst, f);
                }
                Eff::LoadSx32 { dst } => {
                    let f = d
                        .operands
                        .mem
                        .map_or(Fact::Unknown, |m| table_entry(state, &m, ctx));
                    set(state, dst, f);
                }
                Eff::Push { src } => {
                    // `[rsp − 8] := src; rsp −= 8` — the pushed fact is read before rsp moves.
                    let f = src.map_or(Fact::Unknown, |s| fact(state, s));
                    let rsp = match fact(state, reg::RSP) {
                        Fact::Stack(Some(o)) => {
                            state.slot_write_8(o - 8, f);
                            slot_vals.retain(|&(x, _)| x >= o || x + 8 <= o - 8);
                            frame_write(FrameWrite::At {
                                lo: o - 8,
                                hi: o,
                                fact: f,
                            });
                            Fact::Stack(Some(o - 8))
                        }
                        Fact::Stack(None) => {
                            state.clear_slots();
                            slot_vals.clear();
                            frame_write(FrameWrite::Anywhere);
                            Fact::Stack(None)
                        }
                        _ => {
                            frame_write(FrameWrite::Anywhere);
                            Fact::Unknown
                        }
                    };
                    set(state, reg::RSP, rsp);
                }
                Eff::Pop { dst } => {
                    // `dst := [rsp]; rsp += 8` (a `pop rsp` keeps the loaded value).
                    let (f, rsp) = match fact(state, reg::RSP) {
                        Fact::Stack(Some(o)) => (state.slot_get(o), Fact::Stack(Some(o + 8))),
                        Fact::Stack(None) => (Fact::Unknown, Fact::Stack(None)),
                        _ => (Fact::Unknown, Fact::Unknown),
                    };
                    set(state, reg::RSP, rsp);
                    match dst {
                        Some(r) => set(state, r, f),
                        // `pop [mem]`: a frame store whose address is taken after the pop, so forget
                        // every slot — and every slot identity, which `State::copies` carries out.
                        None => {
                            state.clear_slots();
                            slot_vals.clear();
                            frame_write(FrameWrite::Anywhere);
                        }
                    }
                }
                Eff::StoreReg { .. }
                | Eff::WrReg
                | Eff::WrRm
                | Eff::Wr(_)
                | Eff::NoGp
                | Eff::Nop => {}
            }
            if matches!(d.kind, Kind::DirectCall | Kind::IndirectCall) {
                // A call runs its callee's contract: the registers it clobbers become unknown (below),
                // the rest keep their facts, the flags are forgotten, and rsp moves by what the
                // callee pops. An unidentified callee is a finding, and is taken to clobber the SysV
                // set and pop an unknown amount.
                let callee = match d.kind {
                    Kind::DirectCall => ctx.call_reloc(pos, &d).and_then(|r| r.callee),
                    _ => indirect_callee(state, &d, ctx),
                };
                if let Some(f) = findings.as_deref_mut() {
                    if callee.is_none() && d.kind == Kind::IndirectCall {
                        f.push(Finding {
                            at: pos,
                            why: "indirect call to an unidentified callee".into(),
                        });
                    }
                    // A call pushes the return address below the frame and enters a callee that
                    // relies on the limit, so the overflow check must dominate it (I5). The
                    // exception is a prologue/trap **safepoint** (`Contract::safepoint`): it rides a
                    // path the check does not dominate but the same `RED_ZONE` margin covers (like the
                    // pre-check register spills, `STACK_GUARD.md`). Two carry the flag: the fuel refill
                    // (a bounded `PreserveAll` call in `emit_fuel_check`, which `emit_stack_check`
                    // follows) and `emit_trap`'s `-g` `trap_capture` call on each trap path. The signal
                    // delivery calls are *not* exempt: `emit_signal_check` now follows the stack check
                    // (#932), so they are dominated like any body call.
                    if !state.checked && !callee.is_some_and(|c| c.safepoint) {
                        f.push(Finding {
                            at: pos,
                            why: "call not dominated by the stack-overflow check".into(),
                        });
                    }
                }
                let c = callee.unwrap_or(Contract {
                    clobbers: SYSV_CLOBBERS,
                    pops: None,
                    abi: CallAbi::SysV,
                    args: &[],
                    safepoint: false,
                    ret: Ret::Unknown,
                });
                ret = c.ret;
                if let Some(f) = findings.as_deref_mut() {
                    check_args(&c, state, pos, f);
                }
                // The caller's slots survive the call: an **identified** callee writes the caller's
                // stack only through a write-buffer pointer its contract tags (#2534, §2a handler
                // hygiene) — a guest callee writes only its own frame (below this `rsp`, claim item 4,
                // the induction) and so tags none; a host callee tags exactly the buffers it was
                // handed. So drop exactly those tagged buffers' slots and let the context-pointer
                // spills (`mem_base`, `vmctx`, the fuel cell, …) survive. Only an **unidentified**
                // callee (an empty fallback contract, target unknown) could write anywhere, so there
                // a frame pointer in an argument register forces a full data-slot clear — sound but
                // imprecise. For an identified callee, a frame pointer in a register past its tagged
                // arguments is caller scratch, not something it writes through, and is ignored (e.g. a
                // `mem_base`/fuel-cell pointer left in an argument register across a `call.dyn`, whose
                // Tail-CC guest callee has no tagged buffers — #2739: keying this clear on
                // `args.is_empty()` instead of identification dropped that spill and cascaded).
                // (`ReturnArea`, the caller's own `sret` area, is outside this frame, so a callee
                // handed it writes the caller's result slots, not ours.)
                let conservative = callee.is_none();
                let mut unexpected = false;
                let mut buffers = [(0i64, 0i64); 6];
                let mut nbuf = 0usize;
                let nargs = c.arg_regs().len().max(c.args.len());
                for i in 0..nargs {
                    let f = call_arg_fact(state, &c, i);
                    match c.args.get(i) {
                        Some(ArgTag::StackSlot { len, write: true }) => match f {
                            Fact::Stack(Some(off)) if nbuf < buffers.len() => {
                                buffers[nbuf] = (off, off.saturating_add(i64::from(*len)));
                                nbuf += 1;
                            }
                            // A write buffer at an unknown offset (or past the fixed buffer list):
                            // clear conservatively.
                            _ => unexpected = true,
                        },
                        // A read buffer: the host doesn't write our stack through it, nor does the
                        // trap capture through the frame pointer it walks from.
                        Some(ArgTag::StackSlot { write: false, .. } | ArgTag::FramePointer) => {}
                        // Another tagged argument (a window value, vmctx, a guest value): a frame
                        // pointer where the contract expects none is unexpected.
                        Some(_) => unexpected |= matches!(f, Fact::Stack(_)),
                        // Past the contract's arguments: scratch, unless the callee is unidentified.
                        // (`ReturnArea`, the caller's own `sret` area, is never one of our slots.)
                        None => unexpected |= conservative && matches!(f, Fact::Stack(_)),
                    }
                }
                if c.abi == CallAbi::Win64 {
                    // Win64 callees may spill register arguments into the caller's 32-byte home
                    // space `[rsp, rsp + 32)` and reuse any outgoing stack-argument slots.
                    if let Fact::Stack(Some(cur)) = fact(state, reg::RSP) {
                        let extra = c.args.len().saturating_sub(4).saturating_mul(8) as i64;
                        let hi = cur.saturating_add(32).saturating_add(extra);
                        state.clobber(cur, hi);
                        slot_vals.retain(|&(o, _)| o >= hi || o + 8 <= cur);
                        frame_write(FrameWrite::At {
                            lo: cur,
                            hi,
                            fact: Fact::Unknown,
                        });
                    } else {
                        unexpected = true;
                    }
                }
                if unexpected {
                    state.clear_data_slots();
                    slot_vals.clear();
                    frame_write(FrameWrite::DataAnywhere);
                } else {
                    for &(lo, hi) in &buffers[..nbuf] {
                        state.clobber(lo, hi);
                        slot_vals.retain(|&(o, _)| o >= hi || o + 8 <= lo);
                        frame_write(FrameWrite::At {
                            lo,
                            hi,
                            fact: Fact::Unknown,
                        });
                    }
                }
                // `_setjmp` returns again whenever a `_longjmp` re-enters it, with `rsp` and the
                // callee-saved registers as at the call (from the `jmp_buf`, so their facts hold)
                // but each frame slot holding its latest write, which can come from anywhere after
                // this return. So a slot keeps only the fact every write to it implies
                // (`ctx.reentry`, which verify checks against every write), and no register stays
                // tied to a slot: a callee-saved one can come from an older execution of the call
                // than the slot's latest write (#2801).
                if c.ret == Ret::Twice {
                    if let Some(reentry) = ctx.reentry {
                        state.slots = state
                            .slots
                            .iter()
                            .filter_map(|s| {
                                let k = reentry.iter().find(|r| r.off == s.off)?;
                                let fact = s.fact.meet(k.fact);
                                (fact != Fact::Unknown).then_some(Slot { off: s.off, fact })
                            })
                            .collect();
                    }
                    slot_vals.clear();
                }
                let rsp = match (fact(state, reg::RSP), c.pops) {
                    (Fact::Stack(Some(h)), Some(p)) => Fact::Stack(h.checked_add(i64::from(p))),
                    (Fact::Stack(_), _) => Fact::Stack(None),
                    _ => Fact::Unknown,
                };
                set(state, reg::RSP, rsp);
                let c_clob = c.clobbers as u16;
                written = c_clob | bit(reg::RSP);
                defined |= !c_clob;
            }
            let mut clob = written & !defined;
            while clob != 0 {
                let r = clob.trailing_zeros() as usize;
                clob &= clob - 1;
                state.regs[r] = Fact::Unknown;
            }
            if ret == Ret::JmpBuf {
                state.regs[reg::RAX as usize] = Fact::JmpBuf;
            }
            // The symbolic values: a 64-bit copy keeps the source's, a constant offset moves it, and
            // any other write makes a fresh one.
            let offset = |r: u8, by: Option<i64>| {
                let s = sym_of(r);
                by.and_then(|b| s.off.checked_add(b))
                    .map(|off| Sym { id: s.id, off })
            };
            let reloaded = match (d.eff, slot8) {
                (Eff::LoadReg { dst }, Some(off)) => Some((dst, off)),
                _ => None,
            };
            if let (Eff::StoreReg { src, w: 8 }, Some(off)) = (d.eff, slot8) {
                slot_vals.push((off, sym_of(src)));
            }
            let kept = match d.eff {
                Eff::LoadReg { dst } => reloaded.and_then(|(_, off)| {
                    let s = slot_vals.iter().find(|&&(o, _)| o == off)?.1;
                    Some((dst, Some(s)))
                }),
                Eff::MovReg { dst, src } => Some((dst, Some(sym_of(src)))),
                Eff::Lea { dst, w: 8 } => lea_tie.map(|s| (dst, Some(s))),
                Eff::Alu { dst, alu, src, imm } => match (alu, alu_k, src.to_opnd(imm), dst_k) {
                    (Alu::Add, Some(k), ..) => Some((dst, offset(dst, Some(k)))),
                    (Alu::Sub, Some(k), ..) => Some((dst, offset(dst, k.checked_neg()))),
                    // A destination holding a constant `c`: `dst + s` is `s + c`. D63 compares
                    // `v = x − k` and selects `x + c'`, computed as `mov r, c'; add r, x` (#2799).
                    (Alu::Add, None, Opnd::Reg(s), Some(c)) => Some((dst, offset(s, Some(c)))),
                    // Two non-constant registers: `dst + s` shares `Vn::Sum` with `lea [dst + s + disp]`.
                    (Alu::Add, None, Opnd::Reg(s), None) => {
                        let (a, c) = (sym_of(dst), sym_of(s));
                        a.off.checked_add(c.off).map(|off| {
                            let key = Vn::Sum(a.id.min(c.id), a.id.max(c.id));
                            let id = value_number(vn, &mut next_id, key);
                            (dst, Some(Sym { id, off }))
                        })
                    }
                    // `and r, k` masks `r` — a deterministic function of `r`, so two `and`s of one
                    // value with the same mask are equal (D63 masks both its compared and its index,
                    // #2858). Value-numbered by the input value and the mask.
                    (Alu::And, Some(k), ..) => {
                        let id = value_number(vn, &mut next_id, Vn::Mask(sym_of(dst), k));
                        Some((dst, Some(Sym { id, off: 0 })))
                    }
                    _ => None,
                },
                _ => None,
            };
            let mut wr = written;
            while wr != 0 {
                let r = wr.trailing_zeros() as usize;
                wr &= wr - 1;
                sym[r] = Sym {
                    id: next_id,
                    off: 0,
                };
                next_id += 1;
            }
            if let Some((dst, Some(s))) = kept {
                sym[dst as usize & 15] = s;
            } else if let Some((dst, off)) = reloaded {
                slot_vals.push((off, sym[dst as usize & 15]));
            }
            if let Some((dst, entry)) = loaded_type_id {
                type_id = Some((sym[dst as usize & 15], entry));
            }
            if !matches!(
                d.eff,
                Eff::Cmp { .. } | Eff::TestReg { .. } | Eff::Alu { alu: Alu::Sub, .. }
            ) && !d.keeps_flags
            {
                flags = None;
                sc_cmp = None;
            }
            if (written & bit(reg::RSP)) != 0 {
                rsp_dirty = true;
            }
        }
        if !export_ties {
            state.clear_copies();
            state.slot_copies.clear();
            state.slot_lin.clear();
        } else {
            // Fast path when no spill slots or value-numbered expressions exist: check whether
            // any two registers share a symbolic id before touching the 256-byte `copies` array.
            let mut fast_empty = false;
            if slot_vals.is_empty() && vn.is_empty() {
                let mut seen = 0u64;
                let mut has_dup_reg = false;
                for s in &sym {
                    let b = 1u64 << (s.id & 63);
                    if (seen & b) != 0 {
                        has_dup_reg = true;
                        break;
                    }
                    seen |= b;
                }
                if !has_dup_reg {
                    state.clear_copies();
                    state.slot_copies.clear();
                    state.slot_lin.clear();
                    fast_empty = true;
                }
            }
            if !fast_empty {
                // Carry the identity out: prefer a register's incoming slot representative (when still valid)
                // so extra spills or `slot_copies` inside a loop never flip a register's tie across a meet;
                // otherwise pick any matching frame slot, or the lowest-numbered register `base < r`.
                let in_copies_mask = state.copies_mask;
                if in_copies_mask != 0 {
                    scratch.in_copies = state.copies;
                }
                let in_copies = &scratch.in_copies;
                // 64-bit bloom filter over `slot_vals` symbolic ids: skips scanning `slot_vals` for every
                // register whose id is absent, and detects duplicate slot ids so `slot_copies` skips
                // sorting completely when every slot holds a distinct symbolic id.
                let mut slot_id_bits = 0u64;
                let mut has_dup_slot_id = false;
                for &(_, s) in slot_vals.iter() {
                    let b = 1u64 << (s.id & 63);
                    if (slot_id_bits & b) != 0 {
                        has_dup_slot_id = true;
                    }
                    slot_id_bits |= b;
                }
                let mut seen_reg_ids = 0u64;
                let mut new_copies_mask = 0u16;
                for r in 0..16 {
                    let sr = sym[r];
                    let id_bit = 1u64 << (sr.id & 63);
                    let from_slot = if (slot_id_bits & id_bit) != 0 {
                        let tie_slot = |o: i64, s: Sym| {
                            (s.id == sr.id)
                                .then(|| {
                                    let off = i16::try_from(o).ok()?;
                                    let disp = sr
                                        .off
                                        .checked_sub(s.off)
                                        .and_then(|d| i32::try_from(d).ok())?;
                                    Some(CopyOf::Slot(off, disp))
                                })
                                .flatten()
                        };
                        if (in_copies_mask & (1u16 << r)) != 0 {
                            in_copies[r].and_then(|c| match c {
                                CopyOf::Slot(prev_o, _) => slot_vals
                                    .iter()
                                    .find(|&&(o, _)| o == i64::from(prev_o))
                                    .and_then(|&(o, s)| tie_slot(o, s)),
                                CopyOf::Reg(..) | CopyOf::Lin { .. } => None,
                            })
                        } else {
                            None
                        }
                        .or_else(|| slot_vals.iter().find_map(|&(o, s)| tie_slot(o, s)))
                    } else {
                        None
                    };
                    let res = from_slot.or_else(|| {
                        if (seen_reg_ids & id_bit) == 0 {
                            return None;
                        }
                        (0..r).find_map(|base| {
                            let sb = sym[base];
                            (sb.id == sr.id)
                                .then(|| {
                                    let disp = sr
                                        .off
                                        .checked_sub(sb.off)
                                        .and_then(|d| i32::try_from(d).ok())?;
                                    Some(CopyOf::Reg(base as u8, disp))
                                })
                                .flatten()
                        })
                    });
                    seen_reg_ids |= id_bit;
                    if res.is_some() {
                        state.copies[r] = res;
                        new_copies_mask |= 1u16 << r;
                    } else if (in_copies_mask & (1u16 << r)) != 0 {
                        state.copies[r] = None;
                    }
                }
                state.copies_mask = new_copies_mask;
                if !vn.is_empty() {
                    let find_atom = |target_id: u32,
                                     prefer: Option<Atom>,
                                     self_r: usize|
                     -> Option<(Atom, i64)> {
                        if let Some(a) = prefer {
                            let matched = match a {
                                Atom::Slot(o) => slot_vals
                                    .iter()
                                    .find(|&&(so, s)| so == i64::from(o) && s.id == target_id)
                                    .map(|&(_, s)| (a, s.off)),
                                Atom::Reg(reg)
                                    if usize::from(reg) != self_r
                                        && sym[usize::from(reg)].id == target_id =>
                                {
                                    Some((a, sym[usize::from(reg)].off))
                                }
                                _ => None,
                            };
                            if matched.is_some() {
                                return matched;
                            }
                        }
                        slot_vals
                            .iter()
                            .find_map(|&(o, s)| {
                                (s.id == target_id)
                                    .then(|| Some((Atom::Slot(i16::try_from(o).ok()?), s.off)))
                                    .flatten()
                            })
                            .or_else(|| {
                                (0..16).find_map(|reg| {
                                    (reg != self_r && sym[reg].id == target_id)
                                        .then_some((Atom::Reg(reg as u8), sym[reg].off))
                                })
                            })
                    };
                    for r in 0..16 {
                        if (state.copies_mask & (1u16 << r)) != 0 {
                            continue;
                        }
                        let sr = sym[r];
                        let Some(&(key, _)) = vn.iter().find(|&&(_, id)| id == sr.id) else {
                            continue;
                        };
                        let prev = if (in_copies_mask & (1u16 << r)) != 0 {
                            match in_copies[r] {
                                Some(CopyOf::Lin { base, index, .. }) => Some((base, index)),
                                _ => None,
                            }
                        } else {
                            None
                        };
                        let lin = match key {
                            Vn::Sum(id_a, id_b) => {
                                let (pa, pb) = match prev {
                                    Some((Some(p1), p2)) => {
                                        let p1_is_a = match p1 {
                                            Atom::Slot(o) => slot_vals
                                                .iter()
                                                .any(|&(so, s)| so == i64::from(o) && s.id == id_a),
                                            Atom::Reg(reg) => sym[usize::from(reg)].id == id_a,
                                        };
                                        if p1_is_a {
                                            (Some(p1), Some(p2))
                                        } else {
                                            (Some(p2), Some(p1))
                                        }
                                    }
                                    _ => (None, None),
                                };
                                find_atom(id_a, pa, r).zip(find_atom(id_b, pb, r)).and_then(
                                    |((a1, o1), (a2, o2))| {
                                        let disp = sr
                                            .off
                                            .checked_sub(o1)?
                                            .checked_sub(o2)
                                            .and_then(|d| i32::try_from(d).ok())?;
                                        let (base, index) =
                                            if a1 <= a2 { (a1, a2) } else { (a2, a1) };
                                        Some(CopyOf::Lin {
                                            base: Some(base),
                                            index,
                                            scale: 1,
                                            disp,
                                        })
                                    },
                                )
                            }
                            Vn::Scaled {
                                base: Some(id_b),
                                index: id_i,
                                scale,
                            } => {
                                let (pb, pi) = prev.map_or((None, None), |(b, i)| (b, Some(i)));
                                find_atom(id_b, pb, r).zip(find_atom(id_i, pi, r)).and_then(
                                    |((ab, ob), (ai, oi))| {
                                        let scaled_oi = oi.checked_mul(i64::from(scale))?;
                                        let disp = sr
                                            .off
                                            .checked_sub(ob)?
                                            .checked_sub(scaled_oi)
                                            .and_then(|d| i32::try_from(d).ok())?;
                                        Some(CopyOf::Lin {
                                            base: Some(ab),
                                            index: ai,
                                            scale,
                                            disp,
                                        })
                                    },
                                )
                            }
                            Vn::Scaled {
                                base: None,
                                index: id_i,
                                scale,
                            } => {
                                let pi = prev.map(|(_, i)| i);
                                find_atom(id_i, pi, r).and_then(|(ai, oi)| {
                                    let scaled_oi = oi.checked_mul(i64::from(scale))?;
                                    let disp = sr
                                        .off
                                        .checked_sub(scaled_oi)
                                        .and_then(|d| i32::try_from(d).ok())?;
                                    Some(CopyOf::Lin {
                                        base: None,
                                        index: ai,
                                        scale,
                                        disp,
                                    })
                                })
                            }
                            Vn::Mask(..) => None,
                        };
                        if let Some(c) = lin {
                            state.copies[r] = Some(c);
                            state.copies_mask |= 1u16 << r;
                        }
                    }
                    // Keep every `CopyOf::Lin` that resolves acyclically in topological order; drop only
                    // ties that participate in a cycle (guaranteeing the block-entry pass resolves all).
                    if state.copies_mask != 0 {
                        let mut resolved = 0u16;
                        for (r, tie) in state.copies.iter().enumerate() {
                            if !matches!(tie, Some(CopyOf::Lin { .. }))
                                && !matches!(
                                    tie,
                                    Some(CopyOf::Reg(b, _))
                                        if usize::from(*b) < r && (resolved & bit(*b)) == 0
                                )
                            {
                                resolved |= bit(r as u8);
                            }
                        }
                        loop {
                            let mut progressed = false;
                            for (r, tie) in state.copies.iter().enumerate() {
                                if (resolved & bit(r as u8)) != 0 {
                                    continue;
                                }
                                let ready = match *tie {
                                    Some(CopyOf::Reg(b, _)) if usize::from(b) < r => {
                                        (resolved & bit(b)) != 0
                                    }
                                    Some(CopyOf::Lin { base, index, .. }) => {
                                        let ok = |a: Atom| match a {
                                            Atom::Slot(_) => true,
                                            Atom::Reg(reg) => {
                                                usize::from(reg) != r && (resolved & bit(reg)) != 0
                                            }
                                        };
                                        base.is_none_or(ok) && ok(index)
                                    }
                                    _ => true,
                                };
                                if ready {
                                    resolved |= bit(r as u8);
                                    progressed = true;
                                }
                            }
                            if !progressed {
                                break;
                            }
                        }
                        let mut drop_mask = state.copies_mask & !resolved;
                        while drop_mask != 0 {
                            let r = drop_mask.trailing_zeros() as usize;
                            drop_mask &= drop_mask - 1;
                            state.copies[r] = None;
                            state.copies_mask &= !(1u16 << r);
                        }
                    }
                }
                // Build `state.slot_copies` in `O(n log n)` via `scratch.slot_id_buf` sorted by `(id, off)`,
                // skipping completely when `has_dup_slot_id` proves no two slots share a symbolic id.
                state.slot_copies.clear();
                if has_dup_slot_id {
                    scratch.slot_id_buf.clear();
                    for &(o, s) in slot_vals.iter() {
                        scratch.slot_id_buf.push((s.id, o, s.off));
                    }
                    scratch
                        .slot_id_buf
                        .sort_unstable_by_key(|&(id, o, _)| (id, o));
                    let mut k = 0usize;
                    let n = scratch.slot_id_buf.len();
                    while k < n {
                        let id = scratch.slot_id_buf[k].0;
                        let mut end = k + 1;
                        while end < n && scratch.slot_id_buf[end].0 == id {
                            end += 1;
                        }
                        if end - k > 1 {
                            let run = &scratch.slot_id_buf[k..end];
                            for idx in 1..run.len() {
                                let (_, o, sd_off) = run[idx];
                                let Ok(dst) = i16::try_from(o) else {
                                    continue;
                                };
                                for &(_, bo, sb_off) in &run[..idx] {
                                    if bo < o {
                                        if let (Ok(src), Some(disp)) = (
                                            i16::try_from(bo),
                                            sd_off
                                                .checked_sub(sb_off)
                                                .and_then(|d| i32::try_from(d).ok()),
                                        ) {
                                            state.slot_copies.push((dst, src, disp));
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        k = end;
                    }
                    state.slot_copies.sort_unstable_by_key(|&(dst, _, _)| dst);
                }
                state.slot_lin.clear();
                if !vn.is_empty() && !slot_vals.is_empty() {
                    slot_vals.sort_unstable_by_key(|&(o, _)| o);
                    let vn_rank = |id: u32| vn.iter().position(|&(_, vid)| vid == id);
                    let find_slot_atom =
                        |target_id: u32, self_o: i64, self_rank: usize| -> Option<(Atom, i64)> {
                            if vn_rank(target_id).is_some_and(|r| r >= self_rank) {
                                return None;
                            }
                            slot_vals.iter().find_map(|&(o, s)| {
                                (o != self_o && s.id == target_id)
                                    .then(|| Some((Atom::Slot(i16::try_from(o).ok()?), s.off)))
                                    .flatten()
                            })
                        };
                    for &(o, sr) in slot_vals.iter() {
                        let Ok(dst) = i16::try_from(o) else {
                            continue;
                        };
                        if state
                            .slot_copies
                            .binary_search_by_key(&dst, |&(d, _, _)| d)
                            .is_ok()
                        {
                            continue;
                        }
                        let Some(self_rank) = vn_rank(sr.id) else {
                            continue;
                        };
                        let key = vn[self_rank].0;
                        let tie = match key {
                            Vn::Sum(id_a, id_b) => find_slot_atom(id_a, o, self_rank)
                                .zip(find_slot_atom(id_b, o, self_rank))
                                .and_then(|((a1, o1), (a2, o2))| {
                                    let disp = sr
                                        .off
                                        .checked_sub(o1)?
                                        .checked_sub(o2)
                                        .and_then(|d| i32::try_from(d).ok())?;
                                    let (base, index) = if a1 <= a2 { (a1, a2) } else { (a2, a1) };
                                    Some(CopyOf::Lin {
                                        base: Some(base),
                                        index,
                                        scale: 1,
                                        disp,
                                    })
                                }),
                            Vn::Scaled {
                                base: Some(id_b),
                                index: id_i,
                                scale,
                            } => find_slot_atom(id_b, o, self_rank)
                                .zip(find_slot_atom(id_i, o, self_rank))
                                .and_then(|((ab, ob), (ai, oi))| {
                                    let scaled_oi = oi.checked_mul(i64::from(scale))?;
                                    let disp = sr
                                        .off
                                        .checked_sub(ob)?
                                        .checked_sub(scaled_oi)
                                        .and_then(|d| i32::try_from(d).ok())?;
                                    Some(CopyOf::Lin {
                                        base: Some(ab),
                                        index: ai,
                                        scale,
                                        disp,
                                    })
                                }),
                            Vn::Scaled {
                                base: None,
                                index: id_i,
                                scale,
                            } => find_slot_atom(id_i, o, self_rank).and_then(|(ai, oi)| {
                                let scaled_oi = oi.checked_mul(i64::from(scale))?;
                                let disp = sr
                                    .off
                                    .checked_sub(scaled_oi)
                                    .and_then(|d| i32::try_from(d).ok())?;
                                Some(CopyOf::Lin {
                                    base: None,
                                    index: ai,
                                    scale,
                                    disp,
                                })
                            }),
                            Vn::Mask(..) => None,
                        };
                        if let Some(tie) = tie {
                            state.slot_lin.push((dst, tie));
                        }
                    }
                }
            }
        }
        // Two terminating branches refine one out-edge — only `regs` and `checked` ever differ
        // between `taken` and `fall`, and only on ~2% of blocks (`DirectJcc` with a refining cmp).
        // Materialize `scratch.taken_regs` lazily only when a `DirectJcc` actually mutates an edge.
        let mut has_taken_override = false;
        let mut taken_checked = false;
        let mut decided = None;
        if let Some(Kind::DirectJcc { cc, .. }) = insns.last().map(|&(_, d)| d.kind) {
            if let Some(flipped) = sc_cmp {
                match (flipped, cc) {
                    (false, 0x2) | (true, 0x7) if !state.checked => {
                        if !has_taken_override {
                            scratch.taken_regs = state.regs;
                            taken_checked = state.checked;
                            has_taken_override = true;
                        }
                        state.checked = true;
                    }
                    (false, 0x3) | (true, 0x6) if !state.checked => {
                        if !has_taken_override {
                            scratch.taken_regs = state.regs;
                            has_taken_override = true;
                        }
                        taken_checked = true;
                    }
                    _ => {}
                }
            }
            if let Some(f) = flags {
                if let (cc @ (0x4 | 0x5), Some((loaded, record))) = (cc, type_id) {
                    if let Some(ty) = compared_type(f, loaded, &ctx.guest) {
                        if cc == 0x4 {
                            if !has_taken_override {
                                scratch.taken_regs = state.regs;
                                taken_checked = state.checked;
                                has_taken_override = true;
                            }
                            for (fa, &sy) in scratch.taken_regs.iter_mut().zip(&sym) {
                                if sy == record && matches!(*fa, Fact::Record(_)) {
                                    *fa = Fact::Record(Some(ty));
                                }
                            }
                        } else {
                            let saved_regs = state.regs;
                            let saved_checked = state.checked;
                            let mut changed = false;
                            for (fa, &sy) in state.regs.iter_mut().zip(&sym) {
                                if sy == record && matches!(*fa, Fact::Record(_)) {
                                    *fa = Fact::Record(Some(ty));
                                    changed = true;
                                }
                            }
                            if changed && !has_taken_override {
                                scratch.taken_regs = saved_regs;
                                taken_checked = saved_checked;
                                has_taken_override = true;
                            }
                        }
                    }
                }
                if let (Some(s), None, Some(k), None) =
                    (f.lhs.sym, f.lhs.konst, f.rhs.konst, f.rhs.sym)
                {
                    let plan = match cc {
                        0x2 => Some((true, k)),
                        0x3 => Some((false, k)),
                        0x6 => k.checked_add(1).map(|b| (true, b)),
                        0x7 => k.checked_add(1).map(|b| (false, b)),
                        _ => None,
                    };
                    if let Some((on_taken, bound)) = plan {
                        let bits = 8 * u32::from(f.w);
                        let refine_reg = |fa: &mut Fact| -> bool {
                            let whole =
                                bits >= 64 || max_value(*fa).is_some_and(|m| m >> bits == 0);
                            if !whole {
                                return false;
                            }
                            let next = match *fa {
                                Fact::Bounded(b) => Fact::Bounded(b.min(bound)),
                                Fact::Unknown | Fact::Confined { .. } => Fact::Bounded(bound),
                                Fact::DynConfined {
                                    margin,
                                    bound: prev,
                                } => Fact::DynConfined {
                                    margin,
                                    bound: Some(prev.map_or(bound, |p| p.min(bound))),
                                },
                                other => other,
                            };
                            if next != *fa {
                                *fa = next;
                                true
                            } else {
                                false
                            }
                        };
                        if on_taken {
                            for (r, &sy) in sym.iter().enumerate() {
                                if sy == s {
                                    if !has_taken_override {
                                        let mut cand = state.regs[r];
                                        if refine_reg(&mut cand) {
                                            scratch.taken_regs = state.regs;
                                            taken_checked = state.checked;
                                            scratch.taken_regs[r] = cand;
                                            has_taken_override = true;
                                        }
                                    } else {
                                        refine_reg(&mut scratch.taken_regs[r]);
                                    }
                                }
                            }
                        } else {
                            let mut saved_first = false;
                            for (r, &sy) in sym.iter().enumerate() {
                                if sy == s {
                                    let old = state.regs[r];
                                    if refine_reg(&mut state.regs[r])
                                        && !has_taken_override
                                        && !saved_first
                                    {
                                        scratch.taken_regs = state.regs;
                                        scratch.taken_regs[r] = old;
                                        taken_checked = state.checked;
                                        saved_first = true;
                                    }
                                }
                            }
                            if saved_first {
                                has_taken_override = true;
                            }
                        }
                    }
                }
                decided = f.decide(cc);
            }
        }
        OutMeta {
            decided,
            has_taken_override,
            taken_checked,
        }
    }

    /// A block's out-states: `fall` on every non-refining edge, plus optional `taken_override`
    /// `(regs, checked)` when a terminating `jcc` refines the taken edge (~2% of blocks). All
    /// heap-backed fields (`slots`, `copies`, `slot_copies`, `slot_lin`) are identical on both
    /// edges and live once in `fall`. When the state decides the branch, `decided` says which way
    /// it goes, and the other edge carries no state: a block only it reaches is dead.
    #[derive(Clone, PartialEq, Eq)]
    struct Out {
        fall: State,
        taken_override: Option<([Fact; 16], bool)>,
        decided: Option<bool>,
    }

    impl Out {
        #[inline]
        fn from_meta(fall: State, taken_regs: &[Fact; 16], meta: OutMeta) -> Out {
            Out {
                fall,
                taken_override: meta
                    .has_taken_override
                    .then_some((*taken_regs, meta.taken_checked)),
                decided: meta.decided,
            }
        }

        #[inline]
        fn as_view(&self) -> OutView<'_> {
            match &self.taken_override {
                Some((regs, checked)) => OutView {
                    fall: &self.fall,
                    taken_regs: regs,
                    meta: OutMeta {
                        decided: self.decided,
                        has_taken_override: true,
                        taken_checked: *checked,
                    },
                },
                None => OutView {
                    fall: &self.fall,
                    taken_regs: &self.fall.regs,
                    meta: OutMeta {
                        decided: self.decided,
                        has_taken_override: false,
                        taken_checked: false,
                    },
                },
            }
        }
    }

    /// The record `mov` reads the type id of, if `m` addresses a record's type-id field (`+0` under
    /// both `Abi::Legacy` (`u32`) and `Abi::Kernel` (`u64` — `#2680`)): its symbolic id.
    fn record_of_type_id(state: &State, m: &Mem, sym: &[Sym; 16], _guest: &Guest) -> Option<Sym> {
        let b = m.base?;
        let bf = state.regs[b as usize & 15];
        (matches!(bf, Fact::Record(_)) && m.index.is_none() && m.disp == 0)
            .then(|| sym[b as usize & 15])
    }

    /// The type index a compare tests the loaded type id `loaded` against: under `Abi::Legacy`,
    /// the compared `u32` constant directly; under `Abi::Kernel`, the index into `guest.types`
    /// matching the compared 64-bit structural `TypeId` hash (`u32::MAX` for an unmatched hash,
    /// which is an unreachable dead-edge sentinel like `NO_MATCH`).
    fn compared_type(f: Cmp, loaded: Sym, guest: &Guest) -> Option<u32> {
        let k = if f.lhs.sym == Some(loaded) {
            f.rhs.konst?
        } else if f.rhs.sym == Some(loaded) {
            f.lhs.konst?
        } else {
            return None;
        };
        resolve_type_id(k, guest)
    }

    /// The contract of the fuel cell's refill (a `PreserveAll` trampoline with no result) and of its
    /// `remaining` (a C function).
    // Each takes the fuel cell pointer alone (never a frame pointer), so the contract lists that one
    // argument — a scratch frame pointer left in another register is then not mistaken for a buffer.
    // The host writes the cell it is handed, so it must be the context's (#2534).
    #[cfg(test)]
    const FUEL_REFILL: Contract = Contract {
        clobbers: 0,
        pops: Some(0),
        abi: CallAbi::SysV,
        args: &[ArgTag::FuelCell],
        // The fuel refill rides the prologue fuel safepoint, before the stack check (I5).
        safepoint: true,
        ret: Ret::Unknown,
    };
    #[cfg(test)]
    const FUEL_REMAINING: Contract = Contract {
        clobbers: SYSV_CLOBBERS,
        pops: Some(0),
        abi: CallAbi::SysV,
        args: &[ArgTag::FuelCell],
        safepoint: false,
        ret: Ret::Unknown,
    };

    /// What a 64-bit load from `m` yields: the fact a tracked spill slot holds, a fn-table record (of
    /// a known type when the slot is an own function's), the code pointer of a record whose type is
    /// known, what a vmctx field points to, or a fuel cell's function.
    fn load_fact(state: &State, m: &Mem, guest: &Guest) -> Fact {
        if let Some(Some(off)) = frame_addr(state, m) {
            return state.slot_get(off);
        }
        if let Some(Ok(reach)) = table_reach(m, state) {
            // A slot at a fixed offset (no index) that an own function holds names that function's
            // record for the table's life (#2594): a direct call's callee, of the function's type.
            let own = match reach {
                TableReach::Fixed(at) if m.index.is_none() => guest.own.get((at / 8) as usize),
                _ => None,
            };
            return Fact::Record(own.copied());
        }
        let fact = |r: Option<u8>| r.map(|x| state.regs[x as usize & 15]);
        let (base, index) = (fact(m.base), fact(m.index));
        match (base, index, m.disp) {
            (Some(Fact::FnTableSlot), None, 0) => Fact::Record(None),
            (Some(Fact::Record(Some(ty))), None, 8) => Fact::FnPtr(ty),
            (Some(Fact::Record(_)), None, 16) if matches!(guest.abi, Abi::Kernel { .. }) => {
                Fact::Got
            }
            (Some(Fact::Got), None, d) => {
                if let Some(got) = guest.got {
                    if d >= 0 && d % 8 == 0 {
                        let off = d as u64;
                        if off.saturating_add(8) <= got.total_bytes && off >= got.call_start {
                            let rel = off - got.call_start;
                            let idx = (rel / 16) as usize;
                            if let Some(&ty) = got.call_sigs.get(idx) {
                                return if rel.is_multiple_of(16) {
                                    Fact::FnPtr(ty)
                                } else {
                                    Fact::Got
                                };
                            }
                        }
                    }
                }
                Fact::Unknown
            }
            (Some(Fact::Vmctx), None, d) => vmctx_field(d, guest).map_or(Fact::Unknown, |f| f.1),
            #[cfg(test)]
            (Some(Fact::Cell(Cell::Fuel)), None, d) if d == i64::from(LEGACY_FUEL_REFILL_OFF) => {
                Fact::FnAddr(FUEL_REFILL)
            }
            #[cfg(test)]
            (Some(Fact::Cell(Cell::Fuel)), None, d)
                if d == i64::from(LEGACY_FUEL_REMAINING_OFF) =>
            {
                Fact::FnAddr(FUEL_REMAINING)
            }
            _ => Fact::Unknown,
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum TableReach {
        /// Proven byte offset into `fn_table` (`<= guest.table * 8 - 8`).
        Fixed(u64),
        /// Indexed by a slot masked with `KernelVmCtx.fn_table_mask` (`< runtime fn_table.len()`).
        DynamicMask,
    }

    /// Whether `m` addresses the fn table, and if so whether it reads one whole 8-byte slot: `Ok`
    /// with either a static byte offset or a runtime-masked dynamic slot, `Err` with why not.
    fn table_reach(m: &Mem, state: &State) -> Option<Result<TableReach, &'static str>> {
        let fact = |r: Option<u8>| r.map(|x| state.regs[x as usize & 15]);
        let (index, scale) = match (fact(m.base), fact(m.index)) {
            (Some(Fact::FnTableBase), i) => (i, m.scale),
            (b, Some(Fact::FnTableBase)) if m.scale == 1 => (b, 1),
            _ => return None,
        };
        if (matches!(index, Some(Fact::FnTableIdx)) && scale == 8)
            || (matches!(index, Some(Fact::FnTableOff)) && scale == 1)
        {
            return Some(if m.disp == 0 {
                Ok(TableReach::DynamicMask)
            } else {
                Err("dynamic fn-table access with non-zero displacement")
            });
        }
        let reach = match index {
            None => Some(0),
            Some(f) if scale == 8 => max_value(f).and_then(|k| k.checked_mul(8)),
            Some(_) => None,
        };
        Some(match reach {
            None => Err("fn-table access through an index that selects no whole slot"),
            Some(_) if m.disp < 0 || m.disp % 8 != 0 => Err("fn-table access between two slots"),
            Some(r) => Ok(TableReach::Fixed(r.saturating_add(m.disp as u64))),
        })
    }

    /// The contract of what an indirect `call` (or tail-calling `jmp`) reaches: a callee whose
    /// address a relocation names (`movabs r, sym; call r`) or a fuel cell holds, or a function of the
    /// type a fn-table entry's type check proved. Anything else is unidentified.
    fn indirect_callee(state: &State, d: &Decoded, ctx: Ctx) -> Option<Contract> {
        let target = match (d.operands.mem, d.operands.rm_reg) {
            (Some(m), _) => load_fact(state, &m, &ctx.guest),
            (None, Some(r)) => state.regs[r as usize & 15],
            (None, None) => return None,
        };
        match target {
            Fact::FnAddr(c) => Some(c),
            // A verified fn-table dispatch (§3c): `FnPtr(ty)` was derived from a `Record` whose type
            // id the code checked, so the callee is a compiled guest function with the standard CC.
            // An in-range `ty` gives its exact contract (`None` only for an exotic convention — left
            // unidentified, since its stack pops are unknown and it is reachable). An out-of-range
            // `ty` is the `NO_MATCH` sentinel (§3c `type_id_of`), which no installed record carries,
            // so the matched edge is unreachable and the dispatch always traps: give it the standard
            // no-pop dispatch contract so a dead dispatch keeps `rsp` tracked rather than poisoning it
            // through a signal re-poll loop (an unidentified fallback's `pops: None` cascades). Sound
            // because that edge never executes.
            Fact::FnPtr(ty) => match ctx.guest.types.get(ty as usize) {
                Some(c) => *c,
                None => Some(FN_TABLE_DISPATCH),
            },
            _ => None,
        }
    }

    /// The contract of a verified fn-table dispatch to an out-of-range (`NO_MATCH`) type id — an
    /// always-trapping dead edge (§3c). The standard guest CC clobbers the SysV set and pops nothing.
    const FN_TABLE_DISPATCH: Contract = Contract {
        clobbers: SYSV_CLOBBERS,
        pops: Some(0),
        abi: CallAbi::SysV,
        args: &[],
        safepoint: false,
        ret: Ret::Unknown,
    };

    /// Where an explicit memory operand points in the stack frame: `Some(Some(off))` for a plain
    /// `[s + disp]` through a stack pointer `s` at a known entry-relative offset, `Some(None)` for any
    /// other access the frame might hold (a stack pointer at an unknown offset, or indexed by one),
    /// `None` for an access that cannot reach the stack.
    fn frame_addr(state: &State, m: &Mem) -> Option<Option<i64>> {
        if m.rip {
            return None;
        }
        let fact = |r: Option<u8>| r.map(|x| state.regs[x as usize & 15]);
        match (fact(m.base), fact(m.index)) {
            (Some(Fact::Stack(Some(off))), None) => Some(off.checked_add(m.disp)),
            (Some(Fact::Stack(_)), _) | (_, Some(Fact::Stack(_))) => Some(None),
            _ => None,
        }
    }

    /// Whether an instruction writes its explicit memory operand. Only the forms known to just read
    /// it say no; every other form — each SSE/AVX one among them — is taken to write it, which can
    /// only forget slots.
    fn writes_memory(d: &Decoded) -> bool {
        !d.reads_only
            && !matches!(
                d.eff,
                Eff::LoadReg { .. }
                    | Eff::LoadSx32 { .. }
                    | Eff::LoadZx32 { .. }
                    | Eff::WrReg
                    | Eff::Cmp { .. }
                    | Eff::TestReg { .. }
                    | Eff::Cmov { .. }
                    | Eff::Lea { .. }
                    | Eff::Nop
                    | Eff::Push { .. }
            )
            && !matches!(d.kind, Kind::IndirectCall | Kind::IndirectJmp)
    }

    /// An explicit memory operand's effect on the tracked slots (#2603 holes 5–6): a 64-bit store to
    /// a known frame offset records the stored register's fact there, after forgetting every slot it
    /// overlaps; any other write to the frame only forgets — the slots it may overlap, or all of them
    /// when its offset is unknown. An access that cannot reach the stack leaves the slots alone (one
    /// through a wild base is itself a policy finding). Returns the frame bytes it writes: `None` for
    /// none, `Some(None)` when where is unknown.
    fn slot_effect(state: &mut State, d: &Decoded) -> Option<FrameWrite> {
        let m = d.operands.mem?;
        if !writes_memory(d) {
            return None;
        }
        let Some(off_opt) = frame_addr(state, &m) else {
            // A write through a proven non-stack region cannot alias the stack; any other
            // (unverified/unknown) base might, so drop tracked slots (keeping `table_targets`
            // sound even without layer 3).
            let disjoint = m.rip
                || [m.base, m.index].into_iter().flatten().any(|r| {
                    matches!(
                        state.regs[r as usize & 15],
                        Fact::MemBase
                            | Fact::WinPtr(_)
                            | Fact::DynWinPtr(_)
                            | Fact::Vmctx
                            | Fact::Cell(_)
                            | Fact::ReturnArea(_)
                            | Fact::FnTableBase
                            | Fact::Record(_)
                            | Fact::PageTable
                            | Fact::RipRel(_)
                    )
                });
            if !disjoint {
                state.clear_slots();
                return Some(FrameWrite::Anywhere);
            }
            return None;
        };
        let Some(off) = off_opt else {
            state.clear_slots();
            return Some(FrameWrite::Anywhere);
        };
        let (w, fact) = match d.eff {
            Eff::StoreReg { src, w } => (
                i64::from(w),
                if w == 8 {
                    state.regs[src as usize & 15]
                } else {
                    Fact::Unknown
                },
            ),
            _ => (
                match d.width {
                    0 => MAX_ACCESS_WIDTH as i64,
                    w => i64::from(w),
                },
                Fact::Unknown,
            ),
        };
        let (lo, hi) = (off, off.saturating_add(w));
        if w == 8 {
            state.slot_write_8(lo, fact);
        } else {
            state.clobber(lo, hi);
        }
        Some(FrameWrite::At { lo, hi, fact })
    }

    /// The GP registers an instruction writes: its effect's destinations plus a call's clobbers and
    /// the `rsp` that `push`/`pop`/`call`/`ret` move. A sound superset of what it actually writes
    /// (clearing extra facts is safe; missing a real write is not) — cross-checked against iced-x86 in
    /// the tests.
    fn writes_of(d: &Decoded) -> u16 {
        let eff = match d.eff {
            Eff::NoGp | Eff::Nop | Eff::Cmp { .. } | Eff::TestReg { .. } | Eff::StoreReg { .. } => {
                0
            }
            Eff::MovImm { dst, .. }
            | Eff::MovReg { dst, .. }
            | Eff::Mov32 { dst, .. }
            | Eff::LoadReg { dst }
            | Eff::LoadSx32 { dst }
            | Eff::LoadZx32 { dst }
            | Eff::Zext { dst, .. }
            | Eff::SetByte { dst }
            | Eff::Lea { dst, .. }
            | Eff::Alu { dst, .. }
            | Eff::Shr { dst, .. }
            | Eff::Shl { dst, .. }
            | Eff::ImulImm { dst, .. }
            | Eff::Cmov { dst, .. } => bit(dst),
            Eff::Push { .. } => bit(reg::RSP),
            Eff::Pop { dst } => bit(reg::RSP) | dst.map_or(0, bit),
            Eff::WrReg => d.operands.reg.map_or(0, bit),
            Eff::WrRm => d.operands.rm_reg.map_or(0, bit),
            Eff::Wr(m) | Eff::Wr32(m) => m,
        };
        let implicit = match d.kind {
            Kind::DirectCall | Kind::IndirectCall => (SYSV_CLOBBERS as u16) | bit(reg::RSP),
            Kind::Ret => bit(reg::RSP),
            _ => 0,
        };
        eff | implicit
    }

    /// The value the address `m` (not rip-relative) is, which `lea` computes and `add` and `sub`
    /// compute too: a constant, a jump table's target (`table + entry`), a pointer into the window
    /// ([`window_offset`]'s rule), or a pointer into the stack (the prologue's `sub rsp, frame`).
    /// Anything else is `Unknown`. The one rule for address arithmetic (#2603).
    fn addr_fact(m: &Mem, state: &State, ctx: Ctx) -> Fact {
        let fact = |r: Option<u8>| r.map(|x| state.regs[x as usize & 15]);
        let (base, index) = (fact(m.base), fact(m.index));
        let konst = |f: Option<Fact>| match f {
            None => Some(0),
            Some(Fact::Const(c)) => Some(c),
            _ => None,
        };
        // Bounded operands and a non-negative displacement sum to a bounded value: `b ≤ x` and `i ≤
        // y` ⇒ `b + i·s + disp ≤ x + y·s + disp`. The paged access check forms its last-page index
        // this way (`lea r, [off + (len − 1)]` before `off >> page_shift`, #2164), and a lowering
        // adds two bounded indices so (`add rax, rax`). An absent operand adds 0.
        let max = |f: Option<Fact>| f.map_or(Some(0), max_value);
        let sum = (m.disp >= 0)
            .then(|| {
                let scaled = max(index)?.checked_mul(u64::from(m.scale))?;
                max(base)?
                    .checked_add(scaled)?
                    .checked_add(m.disp as u64)?
                    .checked_add(1)
            })
            .flatten();
        // Materialized in-bounds 8-byte `fn_table` slot pointer (`lea`/`add` of `fn_table + slot*8`).
        if let Some(Ok(reach)) = table_reach(m, state) {
            let in_bounds = match reach {
                TableReach::DynamicMask => true,
                TableReach::Fixed(r) => r.saturating_add(8) <= ctx.guest.table.saturating_mul(8),
            };
            if in_bounds {
                return Fact::FnTableSlot;
            }
        }
        let dyn_win = dyn_window_margin(m, state, ctx.guest.window)
            .ok()
            .flatten()
            .filter(|&rem| rem >= 1);
        let static_win = if matches!(
            ctx.guest.abi,
            Abi::Kernel {
                dynamic_window: true
            }
        ) {
            if ctx.guest.window.is_some_and(|w| w.min_reserved > 0) {
                window_offset(m, state, ctx.guest.window, false)
            } else {
                Ok(None)
            }
        } else {
            window_offset(m, state, ctx.guest.window, true)
        };
        match (base, index, konst(base), konst(index)) {
            (.., Some(b), Some(i)) => Fact::Const(
                b.wrapping_add(i.wrapping_mul(i64::from(m.scale)))
                    .wrapping_add(m.disp),
            ),
            (Some(Fact::RipRel(t)), Some(Fact::TableEntry { at, n }), ..)
            | (Some(Fact::TableEntry { at, n }), Some(Fact::RipRel(t)), ..)
                if t == i64::from(at) && m.scale == 1 && m.disp == 0 =>
            {
                Fact::TableTarget { at, n }
            }
            _ => match (sum, dyn_win, static_win, frame_addr(state, m)) {
                (Some(n), ..) => Fact::Bounded(n),
                (_, Some(rem), ..) => Fact::DynWinPtr(rem),
                (_, _, Ok(Some(off)), _) => Fact::WinPtr(off),
                (.., Some(Some(off))) => Fact::Stack(Some(off)),
                (.., Some(None)) if m.index.is_none() => Fact::Stack(None),
                _ => Fact::Unknown,
            },
        }
    }

    /// The memory-access policy (#2535/#2603): every explicit memory operand must land in a region
    /// the facts grant, within its extent, and write only what the region lets code write:
    /// - the **window**: the physical offset from `mem_base` stays within the reservation
    ///   `[0, guard_offset + page)` — everything there is mapped or `PROT_NONE` guard, so an access
    ///   can fault but never escape;
    /// - the function's **rodata**: rip-relative, read-only, inside the function's own bytes;
    /// - the **fn table**: a whole entry's type id or code pointer, read-only, inside the table;
    /// - **vmctx** and the host cells it points to: one of their fields, written only where compiled
    ///   code owns it.
    ///
    /// An access whose exact width the decoder doesn't know is taken at the widest. The stack's
    /// extent is #2603 PR 3.
    fn mem_policy(pos: usize, d: &Decoded, state: &State, ctx: Ctx, findings: &mut Vec<Finding>) {
        let mut flag = |why: String| findings.push(Finding { at: pos, why });
        // `push`/`pop`/`call`/`ret` read or write the stack at `rsp` implicitly.
        let implicit_stack = matches!(d.eff, Eff::Push { .. } | Eff::Pop { .. })
            || matches!(d.kind, Kind::DirectCall | Kind::IndirectCall | Kind::Ret);
        if implicit_stack && !matches!(state.regs[reg::RSP as usize], Fact::Stack(_)) {
            flag("stack access through an rsp that is not a stack pointer".into());
        }
        let Some(mem) = d.operands.mem else { return };
        // `lea` computes an address and multi-byte `nop` (`0F 1F /0`, #2831) discards it; neither
        // dereferences memory.
        if matches!(d.eff, Eff::Lea { .. } | Eff::Nop) {
            return;
        }
        let width = match d.width {
            0 => MAX_ACCESS_WIDTH,
            w => u64::from(w),
        };
        let write = writes_memory(d);
        let fact = |r: Option<u8>| r.map(|x| state.regs[x as usize & 15]);
        let (base_f, index_f) = (fact(mem.base), fact(mem.index));
        let scale = u64::from(mem.scale);

        // Rodata: a rip-relative operand, or a base `lea`'d from one (a jump table's read).
        let rodata = match base_f {
            _ if mem.rip => Some(ctx.rip_target(d, pos + d.len)),
            Some(Fact::RipRel(t)) => Some(t.checked_add(mem.disp)),
            _ => None,
        };
        if let Some(lo) = rodata {
            let Some(lo) = lo else {
                flag("rip-relative access to a relocated symbol".into());
                return;
            };
            if write {
                flag(format!("store to the function's rodata at +0x{lo:x}"));
                return;
            }
            let reach = match index_f {
                None => Some(0),
                Some(f) => max_value(f).and_then(|m| m.checked_mul(scale)),
            };
            let hi = reach.and_then(|r| u64::try_from(lo).ok()?.checked_add(r)?.checked_add(width));
            if !hi.is_some_and(|hi| hi <= ctx.bytes.len() as u64) {
                flag(format!(
                    "rodata access at +0x{lo:x} reaches past the function's {} bytes",
                    ctx.bytes.len()
                ));
            }
            return;
        }

        // Stack: an access through a stack pointer stays in the function's own frame: strictly below
        // the return address (entry-relative `< 0`), or in the incoming stack arguments
        // `[8, 8 + stack_args)`, which are the callee's under the tail convention (it pops them). A
        // read of an argument lands there, and so does a tail call's write of its own callee's
        // arguments (a lazy entry's tail call, #2594). The low bound is the current `rsp`: nothing
        // legitimately touches below the allocated frame. The frame is host memory outside the
        // window, so reads are bounded too, not only writes.
        if matches!(base_f, Some(Fact::Stack(_))) || matches!(index_f, Some(Fact::Stack(_))) {
            let Fact::Stack(Some(cur)) = state.regs[reg::RSP as usize] else {
                flag("stack access while rsp is not a known stack pointer".into());
                return;
            };
            let Some(Some(off)) = frame_addr(state, &mem) else {
                flag("stack access at an unknown frame offset".into());
                return;
            };
            let top = off.saturating_add(width as i64);
            let args = i64::from(ctx.frame.stack_args.unwrap_or(0));
            // `[cur, 0)` is the function's own frame; `[0, 8)` is the entry return address (which a
            // tail call with a different stack-argument size reads to relocate and, when growing
            // outgoing args, overwrites with outgoing arguments — `exit_restores` requires
            // `Fact::RetAddr` at the exit `rsp`, so no return or tail call can run with a forged
            // return address); `[8, 8 + args)` is the incoming stack-argument area.
            if !(off >= cur && top <= 8 + args) {
                flag(format!(
                    "stack {} [{off}, {top}) is outside the frame [{cur}, {})",
                    if write { "write" } else { "read" },
                    8 + args,
                ));
            }
            return;
        }
        // The caller's result area (`sret`): the function writes its result slots through the pointer
        // the caller passed in r8. `[0, n·8)` is writable; nothing else.
        if let Some(Fact::ReturnArea(n)) = base_f {
            let size = u64::from(n) * 8;
            let past = mem.index.is_some()
                || mem.disp < 0
                || (mem.disp as u64).saturating_add(width) > size;
            if past {
                flag(format!(
                    "sret result-area access of {width} bytes at +0x{:x} past 0x{size:x}",
                    mem.disp
                ));
            }
            return;
        }
        // Dynamic-bound window access (`BoundMode::DynamicVmCtx`): proven against runtime
        // `mem_reserved` + trailing guard, independent of any compile-time reservation constant.
        match dyn_window_margin(&mem, state, ctx.guest.window) {
            Ok(Some(rem)) => {
                if width > rem {
                    flag(format!(
                        "dynamic window access of {width} bytes exceeds proven margin 0x{rem:x}"
                    ));
                }
                return;
            }
            Err(why) => {
                flag(why);
                return;
            }
            Ok(None) => {}
        }
        // Static-bound window access: re-prove the largest offset from `mem_base` stays within the
        // proven bound. Under `dynamic_window: true`, only `Bounded`/`Const` offsets strictly
        // inside `[0, min_reserved)` are admitted (no baked `guard_offset`; `min_reserved == 0`
        // for PIC libraries/guest-JIT units admits none, #3285).
        if matches!(
            ctx.guest.abi,
            Abi::Kernel {
                dynamic_window: true
            }
        ) {
            match window_offset(&mem, state, ctx.guest.window, false) {
                Ok(Some(off)) => {
                    let reach = ctx.guest.window.map_or(0, |l| l.min_reserved);
                    let top = off.saturating_add(width);
                    if top > reach {
                        flag(format!(
                            "dynamic-bound window access reaches +0x{top:x}, past guaranteed min_reserved +0x{reach:x}"
                        ));
                    }
                    return;
                }
                Err(why) => {
                    flag(why);
                    return;
                }
                Ok(None) => {}
            }
        } else {
            match window_offset(&mem, state, ctx.guest.window, true) {
                Ok(Some(off)) => {
                    let page = crate::mem::trailing_guard() as u64;
                    let reach = ctx
                        .guest
                        .window
                        .map_or(0, |l| l.guard_offset.saturating_add(page));
                    let top = off.saturating_add(width);
                    if top > reach {
                        flag(format!(
                            "window access reaches +0x{top:x}, past the reservation +0x{reach:x}"
                        ));
                    }
                    return;
                }
                Err(why) => {
                    flag(why);
                    return;
                }
                Ok(None) => {}
            }
        }
        // The fn table: 8-byte atomic record-pointer slots under both `Abi::Legacy` and
        // `Abi::Kernel` (`#2680`), read-only.
        if let Some(reach) = table_reach(&mem, state) {
            let size = ctx.guest.table.saturating_mul(8);
            match reach {
                Err(why) => flag(why.into()),
                Ok(_) if write => flag("write to the fn table".into()),
                Ok(_) if width != 8 => flag(format!("fn-table access of {width} bytes")),
                Ok(TableReach::Fixed(r)) if r.saturating_add(8) > size => flag(format!(
                    "fn-table access reaches +0x{:x}, past the table's 0x{size:x} bytes",
                    r.saturating_add(8)
                )),
                Ok(_) => {}
            }
            return;
        }
        // Materialized in-bounds `fn_table` slot pointer: read-only 8-byte load at `+0`.
        if let Some(Fact::FnTableSlot) = base_f {
            if write {
                flag("write to the fn table".into());
            } else if mem.index.is_some() || mem.disp != 0 || width != 8 {
                flag(format!(
                    "fn-table slot access of {width} bytes at +0x{:x} is invalid",
                    mem.disp
                ));
            }
            return;
        }
        // A record a slot names: its type id, code pointer, or (Abi::Kernel) GOT pointer, read.
        if let Some(Fact::Record(_)) = base_f {
            let valid_field = match ctx.guest.abi {
                #[cfg(test)]
                Abi::Legacy => matches!((mem.disp, width), (0, 4) | (8, 8)),
                Abi::Kernel { .. } => matches!((mem.disp, width), (0, 8) | (8, 8) | (16, 8)),
            };
            if mem.index.is_some() || !valid_field {
                flag(format!(
                    "record access of {width} bytes at +0x{:x} is neither its type id, code \
                     pointer, nor GOT pointer",
                    mem.disp
                ));
            } else if write {
                flag("write to a fn-table record".into());
            }
            return;
        }

        // Stage 4 PIC GOT (`#3192`): immutable 8-byte-aligned read-only table within `Guest::got`.
        if let Some(Fact::Got) = base_f {
            if write {
                flag("write to read-only PIC GOT".into());
            } else if let Some(got) = ctx.guest.got {
                if mem.index.is_some()
                    || width != 8
                    || mem.disp < 0
                    || mem.disp % 8 != 0
                    || (mem.disp as u64).saturating_add(8) > got.total_bytes
                {
                    flag(format!(
                        "PIC GOT read of {width} bytes at +0x{:x} is misaligned or past 0x{:x} bytes",
                        mem.disp, got.total_bytes
                    ));
                }
            } else {
                flag("dereference of PIC GOT in non-PIC function".into());
            }
            return;
        }

        // #2164 — the demand-paged access table: a read of one byte at `table[index]`, the index
        // bounded below the declared window's page count by the `in_window` check, so within the
        // table's `pages + 1` bytes. Read-only (the host owns it); the guest's code only tests it.
        if matches!(base_f, Some(Fact::PageTable)) || matches!(index_f, Some(Fact::PageTable)) {
            let size = ctx.guest.window.map_or(0, |w| w.pages).saturating_add(1);
            // The table is the base; the other operand is the index.
            let idx = if matches!(base_f, Some(Fact::PageTable)) {
                index_f
            } else {
                base_f
            };
            let reach = match idx {
                None => Some(0),
                Some(f) => max_value(f).and_then(|m| m.checked_mul(scale)),
            };
            let hi = reach.and_then(|r| {
                u64::try_from(mem.disp)
                    .ok()?
                    .checked_add(r)?
                    .checked_add(width)
            });
            if write {
                flag("write to the demand-paged access table".into());
            } else if !hi.is_some_and(|hi| hi <= size) {
                flag(format!(
                    "access-table read reaches +0x{:x}, past the table's 0x{size:x} bytes",
                    hi.unwrap_or(0)
                ));
            }
            return;
        }
        // vmctx and the host cells it points to: one field each, at a fixed offset.
        if matches!(base_f, Some(Fact::Vmctx | Fact::Cell(_))) {
            let field = match base_f {
                Some(Fact::Vmctx) if width == 8 => {
                    vmctx_field(mem.disp, &ctx.guest).map(|(w, _)| w)
                }
                Some(Fact::Cell(c)) => cell_fields(c)
                    .iter()
                    .find(|&&(at, w, _)| at == mem.disp && u64::from(w) == width)
                    .map(|&(_, _, writable)| writable),
                _ => None,
            };
            match (mem.index, field) {
                (None, Some(writable)) if writable || !write => {
                    // Fail-closed: `KernelVmCtx.got` may only be written with a value proven to
                    // carry `Fact::Got` (never an arbitrary guest integer).
                    #[cfg(not(loom))]
                    if write
                        && matches!(base_f, Some(Fact::Vmctx))
                        && matches!(ctx.guest.abi, Abi::Kernel { .. })
                        && mem.disp == i64::from(crate::kernel_engine::OFF_GOT)
                    {
                        let stores_got = matches!(
                            d.eff,
                            Eff::StoreReg { src, w: 8 }
                                if matches!(state.regs[src as usize & 15], Fact::Got)
                        );
                        if !stores_got {
                            flag("write of non-GOT value to KernelVmCtx.got".into());
                        }
                    }
                }
                (None, Some(_)) => flag(format!(
                    "write to the read-only host field at +0x{:x}",
                    mem.disp
                )),
                _ => flag(format!(
                    "access of {width} bytes at +0x{:x} of {:?} is no field compiled code may \
                     access",
                    mem.disp,
                    base_f.unwrap_or(Fact::Unknown)
                )),
            }
            return;
        }
        // Anything else: an access through a base of unknown or non-pointer provenance.
        match mem.base {
            Some(b) => flag(format!(
                "memory access through r{b} of unrecognized provenance ({:?})",
                base_f.unwrap_or(Fact::Unknown)
            )),
            None => flag("absolute memory access (no base register)".into()),
        }
    }

    /// What one decoded instruction is, for the slice-1 policy.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Kind {
        /// Allowed, not a control transfer.
        Normal,
        /// `jmp rel8`/`rel32`: unconditional direct branch to `target` (absolute function offset).
        DirectJmp { target: usize },
        /// `jcc rel8`/`rel32`: conditional direct branch to `target`.
        DirectJcc { target: usize, cc: u8 },
        /// `call rel32`: a direct call, whose relocation names its callee (`classify_relocs`). Falls
        /// through.
        DirectCall,
        /// Indirect `call` (through a register or memory), to a callee the state identifies
        /// (`indirect_callee`). Falls through.
        IndirectCall,
        /// Indirect `jmp` (through a register or memory): a `br_table` dispatch through its jump
        /// table, or a tail call to a callee the state identifies. Does not fall through.
        IndirectJmp,
        /// `ret`/`ret imm16`. Does not fall through.
        Ret,
        /// `ud2` — the trap Cranelift emits for `unreachable`. Allowed; does not fall through.
        Ud2,
        /// Outside the allowlist (`syscall`, `int`, privileged, segment/control-register, I/O, …).
        Forbidden(&'static str),
        /// The decoder does not model this encoding yet.
        Undecodable,
    }

    /// A small-integer ALU op the transfer models for bound/const tracking (#2535). Everything else
    /// is an opaque GP write (the value becomes `Fact::Unknown`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Alu {
        Add,
        Sub,
        And,
        Xor,
    }

    impl Alu {
        /// The op an ALU group's `digit` (its ModRM.reg field, or bits 3–5 of a one-byte opcode)
        /// names, if the transfer models it: or/adc/sbb/cmp aren't.
        fn of(digit: u8) -> Option<Alu> {
            match digit {
                0 => Some(Alu::Add),
                4 => Some(Alu::And),
                5 => Some(Alu::Sub),
                6 => Some(Alu::Xor),
                _ => None,
            }
        }
    }

    /// The data-flow **effect** of an instruction, for the abstract interpreter (#2535): which GP
    /// register it writes and, for the handful of operations the window-access policy models, how.
    /// The decoder — the one place that parses opcodes (invariant #15) — sets this; the transfer
    /// derives the GP write-set from it (cross-checked against iced-x86 in the tests, so a missed
    /// write is caught). `dst`/`src`/`reg` are GP register numbers (0..15).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Eff {
        /// Writes no GP register the state tracks: flags-only (`test`, a narrower `cmp`), control
        /// flow, SSE/vector ops (their operands are XMM, not GP), fences, nops.
        NoGp,
        /// Multi-byte `nop` (`0F 1F /0`, #2831): writes no GP register and does not dereference
        /// its ModRM operand (like `Lea`, skipped by the memory-access policy).
        Nop,
        /// A 32- or 64-bit `mov dst, imm` — `dst := Const(imm)`, `imm` the value the full register
        /// ends up holding (a 32-bit write zero-extends).
        MovImm { dst: u8, imm: i64 },
        /// A 64-bit `mov dst, src` between GP registers — `dst := fact(src)`.
        MovReg { dst: u8, src: u8 },
        /// A 32-bit `mov dst, src` between GP registers — `dst := zext32(src)`, which is `< 2^32` and,
        /// when `src` is `Bounded`/`Confined` below `2^32`, no larger than `src`. So `dst` keeps the
        /// source's bound (clamped to `2^32`); a spilled/moved window index stays confined (#2784).
        Mov32 { dst: u8, src: u8 },
        /// A 64-bit GP load `mov dst, [mem]` (mem in `operands.mem`) — `dst := loaded value`, or the
        /// spill slot's fact when `mem` is a tracked frame slot. A narrower load is a `WrReg`.
        LoadReg { dst: u8 },
        /// A GP store `mov [mem], src` of `w` bytes (mem in `operands.mem`). A 64-bit store records
        /// `src`'s fact in the spill slot it writes. Writes no GP register.
        StoreReg { src: u8, w: u8 },
        /// `movsxd dst, dword [mem]` (REX.W) — a sign-extending 32-bit load, the read of a jump-table
        /// entry.
        LoadSx32 { dst: u8 },
        /// `mov dst32, [mem]` — a zero-extending 32-bit load, the read of a fn-table record's type id.
        LoadZx32 { dst: u8 },
        /// A `movzx dst, …` that leaves `dst` below `bound` (`2^8` or `2^16`); `low` is the register
        /// whose low byte it reads, when it reads one.
        Zext {
            dst: u8,
            bound: u32,
            low: Option<u8>,
        },
        /// `setcc dst8`: writes 0 or 1 to `dst`'s low byte, leaving the rest of it.
        SetByte { dst: u8 },
        /// `lea dst, [mem]` — computes an address into `dst` (does **not** dereference). Only a 64-bit
        /// one (`w == 8`) yields a pointer; a 32-bit one (`w == 4`) zero-extends to `< 2^32`; a 16-bit
        /// one merges the low 16 bits and clobbers.
        Lea { dst: u8, w: u8 },
        /// A 64-bit `add`/`sub`/`and dst, src`, `src` an immediate, a register, or a memory operand
        /// (the function's constant pool holds a mask too wide for an `imm32`).
        Alu {
            dst: u8,
            alu: Alu,
            src: OpndTag,
            imm: u64,
        },
        /// A `w`-byte (4 or 8) `shr dst, by` (logical right shift by an immediate `by < 64`): the
        /// result is at most `v >> by`, and below `2^(8w − by)`. The paged access check shifts a
        /// window offset to a page index this way (#2164), and a lowering takes a sign bit as a
        /// fn-table index with a 32-bit one.
        Shr { dst: u8, by: u8, w: u8 },
        /// A 64-bit `shl dst, by` (by a known count `by < 64`): a `Bounded` value stays bounded while
        /// the shift cannot overflow, `v < n ⇒ v << by < ((n − 1) << by) + 1`. A scaled index is
        /// formed this way (#2815). Other 64-bit shifts clobber `dst` (`WrRm`).
        Shl { dst: u8, by: u8 },
        /// A 64-bit `imul dst, src, imm`: preserves `Bounded` when `imm > 0` and `(n - 1) * imm`
        /// does not overflow `u64` (e.g. stride scaling of a zero-extended 32-bit index).
        ImulImm { dst: u8, src: u8, imm: i64 },
        /// A 32-bit GP write of the registers in the mask, which zero-extends each to `< 2^32`, even
        /// when the op wraps — what lets a lowering elide D63 for an index computed in 32 bits
        /// (#2815). Only for forms that are never 8-bit: a byte or 16-bit write keeps the
        /// register's upper bits, so it stays a clobber (`WrRm`/`WrReg`/`Wr`).
        Wr32(u16),
        /// A 32- or 64-bit `cmp lhs, rhs` (it computes `lhs − rhs`), or a `test r, r`, which sets the
        /// flags `cmp r, 0` does. Writes only the flags. At most one operand is an immediate (`imm`),
        /// keeping `Eff` at 16 bytes instead of 40.
        Cmp {
            w: u8,
            lhs: OpndTag,
            rhs: OpndTag,
            imm: u64,
        },
        /// A 32- or 64-bit `test lhs, rhs` on distinct GP registers — equivalent to `cmp lhs, 0`
        /// when both registers hold the same symbolic value (e.g. two reloads of a spill slot).
        TestReg { w: u8, lhs: u8, rhs: u8 },
        /// A 32- or 64-bit `cmovcc dst, src` (`src` in `operands`), `cc` its condition (`0F 40+cc`).
        /// Conditional, so always a write of `dst`.
        Cmov { dst: u8, cc: u8, w: u8 },
        /// `push src` — `[rsp − 8] := src; rsp −= 8` (`None` for an immediate or memory source).
        Push { src: Option<u8> },
        /// `pop dst` — `dst := [rsp]; rsp += 8` (`None` for `pop [mem]`).
        Pop { dst: Option<u8> },
        /// Writes `operands.reg` (a GP op whose destination is its reg field: `op reg, r/m`).
        WrReg,
        /// Writes `operands.rm_reg` when the r/m is a register (`op r/m, reg`); the memory form writes
        /// memory, no GP register.
        WrRm,
        /// Writes a fixed implicit GP mask (e.g. `mul`/`div` → rax,rdx; `cpuid`; accumulator forms).
        Wr(u16),
    }

    /// Compact 2-byte tag for an [`Opnd`] inside `Eff::Alu` / `Eff::Cmp` (whose single shared
    /// `imm: u64` holds the immediate value when `OpndTag::Imm`).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum OpndTag {
        Reg(u8),
        Imm,
        Mem,
    }

    impl OpndTag {
        #[inline]
        fn to_opnd(self, imm: u64) -> Opnd {
            match self {
                OpndTag::Reg(r) => Opnd::Reg(r),
                OpndTag::Imm => Opnd::Imm(imm),
                OpndTag::Mem => Opnd::Mem,
            }
        }
    }

    /// A `cmp` operand: a GP register, an immediate (sign-extended to 64 bits), or the memory
    /// operand in `operands.mem`.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Opnd {
        Reg(u8),
        Imm(u64),
        Mem,
    }

    /// One decoded instruction: its length, its control-flow classification, its operands, its
    /// data-flow effect ([`Eff`], consumed by the #2535 abstract interpreter), the length of the
    /// immediate it ends with (a relocation may patch it), and whether it leaves the flags as they
    /// were. That is `false` unless its decode arm says so, so a `cmp`'s flags never outlive an
    /// instruction this decoder doesn't know to keep them (#2603).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Decoded {
        pub len: usize,
        pub kind: Kind,
        pub operands: Operands,
        pub eff: Eff,
        pub imm_len: u8,
        pub keeps_flags: bool,
        /// How many bytes its explicit memory operand accesses, `0` when this decoder doesn't model
        /// it (the policy then assumes the widest access). Cross-checked against iced-x86.
        pub width: u8,
        /// Whether it only reads its memory operand: a load, a compare, a test, an arithmetic source.
        /// Unset, an instruction whose effect doesn't say is taken to write it. Cross-checked against
        /// iced-x86.
        pub reads_only: bool,
    }

    impl Decoded {
        /// Mark an instruction that leaves the flags unchanged (cross-checked against iced-x86).
        fn keep_flags(mut self) -> Decoded {
            self.keeps_flags = true;
            self
        }
        /// Record how many bytes its memory operand accesses (cross-checked against iced-x86).
        fn width(mut self, w: u8) -> Decoded {
            self.width = w;
            self
        }
        /// Mark an instruction that only reads its memory operand (cross-checked against iced-x86).
        fn reads(mut self) -> Decoded {
            self.reads_only = true;
            self
        }
        /// Record a vector instruction's memory width and whether it only reads it, from its 0F-map
        /// opcode and prefixes.
        fn vector(mut self, op2: u8, p: &Pfx) -> Decoded {
            self.width = vec_width(op2, p);
            self.reads_only = vec_reads(op2, p);
            self
        }
    }

    const NO_OPERANDS: Operands = Operands {
        reg: None,
        rm_reg: None,
        mem: None,
    };

    const UNDECODABLE: Decoded = Decoded {
        len: 0,
        kind: Kind::Undecodable,
        operands: NO_OPERANDS,
        eff: Eff::NoGp,
        imm_len: 0,
        keeps_flags: false,
        width: 0,
        reads_only: false,
    };

    /// Decode the instruction at `bytes[start..]`. Returns [`UNDECODABLE`] (length 0) for an encoding
    /// not modelled yet or a truncated instruction — rejected by the policy.
    pub(crate) fn decode(bytes: &[u8], start: usize) -> Decoded {
        let mut c = Cursor { bytes, pos: start };
        decode_inner(&mut c, start).unwrap_or(UNDECODABLE)
    }

    /// A bounds-checked forward reader; every read returns `None` past the end, so a truncated
    /// instruction decodes as `Undecodable` rather than panicking.
    struct Cursor<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl Cursor<'_> {
        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }
        fn next(&mut self) -> Option<u8> {
            let b = self.bytes.get(self.pos).copied()?;
            self.pos += 1;
            Some(b)
        }
        fn skip(&mut self, n: usize) -> Option<()> {
            self.pos = self.pos.checked_add(n)?;
            (self.pos <= self.bytes.len()).then_some(())
        }
        /// A signed `rel8`/`rel32` at the cursor, consuming it, as an `i64`.
        fn rel(&mut self, width: usize) -> Option<i64> {
            let v = match width {
                1 => i64::from(*self.bytes.get(self.pos)? as i8),
                4 => {
                    let b = self.bytes.get(self.pos..self.pos + 4)?;
                    i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                }
                _ => return None,
            };
            self.pos += width;
            Some(v)
        }
    }

    /// Operand-size inputs gathered from the prefixes and REX.
    #[derive(Default, Clone, Copy)]
    struct Pfx {
        op66: bool,  // 0x66 operand-size override (or VEX pp = 66)
        rep: u8,     // the F2/F3 prefix an SSE instruction takes as part of its opcode (or VEX pp)
        vex_l: bool, // VEX.L: a 256-bit vector operand
        rex_w: bool, // 64-bit operand size
        rex_r: bool, // ModRM.reg extension (bit 3)
        rex_x: bool, // SIB.index extension
        rex_b: bool, // ModRM.rm / SIB.base extension
        rex: bool,   // any REX prefix: byte registers 4–7 are spl–dil with one, ah–bh without
        vvvv: u8,    // the GP/XMM register VEX/EVEX names in its vvvv field (the BMI ops write it)
    }

    impl Pfx {
        /// The operand size of a non-byte instruction: 8 under REX.W, else 2 under `0x66`, else 4.
        fn osz(&self) -> u8 {
            if self.rex_w {
                8
            } else if self.op66 {
                2
            } else {
                4
            }
        }
    }

    #[inline]
    fn decode_inner(c: &mut Cursor, start: usize) -> Option<Decoded> {
        let mut p = Pfx::default();
        // fs/gs add a segment base and `0x67` truncates the address to 32 bits: either makes a memory
        // operand mean something other than `[base + index*scale + disp]`, the address the policy
        // checks, and Cranelift emits neither for guest code (#2603 hole 8).
        let mut addressing = None;
        let mut b = c.peek()?;
        // Fast path: ~90% of x86-64 instructions begin directly with a REX prefix or opcode.
        if matches!(
            b,
            0x66 | 0x64 | 0x65 | 0x67 | 0xF2 | 0xF3 | 0xF0 | 0x2E | 0x36 | 0x3E | 0x26
        ) {
            // Legacy prefixes (any order/number in valid code; Cranelift emits at most a couple).
            loop {
                match b {
                    0x66 => p.op66 = true,
                    0x64 | 0x65 => addressing = Some("fs/gs segment override"),
                    0x67 => addressing = Some("address-size override"),
                    // rep/repne (also SSE mandatory prefixes), lock, and the cs/ss/ds/es overrides (a
                    // zero base in 64-bit mode): consumed; none changes the length or the address.
                    0xF2 | 0xF3 => p.rep = b,
                    0xF0 | 0x2E | 0x36 | 0x3E | 0x26 => {}
                    _ => break,
                }
                c.pos += 1;
                b = c.peek()?;
            }
        }
        let d = match b {
            // VEX / EVEX (AVX): their prefix encodes the opcode map + ModRM-implied operands.
            0xC5 => decode_vex2(c, start),
            0xC4 => decode_vex3(c, start),
            0x62 => decode_evex(c, start),
            _ => {
                // REX (0x40..=0x4F) — the last prefix before the opcode in 64-bit mode.
                let op = if (0x40..=0x4F).contains(&b) {
                    p.rex = true;
                    p.rex_w = b & 0x08 != 0;
                    p.rex_r = b & 0x04 != 0;
                    p.rex_x = b & 0x02 != 0;
                    p.rex_b = b & 0x01 != 0;
                    c.pos += 1;
                    c.next()?
                } else {
                    c.pos += 1;
                    b
                };
                if op == 0x0F {
                    let op2 = c.next()?;
                    match op2 {
                        0x38 => decode_0f38(c, start, &p),
                        0x3A => decode_0f3a(c, start, &p),
                        _ => decode_0f(c, start, &p, op2),
                    }
                } else {
                    decode_1byte(c, start, &p, op)
                }
            }
        }?;
        // A 16-bit push or pop moves rsp by 2, not the 8 the transfer models, which would misplace
        // every later frame access. Cranelift's encoder has the forms, but it emits none for guest
        // code.
        let stack16 = p.op66 && matches!(d.eff, Eff::Push { .. } | Eff::Pop { .. });
        Some(match addressing.or(stack16.then_some("16-bit push/pop")) {
            Some(why) => Decoded {
                kind: Kind::Forbidden(why),
                ..d
            },
            None => d,
        })
    }

    /// A memory operand `[base + index*scale + disp]`, or RIP-relative. Register numbers are the full
    /// 0..15 (REX-extended). `base`/`index` are `None` when absent. Consumed by the window-access
    /// policy ([`mem_policy`]) and cross-checked against iced-x86.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Mem {
        pub base: Option<u8>,
        pub index: Option<u8>,
        pub scale: u8,
        pub disp: i64,
        pub rip: bool,
    }

    /// The operands a ModRM instruction carries, as the policy/dataflow needs them: the `reg`-field
    /// register, and the r/m operand — either a register or a memory reference.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub(crate) struct Operands {
        pub reg: Option<u8>,
        pub rm_reg: Option<u8>,
        pub mem: Option<Mem>,
    }

    /// How the decoder tells [`resolve_eff`] what an instruction does, before the operands and
    /// immediate are read. `resolve_eff` turns it into the final [`Eff`] using the parsed operands,
    /// the operand size (only a 64-bit operation preserves a pointer or bound fact — a narrower write
    /// truncates, zero-extends or merges, so it clobbers; `cmp`/`cmov` are modeled at 32 bits too),
    /// and the immediate.
    #[derive(Clone, Copy)]
    enum EffIntent {
        /// Writes no GP register (flags-only, control flow, SSE/vector, fences, nops).
        NoGp,
        /// Multi-byte `nop` (`0F 1F /0`, #2831): no GP write and no memory access.
        Nop,
        /// Writes `operands.reg` with an unmodeled value (`op reg, r/m`), including byte forms.
        WrReg,
        /// Non-byte `op reg, r/m`: 32-bit form (`osz == 4`) zero-extends to `< 2^32`.
        WrRegZext,
        /// `imul reg, r/m, imm` (`69`/`6B`): 64-bit register form preserves bounds; 32-bit zero-extends.
        ImulImm,
        /// Writes `operands.rm_reg` (a register r/m) with an unmodeled value; a memory r/m writes
        /// memory, no GP register.
        WrRm,
        /// Non-byte `op r/m, ...`: 32-bit register form (`osz == 4`, `!mem`) zero-extends to `< 2^32`.
        WrRmZext,
        /// Writes a fixed implicit GP mask (`mul`/`div` → rax,rdx; `pop r`/`xchg eax,r`; …).
        Wr(u16),
        /// `mov reg, r/m` — a GP-GP move (fact copy) or a load.
        MovToReg,
        /// `mov r/m, reg` — a GP-GP move or a store.
        MovToRm,
        /// `mov r/m, imm` — a const into the r/m register, or a store of an immediate.
        MovImmToRm,
        /// `lea reg, [mem]`.
        Lea,
        /// `cmp reg, r/m` (`3B`).
        CmpRegRm,
        /// `cmp r/m, reg` (`39`).
        CmpRmReg,
        /// A non-byte ALU `op r/m, reg` (`01`/`09`/`11`/`19`/`21`/`29`/`31`), the op when the
        /// transfer models it (add/and/sub).
        AluRmReg(Option<Alu>),
        /// A non-byte ALU `op reg, r/m` (`03`/`0B`/`13`/`1B`/`23`/`2B`/`33`), as [`Self::AluRmReg`].
        AluRegRm(Option<Alu>),
        /// `test r/m, reg` (`85`).
        Test,
        /// `test r/m8, r8` (`84`), the low byte of a register 4–7 when `false`, `ah`–`bh` when `true`
        /// (no REX).
        TestByte(bool),
        /// `movsxd reg, r/m32` (`63`).
        Movsxd,
        /// `movzx reg, r/m` from a source of this many bytes; `true` when a byte source register
        /// 4–7 is ah–bh (no REX).
        Movzx(u8, bool),
        /// `setcc r/m8`; `true` when a register r/m 4–7 is ah–bh (no REX).
        Setcc(bool),
        /// `0x81/0x83 /digit` — the ModRM.reg field (`digit`) picks add/or/.../cmp with `imm`.
        AluImmGroup(u8),
        /// `0xC1 /digit, imm8` — the shift group by an immediate ([`shift_eff`]).
        ShiftImm(u8),
        /// `0xD1 /digit` — the shift group by one ([`shift_eff`]).
        ShiftOne(u8),
        /// `0xD3 /digit` — the shift group by `cl`, an unknown count ([`shift_eff`]).
        ShiftCl,
        /// `0x80/0x82 /digit` — the byte forms, 8-bit whatever the prefixes say (REX.W doesn't widen
        /// a byte operation), so never a tracked value.
        ByteAluImm,
        /// `0xF6/0xF7 /digit` — test (writes flags), not/neg (writes r/m), or mul/div (writes rax,rdx).
        Group3 { digit: u8, byte: bool },
        /// `0xFF /digit` — inc/dec (writes r/m), push r/m, or call/jmp (no GP write of their own).
        Group5(u8),
        /// `cmovcc reg, r/m`, `cc` its condition.
        Cmov(u8),
        /// `xchg reg, r/m` — writes both.
        XchgRegRm,
        /// `pop r/m` (`8F /0`).
        PopRm,
    }

    /// A one-register GP write mask bit.
    fn bit(r: u8) -> u16 {
        1u16 << (r & 15)
    }

    /// Turn an [`EffIntent`] into the final [`Eff`] now that the operands, the operand size `osz`
    /// (8/4/2 bytes), and the immediate are known. The guiding rule for soundness: a fact (`MemBase`,
    /// `Confined`, …) is a property of a full 64-bit register value, so only a **64-bit** operation
    /// may carry one; a narrower write truncates, zero-extends or merges, and therefore *clobbers* the
    /// destination. The exceptions, each exact, are 32-bit writes, which zero-extend: a `mov r, imm`
    /// gives a known value, a reg-reg `mov` keeps a bounded source's bound (#2784), a `cmp`/`cmov`
    /// pair confines what the `cmov` selects (#2603), and any non-byte 32-bit GP write (`lea`, ALU,
    /// shift, `imul`, `div`, `not`/`neg`, `inc`/`dec`, `movsx`, …) is below `2^32` (#2815). `osz`
    /// is the prefixes' operand size, which a byte opcode ignores, so 32-bit zero-extension applies
    /// only to intents that are never byte forms.
    fn resolve_eff(intent: EffIntent, ops: &Operands, osz: u8, immv: i64) -> Eff {
        use EffIntent as I;
        let (reg, rm, mem) = (ops.reg, ops.rm_reg, ops.mem.is_some());
        let rm_opnd = if mem {
            Some(OpndTag::Mem)
        } else {
            rm.map(OpndTag::Reg)
        };
        let modeled = matches!(osz, 4 | 8); // the widths a `cmp`/`cmov` is modeled at
        match intent {
            I::NoGp => Eff::NoGp,
            I::Nop => Eff::Nop,
            I::WrReg => Eff::WrReg,
            I::WrRegZext => match (reg, osz) {
                (Some(dst), 4) => Eff::Wr32(bit(dst)),
                _ => Eff::WrReg,
            },
            I::WrRm => Eff::WrRm,
            I::WrRmZext => match (rm, mem, osz) {
                (Some(dst), false, 4) => Eff::Wr32(bit(dst)),
                (_, false, _) => Eff::WrRm,
                _ => Eff::NoGp,
            },
            I::Wr(m) => Eff::Wr(m),
            // A 64-bit `lea` computes a pointer; a 32-bit `lea` zero-extends to `< 2^32`; a 16-bit
            // `lea` merges the low 16 bits and clobbers (#2603 hole 7).
            I::Lea => reg.map_or(Eff::NoGp, |dst| Eff::Lea { dst, w: osz }),
            // Only a full-width load can restore a tracked fact (#2603 hole 5).
            I::MovToReg => match (reg, rm, mem) {
                (Some(dst), _, true) if osz == 8 => Eff::LoadReg { dst },
                (Some(dst), _, true) if osz == 4 => Eff::LoadZx32 { dst },
                (Some(dst), Some(src), false) if osz == 8 => Eff::MovReg { dst, src },
                // A 32-bit reg-reg `mov` zero-extends, so it keeps a confined/bounded source bound.
                (Some(dst), Some(src), false) if osz == 4 => Eff::Mov32 { dst, src },
                (Some(_), ..) => Eff::WrReg, // narrower: truncates or merges, so clobber
                _ => Eff::NoGp,
            },
            I::MovToRm => match (reg, rm, mem) {
                (Some(src), _, true) => Eff::StoreReg { src, w: osz },
                (Some(src), Some(dst), false) if osz == 8 => Eff::MovReg { dst, src },
                (Some(src), Some(dst), false) if osz == 4 => Eff::Mov32 { dst, src },
                (_, Some(_), false) => Eff::WrRm,
                _ => Eff::NoGp,
            },
            // A 16-bit write keeps the upper 48 bits, so its result is not known (#2603 hole 7).
            I::MovImmToRm => match (rm, mem) {
                (_, true) => Eff::NoGp, // store of an immediate
                (Some(dst), false) if osz == 8 => Eff::MovImm { dst, imm: immv },
                (Some(dst), false) if osz == 4 => Eff::MovImm {
                    dst,
                    imm: immv & 0xFFFF_FFFF,
                },
                (Some(_), false) => Eff::WrRm,
                _ => Eff::NoGp,
            },
            I::AluRmReg(alu) => match (rm, reg, mem, alu) {
                (Some(dst), Some(src), false, Some(alu)) if osz == 8 => Eff::Alu {
                    dst,
                    alu,
                    src: OpndTag::Reg(src),
                    imm: 0,
                },
                (_, _, true, _) => Eff::NoGp, // RMW on memory (access checked); no GP write
                (Some(dst), _, false, _) if osz == 4 => Eff::Wr32(bit(dst)),
                _ => Eff::WrRm, // 64-bit or/adc/sbb/xor, or 16-bit (keeps the upper bits): clobber
            },
            I::AluRegRm(alu) => match (reg, rm_opnd, alu) {
                (Some(dst), Some(src), Some(alu)) if osz == 8 => Eff::Alu {
                    dst,
                    alu,
                    src,
                    imm: 0,
                },
                (Some(dst), _, _) if osz == 4 => Eff::Wr32(bit(dst)),
                _ => Eff::WrReg,
            },
            // `test r, r` sets every flag a condition reads as `cmp r, 0` does: ZF and SF from `r`, CF
            // and OF clear.
            I::Test => match (rm, reg, mem) {
                (Some(r), Some(s), false) if r == s && modeled => Eff::Cmp {
                    w: osz,
                    lhs: OpndTag::Reg(r),
                    rhs: OpndTag::Imm,
                    imm: 0,
                },
                (Some(r), Some(s), false) if modeled => Eff::TestReg {
                    w: osz,
                    lhs: r,
                    rhs: s,
                },
                _ => Eff::NoGp,
            },
            // `test r8, r8` as a byte `cmp r8, 0`, so a branch on a known byte is decided (#2811);
            // `ah`–`bh` are bits 8–15, not the low byte the compare would read.
            I::TestByte(high) => match (rm, reg, mem) {
                (Some(r), Some(s), false) if r == s && !(high && (4..=7).contains(&r)) => {
                    Eff::Cmp {
                        w: 1,
                        lhs: OpndTag::Reg(r),
                        rhs: OpndTag::Imm,
                        imm: 0,
                    }
                }
                _ => Eff::NoGp,
            },
            I::Setcc(high) => match (rm, mem) {
                // ah–bh are bits 8–15 of rax–rbx.
                (Some(r @ 4..=7), false) if high => Eff::Wr(bit(r - 4)),
                (Some(dst), false) => Eff::SetByte { dst },
                _ => Eff::NoGp, // a store of the byte
            },
            I::Movzx(bytes, high) => match reg {
                Some(dst) if matches!(osz, 4 | 8) => Eff::Zext {
                    dst,
                    bound: 1 << (8 * u32::from(bytes)),
                    low: rm.filter(|&r| bytes == 1 && !(high && (4..8).contains(&r))),
                },
                _ => Eff::WrReg,
            },
            I::Movsxd => match (reg, mem, osz) {
                (Some(dst), true, 8) => Eff::LoadSx32 { dst },
                (Some(dst), _, 4) => Eff::Wr32(bit(dst)), // without REX.W: 32-bit move, zero-extends
                _ => Eff::WrReg,
            },
            I::CmpRegRm => match (reg, rm_opnd) {
                (Some(r), Some(rhs)) if modeled => Eff::Cmp {
                    w: osz,
                    lhs: OpndTag::Reg(r),
                    rhs,
                    imm: 0,
                },
                _ => Eff::NoGp,
            },
            I::CmpRmReg => match (rm_opnd, reg) {
                (Some(lhs), Some(r)) if modeled => Eff::Cmp {
                    w: osz,
                    lhs,
                    rhs: OpndTag::Reg(r),
                    imm: 0,
                },
                _ => Eff::NoGp,
            },
            I::AluImmGroup(digit) => {
                if digit == 7 {
                    // cmp r/m, imm
                    return match rm_opnd {
                        Some(lhs) if modeled => Eff::Cmp {
                            w: osz,
                            lhs,
                            rhs: OpndTag::Imm,
                            imm: immv as u64,
                        },
                        _ => Eff::NoGp,
                    };
                }
                match (mem, osz, Alu::of(digit), rm) {
                    (true, ..) => Eff::NoGp, // RMW on memory (access checked); no GP write
                    (false, 8, Some(alu), Some(dst)) => Eff::Alu {
                        dst,
                        alu,
                        src: OpndTag::Imm,
                        imm: immv as u64,
                    },
                    // 32-bit `and r32, imm` zero-extends into the 64-bit register, so it is
                    // bit-identical to 64-bit `and r64, (imm as u32 as u64)`. Cranelift emits this
                    // shorter encoding for `i64.and` masks fitting in `u32` (e.g. `and eax, 0x7fff`).
                    (false, 4, Some(Alu::And), Some(dst)) => Eff::Alu {
                        dst,
                        alu: Alu::And,
                        src: OpndTag::Imm,
                        imm: immv as u32 as u64,
                    },
                    (false, 4, _, Some(dst)) => Eff::Wr32(bit(dst)),
                    (false, ..) => Eff::WrRm, // 64-bit or/adc/sbb/xor, or 16-bit: clobber r/m
                }
            }
            I::ShiftImm(digit) => shift_eff(Some((digit, (immv as u8) & 0x3f)), ops, osz),
            I::ShiftOne(digit) => shift_eff(Some((digit, 1)), ops, osz),
            I::ShiftCl => shift_eff(None, ops, osz),
            I::ByteAluImm if mem => Eff::NoGp,
            I::ByteAluImm => Eff::WrRm,
            I::ImulImm => match (osz, reg, rm, mem) {
                (8, Some(dst), Some(src), false) => Eff::ImulImm {
                    dst,
                    src,
                    imm: immv,
                },
                (4, Some(dst), ..) => Eff::Wr32(bit(dst)),
                _ => Eff::WrReg,
            },
            I::Group3 { digit, byte } => match digit {
                0 | 1 => Eff::NoGp,                              // test r/m, imm — flags only
                4..=7 if byte => Eff::Wr(bit(0)), // 8-bit mul/imul/div/idiv → ax (al/ah) only, never rdx
                4..=7 if osz == 4 => Eff::Wr32(bit(0) | bit(2)), // 32-bit mul/imul/div/idiv → eax, edx
                4..=7 => Eff::Wr(bit(0) | bit(2)), // 16/64-bit mul/imul/div/idiv → ax:dx / rax:rdx
                _ if mem => Eff::NoGp,             // not/neg [mem]
                _ if !byte && osz == 4 => rm.map_or(Eff::NoGp, |dst| Eff::Wr32(bit(dst))), // not/neg r32
                _ => Eff::WrRm, // not/neg r8/r16/r64
            },
            I::Group5(digit) => match digit {
                0 | 1 if !mem && osz == 4 => rm.map_or(Eff::NoGp, |dst| Eff::Wr32(bit(dst))), // inc/dec r32
                0 | 1 if !mem => Eff::WrRm, // inc/dec r16/r64
                6 => Eff::Push {
                    src: rm.filter(|_| !mem),
                }, // push r/m
                _ => Eff::NoGp,             // inc/dec [mem]; call/jmp (kind already set)
            },
            I::Cmov(cc) => match reg {
                Some(dst) if modeled => Eff::Cmov { dst, cc, w: osz },
                Some(_) => Eff::WrReg, // 16-bit cmov: merges, so clobber
                None => Eff::NoGp,
            },
            I::XchgRegRm => Eff::Wr(reg.map_or(0, bit) | rm.map_or(0, bit)),
            I::PopRm => Eff::Pop {
                dst: rm.filter(|_| !mem),
            },
        }
    }

    /// `2^32`: every value a 32-bit write leaves in a register is below it.
    const W32: u64 = 1 << 32;

    /// The effect of a non-byte shift of the r/m (`C1`/`D1`/`D3`), with `known` its ModRM digit and
    /// count when the count is not in `cl`. A `shr` of a register by a known count keeps a bound
    /// (#2164), as does a 64-bit `shl` (#2815), another 32-bit shift of a register zero-extends
    /// ([`Eff::Wr32`]), a memory operand is a read-modify-write whose access is checked, and anything
    /// else clobbers the register.
    fn shift_eff(known: Option<(u8, u8)>, ops: &Operands, osz: u8) -> Eff {
        match (known, ops.mem.is_some(), osz, ops.rm_reg) {
            (_, true, ..) => Eff::NoGp,
            (Some((5, by)), false, 4 | 8, Some(dst)) => Eff::Shr { dst, by, w: osz },
            (Some((4, by)), false, 8, Some(dst)) => Eff::Shl { dst, by },
            (_, false, 4, Some(dst)) => Eff::Wr32(bit(dst)),
            (_, false, _, Some(_)) => Eff::WrRm,
            _ => Eff::NoGp,
        }
    }

    /// Consume a ModRM byte and whatever addressing bytes it implies (SIB, displacement) in 64-bit
    /// mode, then `imm_bytes` of immediate; classify control flow as `kind`, attach the decoded
    /// operands, and resolve the data-flow effect from `intent`.
    fn finish_modrm(
        c: &mut Cursor,
        start: usize,
        p: &Pfx,
        imm_bytes: usize,
        kind: Kind,
        intent: EffIntent,
    ) -> Option<Decoded> {
        let operands = read_modrm(c, p)?;
        let immv = read_imm(c, imm_bytes)?;
        let eff = resolve_eff(intent, &operands, p.osz(), immv);
        Some(Decoded {
            len: c.pos - start,
            kind,
            operands,
            eff,
            imm_len: imm_bytes as u8,
            keeps_flags: false,
            width: 0,
            reads_only: false,
        })
    }

    /// Read a sign-extended immediate of `bytes` (0, 1, 2, 4, or 8) and advance the cursor.
    fn read_imm(c: &mut Cursor, bytes: usize) -> Option<i64> {
        let s = c.bytes.get(c.pos..c.pos + bytes)?;
        let v = match bytes {
            0 => 0,
            1 => i64::from(s[0] as i8),
            2 => i64::from(i16::from_le_bytes([s[0], s[1]])),
            4 => i64::from(i32::from_le_bytes([s[0], s[1], s[2], s[3]])),
            8 => i64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]),
            _ => return None,
        };
        c.pos += bytes;
        Some(v)
    }

    /// Read a ModRM byte and its SIB/displacement in 64-bit mode, returning the operands and leaving
    /// the cursor just past them. The byte count consumed is identical to the length-only form this
    /// replaces, so instruction lengths are unchanged.
    fn read_modrm(c: &mut Cursor, p: &Pfx) -> Option<Operands> {
        let modrm = c.next()?;
        let md = modrm >> 6;
        let rm = modrm & 0x07;
        let reg = Some((u8::from(p.rex_r) << 3) | ((modrm >> 3) & 0x07));
        if md == 0b11 {
            // Register r/m: no SIB, no displacement.
            let rm_reg = Some((u8::from(p.rex_b) << 3) | rm);
            return Some(Operands {
                reg,
                rm_reg,
                mem: None,
            });
        }
        // Scale is reported as 1 when there is no index (iced's normalization), so default it to 1
        // and only derive it from the SIB scale field when an index is actually present.
        let mut m = Mem {
            scale: 1,
            ..Mem::default()
        };
        let mut disp_bytes = 0usize;
        if rm == 0b100 {
            // SIB byte.
            let sib = c.next()?;
            let ss = sib >> 6;
            let idx = (u8::from(p.rex_x) << 3) | ((sib >> 3) & 0x07);
            let base = (u8::from(p.rex_b) << 3) | (sib & 0x07);
            // index == 100 (no REX.X) encodes "no index".
            if idx != 0b100 {
                m.index = Some(idx);
                m.scale = 1 << ss;
            }
            if md == 0b00 && (sib & 0x07) == 0b101 {
                disp_bytes = 4; // base absent, disp32
            } else {
                m.base = Some(base);
            }
        } else if md == 0b00 && rm == 0b101 {
            m.rip = true; // RIP-relative disp32
            disp_bytes = 4;
        } else {
            m.base = Some((u8::from(p.rex_b) << 3) | rm);
        }
        match md {
            0b01 => disp_bytes = 1,
            0b10 => disp_bytes = 4,
            _ => {}
        }
        m.disp = read_disp(c, disp_bytes)?;
        Some(Operands {
            reg,
            rm_reg: None,
            mem: Some(m),
        })
    }

    /// Read a sign-extended displacement of `bytes` (0, 1, or 4) and advance the cursor.
    fn read_disp(c: &mut Cursor, bytes: usize) -> Option<i64> {
        let v = match bytes {
            0 => 0,
            1 => i64::from(*c.bytes.get(c.pos)? as i8),
            4 => {
                let b = c.bytes.get(c.pos..c.pos + 4)?;
                i64::from(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            }
            _ => return None,
        };
        c.pos += bytes;
        Some(v)
    }

    /// Size of an operand-size-dependent "immediate word" (`Iz`): 2 bytes under 0x66, else 4 (a
    /// REX.W instruction still takes a 4-byte sign-extended immediate).
    fn imm_z(p: &Pfx) -> usize {
        if p.op66 {
            2
        } else {
            4
        }
    }

    fn decode_1byte(c: &mut Cursor, start: usize, p: &Pfx, op: u8) -> Option<Decoded> {
        use EffIntent as E;
        use Kind::*;
        match op {
            // --- forbidden / privileged / system ---
            0xF4 => return Some(one(c, start, Forbidden("hlt"), Eff::NoGp)),
            0xFA => return Some(one(c, start, Forbidden("cli"), Eff::NoGp)),
            0xFB => return Some(one(c, start, Forbidden("sti"), Eff::NoGp)),
            0xCC => return Some(one(c, start, Normal, Eff::NoGp)), // int3 — debugtrap/padding, allowed
            0xCD => return finish_imm(c, start, 1, Forbidden("int imm8"), Eff::NoGp),
            0xCE => return Some(one(c, start, Forbidden("into"), Eff::NoGp)),
            0xCF => return Some(one(c, start, Forbidden("iret"), Eff::NoGp)),
            0xE4 | 0xE5 => return finish_imm(c, start, 1, Forbidden("in imm8"), Eff::NoGp),
            0xE6 | 0xE7 => return finish_imm(c, start, 1, Forbidden("out imm8"), Eff::NoGp),
            0xEC..=0xEF => return Some(one(c, start, Forbidden("in/out dx"), Eff::NoGp)),
            0x6C..=0x6F => return Some(one(c, start, Forbidden("ins/outs"), Eff::NoGp)),
            0xCB | 0xCA => return Some(one(c, start, Forbidden("far ret"), Eff::NoGp)),
            0xEA => return Some(one(c, start, Forbidden("far jmp"), Eff::NoGp)),
            0x9A => return Some(one(c, start, Forbidden("far call"), Eff::NoGp)),
            // `xlat` reads `[rbx + al]`, a memory operand the ModRM doesn't name (#2603 hole 9).
            0xD7 => {
                return Some(one(
                    c,
                    start,
                    Forbidden("xlat (implicit memory operand)"),
                    Eff::NoGp,
                ))
            }
            // --- control transfers ---
            0xE9 => {
                let rel = c.rel(4)?; // jmp rel32
                return Some(rel_insn(start, c.pos, rel, Branch::Jmp));
            }
            0xEB => {
                let rel = c.rel(1)?; // jmp rel8
                return Some(rel_insn(start, c.pos, rel, Branch::Jmp));
            }
            0xE8 => {
                c.rel(4)?; // call rel32 — its relocation names the callee
                return Some(Decoded {
                    len: c.pos - start,
                    kind: DirectCall,
                    operands: NO_OPERANDS,
                    eff: Eff::NoGp,
                    imm_len: 0,
                    keeps_flags: false,
                    width: 0,
                    reads_only: false,
                });
            }
            0x70..=0x7F => {
                let rel = c.rel(1)?; // jcc rel8
                return Some(rel_insn(start, c.pos, rel, Branch::Jcc(op & 0x0F)));
            }
            0xC3 => return Some(one(c, start, Ret, Eff::NoGp)),
            0xC2 => return finish_imm(c, start, 2, Ret, Eff::NoGp), // ret imm16
            _ => {}
        }
        // ALU r/m,reg forms (add/or/adc/sbb/and/sub/xor/cmp): columns rm8,r8 / rm,r / r8,rm8 / r,rm.
        // Group 7 is `cmp` (flags only — the dataflow models it); the rest write their destination.
        if matches!(op,
            0x00..=0x03 | 0x08..=0x0B | 0x10..=0x13 | 0x18..=0x1B
            | 0x20..=0x23 | 0x28..=0x2B | 0x30..=0x33 | 0x38..=0x3B)
        {
            let is_cmp = (op >> 3) & 0x07 == 0x07;
            let byte = op & 0x01 == 0; // the r/m8, r8 / r8, r/m8 columns: 8-bit whatever REX.W says
            let intent = match (is_cmp, op & 0x07, Alu::of(op >> 3)) {
                (true, ..) if byte => E::NoGp, // an 8-bit compare: flags only, not modeled
                (true, 0 | 1, _) => E::CmpRmReg,
                (true, ..) => E::CmpRegRm,
                (false, 1, alu) => E::AluRmReg(alu),
                (false, 3, alu) => E::AluRegRm(alu),
                // The byte columns: an 8-bit write keeps the register's upper bits.
                (false, 0, _) => E::WrRm,
                (false, ..) => E::WrReg,
            };
            let w = if byte { 1 } else { p.osz() };
            let d = finish_modrm(c, start, p, 0, Normal, intent)?.width(w);
            // `xor r, r` zeroes the register whatever it held, at 32 or 64 bits: the idiom Cranelift
            // materializes 0 with, which a decided branch reads (#2811).
            let ops = d.operands;
            let d = match (op & 0xF8, ops.reg, ops.rm_reg, ops.mem) {
                (0x30, Some(a), Some(b), None) if a == b && !byte && p.osz() >= 4 => Decoded {
                    eff: Eff::MovImm { dst: a, imm: 0 },
                    ..d
                },
                _ => d,
            };
            // A compare, and an op whose destination is its reg field, only read the r/m.
            return Some(if is_cmp || op & 0x02 != 0 {
                d.reads()
            } else {
                d
            });
        }
        // The width of an arm's memory operand: the byte form (even opcode) of the pairs that have one
        // takes 1 byte, the rest the operand size.
        let w = match op {
            0x84 | 0x86 | 0xD0 | 0xD2 | 0xC0 => 1,
            _ => p.osz(),
        };
        match op {
            // ModRM, no immediate.
            0x84 => finish_modrm(c, start, p, 0, Normal, E::TestByte(!p.rex))
                .map(|d| d.width(1).reads()), // test r/m8, r8
            0x85 => finish_modrm(c, start, p, 0, Normal, E::Test).map(|d| d.width(w).reads()),
            // The moves, `lea`, `xchg` and `pop` leave the flags (a register allocator's moves may sit
            // between a `cmp` and the `cmov` that tests it).
            0x86 | 0x87 => {
                keep(finish_modrm(c, start, p, 0, Normal, E::XchgRegRm)).map(|d| d.width(w))
            }
            0x88 => keep(finish_modrm(c, start, p, 0, Normal, E::WrRm)).map(|d| d.width(1)), // mov rm8, r8
            0x89 => keep(finish_modrm(c, start, p, 0, Normal, E::MovToRm)).map(|d| d.width(w)), // mov rm, r
            0x8A => keep(finish_modrm(c, start, p, 0, Normal, E::WrReg)).map(|d| d.width(1)), // mov r8, rm8
            0x8B => keep(finish_modrm(c, start, p, 0, Normal, E::MovToReg)).map(|d| d.width(w)), // mov r, rm
            0x63 => keep(finish_modrm(c, start, p, 0, Normal, E::Movsxd)).map(|d| d.width(4)), // movsxd r64, rm32
            0x8D => keep(finish_modrm(c, start, p, 0, Normal, E::Lea)),
            0x8F => keep(finish_modrm(c, start, p, 0, Normal, E::PopRm)).map(|d| d.width(8)), // pop r/m
            0xD0 | 0xD2 => finish_modrm(c, start, p, 0, Normal, E::WrRm).map(|d| d.width(1)), // shift r/m8, 1|cl
            0xD1 => {
                // shift r/m, 1
                let digit = (c.peek()? >> 3) & 0x07;
                finish_modrm(c, start, p, 0, Normal, E::ShiftOne(digit)).map(|d| d.width(w))
            }
            0xD3 => finish_modrm(c, start, p, 0, Normal, E::ShiftCl).map(|d| d.width(w)), // shift r/m, cl
            0xFE => finish_modrm(c, start, p, 0, Normal, E::WrRm).map(|d| d.width(1)), // inc/dec r/m8
            // The ALU group with an immediate: imm8, or immZ for `81`. `/7` is `cmp`, which only
            // reads its r/m at every width (#2813).
            0x80..=0x83 => {
                let digit = (c.peek()? >> 3) & 0x07;
                let (intent, imm, width) = match op {
                    0x81 => (E::AluImmGroup(digit), imm_z(p), w),
                    0x83 => (E::AluImmGroup(digit), 1, w),
                    _ => (E::ByteAluImm, 1, 1),
                };
                let d = finish_modrm(c, start, p, imm, Normal, intent)?.width(width);
                Some(if digit == 7 { d.reads() } else { d })
            }
            // ModRM + imm8.
            0x6B => finish_modrm(c, start, p, 1, Normal, E::ImulImm).map(|d| d.width(w).reads()), // imul r, r/m, imm8
            0xC0 => finish_modrm(c, start, p, 1, Normal, E::WrRm).map(|d| d.width(w)), // shift r/m8, imm8
            0xC1 => {
                // shift r/m, imm8 — the ModRM.reg field (`digit`) picks the shift ([`shift_eff`]).
                let digit = (c.peek()? >> 3) & 0x07;
                finish_modrm(c, start, p, 1, Normal, E::ShiftImm(digit)).map(|d| d.width(w))
            }
            0xC6 => keep(finish_modrm(c, start, p, 1, Normal, E::WrRm)).map(|d| d.width(1)), // mov r/m8, imm8
            // ModRM + immZ.
            0x69 => {
                finish_modrm(c, start, p, imm_z(p), Normal, E::ImulImm).map(|d| d.width(w).reads())
            } // imul r, r/m, immZ
            0xC7 => {
                keep(finish_modrm(c, start, p, imm_z(p), Normal, E::MovImmToRm)).map(|d| d.width(w))
            }
            // groups 3/5: immediate (if any) depends on the /reg field — peek at the ModRM.
            0xF6 => group3(c, start, p, 1),
            0xF7 => group3(c, start, p, imm_z(p)),
            0xFF => group5(c, start, p),
            // push r / pop r — the opcode-encoded register.
            0x50..=0x57 => {
                let src = Some((op & 0x07) | (u8::from(p.rex_b) << 3));
                Some(one(c, start, Normal, Eff::Push { src }).keep_flags())
            }
            0x58..=0x5F => {
                let dst = Some((op & 0x07) | (u8::from(p.rex_b) << 3));
                Some(one(c, start, Normal, Eff::Pop { dst }).keep_flags())
            }
            0x68 => keep(finish_imm(
                c,
                start,
                imm_z(p),
                Normal,
                Eff::Push { src: None },
            )),
            0x6A => keep(finish_imm(c, start, 1, Normal, Eff::Push { src: None })),
            // xchg eax, r — writes rax and r.
            0x91..=0x97 => {
                let r = (op & 0x07) | (u8::from(p.rex_b) << 3);
                Some(one(c, start, Normal, Eff::Wr(bit(0) | bit(r))))
            }
            0x98 => {
                let eff = if p.osz() == 4 {
                    Eff::Wr32(bit(0))
                } else {
                    Eff::Wr(bit(0))
                };
                Some(one(c, start, Normal, eff))
            } // cwde/cdqe → rax
            0x99 => {
                let eff = if p.osz() == 4 {
                    Eff::Wr32(bit(2))
                } else {
                    Eff::Wr(bit(2))
                };
                Some(one(c, start, Normal, eff))
            } // cwd/cdq/cqo → rdx
            // The one-byte segment push/pop and BCD ops, invalid in 64-bit mode (they `#UD`).
            // Cranelift never emits them, so a default-deny decoder rejects them rather than model a
            // trapping byte as a nop (#2856, #2603 hole 17).
            0x06 | 0x07 | 0x0E | 0x16 | 0x17 | 0x1E | 0x1F | 0x27 | 0x2F | 0x37 | 0x3F => {
                Some(one(
                    c,
                    start,
                    Forbidden("invalid-in-64-bit one-byte opcode"),
                    Eff::NoGp,
                ))
            }
            // nops and flag ops: no tracked GP write, no memory.
            0x90 | 0x9B | 0x9E | 0x9F | 0xF5 | 0xF8 | 0xF9 | 0xFC | 0xFD => {
                Some(one(c, start, Normal, Eff::NoGp))
            }
            // `pushf`/`popf` move rsp by 8, but this decoder would track no change — the same rsp
            // desync the 16-bit push/pop forms carry (#2813), where a later frame store the validator
            // places inside the frame could land on the return address. Cranelift never emits them,
            // so reject rather than model (#2799).
            0x9C => Some(one(c, start, Forbidden("pushf"), Eff::NoGp)),
            0x9D => Some(one(c, start, Forbidden("popf"), Eff::NoGp)),
            // Accumulator ALU + immediate (writes rax); cmp/test/push imm write no GP register.
            0x04 | 0x0C | 0x14 | 0x1C | 0x24 | 0x2C | 0x34 => {
                finish_imm(c, start, 1, Normal, Eff::Wr(bit(0)))
            }
            0x3C | 0xA8 => finish_imm(c, start, 1, Normal, Eff::NoGp),
            // `add`/`and`/`sub rax, imm32` are the accumulator forms of the 64-bit ALU ops the
            // transfer models (Cranelift emits `and rax, mask` for a fn-table index).
            0x05 | 0x25 | 0x2D if p.rex_w => {
                let imm = read_imm(c, 4)?;
                let alu = Alu::of(op >> 3)?;
                Some(Decoded {
                    imm_len: 4,
                    ..one(
                        c,
                        start,
                        Normal,
                        Eff::Alu {
                            dst: 0,
                            alu,
                            src: OpndTag::Imm,
                            imm: imm as u64,
                        },
                    )
                })
            }
            // 32-bit accumulator `and eax, imm32` zero-extends into `rax`, bit-identical to
            // 64-bit `and rax, (imm as u32 as u64)`.
            0x25 if !p.rex_w && p.osz() == 4 => {
                let imm = read_imm(c, 4)?;
                Some(Decoded {
                    imm_len: 4,
                    ..one(
                        c,
                        start,
                        Normal,
                        Eff::Alu {
                            dst: 0,
                            alu: Alu::And,
                            src: OpndTag::Imm,
                            imm: imm as u32 as u64,
                        },
                    )
                })
            }
            // The 32-bit forms zero-extend, as every 32-bit ALU write does (#2815).
            0x05 | 0x0D | 0x15 | 0x1D | 0x25 | 0x2D | 0x35 => {
                let eff = if p.osz() == 4 {
                    Eff::Wr32(bit(0))
                } else {
                    Eff::Wr(bit(0))
                };
                finish_imm(c, start, imm_z(p), Normal, eff)
            }
            // `cmp eax/rax, imm32`: the accumulator form of a compare the `cmov` rule reads.
            0x3D if !p.op66 => {
                let imm = read_imm(c, 4)?;
                let eff = Eff::Cmp {
                    w: p.osz(),
                    lhs: OpndTag::Reg(0),
                    rhs: OpndTag::Imm,
                    imm: imm as u64,
                };
                Some(Decoded {
                    imm_len: 4,
                    ..one(c, start, Normal, eff)
                })
            }
            0x3D | 0xA9 => finish_imm(c, start, imm_z(p), Normal, Eff::NoGp),
            // mov r8, imm8 — writes the opcode-encoded register (byte write → clobber).
            0xB0..=0xB7 => {
                let dst = (op & 0x07) | (u8::from(p.rex_b) << 3);
                keep(finish_imm(c, start, 1, Normal, Eff::Wr(bit(dst))))
            }
            // mov r32/r64, imm — writes a known constant into the opcode-encoded register; `mov r16,
            // imm16` keeps the upper 48 bits, so it only clobbers (#2603 hole 7).
            0xB8..=0xBF => {
                let dst = (op & 0x07) | (u8::from(p.rex_b) << 3);
                let size = if p.rex_w { 8 } else { imm_z(p) };
                let immv = read_imm(c, size)?;
                let eff = match size {
                    8 => Eff::MovImm { dst, imm: immv },
                    4 => Eff::MovImm {
                        dst,
                        imm: immv & 0xFFFF_FFFF,
                    },
                    _ => Eff::Wr(bit(dst)),
                };
                Some(Decoded {
                    len: c.pos - start,
                    kind: Normal,
                    operands: NO_OPERANDS,
                    eff,
                    imm_len: size as u8,
                    keeps_flags: true,
                    width: 0,
                    reads_only: false,
                })
            }
            _ => Some(UNDECODABLE),
        }
    }

    /// Group 3 (`F6`/`F7`): `/0`,`/1` (test) carry an immediate; `/2..` (not/neg/mul/imul/div/idiv)
    /// do not.
    fn group3(c: &mut Cursor, start: usize, p: &Pfx, imm: usize) -> Option<Decoded> {
        let digit = (c.peek()? >> 3) & 0x07;
        let imm_bytes = if digit <= 1 { imm } else { 0 };
        // `F6` is the byte form; its immediate is the one byte `imm`.
        let w = if imm == 1 { 1 } else { p.osz() };
        let d = finish_modrm(
            c,
            start,
            p,
            imm_bytes,
            Kind::Normal,
            EffIntent::Group3 {
                digit,
                byte: imm == 1,
            },
        )?
        .width(w);
        // test (`/0`,`/1`) and mul/imul/div/idiv (`/4`..`/7`) only read the r/m; not/neg write it.
        Some(if matches!(digit, 2 | 3) { d } else { d.reads() })
    }

    /// Group 5 (`FF`): `/2` indirect call, `/4` indirect jmp, `/6` push r/m, `/0`,`/1` inc/dec. The far
    /// forms `/3`,`/5` load a new `cs:rip` from memory, so they are forbidden like `9A`/`EA`.
    fn group5(c: &mut Cursor, start: usize, p: &Pfx) -> Option<Decoded> {
        let digit = (c.peek()? >> 3) & 0x07;
        let kind = match digit {
            2 => Kind::IndirectCall,
            4 => Kind::IndirectJmp,
            3 => Kind::Forbidden("far call"),
            5 => Kind::Forbidden("far jmp"),
            _ => Kind::Normal,
        };
        let d = finish_modrm(c, start, p, 0, kind, EffIntent::Group5(digit))?;
        // `inc`/`dec` access the operand size; a call, jmp or push through memory reads 8 bytes.
        let d = d.width(if digit <= 1 { p.osz() } else { 8 });
        // `jmp`/`push` leave the flags; `inc`/`dec` write them, and a call's callee clobbers them.
        Some(if matches!(digit, 4 | 6) {
            d.keep_flags()
        } else {
            d
        })
    }

    fn decode_0f(c: &mut Cursor, start: usize, p: &Pfx, op2: u8) -> Option<Decoded> {
        use EffIntent as E;
        use Kind::*;
        let osz = p.osz();
        match op2 {
            0x05 => return Some(one(c, start, Forbidden("syscall"), Eff::NoGp)),
            0x07 => return Some(one(c, start, Forbidden("sysret"), Eff::NoGp)),
            0x34 => return Some(one(c, start, Forbidden("sysenter"), Eff::NoGp)),
            0x35 => return Some(one(c, start, Forbidden("sysexit"), Eff::NoGp)),
            0x0B => return Some(one(c, start, Ud2, Eff::NoGp)), // trap Cranelift emits for `unreachable`
            // Multi-byte NOP (`0F 1F /0`, Intel/AMD `NOP r/m`): never dereferences its ModRM
            // operand, writes no GP register, and preserves flags (#2831).
            0x1F if (c.peek()? >> 3) & 0x07 == 0 => {
                return finish_modrm(c, start, p, 0, Normal, E::Nop).map(|d| d.keep_flags());
            }
            0x20..=0x23 => return finish_modrm(c, start, p, 0, Forbidden("mov cr/dr"), E::NoGp),
            0x80..=0x8F => {
                let rel = c.rel(4)?; // jcc rel32
                return Some(rel_insn(start, c.pos, rel, Branch::Jcc(op2 & 0x0F)));
            }
            // cmovcc r, r/m — the D63 confinement redirect.
            0x40..=0x4F => {
                let d = keep(finish_modrm(c, start, p, 0, Normal, E::Cmov(op2 & 0x0F)));
                return d.map(|d| d.width(osz));
            }
            // setcc r/m8 — a byte write (0 or 1) that clobbers the r/m register's 64-bit fact.
            0x90..=0x9F => {
                return keep(finish_modrm(c, start, p, 0, Normal, E::Setcc(!p.rex)))
                    .map(|d| d.width(1))
            }
            // movzx r, r/m — bounded by its source's width (a 16-bit destination keeps its upper
            // bits, so it only clobbers); movsx r, r/m — sign-extended to operand width (so a 32-bit
            // destination zero-extends to `< 2^32`).
            0xB6 | 0xB7 | 0xBE | 0xBF => {
                let w = if op2 & 1 == 0 { 1 } else { 2 };
                let intent = if op2 <= 0xB7 {
                    E::Movzx(w, !p.rex)
                } else {
                    E::WrRegZext
                };
                return keep(finish_modrm(c, start, p, 0, Normal, intent))
                    .map(|d| d.width(w).reads());
            }
            // popcnt r, r/m (`F3 0F B8`) — a GP result (32-bit form zero-extends).
            0xB8 if p.rep == 0xF3 => {
                return finish_modrm(c, start, p, 0, Normal, E::WrRegZext)
                    .map(|d| d.width(osz).reads());
            }
            0xAF | 0xBC | 0xBD => {
                // imul r, r/m; bsf/bsr r, r/m (tzcnt/lzcnt under F3) — memory operand is read-only.
                return finish_modrm(c, start, p, 0, Normal, E::WrRegZext)
                    .map(|d| d.width(osz).reads());
            }
            // shld/shrd r/m, r, (imm8|cl) — write the r/m (32-bit register form zero-extends).
            0xA4 | 0xAC => {
                return finish_modrm(c, start, p, 1, Normal, E::WrRmZext).map(|d| d.width(osz))
            }
            0xA5 | 0xAD => {
                return finish_modrm(c, start, p, 0, Normal, E::WrRmZext).map(|d| d.width(osz))
            }
            // bt/bts/btr/btc r/m, reg: with a memory operand the register is a *signed bit offset*
            // into memory, reaching `[mem + (reg >> 3)]` far past the operand the policy checks
            // (#2603 hole 9). Cranelift emits only the register forms.
            0xA3 | 0xAB | 0xB3 | 0xBB => {
                let intent = if op2 == 0xA3 { E::NoGp } else { E::WrRm };
                let d = finish_modrm(c, start, p, 0, Normal, intent)?;
                return Some(if d.operands.mem.is_some() {
                    Decoded {
                        kind: Forbidden("bt* with a register bit offset into memory"),
                        ..d
                    }
                } else {
                    d
                });
            }
            // xadd — writes its reg and its r/m. The even opcode is the byte form.
            0xC0 | 0xC1 => {
                let w = if op2 & 1 == 0 { 1 } else { osz };
                return finish_modrm(c, start, p, 0, Normal, E::XchgRegRm).map(|d| d.width(w));
            }
            // cmpxchg r/m, reg — compares rax with r/m, then writes either r/m (equal) or rax: so it
            // writes both rax and its r/m destination (a register, or memory for the memory form).
            0xB0 | 0xB1 => {
                let w = if op2 & 1 == 0 { 1 } else { osz };
                let d = finish_modrm(c, start, p, 0, Normal, E::Wr(bit(0)))?.width(w);
                let eff = Eff::Wr(bit(0) | d.operands.rm_reg.map_or(0, bit));
                return Some(Decoded { eff, ..d });
            }
            // cmpxchg8b/16b m, — compares and conditionally writes rdx:rax (and the memory operand).
            // (`/1`; Cranelift emits no other `0F C7` form.) `C7` is 16 bytes under REX.W, else 8.
            0xC7 => {
                let w = if p.rex_w { 16 } else { 8 };
                return finish_modrm(c, start, p, 0, Normal, E::Wr(bit(0) | bit(2)))
                    .map(|d| d.width(w));
            }
            // bt/bts/btr/btc r/m, imm8 (`/4`..`/7`): the imm8 bit offset is masked to the operand's
            // own bits, so the access stays within the operand (unlike the register-offset forms
            // `A3`/`AB`/`B3`/`BB`, forbidden above). `/4` (bt) only reads; the rest write the r/m.
            0xBA => {
                let digit = (c.peek()? >> 3) & 0x07;
                let intent = if digit == 4 { E::NoGp } else { E::WrRm };
                let d = finish_modrm(c, start, p, 1, Normal, intent)?.width(osz);
                return Some(if digit == 4 { d.reads() } else { d });
            }
            0xA2 => {
                return Some(one(
                    c,
                    start,
                    Normal,
                    Eff::Wr(bit(0) | bit(1) | bit(2) | bit(3)),
                ))
            } // cpuid
            0x31 => return Some(one(c, start, Normal, Eff::Wr(bit(0) | bit(2)))), // rdtsc → rax, rdx
            0x77 => return Some(one(c, start, Normal, Eff::NoGp)),                // emms
            // `0F AE`: Cranelift emits only the register-form fences (`lfence`/`mfence`/`sfence`,
            // ModRM `E8`/`F0`/`F8`), which touch no GP register or memory. The memory forms
            // (`fxsave`/`fxrstor` 512 bytes, `xsave`, `ldmxcsr`/`stmxcsr`) access a span this decoder
            // does not size, so a default-deny rejects them rather than model a wrong width (#2799).
            0xAE => {
                let kind = if c.peek()? >> 6 == 3 {
                    Normal // a register-form fence
                } else {
                    Forbidden("fxsave/xsave family (unmodeled width)")
                };
                return finish_modrm(c, start, p, 0, kind, E::NoGp);
            }
            // bswap r32/r64 (`0F C8+r`): byte-reverses a GP register in place (no memory, no flags);
            // 32-bit form (`!rex_w`) zero-extends to `< 2^32`.
            0xC8..=0xCF => {
                let r = (op2 & 0x07) | (u8::from(p.rex_b) << 3);
                let eff = if p.rex_w {
                    Eff::Wr(bit(r))
                } else {
                    Eff::Wr32(bit(r))
                };
                return Some(one(c, start, Normal, eff).keep_flags());
            }
            _ => {}
        }
        // The rest of the 0F map: SSE/SSE2 float+int vector ops and the SSE moves. All take a ModRM
        // and, in the `imm8` group, a trailing byte; none has a modeled ALU effect. `vector` stamps
        // the memory direction/width, then `vec_gp_writes` + `vec_gp_eff` add the GP destination
        // for the handful that write one (`cvt*2si` `2C`/`2D`, `movmsk` `50`, `pmovmskb` `D7`,
        // `movd/q`-store `7E`, `pextrw` `C5`) — 32-bit forms zero-extend, matching `vex_body`.
        let d = match op2 {
            0x70..=0x73 | 0xC2 | 0xC4 | 0xC5 | 0xC6 => {
                finish_modrm(c, start, p, 1, Normal, E::NoGp)?
            }
            // The SSE moves (movups/movss/movsd, movaps, movd/movq, movdqa/movdqu, movq) leave the
            // flags: a register allocator's spills and moves.
            0x10 | 0x11 | 0x28 | 0x29 | 0x6E | 0x6F | 0x7E | 0x7F | 0xD6 => {
                finish_modrm(c, start, p, 0, Normal, E::NoGp)?.keep_flags()
            }
            _ => finish_modrm(c, start, p, 0, Normal, E::NoGp)?,
        }
        .vector(op2, p);
        if !vec_allowed(Map::Of, pp_of(p), op2) {
            return Some(gate_vec(d, false));
        }
        let gp = vec_gp_writes(Map::Of, op2, p, &d.operands);
        Some(Decoded {
            eff: vec_gp_eff(gp, p, d.eff),
            ..d
        })
    }

    /// Whether an SSE or AVX instruction of the 0F map only reads its memory operand: a load, a
    /// compare, a shuffle or an arithmetic source. The stores (`11`, `13`, `17`, `29`, `7F`, `D6`,
    /// and `66 0F 7E`) and the rest are not.
    fn vec_reads(op2: u8, p: &Pfx) -> bool {
        match op2 {
            0x10 | 0x28 | 0x2A | 0x2C..=0x2F | 0x51..=0x5F | 0x6E | 0x6F | 0xE6 => true,
            // The half-vector loads `movlps`/`movhps`/`movlpd`/`movhpd`/`movddup`/`movs{l,h}dup`
            // (their stores are `13`/`17`), the `unpck`s, and the `pshuf`/`cmp`/`pinsrw`/`shuf`
            // forms with an imm8 (#2813).
            0x12 | 0x14..=0x16 | 0x70 | 0xC2 | 0xC4 | 0xC6 => true,
            // Packed-integer arithmetic (SSE2/AVX): the memory operand is a source the op reads
            // (`padd*`/`psub*`/`pand`/`por`/`pxor`/`pcmp*`/`pmul*`/`pavg*`/`pmin*`/`pmax*`/`psll*`/
            // `psrl*`/`psad*`/`punpck*`/`pack*`, and `lddqu`). The stores in these rows are excluded
            // by the gaps: `movq` store `0xD6`, `pmovmskb` `0xD7` (writes a GP reg, no memory),
            // `movntdq` `0xE7`, and `maskmovdqu` `0xF7`. (`0x7E`/`0x7F` moves are handled above/below.)
            0x60..=0x6D | 0x74..=0x76 | 0xD0..=0xD5 | 0xD8..=0xDF => true,
            0xE0..=0xE5 | 0xE8..=0xEF | 0xF0..=0xF6 | 0xF8..=0xFE => true,
            0x7E => p.rep == 0xF3, // movq xmm, xmm/m64; without F3 it stores a GP or xmm value
            _ => false,
        }
    }

    /// The mandatory-prefix code the vector allowlist keys on: `0` none, `1` `66`, `2` `F3`, `3`
    /// `F2`. `F3`/`F2` (the `rep` field) outrank `66`, as a mandatory prefix does.
    fn pp_of(p: &Pfx) -> u8 {
        match p.rep {
            0xF3 => 2,
            0xF2 => 3,
            _ => u8::from(p.op66),
        }
    }

    /// Whether Cranelift's x64 encoder emits a form at this `(map, pp, op)` in a **legacy or VEX**
    /// encoding — the decoder's vector-map allowlist (#2856, #2603 hole 17). A vector decode whose
    /// `(map, pp, op)` is not listed is a form the decoder does not model, so [`gate_vec`] rejects it
    /// rather than let the permissive vector default classify it: an unmodeled form could be a wide
    /// store read as a narrow one, or a GP-writer read as XMM-only, admitted on the decoder's word
    /// once the gate fails closed (#2536). Legacy and VEX share one list — the same `(map, pp, op)`
    /// is the same operation in both, so the shared classification models it the same way, and a
    /// legacy encoding of a VEX-only key (or the reverse) is `#UD` on hardware and so cannot run.
    /// EVEX reuses VEX's opcode slots for different operations, so it has its own list
    /// ([`evex_allowed`]). The completeness oracle checks this against Cranelift's DSL both ways:
    /// every emitted form is listed, and a sampled non-emitted form is rejected, so the list cannot
    /// drift from the encoder.
    #[rustfmt::skip]
    fn vec_allowed(map: Map, pp: u8, op: u8) -> bool {
        match map {
            // 0F map (SSE/SSE2/AVX), by mandatory prefix: none, 66, F3, F2.
            Map::Of => match pp {
                0 => matches!(op, 0x10 | 0x11 | 0x14 | 0x15 | 0x16 | 0x28 | 0x29 | 0x2E | 0x50..=0x5F | 0xC2 | 0xC6),
                1 => matches!(op, 0x10 | 0x11 | 0x14 | 0x28 | 0x29 | 0x2E | 0x50 | 0x51 | 0x54..=0x5A | 0x5C..=0x5F | 0x60..=0x76 | 0x7E | 0x7F | 0xC2 | 0xC4 | 0xC5 | 0xC6 | 0xD1..=0xD5 | 0xD7..=0xDF | 0xE0..=0xE6 | 0xE8..=0xEF | 0xF1..=0xF5 | 0xF8..=0xFE),
                2 => matches!(op, 0x10 | 0x11 | 0x2A | 0x2C | 0x2D | 0x51 | 0x52 | 0x53 | 0x58..=0x5F | 0x6F | 0x70 | 0x7F | 0xC2 | 0xE6),
                3 => matches!(op, 0x10 | 0x11 | 0x12 | 0x2A | 0x2C | 0x2D | 0x51 | 0x58 | 0x59 | 0x5A | 0x5C..=0x5F | 0x70 | 0xC2),
                _ => false,
            },
            Map::Of38 => match pp {
                0 => matches!(op, 0xF2 | 0xF3 | 0xF5),
                1 => matches!(op, 0x00 | 0x01 | 0x02 | 0x04 | 0x0B | 0x10 | 0x14 | 0x15 | 0x17 | 0x18 | 0x1C..=0x1E | 0x20..=0x25 | 0x28 | 0x29 | 0x2B | 0x30..=0x35 | 0x37..=0x40 | 0x58 | 0x59 | 0x78 | 0x79 | 0x98..=0x9F | 0xA8..=0xAF | 0xB8..=0xBF | 0xF7),
                2 => op == 0xF7,
                3 => matches!(op, 0xF6 | 0xF7),
                _ => false,
            },
            Map::Of3a => match pp {
                1 => matches!(op, 0x08..=0x0B | 0x0E | 0x0F | 0x14..=0x17 | 0x20..=0x22 | 0x4A..=0x4C),
                3 => op == 0xF0,
                _ => false,
            },
        }
    }

    /// Whether Cranelift's x64 encoder emits a form at this `(map, pp, op)` in an **EVEX** encoding —
    /// the AVX-512 allowlist, separate from [`vec_allowed`] because EVEX puts stores in slots where
    /// VEX has loads, so the two maps' opcodes cannot be shared (#2856). A handful of 128-bit element
    /// ops; the oracle checks it against the DSL like `vec_allowed`.
    fn evex_allowed(map: Map, pp: u8, op: u8) -> bool {
        match (map, pp) {
            (Map::Of, 1) => matches!(op, 0x58 | 0x72 | 0x73 | 0xD2 | 0xD3 | 0xE2 | 0xF2 | 0xF3),
            (Map::Of, 3) => op == 0x7A,
            (Map::Of38, 1) => matches!(op, 0x1E | 0x1F | 0x40 | 0x54 | 0x75),
            _ => false,
        }
    }

    /// Reject a vector decode the allowlist does not list: keep its length (so the block walk stays in
    /// sync and reports this one form, not a cascade) but mark it `Forbidden`, so the policy rejects
    /// it (#2856).
    fn gate_vec(d: Decoded, allowed: bool) -> Decoded {
        if allowed {
            d
        } else {
            Decoded {
                kind: Kind::Forbidden("vector form outside the modeled set"),
                ..d
            }
        }
    }

    /// The memory operand of a `0F38`/`0F3A`-map instruction: whether it is only **read**, and how
    /// many bytes it accesses. Every form Cranelift emits in these maps reads its memory operand
    /// except the lane *extracts* (`pextr{b,w,d,q}`/`extractps`, `0F3A 14..=17`), which store a lane.
    /// Most access a full 128-bit vector (`packed`; 256 under VEX.L); the sub-packed forms read one
    /// lane (`pmovsx`/`pmovzx`, broadcasts, inserts, scalar round/FMA) or a GP word (BMI, `rorx`).
    /// The default-deny spirit: an unlisted form reads a full vector, the widest access in the map, so
    /// an unmodeled read is never under-measured. Cross-checked against iced by the completeness
    /// oracle, so a Cranelift bump that changes a width fails a test, not a user's compile.
    fn vec_mem_0f38_3a(map: Map, op: u8, p: &Pfx) -> (bool, u8) {
        let packed = if p.vex_l { 32 } else { 16 };
        let gpw = if p.rex_w { 8 } else { 4 }; // a BMI op's GP memory source
        match map {
            Map::Of38 => match op {
                // Sign/zero-extending lane loads read a sub-vector: 8/4/2 bytes by the source lanes.
                0x20..=0x25 | 0x30..=0x35 => (true, [8, 4, 2, 8, 4, 8][usize::from(op & 0x0F) % 6]),
                0x18 | 0x58 => (true, 4), // vbroadcastss, vpbroadcastd
                0x59 => (true, 8),        // vpbroadcastq
                0x78 => (true, 1),        // vpbroadcastb
                0x79 => (true, 2),        // vpbroadcastw
                // FMA: packed `ps`/`pd` read a full vector; scalar `ss`/`sd` read one lane (W → sd).
                0x98..=0x9F | 0xA8..=0xAF | 0xB8..=0xBF if op & 1 == 1 => {
                    (true, if p.rex_w { 8 } else { 4 })
                }
                // BMI (andn, blsr/blsmsk/blsi, bzhi, mulx, shlx/shrx/sarx) and legacy adcx/adox read
                // a GP memory source.
                0xF2 | 0xF3 | 0xF5 | 0xF6 | 0xF7 => (true, gpw),
                _ => (true, packed),
            },
            Map::Of3a => match op {
                0x0A => (true, 4),                            // roundss
                0x0B => (true, 8),                            // roundsd
                0x14 => (false, 1),                           // pextrb → store 1 byte
                0x15 => (false, 2),                           // pextrw → store 2
                0x16 => (false, if p.rex_w { 8 } else { 4 }), // pextrd/pextrq
                0x17 => (false, 4),                           // extractps → store 4
                0x20 => (true, 1),                            // pinsrb
                0x21 => (true, 4),                            // insertps
                0x22 => (true, if p.rex_w { 8 } else { 4 }),  // pinsrd/pinsrq
                0xF0 => (true, gpw),                          // rorx (GP source)
                _ => (true, packed), // roundps/pd, pblendw, palignr, blendv*
            },
            // Not called for the 0F map (it uses `vec_reads`/`vec_width`); the sound default —
            // memory treated as written, width unknown — covers the unreachable case without a panic.
            Map::Of => (false, 0),
        }
    }

    /// The GP registers a vector-map instruction writes, keyed by its ModRM-field register
    /// (`ops.reg`) and its r/m register (`ops.rm_reg`, `0` for a memory r/m — then it stores to
    /// memory, no GP write). `0` for the XMM-only majority. A missed GP write would let a stale fact
    /// (`mem_base`, a confined index) survive a real overwrite, so the completeness oracle checks this
    /// against iced's write-set for every form. The second GP destination the VEX forms write in
    /// `vvvv` (`blsi`/`blsr`/`blsmsk`, `mulx`) is added by the caller, which knows `vvvv`.
    fn vec_gp_writes(map: Map, op: u8, p: &Pfx, ops: &Operands) -> u16 {
        let reg = ops.reg.map_or(0, bit);
        let rm = ops.rm_reg.map_or(0, bit);
        match map {
            Map::Of => match op {
                0x2C | 0x2D | 0x50 | 0xD7 => reg, // cvt(t)s{s,d}2si, movmskp{s,d}, pmovmskb → GP
                0x7E if p.op66 => rm, // movd/movq r/m, xmm (store to a GP reg or memory)
                0xC5 if p.op66 => reg, // pextrw r32, xmm, imm8
                _ => 0,
            },
            // andn/bzhi/shlx/shrx/sarx write `reg`; mulx writes `reg` and a second dest in `vvvv`;
            // adcx/adox (legacy `F6`) write `reg`. blsi/blsr/blsmsk (`F3`) write only `vvvv` (their
            // `reg` field is a `/digit`), so they are not here — the caller adds their `vvvv` write.
            Map::Of38 => match op {
                0xF2 | 0xF5 | 0xF6 | 0xF7 => reg,
                _ => 0,
            },
            Map::Of3a => match op {
                0x14..=0x17 => rm, // pextr{b,w,d,q}/extractps → a GP reg (or a memory store)
                0xF0 => reg,       // rorx
                _ => 0,
            },
        }
    }

    /// The `vvvv`-named GP destination of the VEX `0F38` forms that write one: `blsi`/`blsr`/`blsmsk`
    /// (`F3`, their only destination) and `mulx` (`F6`, its second). A legacy encoding has no `vvvv`,
    /// and no legacy form in these maps writes one, so this is VEX/EVEX-only.
    fn vec_gp_writes_vvvv(map: Map, op: u8, p: &Pfx) -> u16 {
        match (map, op) {
            (Map::Of38, 0xF3 | 0xF6) => bit(p.vvvv),
            _ => 0,
        }
    }

    /// The bytes an SSE or AVX instruction of the 0F map accesses through its memory operand, for the
    /// moves and the scalar and packed arithmetic Cranelift emits; `0` for the rest. Its mandatory
    /// prefix (or VEX `pp`) picks scalar single (F3: 4 bytes), scalar double (F2: 8) or packed, and
    /// VEX.L a 256-bit packed operand.
    fn vec_width(op2: u8, p: &Pfx) -> u8 {
        let packed = if p.vex_l { 32 } else { 16 };
        match (op2, p.rep) {
            (0x10 | 0x11 | 0x51 | 0x58 | 0x59 | 0x5C..=0x5F, 0xF3) => 4,
            (0x10 | 0x11 | 0x51 | 0x58 | 0x59 | 0x5C..=0x5F, 0xF2) => 8,
            (0x10 | 0x11 | 0x51 | 0x58 | 0x59 | 0x5C..=0x5F, _) => packed,
            (0x28 | 0x29 | 0x54..=0x57, _) => packed,
            (0x52 | 0x53 | 0xC2, 0xF3) => 4,   // rsqrtss/rcpss/cmpss
            (0xC2, 0xF2) => 8,                 // cmpsd
            (0x12, 0xF2) if p.vex_l => packed, // vmovddup ymm: the whole vector
            (0x12 | 0x16, 0xF3) => packed,     // movsldup/movshdup
            (0x12 | 0x16, _) => 8,             // a lane: movddup xmm, movlps/movhps/movlpd/movhpd
            (0x14 | 0x15 | 0x52 | 0x53 | 0x70 | 0xC2 | 0xC6, _) => packed,
            (0xC4, _) => 2,                       // pinsrw xmm, m16
            (0x2E | 0x2F, _) if p.op66 => 8,      // ucomisd/comisd
            (0x2E | 0x2F, _) => 4,                // ucomiss/comiss
            (0x6F | 0x7F, 0xF3) => packed,        // movdqu
            (0x6F | 0x7F, _) if p.op66 => packed, // movdqa
            (0x7E, 0xF3) | (0xD6, _) => 8,        // movq xmm, xmm/m64; movq xmm/m64, xmm
            (0x2A, _) => {
                if p.rex_w {
                    8
                } else {
                    4
                }
            } // cvtsi2ss/sd: the GP source's width
            (0x2C | 0x2D | 0x5A, 0xF3) => 4,      // cvt(t)ss2si, cvtss2sd
            (0x2C | 0x2D | 0x5A, 0xF2) => 8,      // cvt(t)sd2si, cvtsd2ss
            (0x5A, _) if p.op66 => packed,        // cvtpd2ps
            (0x5A, _) | (0xE6, 0xF3) => packed / 2, // cvtps2pd, cvtdq2pd: half a vector
            (0x5B, _) | (0xE6, 0xF2) => packed,   // the dq/ps conversions
            (0xE6, _) if p.op66 => packed,
            (0x6E | 0x7E, _) if p.op66 => {
                if p.rex_w {
                    8
                } else {
                    4
                }
            } // movd/movq with a GP side
            // Packed-integer arithmetic reads a packed (16-byte, or 32 under VEX.L) memory source —
            // the same opcode rows `vec_reads` classifies as reads; its access width bounds the
            // constant-pool read so it is not flagged as reaching past the function's bytes.
            (0x60..=0x6D | 0x74..=0x76 | 0xD0..=0xD5 | 0xD8..=0xDF, _) => packed,
            (0xE0..=0xE5 | 0xE8..=0xEF | 0xF0..=0xF6 | 0xF8..=0xFE, _) => packed,
            _ => 0,
        }
    }

    fn decode_0f38(c: &mut Cursor, start: usize, p: &Pfx) -> Option<Decoded> {
        let op = c.next()?; // opcode in the 0F38 map — ModRM, no immediate
        let d = finish_modrm(c, start, p, 0, Kind::Normal, EffIntent::NoGp)?;
        let d = apply_vec_class(d, Map::Of38, op, p);
        Some(gate_vec(d, vec_allowed(Map::Of38, pp_of(p), op)))
    }

    fn decode_0f3a(c: &mut Cursor, start: usize, p: &Pfx) -> Option<Decoded> {
        let op = c.next()?; // opcode in the 0F3A map — all have ModRM + imm8
        let d = finish_modrm(c, start, p, 1, Kind::Normal, EffIntent::NoGp)?;
        let d = apply_vec_class(d, Map::Of3a, op, p);
        Some(gate_vec(d, vec_allowed(Map::Of3a, pp_of(p), op)))
    }

    /// Stamp a decoded vector-map instruction with its memory direction/width ([`vec_mem_0f38_3a`])
    /// and GP write-set ([`vec_gp_writes`] + the `vvvv` destination): the one place the `0F38`/`0F3A`
    /// classification is applied, shared by the legacy and VEX/EVEX decoders (invariant #15).
    fn apply_vec_class(d: Decoded, map: Map, op: u8, p: &Pfx) -> Decoded {
        let (reads, width) = vec_mem_0f38_3a(map, op, p);
        let gp = vec_gp_writes(map, op, p, &d.operands) | vec_gp_writes_vvvv(map, op, p);
        Decoded {
            width,
            reads_only: reads,
            eff: vec_gp_eff(gp, p, d.eff),
            ..d
        }
    }

    /// The effect of a vector/BMI form that writes the GP registers `gp` (`eff` when it writes
    /// none): every 32-bit GP destination written without `REX.W` zero-extends ([`Eff::Wr32`]) —
    /// a BMI shift/andn/mulx of an index, a lane extract, or a float→i32 convert (#2799). Any 64-bit
    /// GP write clobbers.
    fn vec_gp_eff(gp: u16, p: &Pfx, eff: Eff) -> Eff {
        match gp {
            0 => eff,
            _ if !p.rex_w => Eff::Wr32(gp),
            _ => Eff::Wr(gp),
        }
    }

    fn decode_vex2(c: &mut Cursor, start: usize) -> Option<Decoded> {
        c.next()?; // 0xC5
        let b1 = c.next()?; // R vvvv L pp (R inverted; no X/B/W in 2-byte VEX)
        let op = c.next()?;
        let p = Pfx {
            rex_r: (b1 & 0x80) == 0,
            vvvv: (!(b1 >> 3)) & 0x0F,
            ..vex_pp_l(b1)
        };
        vex_body(c, start, &p, Map::Of, op)
            .map(|d| gate_vec(d, vec_allowed(Map::Of, pp_of(&p), op)))
    }

    fn decode_vex3(c: &mut Cursor, start: usize) -> Option<Decoded> {
        c.next()?; // 0xC4
        let b1 = c.next()?; // R X B mmmmm (R/X/B inverted)
        let b2 = c.next()?; // W vvvv L pp
        let op = c.next()?;
        let p = Pfx {
            rex_r: (b1 & 0x80) == 0,
            rex_x: (b1 & 0x40) == 0,
            rex_b: (b1 & 0x20) == 0,
            rex_w: (b2 & 0x80) != 0,
            vvvv: (!(b2 >> 3)) & 0x0F,
            ..vex_pp_l(b2)
        };
        let map = match b1 & 0x1f {
            1 => Map::Of,
            2 => Map::Of38,
            3 => Map::Of3a,
            _ => return Some(UNDECODABLE),
        };
        vex_body(c, start, &p, map, op).map(|d| gate_vec(d, vec_allowed(map, pp_of(&p), op)))
    }

    fn decode_evex(c: &mut Cursor, start: usize) -> Option<Decoded> {
        c.next()?; // 0x62
        let b0 = c.next()?; // R X B R' 0 0 m m (R/X/B inverted)
        let b1 = c.next()?; // W v v v v 1 p p
        let p2 = c.next()?; // z L'L b V' a a a
        let op = c.next()?;
        let p = Pfx {
            rex_r: (b0 & 0x80) == 0,
            rex_x: (b0 & 0x40) == 0,
            rex_b: (b0 & 0x20) == 0,
            rex_w: (b1 & 0x80) != 0,
            // EVEX carries pp/L like VEX; the mandatory prefix picks a scalar/packed width.
            op66: (b1 & 0x03) == 1,
            rep: [0, 0, 0xF3, 0xF2][usize::from(b1 & 0x03)],
            vvvv: (!(b1 >> 3)) & 0x0F,
            ..Pfx::default()
        };
        let map = match b0 & 0x07 {
            1 => Map::Of,
            2 => Map::Of38,
            3 => Map::Of3a,
            _ => return Some(UNDECODABLE),
        };
        // An EVEX `disp8` is *compressed*: the processor scales it by the form's tuple size (table
        // 2-34/2-35), so the raw byte the ModRM decoder reads is not the real displacement, and the
        // address the policy would check would be wrong. The scale is a per-form property EVEX does
        // not carry in the bytes, so reject a compressed-`disp8` operand rather than mis-read it
        // (`disp0`/`disp32`/rip are not scaled, so they decode exactly). Cranelift emits AVX-512 only
        // for a few 128-bit element ops, and its pool/stack operands use `disp0`/`disp32`.
        if (c.peek()? >> 6) == 0b01 {
            return Some(Decoded {
                kind: Kind::Forbidden("EVEX compressed disp8 (unknown scale)"),
                ..UNDECODABLE
            });
        }
        // L'L is the vector length, the widest the operand can be: a lane, a broadcast element or a
        // down-convert accesses less, so `16 << L'L` bounds every access (`0`, unknown, for the
        // reserved L'L). The VEX tables' widths and directions don't carry over ([`evex_reads`]).
        let d = vex_body(c, start, &p, map, op)?;
        let d = Decoded {
            width: match (p2 >> 5) & 0x03 {
                ll @ 0..=2 => 16 << ll,
                _ => 0,
            },
            reads_only: evex_reads(map, op, &p),
            ..d
        };
        Some(gate_vec(d, evex_allowed(map, pp_of(&p), op)))
    }

    /// Whether an EVEX instruction only reads its memory operand: exactly the AVX-512 forms
    /// Cranelift emits, each a load or an arithmetic source, by map, mandatory prefix and opcode.
    /// Any other EVEX form is taken to write it, since EVEX puts stores in slots where VEX has loads
    /// (`F3.0F38 30–35` are the `vpmov*` down-converts, `66.0F38 30–35` the `pmovzx` loads), so the
    /// VEX tables don't carry over. Cross-checked against iced by the completeness oracle (#2813).
    fn evex_reads(map: Map, op: u8, p: &Pfx) -> bool {
        match map {
            // vaddpd; the shifts by an imm8 (`72`/`73`, which take a memory source in EVEX) and by
            // xmm/m128.
            Map::Of if p.op66 => {
                matches!(op, 0x58 | 0x72 | 0x73 | 0xD2 | 0xD3 | 0xE2 | 0xF2 | 0xF3)
            }
            Map::Of => p.rep == 0xF2 && op == 0x7A, // vcvtudq2ps
            // vpabsd/q, vpmulld/q, vpopcntb/w, vpermi2b.
            Map::Of38 => p.op66 && matches!(op, 0x1E | 0x1F | 0x40 | 0x54 | 0x75),
            Map::Of3a => false,
        }
    }

    /// The implied prefix (`pp`) and the vector length (`L`) the VEX byte `b` (`… L pp`) carries,
    /// as the legacy prefixes an SSE instruction takes them.
    fn vex_pp_l(b: u8) -> Pfx {
        Pfx {
            op66: b & 0x03 == 1,
            rep: [0, 0, 0xF3, 0xF2][usize::from(b & 0x03)],
            vex_l: b & 0x04 != 0,
            ..Pfx::default()
        }
    }

    #[derive(Clone, Copy)]
    enum Map {
        Of,
        Of38,
        Of3a,
    }

    /// The ModRM (+imm8 for the 0F3A map and the 0F imm8 ops) body shared by VEX/EVEX; the opcode
    /// byte was already consumed.
    fn vex_body(c: &mut Cursor, start: usize, p: &Pfx, map: Map, op: u8) -> Option<Decoded> {
        let imm = match map {
            Map::Of3a => 1,
            Map::Of38 => 0,
            Map::Of => usize::from(matches!(op, 0x70..=0x73 | 0xC2 | 0xC4 | 0xC5 | 0xC6)),
        };
        // Most VEX/EVEX forms are AVX vector ops over XMM/YMM/ZMM (no GP register written); the GP
        // writers (the float→int converts, the lane/mask extracts, and the BMI ops) are classified
        // per map — in the 0F map by `vec_gp_writes`, in the 0F38/0F3A maps by `apply_vec_class`.
        let d = finish_modrm(c, start, p, imm, Kind::Normal, EffIntent::NoGp)?;
        let d = match map {
            Map::Of => {
                let d = d.vector(op, p);
                let gp = vec_gp_writes(Map::Of, op, p, &d.operands);
                Decoded {
                    eff: vec_gp_eff(gp, p, d.eff),
                    ..d
                }
            }
            Map::Of38 | Map::Of3a => apply_vec_class(d, map, op, p),
        };
        // The AVX moves (vmovups/vmovaps/vmovdqu/vmovq/…) leave the flags.
        let moves = matches!(map, Map::Of)
            && matches!(
                op,
                0x10 | 0x11 | 0x28 | 0x29 | 0x6E | 0x6F | 0x7E | 0x7F | 0xD6
            );
        Some(if moves { d.keep_flags() } else { d })
    }

    fn one(c: &Cursor, start: usize, kind: Kind, eff: Eff) -> Decoded {
        Decoded {
            len: c.pos - start,
            kind,
            operands: NO_OPERANDS,
            eff,
            imm_len: 0,
            keeps_flags: false,
            width: 0,
            reads_only: false,
        }
    }

    /// Mark a decode arm's result as leaving the flags unchanged.
    fn keep(d: Option<Decoded>) -> Option<Decoded> {
        d.map(Decoded::keep_flags)
    }

    fn finish_imm(
        c: &mut Cursor,
        start: usize,
        imm: usize,
        kind: Kind,
        eff: Eff,
    ) -> Option<Decoded> {
        c.skip(imm)?;
        Some(Decoded {
            len: c.pos - start,
            kind,
            operands: NO_OPERANDS,
            eff,
            imm_len: imm as u8,
            keeps_flags: false,
            width: 0,
            reads_only: false,
        })
    }

    enum Branch {
        Jmp,
        /// A `jcc` with condition `cc` (`70+cc`, `0F 80+cc`).
        Jcc(u8),
    }

    /// Classify a decoded `rel8`/`rel32` branch whose bytes end at `end` (= start+len), signed `rel`
    /// from the next instruction.
    fn rel_insn(start: usize, end: usize, rel: i64, br: Branch) -> Decoded {
        let target = (end as i64 + rel) as usize;
        let kind = match br {
            Branch::Jmp => Kind::DirectJmp { target },
            Branch::Jcc(cc) => Kind::DirectJcc { target, cc },
        };
        Decoded {
            len: end - start,
            kind,
            operands: NO_OPERANDS,
            eff: Eff::NoGp,
            imm_len: 0,
            keeps_flags: true, // a jmp/jcc leaves the flags
            width: 0,
            reads_only: false,
        }
    }

    /// Every instruction the validator decodes, block by block, as [`check`] visits them. Test-only,
    /// for the iced-x86 cross-check.
    #[cfg(test)]
    pub(crate) fn walk(bytes: &[u8], relocs: &[Reloc]) -> Vec<(usize, Decoded)> {
        let ctx = Ctx {
            bytes,
            relocs,
            guest: NO_GUEST,
            frame: Frame::UNKNOWN,
            reentry: None,
        };
        let mut findings = Vec::new();
        Cfg::build(ctx, &mut findings).insns
    }

    #[cfg(feature = "validator-mutants")]
    pub(crate) mod mutants;

    #[cfg(all(test, not(loom)))]
    mod tests {
        mod oracle;
        mod pins;

        use super::*;
        use crate::{compile, validate};
        use cranelift_codegen::binemit::Reloc as R;
        use iced_x86::{
            Decoder, DecoderOptions, Instruction, InstructionInfoFactory, Mnemonic, OpAccess,
            OpKind, Register,
        };
        use temen_text::parse_module;

        /// Compile `src` through the real JIT path and return each function's capture.
        fn compiled(src: &str) -> Vec<crate::validate::CapturedFn> {
            let m = parse_module(src).expect("parse");
            validate::arm_capture();
            let _ = compile(&m, 0).expect("compile");
            validate::take_capture()
        }

        /// #2856 — the decoder is reject-by-default in the vector maps and the one-byte map's
        /// invalid-in-64 slots: a form Cranelift's encoder never emits is `Forbidden`, never modeled
        /// on the decoder's word. (The allowlist's completeness against the DSL is the oracle's; this
        /// pins the shapes the issue named, and that an emitted form still decodes.)
        #[test]
        fn reject_by_default_outside_the_modeled_set() {
            let forbidden =
                |b: &[u8]| matches!(decode(b, 0).kind, Kind::Forbidden(_) | Kind::Undecodable);
            // The undefined 0F-map opcode the #2799 pins surfaced (iced rejects it too).
            assert!(forbidden(&[0x0F, 0x04, 0xC0]));
            // 3DNow! (`0F 0F /r ib`): the fallback used to read it as a 3-byte vector op.
            assert!(forbidden(&[0x0F, 0x0F, 0xC0, 0x00]));
            // Non-emitted 0F38 / 0F3A opcodes.
            assert!(forbidden(&[0x66, 0x0F, 0x38, 0x05, 0xC0]));
            assert!(forbidden(&[0x66, 0x0F, 0x3A, 0x05, 0xC0, 0x00]));
            // The one-byte segment push/pop and BCD ops, invalid in 64-bit mode.
            for op in [
                0x06u8, 0x07, 0x0E, 0x16, 0x17, 0x1E, 0x1F, 0x27, 0x2F, 0x37, 0x3F,
            ] {
                assert!(forbidden(&[op]), "one-byte {op:#04x} not rejected");
            }
            // But an emitted vector form still decodes: `addps xmm0, xmm1`.
            assert_eq!(decode(&[0x0F, 0x58, 0xC1], 0).kind, Kind::Normal);
        }

        /// iced-x86's decode of the one instruction at `bytes[at..]`, or `None` if iced rejects it.
        fn iced_at(bytes: &[u8], at: usize) -> Option<Instruction> {
            let mut dec = Decoder::with_ip(64, &bytes[at..], at as u64, DecoderOptions::NONE);
            let insn = dec.decode();
            (!insn.is_invalid()).then_some(insn)
        }

        /// A GP register's 0..15 encoding number, or `None` for a non-GP / absent register.
        fn gp(r: Register) -> Option<u8> {
            r.is_gpr64().then(|| r.number() as u8)
        }

        /// iced's GP-register write-set for one instruction, as our 16-bit mask: every register it
        /// writes (unconditionally or conditionally), mapped to its 64-bit container's number.
        fn iced_gp_writes(insn: &Instruction) -> u16 {
            let mut f = InstructionInfoFactory::new();
            let mut w = 0u16;
            for ur in f.info(insn).used_registers() {
                let writes = matches!(
                    ur.access(),
                    OpAccess::Write
                        | OpAccess::ReadWrite
                        | OpAccess::CondWrite
                        | OpAccess::ReadCondWrite
                );
                if writes {
                    if let Some(n) = gp(ur.register().full_register()) {
                        w |= 1 << u16::from(n);
                    }
                }
            }
            w
        }

        /// iced's single explicit memory operand as `(base, index, scale, disp, rip)`, in our shape,
        /// or `None` if the instruction has no explicit memory operand.
        fn iced_mem(insn: &Instruction) -> Option<Mem> {
            let has_mem = (0..insn.op_count()).any(|i| insn.op_kind(i) == OpKind::Memory);
            if !has_mem {
                return None;
            }
            let rip = insn.is_ip_rel_memory_operand();
            Some(Mem {
                base: if rip { None } else { gp(insn.memory_base()) },
                index: gp(insn.memory_index()),
                scale: insn.memory_index_scale() as u8,
                // iced reports the RIP-relative displacement as the resolved absolute target, not the
                // raw field, so only compare disp for non-rip operands.
                disp: if rip {
                    0
                } else {
                    insn.memory_displacement64() as i64
                },
                rip,
            })
        }

        /// The decoder's boundaries, validity, memory-operand decode, and data-flow effect must match
        /// iced-x86 on real output, and `check` must find nothing on clean Cranelift code. The effect
        /// is compared wherever the transfer relies on it: the GP write-set (rsp/rbp included — they
        /// carry stack facts), the flags an instruction claims to keep, a `cmov`'s condition, the value
        /// a `mov r, imm` leaves, a `cmp`'s immediate, and a load's or store's width (#2603).
        fn cross_check(src: &str) {
            for f in compiled(src) {
                let bytes = &f.code;
                for (pos, d) in walk(bytes, &f.relocs) {
                    assert_ne!(d.len, 0, "ours: undecodable at +0x{pos:x}\n{:02x?}", bytes);
                    let insn = iced_at(bytes, pos).unwrap_or_else(|| {
                        panic!("iced rejects what we decoded at +0x{pos:x}\n{:02x?}", bytes)
                    });
                    let at = |what: &str| format!("{what} at +0x{pos:x} ({:?})\n{:02x?}", d, bytes);
                    assert_eq!(d.len, insn.len(), "{}", at("length mismatch"));
                    // When our decoder reports a memory operand, iced must see the same one.
                    if let Some(mem) = d.operands.mem {
                        // Compare the fields iced exposes identically (disp only when not rip-rel).
                        let ours = if mem.rip { Mem { disp: 0, ..mem } } else { mem };
                        assert_eq!(
                            Some(ours),
                            iced_mem(&insn),
                            "{}",
                            at("memory-operand mismatch")
                        );
                    }
                    // A GP register iced says the instruction writes but we don't would let a stale
                    // fact (mem_base, a confined index, a stack offset) survive a real overwrite.
                    let (ours, iced_w) = (writes_of(&d), iced_gp_writes(&insn));
                    assert_eq!(
                        iced_w & !ours,
                        0,
                        "{}",
                        at(&format!(
                            "GP write-set gap: iced writes {iced_w:#06x}, ours {ours:#06x}"
                        ))
                    );
                    // A memory operand's width, where the decoder reports one, is what iced says the
                    // instruction accesses: a narrower one would let an access past a region's end.
                    if d.operands.mem.is_some() && d.width != 0 {
                        let want = usize::from(d.width);
                        assert_eq!(insn.memory_size().size(), want, "{}", at("access width"));
                    }
                    // A vector instruction the decoder says only reads its memory operand writes none.
                    if d.reads_only {
                        let mut f = InstructionInfoFactory::new();
                        let reads = f
                            .info(&insn)
                            .used_memory()
                            .iter()
                            .all(|m| matches!(m.access(), OpAccess::Read | OpAccess::CondRead));
                        assert!(reads, "{}", at("writes the memory it claims to read"));
                    }
                    // An instruction that claims to keep the flags must not modify any.
                    if d.keeps_flags {
                        assert_eq!(insn.rflags_modified(), 0, "{}", at("modifies the flags"));
                    }
                    // A `ret` pops what the function's own signature says its callers pass on the
                    // stack, the stack effect each call to it is checked under (#2603). (No function
                    // here tail-calls with more stack arguments than it takes, which would grow its
                    // argument area and its `ret`.)
                    if d.kind == Kind::Ret {
                        let pops = if d.len == 3 {
                            u32::from(u16::from_le_bytes([bytes[pos + 1], bytes[pos + 2]]))
                        } else {
                            0
                        };
                        let want = f.contract.and_then(|c| c.pops);
                        assert_eq!(Some(pops), want, "{}", at("ret pops"));
                    }
                    match d.eff {
                        Eff::Cmov { cc, .. } => {
                            // iced numbers the conditions from 1 (0 is "none").
                            assert_eq!(insn.condition_code() as u8, cc + 1, "{}", at("cmov cc"));
                        }
                        // `xor r, r` is `mov r, 0`.
                        Eff::MovImm { imm, .. } if insn.mnemonic() == Mnemonic::Xor => {
                            assert_eq!(insn.op0_register(), insn.op1_register(), "{}", at("xor"));
                            assert_eq!(imm, 0, "{}", at("xor"));
                        }
                        Eff::MovImm { imm, .. } => {
                            assert_eq!(imm as u64, insn.immediate(1), "{}", at("mov immediate"));
                        }
                        // `test r, r` is `cmp r, 0`.
                        Eff::Cmp {
                            rhs: OpndTag::Imm,
                            imm: v,
                            ..
                        } if insn.mnemonic() == Mnemonic::Test => {
                            assert_eq!(insn.op0_register(), insn.op1_register(), "{}", at("test"));
                            assert_eq!(v, 0, "{}", at("test"));
                        }
                        Eff::Cmp {
                            w,
                            rhs: OpndTag::Imm,
                            imm: v,
                            ..
                        } => {
                            let mask = if w == 8 {
                                u64::MAX
                            } else {
                                u64::from(u32::MAX)
                            };
                            assert_eq!(v & mask, insn.immediate(1) & mask, "{}", at("cmp imm"));
                        }
                        // The op, its 64-bit destination, and its source.
                        Eff::Alu { dst, alu, src, imm } => {
                            let op = match alu {
                                Alu::Add => Mnemonic::Add,
                                Alu::Sub => Mnemonic::Sub,
                                Alu::And => Mnemonic::And,
                                Alu::Xor => Mnemonic::Xor,
                            };
                            assert_eq!(insn.mnemonic(), op, "{}", at("alu op"));
                            assert_eq!(gp(insn.op0_register()), Some(dst), "{}", at("alu dst"));
                            match src {
                                OpndTag::Imm => {
                                    assert_eq!(imm, insn.immediate(1), "{}", at("alu imm"))
                                }
                                OpndTag::Reg(r) => {
                                    assert_eq!(
                                        gp(insn.op1_register()),
                                        Some(r),
                                        "{}",
                                        at("alu src")
                                    )
                                }
                                OpndTag::Mem => {
                                    assert_eq!(insn.op1_kind(), OpKind::Memory, "{}", at("alu src"))
                                }
                            }
                        }
                        Eff::ImulImm { dst, src, imm } => {
                            assert_eq!(insn.mnemonic(), Mnemonic::Imul, "{}", at("imul op"));
                            assert_eq!(gp(insn.op0_register()), Some(dst), "{}", at("imul dst"));
                            assert_eq!(gp(insn.op1_register()), Some(src), "{}", at("imul src"));
                            assert_eq!(imm as u64, insn.immediate(2), "{}", at("imul imm"));
                        }
                        Eff::LoadReg { .. } => {
                            assert_eq!(insn.memory_size().size(), 8, "{}", at("load width"));
                        }
                        Eff::StoreReg { w, .. } => {
                            let want = usize::from(w);
                            assert_eq!(insn.memory_size().size(), want, "{}", at("store width"));
                        }
                        _ => {}
                    }
                }
                if crate::validate::enforced() {
                    let guest = f.guest();
                    let entry = Entry::Guest(&guest);
                    let frame = Frame {
                        stack_args: f.contract.and_then(|c| c.pops),
                        sret_results: f.sret_results,
                    };
                    let findings = check(bytes, &f.relocs, entry, frame);
                    assert!(
                        findings.is_empty(),
                        "clean Cranelift output flagged: {findings:?}\n{:02x?}",
                        bytes
                    );
                }
            }
        }

        #[test]
        fn integer_arithmetic_and_calls() {
            cross_check(
                "func (i64, i64) -> (i64) {\nblock 0 (v0: i64, v1: i64) {\n  \
                 v2 = i64.add v0 v1\n  v3 = i64.mul v2 v0\n  v4 = i64.sub v3 v1\n  \
                 return v4\n  }\n}\n",
            );
        }

        #[test]
        fn high_register_pressure_spills_membase() {
            // #2603 item 3: enough live values that register allocation spills `mem_base` to the
            // stack (`mov [rsp], rdi`) and reloads it (`mov rdi, [rsp]`) before a window access. The
            // spill-slot tracking must carry the `MemBase` fact across that round-trip, so the policy
            // sees `[mem_base + confined]` and finds nothing. (Before slot tracking the reload read
            // `Unknown` and the access was flagged.) The pair-sum keeps the args live so the pressure
            // is real; the load is late so `mem_base` is live under it.
            use std::fmt::Write;
            let n = 14usize;
            let mut src = String::from("memory 16\nfunc (");
            for i in 0..n {
                src.push_str(if i > 0 { ", i64" } else { "i64" });
            }
            src.push_str(") -> (i64) {\nblock 0 (");
            for i in 0..n {
                if i > 0 {
                    src.push_str(", ");
                }
                write!(src, "v{i}: i64").unwrap();
            }
            src.push_str(") {\n");
            let mut next = n;
            let mut partials = Vec::new();
            for j in 0..n / 2 {
                writeln!(src, "  v{next} = i64.add v{} v{}", 2 * j, 2 * j + 1).unwrap();
                partials.push(next);
                next += 1;
            }
            let load = next;
            writeln!(src, "  v{load} = i64.load v0").unwrap();
            next += 1;
            let mut acc = partials[0];
            for &p in &partials[1..] {
                writeln!(src, "  v{next} = i64.add v{acc} v{p}").unwrap();
                acc = next;
                next += 1;
            }
            writeln!(src, "  v{next} = i64.add v{acc} v{load}").unwrap();
            writeln!(src, "  return v{next}\n  }}\n}}").unwrap();
            cross_check(&src);
        }

        #[test]
        fn memory_access_mask_lowering() {
            // Loads/stores exercise the confinement lowering: cmp, select_spectre_guard (cmov),
            // branches — the bulk of the integer instruction set the decoder must size.
            cross_check(
                "memory 16\nfunc (i64) -> (i64) {\nblock 0 (v0: i64) {\n  \
                 v1 = i64.load v0\n  v2 = i64.const 8\n  v3 = i64.add v0 v2\n  \
                 i64.store v3 v1\n  return v1\n  }\n}\n",
            );
        }

        #[test]
        fn call_with_stack_arguments_then_a_window_access() {
            // A call with five guest arguments (three on the stack: Tail CC passes only six integer
            // arguments in registers, four of them the context params), then a window access. The
            // caller parks mem_base in a callee-saved register across the call, and the D63 bound
            // comes from the constant pool (`cmp idx, [rip + k]`) — the shapes #2603 PR 1 models.
            cross_check(
                "memory 16\nfunc (i64, i64, i64, i64, i64) -> (i64) {\n\
                 block 0 (v0: i64, v1: i64, v2: i64, v3: i64, v4: i64) {\n  \
                 v5 = i64.add v0 v4\n  return v5\n  }\n}\n\
                 func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = i64.const 1\n  \
                 v2 = call 0 (v0, v1, v1, v1, v0)\n  v3 = i64.load v0\n  v4 = i64.add v2 v3\n  \
                 return v4\n  }\n}\n",
            );
        }

        #[test]
        fn loops_and_conditional_branches() {
            // A back-edge loop: jcc/jmp with rel8 and rel32, and block starts the branch targets
            // must land on.
            cross_check(
                "func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = i64.const 0\n  \
                 br 1(v0, v1)\n  }\nblock 1 (v2: i64, v3: i64) {\n  v4 = i64.const 0\n  \
                 v5 = i64.eq v2 v4\n  br_if v5 3(v3) 2(v2, v3)\n  }\n\
                 block 2 (v6: i64, v7: i64) {\n  v8 = i64.const 1\n  v9 = i64.sub v6 v8\n  \
                 v10 = i64.add v7 v6\n  br 1(v9, v10)\n  }\nblock 3 (v11: i64) {\n  \
                 return v11\n  }\n}\n",
            );
        }

        #[test]
        fn float_and_constants() {
            // Floats pull in SSE (movsd/addsd/mulsd) and a constant pool after the code — the island
            // the block-driven walk must not decode as instructions.
            cross_check(
                "func (f64, f64) -> (f64) {\nblock 0 (v0: f64, v1: f64) {\n  \
                 v2 = f64.add v0 v1\n  v3 = f64.mul v2 v0\n  v4 = f64.const 2.5\n  \
                 v5 = f64.div v3 v4\n  return v5\n  }\n}\n",
            );
        }

        #[test]
        fn select_and_extends() {
            // `select` lowers to cmov/setcc, and the i32->i64 extends to movsx/movzx — common opcodes
            // the other cases don't reach.
            cross_check(
                "func (i32, i32) -> (i64) {\nblock 0 (v0: i32, v1: i32) {\n  \
                 v2 = i32.eq v0 v1\n  v3 = i32.const 5\n  v4 = i32.const 9\n  \
                 v5 = select v2 v3 v4\n  v6 = i64.extend_i32_s v5\n  \
                 v7 = i64.extend_i32_u v0\n  v8 = i64.add v6 v7\n  return v8\n  }\n}\n",
            );
        }

        #[test]
        fn memory_loop_carries_membase_across_blocks() {
            // A load inside a loop body: `mem_base` (a context param) stays live across every block
            // while the loop-carried index is confined per iteration — the cross-block dataflow the
            // #2535 engine must get right (and find nothing to flag).
            cross_check(
                "memory 16\nfunc (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = i64.const 0\n  \
                 br 1(v0, v1)\n  }\nblock 1 (v2: i64, v3: i64) {\n  v4 = i64.const 0\n  \
                 v5 = i64.eq v2 v4\n  br_if v5 3(v3) 2(v2, v3)\n  }\n\
                 block 2 (v6: i64, v7: i64) {\n  v8 = i64.load v6\n  v9 = i64.add v7 v8\n  \
                 v10 = i64.const 8\n  v11 = i64.sub v6 v10\n  br 1(v11, v9)\n  }\n\
                 block 3 (v12: i64) {\n  return v12\n  }\n}\n",
            );
        }

        #[test]
        fn br_table_jump_table_island() {
            // `br_table` lowers to a bounds check + an indirect `jmp` through a jump table that
            // Cranelift embeds in the code buffer. The block-driven walk must stop at the indirect
            // jmp and not decode the table bytes as instructions.
            cross_check(
                "func (i32) -> (i32) {\nblock 0 (v0: i32) {\n  \
                 br_table v0 [1(), 2(), 3()] 4()\n  }\n\
                 block 1 () {\n  v1 = i32.const 10\n  return v1\n  }\n\
                 block 2 () {\n  v2 = i32.const 20\n  return v2\n  }\n\
                 block 3 () {\n  v3 = i32.const 30\n  return v3\n  }\n\
                 block 4 () {\n  v4 = i32.const 99\n  return v4\n  }\n}\n",
            );
        }

        /// `call.dyn` and `return_call.dyn` through the fn table, by a guest index and by a constant
        /// one: the slot load, the record's type check and the call through its code pointer.
        #[test]
        fn call_dyn_through_the_fn_table() {
            let leaf = "func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = i64.const 1\n  \
                        v2 = i64.add v0 v1\n  return v2\n  }\n}\n";
            cross_check(&format!(
                "func (i64) -> (i64) {{\nblock 0 (v0: i64) {{\n  v1 = i32.wrap_i64 v0\n  \
                 v2 = call.dyn (i64) -> (i64) v1 (v0)\n  v3 = i32.const 1\n  \
                 v4 = call.dyn (i64) -> (i64) v3 (v2)\n  return v4\n  }}\n}}\n{leaf}"
            ));
            cross_check(&format!(
                "func (i64) -> (i64) {{\nblock 0 (v0: i64) {{\n  v1 = i32.wrap_i64 v0\n  \
                 return_call.dyn (i64) -> (i64) v1 (v0)\n  }}\n}}\n{leaf}"
            ));
        }

        /// #2594 — `call` and `return_call` through the callee's code word: the own slot's load at a
        /// fixed offset, with no type check, names the callee's record, whose code word is a function
        /// of the callee's type. Two callees of different types, so each call is checked against its
        /// own callee's contract.
        #[test]
        fn direct_calls_through_the_code_word() {
            let leaves = "func (i64) -> (i64) {\nblock 0 (v0: i64) {\n  v1 = i64.const 1\n  \
                          v2 = i64.add v0 v1\n  return v2\n  }\n}\n\
                          func (i64, i64) -> (i64) {\nblock 0 (v0: i64, v1: i64) {\n  \
                          v2 = i64.mul v0 v1\n  return v2\n  }\n}\n";
            cross_check(&format!(
                "func (i64) -> (i64) {{\nblock 0 (v0: i64) {{\n  v1 = call 1 (v0)\n  \
                 v2 = call 2 (v1, v0)\n  return_call 1(v2)\n  }}\n}}\n{leaves}"
            ));
        }

        #[test]
        fn decoder_rejects_a_syscall() {
            // Sanity on the allowlist: a hand-assembled `syscall` (0F 05) is Forbidden, and a `ret`
            // (C3) is Ret, with a `mov eax, 1` (B8 01 00 00 00) decoded at length 5 between them.
            let bytes = [0xB8, 0x01, 0x00, 0x00, 0x00, 0x0F, 0x05, 0xC3];
            assert_eq!(decode(&bytes, 0).len, 5);
            assert!(matches!(decode(&bytes, 5).kind, Kind::Forbidden("syscall")));
            assert!(matches!(decode(&bytes, 7).kind, Kind::Ret));
        }

        /// #2603 PR 4a (hole 17): packed-integer arithmetic and `mulx` *read* their memory operand,
        /// so the decoder marks it read-only — a rip-relative constant-pool access must not read as a
        /// store to the function's rodata. A real vector store stays a write. Bytes are the exact
        /// forms Cranelift emitted that this slice fixes.
        #[test]
        fn vector_memory_reads_are_not_stores() {
            // vpaddusb xmm, xmm, [rip+disp32] — VEX.128.66.0F.WIG DC; a 16-byte packed read.
            let d = decode(&[0xc5, 0xf9, 0xdc, 0x0d, 0x0f, 0x03, 0x00, 0x00], 0);
            assert!(
                d.operands.mem.is_some() && d.reads_only,
                "vpaddusb reads: {d:?}"
            );
            assert_eq!(d.width, 16, "packed read is 16 bytes");
            // paddusb xmm, [rip+disp32] — legacy 66 0F DC.
            let d = decode(&[0x66, 0x0f, 0xdc, 0x0d, 0x00, 0x00, 0x00, 0x00], 0);
            assert!(
                d.operands.mem.is_some() && d.reads_only,
                "paddusb reads: {d:?}"
            );
            // mulx r64, r64, [rip+disp32] — VEX.LZ.F2.0F38.W1 F6; reads an 8-byte source.
            let d = decode(&[0xc4, 0xe2, 0xf3, 0xf6, 0x0d, 0xbf, 0x01, 0x00, 0x00], 0);
            assert!(
                d.operands.mem.is_some() && d.reads_only,
                "mulx W1 reads: {d:?}"
            );
            assert_eq!(d.width, 8, "mulx W1 reads 8 bytes");
            // mulx r32, r32, [rip+disp32] — VEX.LZ.F2.0F38.W0 F6; a 4-byte source.
            let d = decode(&[0xc4, 0xe2, 0x7b, 0xf6, 0x05, 0xb9, 0x01, 0x00, 0x00], 0);
            assert!(d.reads_only && d.width == 4, "mulx W0 reads 4 bytes: {d:?}");
            // Regression guard: a real vector store must stay a write (not read-only), or the write
            // policy would miss it. movdqa [rip+disp32], xmm — 66 0F 7F.
            let d = decode(&[0x66, 0x0f, 0x7f, 0x0d, 0x00, 0x00, 0x00, 0x00], 0);
            assert!(
                d.operands.mem.is_some() && !d.reads_only,
                "movdqa store stays a write: {d:?}"
            );
        }

        /// #2813: Cranelift's unsigned-to-float conversion reads two rodata constants with
        /// `vunpcklps` and `vsubpd`. Both only read, each exactly 16 bytes, so neither is a store to
        /// the function's rodata, and the second, which ends the function, doesn't reach past it.
        /// EVEX has its own table: `vpmovqd [rax], xmm1` stores in the slot where `pmovzxdq` loads.
        #[test]
        fn vector_constant_reads_are_not_stores() {
            // [0] vunpcklps xmm0, xmm0, [rip + 0x18] reads [32]; [8] vsubpd xmm0, xmm0, [rip + 0x20]
            // reads [48]; [16] ret; then the two 16-byte constants, the second ending the function.
            let mut code = vec![0xc5, 0xf8, 0x14, 0x05, 0x18, 0, 0, 0];
            code.extend([0xc5, 0xf9, 0x5c, 0x05, 0x20, 0, 0, 0, 0xc3]);
            code.resize(64, 0);
            let f = findings(&code);
            assert!(f.is_empty(), "a constant read was flagged: {f:?}");
            let evex_store = decode(&[0x62, 0xf2, 0x7e, 0x08, 0x35, 0x08], 0); // vpmovqd [rax], xmm1
            assert!(
                evex_store.operands.mem.is_some() && !evex_store.reads_only,
                "{evex_store:?}"
            );
            assert!(decode(&[0x66, 0x0f, 0x38, 0x35, 0x08], 0).reads_only); // pmovzxdq xmm1, [rax]
        }

        /// A 16-bit push or pop moves rsp by 2, not the 8 the transfer models, so it is rejected
        /// rather than tracked 6 bytes off: a store the validator placed inside the frame could land
        /// on the return address.
        #[test]
        fn a_16bit_push_or_pop_is_rejected() {
            for insn in [
                &[0x66, 0x50][..],         // push ax
                &[0x66, 0x41, 0xff, 0x30], // push word [r8]
                &[0x66, 0x68, 0x01, 0x00], // push 1 (imm16)
                &[0x66, 0x58],             // pop ax
                &[0x66, 0x41, 0x8f, 0x00], // pop word [r8]
            ] {
                let d = decode(insn, 0);
                assert!(
                    matches!(d.kind, Kind::Forbidden("16-bit push/pop")),
                    "{insn:02x?}: {d:?}"
                );
            }
            assert!(matches!(decode(&[0x50], 0).kind, Kind::Normal)); // push rax
        }

        #[test]
        fn vector_gp_writes_are_modeled() {
            // The forms that move a value into a GP register must report that write, or a stale fact
            // (mem_base, a confined index) would survive the overwrite. (#2603 hole 17; the
            // completeness oracle checks every form, this pins the corpus-relevant ones by hand.)

            // mulx rax, rbx, [rip] — VEX.LZ.F2.0F38.W1 F6: writes BOTH GP dests (reg=rax, vvvv=rbx).
            let d = decode(&[0xc4, 0xe2, 0xe3, 0xf6, 0x05, 0, 0, 0, 0], 0);
            assert_eq!(
                writes_of(&d),
                bit(0) | bit(3),
                "mulx writes rax and rbx: {d:?}"
            );
            assert!(
                d.reads_only && d.width == 8,
                "mulx reads an 8-byte source: {d:?}"
            );

            // andn eax, ebx, [rip] — VEX.LZ.0F38.W0 F2: writes reg (rax), reads a 4-byte source.
            let d = decode(&[0xc4, 0xe2, 0x60, 0xf2, 0x05, 0, 0, 0, 0], 0);
            assert_eq!(writes_of(&d), bit(0), "andn writes rax: {d:?}");
            assert!(
                d.reads_only && d.width == 4,
                "andn reads a 4-byte source: {d:?}"
            );

            // blsr ebx, [rip] — VEX.LZ.0F38.W0 F3 /1: the destination is in vvvv (ebx), not reg.
            let d = decode(&[0xc4, 0xe2, 0x60, 0xf3, 0x0d, 0, 0, 0, 0], 0);
            assert_eq!(
                writes_of(&d),
                bit(3),
                "blsr writes its vvvv dest rbx: {d:?}"
            );

            // pextrq rbx, xmm0, 0 — 66 REX.W 0F3A 16 /r ib: writes the GP r/m (rbx).
            let d = decode(&[0x66, 0x48, 0x0f, 0x3a, 0x16, 0xc3, 0x00], 0);
            assert_eq!(writes_of(&d), bit(3), "pextrq writes rbx: {d:?}");

            // cvtsd2si rbx, [rip] — F2 REX.W 0F 2D /r: a float→GP-int convert writes the GP reg.
            let d = decode(&[0xf2, 0x48, 0x0f, 0x2d, 0x1d, 0, 0, 0, 0], 0);
            assert_eq!(writes_of(&d), bit(3), "cvtsd2si writes rbx: {d:?}");

            // movmskps eax, xmm1 — 0F 50 /r: a lane-mask into a GP reg (no memory).
            let d = decode(&[0x0f, 0x50, 0xc1], 0);
            assert_eq!(writes_of(&d), bit(0), "movmskps writes rax: {d:?}");

            // movd r/m32, xmm (store to a GP reg) — 66 0F 7E /r: writes the r/m GP reg (rbx).
            let d = decode(&[0x66, 0x0f, 0x7e, 0xc3], 0);
            assert_eq!(writes_of(&d), bit(3), "movd-to-reg writes rbx: {d:?}");

            // cmpxchg rbx, rcx — 0F B1 /r: writes its r/m destination (rbx) and rax.
            let d = decode(&[0x48, 0x0f, 0xb1, 0xcb], 0);
            assert_eq!(
                writes_of(&d),
                bit(0) | bit(3),
                "cmpxchg writes rax and rbx: {d:?}"
            );

            // An EVEX compressed-disp8 memory operand is rejected (its scale is unknown): vaddpd with
            // a disp8 (ModRM 0x40) must not decode to a trusted access. EVEX.66.0F.W1 58.
            let d = decode(&[0x62, 0xf1, 0xfd, 0x08, 0x58, 0x40, 0x02], 0);
            assert!(
                matches!(d.kind, Kind::Forbidden(_)),
                "EVEX disp8 rejected (unknown scale): {d:?}"
            );
            // Its disp32 form (ModRM 0x05, rip-relative) decodes — the scale applies only to disp8.
            let d = decode(&[0x62, 0xf1, 0xfd, 0x08, 0x58, 0x05, 0, 0, 0, 0], 0);
            assert_eq!(d.kind, Kind::Normal, "EVEX disp32 decodes: {d:?}");
        }

        /// The abstract lattice's `meet` (the fact true on both paths, and the order the checker
        /// relies on) and the loop-header widening that bounds the fixpoint (#2535).
        #[test]
        fn lattice_meet_and_widen() {
            use Fact::*;
            let conf = Confined {
                bound: 0x20_0000_0000,
                guard: 0x20_0000_0000,
            };
            assert_eq!(MemBase.meet(MemBase), MemBase);
            assert_eq!(MemBase.meet(Vmctx), Unknown);
            assert_eq!(conf.meet(conf), conf);
            let other_guard = Confined {
                bound: 0x20_0000_0000,
                guard: 4096,
            };
            assert_eq!(conf.meet(other_guard), Unknown); // different guard ⇒ no fact
                                                         // The same guard with a looser bound: the meet keeps the looser one.
            let looser = Confined {
                bound: 0x30_0000_0000,
                guard: 0x20_0000_0000,
            };
            assert_eq!(conf.meet(looser), looser);
            assert_eq!(conf.meet(Unknown), Unknown);
            assert_eq!(Const(5).meet(Const(5)), Const(5));
            assert_eq!(Const(5).meet(Const(6)), Bounded(7));
            assert_eq!(Const(0).meet(Bounded(8)), Bounded(8));
            assert_eq!(Const(-5).meet(Const(6)), Unknown);
            // A bound true on both paths is the looser (larger) of the two.
            assert_eq!(Bounded(4).meet(Bounded(8)), Bounded(8));
            assert_eq!(Bounded(4).meet(MemBase), Unknown);
            // Two stack pointers at different offsets still point into the stack.
            assert_eq!(Stack(Some(-8)).meet(Stack(Some(-16))), Stack(None));
            assert_eq!(Stack(Some(-8)).meet(MemBase), Unknown);

            // Loop-header widening is the standard `∇` operator: a `WinPtr` whose offset rose since the
            // previous round is a strided pointer and is dropped; a loop-invariant one (same offset)
            // and the mask-derived `Bounded`, context-param and `Confined` facts all survive, so an
            // invariant window base, a `call.dyn` index or a strided bound carried around a loop keeps
            // its fact (#2603) and the fixpoint still terminates.
            let mut prev = State::entry(Frame::UNKNOWN);
            prev.regs[8] = Bounded(16);
            prev.regs[9] = conf;
            prev.regs[10] = WinPtr(0x1000); // invariant: same offset this round
            prev.regs[11] = WinPtr(0x1000); // strided: offset rose this round
            let mut s = prev.clone();
            s.regs[11] = WinPtr(0x2000);
            s.widen_against(Some(&prev));
            assert_eq!(
                s.regs[8],
                Bounded(16),
                "a mask bound can't grow, so widening keeps it"
            );
            assert_eq!(s.regs[9], conf);
            assert_eq!(
                s.regs[10],
                WinPtr(0x1000),
                "a loop-invariant window pointer survives"
            );
            assert_eq!(
                s.regs[11], Unknown,
                "a strided window pointer whose offset grew is dropped"
            );
            assert_eq!(s.regs[reg::RDI as usize], MemBase);
            // First visit (no previous state): nothing is widened yet.
            let mut first = State::entry(Frame::UNKNOWN);
            first.regs[10] = WinPtr(0x1000);
            first.widen_against(None);
            assert_eq!(
                first.regs[10],
                WinPtr(0x1000),
                "a newly-seen window pointer is not yet growing"
            );
        }

        // --- the hand-assembled policy tests ---

        /// The 128 GiB reservation of a real module (`guard_offset` 0x20_0000_0000), for the window
        /// accesses the tests below assemble by hand.
        const WIN: Option<WindowLayout> = Some(WindowLayout {
            mask: 0x1F_FFFF_FFFF,
            guard_offset: 0x20_0000_0000,
            min_reserved: 0,
            pages: 0,
        });

        /// `mov rax, 0x20_0000_0000` — the guard offset, D63's redirect target (10 bytes).
        const GUARD: [u8; 10] = [0x48, 0xb8, 0, 0, 0, 0, 0x20, 0, 0, 0];

        /// The module the hand-assembled guest functions below belong to: [`WIN`]'s window, a
        /// four-entry fn table, and two function types — type 0 pops nothing, type 1 pops 16 bytes.
        const G: Guest<'static> = Guest {
            abi: Abi::Legacy,
            window: WIN,
            table: 4,
            types: &[Some(TAIL0), Some(TAIL16)],
            own: &[],
            type_hashes: &[],
            got: None,
        };

        /// The length of the overflow-check prologue [`checked`] prepends.
        const CHECK_LEN: usize = 19;

        /// Wrap a body snippet in the canonical overflow-check prologue the JIT emits
        /// (`emit_stack_check`: `mov rax,rsp; add rax,-RED_ZONE; cmp rax,stack_limit; jb trap`), so
        /// a body-focused snippet runs in the `checked` state a `call` requires (I5), plus the trap
        /// block — a bare `ret` — the check branches to. The body begins at `CHECK_LEN`; a caller
        /// placing relocations adds that to its offsets. The prologue touches only `rax`, so it
        /// disturbs no fact the body relies on, and a fixed prefix preserves intra-body rip-relative
        /// references (instruction and target shift together).
        fn checked(body: &[u8]) -> Vec<u8> {
            let rel = (body.len() as i32).to_le_bytes();
            let mut v = vec![
                0x48, 0x89, 0xe0, // mov rax, rsp
                0x48, 0x81, 0xc0, 0x00, 0xc0, 0xff, 0xff, // add rax, -0x4000
                0x48, 0x3b, 0xc1, // cmp rax, rcx
                0x0f, 0x82, rel[0], rel[1], rel[2], rel[3], // jb <trap, past the body>
            ];
            debug_assert_eq!(v.len(), CHECK_LEN);
            v.extend_from_slice(body);
            v.push(0xc3); // trap block: ret
            v
        }

        fn findings(bytes: &[u8]) -> Vec<Finding> {
            check(bytes, &[], Entry::Guest(&G), Frame::UNKNOWN)
        }

        fn has(f: &[Finding], needle: &str) -> bool {
            f.iter().any(|f| f.why.contains(needle))
        }

        /// What the hand-assembled calls below name: a Tail-CC callee that pops nothing.
        const TAIL0: Contract = Contract {
            clobbers: SYSV_CLOBBERS,
            pops: Some(0),
            abi: CallAbi::SysV,
            args: &[],
            safepoint: false,
            ret: Ret::Unknown,
        };

        /// A Tail-CC callee with 16 bytes of stack arguments.
        const TAIL16: Contract = Contract {
            clobbers: SYSV_CLOBBERS,
            pops: Some(16),
            abi: CallAbi::SysV,
            args: &[],
            safepoint: false,
            ret: Ret::Unknown,
        };

        /// The relocation a call or tail call to [`TAIL0`] carries on the `rel32` at `at`.
        fn call_reloc(at: u32) -> Reloc {
            Reloc {
                at,
                kind: R::X86CallPCRel4,
                addend: -4,
                callee: Some(TAIL0),
            }
        }

        /// A relocation of kind `kind` on data at `at`, naming nothing a call may reach.
        fn data_reloc(at: u32, kind: R) -> Reloc {
            Reloc {
                at,
                kind,
                addend: 0,
                callee: None,
            }
        }

        /// `bytes` = `GUARD` followed by `rest`.
        fn after_guard(rest: &[u8]) -> Vec<u8> {
            [&GUARD[..], rest].concat()
        }

        /// Run `bytes`, one block, from the entry state.
        fn run(bytes: &[u8]) -> State {
            run_with(bytes, &[])
        }

        /// [`run`], with `relocs`.
        fn run_with(bytes: &[u8], relocs: &[Reloc]) -> State {
            let mut fs = Vec::new();
            let ctx = Ctx {
                bytes,
                relocs,
                guest: G,
                frame: Frame::UNKNOWN,
                reentry: None,
            };
            let (insns, _) = decode_block(ctx, 0, bytes.len(), &mut fs);
            let mut scratch = TransferScratch::default();
            let mut state = State::entry(Frame::UNKNOWN);
            transfer_block(
                &insns,
                ctx.relocs,
                &mut state,
                None,
                ctx,
                false,
                None,
                true,
                &mut scratch,
            );
            state
        }

        /// A window access through an index that was **not** confined by the D63 sequence is the
        /// escape-relevant case the policy must flag: `mov rax, [rdi + r8]` with `r8` a guest
        /// argument (unknown, unconfined) and `rdi` = `mem_base`.
        #[test]
        fn policy_flags_unconfined_window_index() {
            let f = findings(&[0x4a, 0x8b, 0x04, 0x07, 0xc3]); // mov rax,[rdi+r8*1]; ret
            assert!(has(&f, "unconfined index"), "{f:?}");
        }

        /// A compare bounds only the bits it compares: `cmp eax, K; jae` proves `eax < K` on the
        /// fall-through, which says nothing of `rax` while its upper half is unknown. A 64-bit compare,
        /// or a 32-bit one of a register already below `2^32`, bounds the register.
        #[test]
        fn refine_a_compare_bounds_only_the_bits_it_compares() {
            let guarded = |cmp: &[u8], pre: &[u8]| {
                // pre; cmp …, 0x100; jae skip; mov rcx, [rdi + rax]; ret; skip: ret
                [pre, cmp, &[0x73, 0x05, 0x48, 0x8b, 0x0c, 0x07, 0xc3, 0xc3]].concat()
            };
            let cmp32 = [0x3d, 0x00, 0x01, 0, 0]; // cmp eax, 0x100
            let cmp64 = [0x48, 0x3d, 0x00, 0x01, 0, 0]; // cmp rax, 0x100
            let f = findings(&guarded(&cmp32, &[]));
            assert!(
                has(&f, "unconfined index"),
                "rax's upper half is unknown: {f:?}"
            );
            assert!(findings(&guarded(&cmp64, &[])).is_empty());
            let zext = [0x89, 0xc0]; // mov eax, eax: rax < 2^32
            let f = findings(&guarded(&cmp32, &zext));
            assert!(f.is_empty(), "{f:?}");
        }

        /// #2811: Cranelift keeps the `brif` of a condition it folded to a constant, materialized as
        /// `xor r, r` (or `mov r, 1`) and tested with `test r8, r8`. The branch goes one way on every
        /// run, so the edge it never takes carries no state, and the code only that edge reaches (in
        /// #2811 a page check's table read past the window) goes unchecked. `dead` is code the policy
        /// rejects: a window access through an unconfined index.
        #[test]
        fn decided_branch_skips_the_edge_it_never_takes() {
            const DEAD: [u8; 5] = [0x4a, 0x8b, 0x04, 0x07, 0xc3]; // mov rax, [rdi + r8]; ret
            const TEST: [u8; 3] = [0x45, 0x84, 0xd2]; // test r10b, r10b
            const RET: [u8; 1] = [0xc3];
            let zero = [0x45, 0x31, 0xd2]; // xor r10d, r10d
            let one = [0x41, 0xba, 1, 0, 0, 0]; // mov r10d, 1
                                                // jne never taken: the target is dead. jne always taken: the fall-through is.
            let never = [&zero[..], &TEST, &[0x75, 0x01], &RET, &DEAD].concat();
            let always = [&one[..], &TEST, &[0x75, 0x05], &DEAD, &RET].concat();
            for code in [&never, &always] {
                let f = findings(code);
                assert!(
                    f.is_empty(),
                    "a decided branch's dead edge was checked: {f:?}"
                );
            }
            // Undecided (r10 unknown), both edges run, and the bad access is flagged.
            let open = [&TEST[..], &[0x75, 0x01], &RET, &DEAD].concat();
            assert!(has(&findings(&open), "unconfined index"));
            // Without REX, `test dh, dh` reads bits 8–15 of rdx, not rsi's low byte, so a known esi
            // decides nothing.
            let esi = [0xbe, 1, 0, 0, 0]; // mov esi, 1
            let high = [&esi[..], &[0x84, 0xf6, 0x75, 0x05], &DEAD, &RET].concat(); // test dh, dh
            assert!(has(&findings(&high), "unconfined index"));
        }

        /// A memory access whose base register has no recognized provenance (here `r9`, a guest
        /// argument) is flagged — it is neither the window, the stack, vmctx, the fn-table, nor rodata.
        #[test]
        fn policy_flags_unknown_base() {
            let f = findings(&[0x49, 0x8b, 0x01, 0xc3]); // mov rax,[r9]; ret
            assert!(has(&f, "unrecognized provenance"), "{f:?}");
        }

        /// A module without a window has no window access to re-prove: one is flagged rather than
        /// checked against the guard the code itself chose.
        #[test]
        fn policy_flags_a_window_access_without_a_window() {
            let bytes = after_guard(&[
                0x4c, 0x3b, 0xc0, // cmp r8, rax
                0x4c, 0x0f, 0x43, 0xc0, // cmovae r8, rax
                0x4a, 0x8b, 0x04, 0x07, // mov rax, [rdi + r8*1]
                0xc3,
            ]);
            let f = check(
                &bytes,
                &[],
                Entry::Guest(&Guest { window: None, ..G }),
                Frame::UNKNOWN,
            );
            assert!(has(&f, "no window"), "{f:?}");
            // A trampoline's arguments are the host's, so the memory policy waits for its contract.
            assert!(check(&bytes, &[], Entry::Host, Frame::UNKNOWN).is_empty());
        }

        /// The full D63 confinement sequence is recognized and produces no finding: materialize the
        /// guard, compare the index, `cmovae` it to the guard, then access `[mem_base + confined]`.
        #[test]
        fn policy_accepts_the_confinement_sequence() {
            let bytes = after_guard(&[
                0x4c, 0x3b, 0xc0, // cmp r8, rax
                0x4c, 0x0f, 0x43, 0xc0, // cmovae r8, rax
                0x4a, 0x8b, 0x04, 0x07, // mov rax, [rdi + r8*1]
                0xc3, // ret
            ]);
            let f = findings(&bytes);
            assert!(f.is_empty(), "the confinement sequence was flagged: {f:?}");
        }

        /// Real D63 code compares against a bound in the function's own constant pool, since the
        /// reservation doesn't fit an `imm32` (`cmp idx, [rip + k]`). The bound is read from the bytes
        /// — and only when no relocation patches them, so a patched constant confines nothing.
        #[test]
        fn policy_reads_the_d63_bound_from_the_constant_pool() {
            let bytes = [
                0x48, 0xb9, 0, 0, 0, 0, 0x20, 0, 0, 0, // [0]  mov rcx, guard
                0x4c, 0x3b, 0x05, 0x09, 0, 0, 0, // [10] cmp r8, [rip + 9] → [26]
                0x4c, 0x0f, 0x43, 0xc1, // [17] cmovae r8, rcx
                0x4a, 0x8b, 0x04, 0x07, // [21] mov rax, [rdi + r8*1]
                0xc3, // [25] ret
                0, 0, 0, 0, 0x20, 0, 0, 0, // [26] the bound, 0x20_0000_0000
            ];
            let f = findings(&bytes);
            assert!(
                f.is_empty(),
                "a constant-pool bound was not recognized: {f:?}"
            );
            let patched = [data_reloc(26, R::Abs8)];
            let f = check(&bytes, &patched, Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                has(&f, "unconfined index"),
                "a patched bound confined: {f:?}"
            );
        }

        /// br_table's index clamp is the mirrored, 32-bit form of the same `cmov` shape: `mov eax, n;
        /// cmp ecx, eax; cmovb eax, ecx` leaves `rax` in `[0, n]`.
        #[test]
        fn the_br_table_clamp_is_confined() {
            let s = run(&[
                0xb8, 0x02, 0, 0, 0, // mov eax, 2
                0x44, 0x89, 0xc1, // mov ecx, r8d
                0x39, 0xc1, // cmp ecx, eax
                0x0f, 0x42, 0xc1, // cmovb eax, ecx
            ]);
            assert_eq!(s.regs[0], Fact::Confined { bound: 2, guard: 2 });
        }

        /// D63 with an access offset compares the address and selects the address *plus the
        /// offset*: `lea r10, [rcx + 0x14]; cmp rcx, k; cmova r10, guard`. `r10` is the compared value
        /// plus 0x14, so it is confined to `[0, k + 0x15) ∪ {guard}`. A negative offset could wrap below
        /// zero, so it confines nothing.
        #[test]
        fn policy_d63_with_an_access_offset_is_confined() {
            let form = |lea_disp: u8| {
                let mut b = vec![0x4c, 0x8d, 0x51, lea_disp]; // lea r10, [rcx + disp8]
                b.extend([0x48, 0xba, 0, 0, 0, 0, 0x20, 0, 0, 0]); // mov rdx, 0x20_0000_0000
                b.extend([0x48, 0x81, 0xf9, 0xe8, 0xff, 0xff, 0x7f]); // cmp rcx, 0x7fff_ffe8
                b.extend([0x4c, 0x0f, 0x47, 0xd2]); // cmova r10, rdx
                b.extend([0x42, 0x89, 0x04, 0x17]); // mov [rdi + r10*1], eax
                b.push(0xc3);
                b
            };
            let f = findings(&form(0x14));
            assert!(f.is_empty(), "D63 with an offset was flagged: {f:?}");
            assert!(has(&findings(&form(0xf8)), "unconfined index")); // lea r10, [rcx − 8]
        }

        /// #2784 (G1): a `cmp idx, K; jae out` bounds `idx` on the **fall-through** edge, where
        /// Cranelift lays the in-range `br_table`/array code. The validator refines that edge (the
        /// mirror of the `jb`-taken refinement), so a window access through the bounded index on the
        /// fall-through is confined. Without the `jae` refinement the index is `Unknown` and flagged.
        /// The compare is 32-bit, so it bounds `r8` only because `r8` is already below `2^32`.
        #[test]
        fn policy_a_jae_bounds_the_fall_through_index() {
            let bytes = [
                0x45, 0x89, 0xc0, // [00] mov r8d, r8d   (r8 < 2^32)
                0x41, 0x83, 0xf8, 0x40, // [03] cmp r8d, 0x40
                0x0f, 0x83, 0x05, 0, 0, 0, // [07] jae +5 (→ 0x12)
                0x42, 0x8b, 0x04, 0x87, // [0d] mov eax, [rdi + r8*4]   (fall: r8 < 0x40)
                0xc3, // [11] ret
                0xc3, // [12] ret  (jae target: out of range)
            ];
            assert!(
                findings(&bytes).is_empty(),
                "a jae-bounded index was flagged: {:?}",
                findings(&bytes)
            );
            // The same access without the bound is the escape-relevant case, and is flagged.
            assert!(has(
                &findings(&[0x42, 0x8b, 0x04, 0x87, 0xc3]),
                "unconfined index"
            ));
        }

        /// #2784 (G2): a 32-bit reg-reg `mov` zero-extends, so it keeps a bounded source bound. Here
        /// `cmp r8d,K; jae` bounds `r8` on the fall-through, `mov eax, r8d` carries that bound to
        /// `rax` (as `Bounded(min(K, 2^32))`), and the window access through `rax` is confined.
        #[test]
        fn transfer_a_32bit_move_keeps_the_source_bound() {
            let bytes = [
                0x41, 0x83, 0xf8, 0x40, // [00] cmp r8d, 0x40
                0x0f, 0x83, 0x07, 0, 0, 0, // [04] jae +7 (→ 0x11)
                0x44, 0x89, 0xc0, // [0a] mov eax, r8d        (Mov32: eax = Bounded(0x40))
                0x8b, 0x0c, 0x87, // [0d] mov ecx, [rdi + rax*4]
                0xc3, // [10] ret
                0xc3, // [11] ret  (jae target)
            ];
            assert!(
                findings(&bytes).is_empty(),
                "a 32-bit move dropped the index bound: {:?}",
                findings(&bytes)
            );
            // A 32-bit move with no source bound still yields `Bounded(2^32)` — a 32-bit write's
            // guarantee — so a register written by one never reads back as an unbounded pointer.
            let s = run(&[0x44, 0x89, 0xc0, 0xc3]); // mov eax, r8d; ret  (r8 = Unknown at entry)
            assert_eq!(s.regs[0], Fact::Bounded(1 << 32));
        }

        /// #2815: a 32-bit ALU or shift write zero-extends, so it is below `2^32` even when it wraps.
        /// tinfl's length lookup indexes two tables with `(sym & 0x1ff) − 0x101` computed in 32 bits,
        /// and the lowering elides D63 because every such index stays inside the reservation. These
        /// are its instructions, with `rdi` as the window base and `r8` for tinfl's callee-saved `r14`.
        #[test]
        fn transfer_a_32bit_alu_or_shift_write_is_below_2_32() {
            const MASK: [u8; 7] = [0x41, 0x81, 0xe0, 0xff, 0x01, 0, 0]; // and r8d, 0x1ff
            const SUB: [u8; 7] = [0x41, 0x81, 0xe8, 0x01, 0x01, 0, 0]; // sub r8d, 0x101

            // movzx ecx, byte [rdi + r8 + 0x8120]
            const LOAD: [u8; 9] = [0x4a, 0x0f, 0xb6, 0x8c, 0x07, 0x20, 0x81, 0, 0];
            // movzx eax, word [rdi + r8*2 + 0x50a6]
            const LOAD2: [u8; 9] = [0x4a, 0x0f, 0xb7, 0x84, 0x47, 0xa6, 0x50, 0, 0];
            let code = [&MASK[..], &SUB, &LOAD, &LOAD2, &[0xc3]].concat();
            assert!(
                findings(&code).is_empty(),
                "a wrapping 32-bit index was flagged: {:?}",
                findings(&code)
            );
            // `sub eax, 0x10` then `lea rdx, [rax + 0x80d5]`: the 32-bit result plus a displacement.
            let lea = [
                0x83, 0xe8, 0x10, // sub eax, 0x10
                0x48, 0x8d, 0x90, 0xd5, 0x80, 0, 0, // lea rdx, [rax + 0x80d5]
                0x0f, 0xbe, 0x14, 0x17, // movsx edx, byte [rdi + rdx]
                0xc3,
            ];
            assert!(findings(&lea).is_empty(), "{:?}", findings(&lea));
            // Every 32-bit register form of the two groups, whatever its op, encoding or count.
            let fact_after = |w: &[u8], r: usize| run(&[w, &[0xc3]].concat()).regs[r];
            for w in [
                &[0x41, 0x01, 0xc8][..],   // add r8d, ecx
                &[0x44, 0x33, 0xc1],       // xor r8d, ecx
                &[0x41, 0x83, 0xf0, 0x01], // xor r8d, 1
                &[0x41, 0xc1, 0xe0, 0x03], // shl r8d, 3
                &[0x41, 0xd1, 0xf8],       // sar r8d, 1
                &[0x41, 0xd3, 0xc0],       // rol r8d, cl
            ] {
                assert_eq!(fact_after(w, 8), Fact::Bounded(1 << 32), "{w:02x?}");
            }
            let sub_eax = [0x2d, 1, 0, 0, 0]; // sub eax, 1 (the accumulator form)
            assert_eq!(fact_after(&sub_eax, 0), Fact::Bounded(1 << 32));

            // A 64-bit op the transfer doesn't model clobbers the bound.
            let xor64 = [&MASK[..], &[0x49, 0x31, 0xc8]].concat(); // …; xor r8, rcx
            assert_eq!(fact_after(&xor64, 8), Fact::Unknown);
            // A 16-bit or an 8-bit write keeps the register's upper bits, so it bounds nothing, even
            // though the prefixes' operand size of the byte form is 32 bits.
            let narrow = |w: &[u8]| [w, &LOAD, &[0xc3]].concat();
            let sub16 = [0x66, 0x41, 0x81, 0xe8, 0x01, 0x01]; // sub r8w, 0x101
            assert!(has(&findings(&narrow(&sub16)), "unconfined index"));
            let add8 = [0x41, 0x00, 0xc8]; // add r8b, cl
            assert!(has(&findings(&narrow(&add8)), "unconfined index"));
            assert_eq!(fact_after(&[0x66, 0x2d, 1, 0], 0), Fact::Unknown); // sub ax, 1
        }

        /// #2815: a 64-bit `shl` of a bounded value stays bounded while it cannot carry out. tinfl
        /// scales a 32-bit index by two this way before adding a table's offset.
        #[test]
        fn transfer_shl_keeps_a_bound() {
            const WIDEN: [u8; 3] = [0x44, 0x89, 0xf2]; // mov edx, r14d    → rdx < 2^32
            const OFFSET: [u8; 7] = [0x48, 0x81, 0xc2, 0x60, 0x50, 0, 0]; // add rdx, 0x5060
            const LOAD: [u8; 4] = [0x0f, 0xb7, 0x14, 0x17]; // movzx edx, word [rdi + rdx]
            let access = |shift: &[u8]| [&WIDEN[..], shift, &OFFSET, &LOAD, &[0xc3]].concat();
            let by_one = access(&[0x48, 0xd1, 0xe2]); // shl rdx, 1
            assert!(findings(&by_one).is_empty(), "{:?}", findings(&by_one));
            let by_three = [&WIDEN[..], &[0x48, 0xc1, 0xe2, 0x03, 0xc3]].concat(); // shl rdx, 3
            assert_eq!(
                run(&by_three).regs[reg::RDX as usize],
                Fact::Bounded(((1u64 << 32) - 1) * 8 + 1)
            );
            // A shift that could carry out, or by `cl`, bounds nothing.
            let by_forty = [0x48, 0xc1, 0xe2, 0x28]; // shl rdx, 40
            let by_cl = [0x48, 0xd3, 0xe2]; // shl rdx, cl
            for shift in [&by_forty[..], &by_cl] {
                let state = run(&[&WIDEN[..], shift, &[0xc3]].concat());
                assert_eq!(state.regs[reg::RDX as usize], Fact::Unknown, "{shift:02x?}");
                assert!(has(&findings(&access(shift)), "unconfined index"));
            }
        }

        /// #2814: a demand-paged page check scales its index by 8 with a 64-bit `shl`, then reads the
        /// access table at `(index·8 + 0x4007) >> 12`, which the `shl`'s bound keeps below `0x44`.
        /// These are `paging_bench`'s instructions, with `rsi`/`r8` for its callee-saved `rbx`/`r12`:
        /// clean against a 256-page window's 0x101-byte table, flagged against a 64-page window's
        /// 0x41 bytes.
        #[test]
        fn page_check_index_through_shl_stays_in_the_table() {
            let mut bytes = vec![0x48, 0x8b, 0xb2]; // mov rsi, [rdx + PAGES]   (the access table)
            bytes.extend_from_slice(&LEGACY_VMCTX_PAGES.to_le_bytes());
            bytes.extend_from_slice(&[
                0x49, 0x81, 0xe0, 0xff, 0x7f, 0, 0, // and r8, 0x7fff
                0x4c, 0x89, 0xc0, // mov rax, r8
                0x48, 0xc1, 0xe0, 0x03, // shl rax, 3
                0x48, 0x81, 0xc0, 0x07, 0x40, 0, 0, // add rax, 0x4007
                0x48, 0xc1, 0xe8, 0x0c, // shr rax, 12
                0x48, 0x0f, 0xb6, 0x04, 0x06, // movzx rax, byte [rsi + rax]
                0xc3,
            ]);
            let with_pages = |pages: u64| {
                let window = Some(WindowLayout {
                    mask: (1u64 << 37) - 1,
                    guard_offset: 1u64 << 37,
                    min_reserved: 0,
                    pages,
                });
                check(
                    &bytes,
                    &[],
                    Entry::Guest(&Guest { window, ..G }),
                    Frame::UNKNOWN,
                )
            };
            assert!(with_pages(0x100).is_empty(), "{:?}", with_pages(0x100));
            assert!(
                has(&with_pages(0x40), "access-table read reaches +0x44"),
                "{:?}",
                with_pages(0x40)
            );
        }

        /// #2784 (G3): a function that spills **more than 32** confined window indices to distinct
        /// frame slots and reloads each keeps every one — the slot store is a `Vec`, not a fixed
        /// 32-entry array whose overflow would drop a later slot and read its reload as `Unknown`.
        /// Mirrors the unrolled libc large-copy (one chibicc function spills 532).
        #[test]
        fn transfer_many_spilled_confined_indices_all_survive() {
            const N: i32 = 40; // > the old SLOT_CAP of 32
            let mut b = vec![
                0x49, 0x83, 0xe0, 0x3f, // and r8, 0x3f        → r8 = Bounded(0x40)
                0x48, 0x81, 0xec, 0x80, 0x01, 0,
                0, // sub rsp, 0x180  (48 slots, within RED_ZONE)
            ];
            // Spill r8 to N distinct frame slots.
            for k in 0..N {
                b.extend([0x4c, 0x89, 0x84, 0x24]); // mov [rsp + disp32], r8
                b.extend((8 * k).to_le_bytes());
            }
            // Reload each and read the window through it — every reload must stay `Bounded`.
            for k in 0..N {
                b.extend([0x4c, 0x8b, 0x8c, 0x24]); // mov r9, [rsp + disp32]
                b.extend((8 * k).to_le_bytes());
                b.extend([0x42, 0x8b, 0x04, 0x0f]); // mov eax, [rdi + r9*1]
            }
            b.extend([0x48, 0x81, 0xc4, 0x80, 0x01, 0, 0]); // add rsp, 0x180
            b.push(0xc3); // ret
            assert!(
                findings(&b).is_empty(),
                "a spilled confined index past slot 32 was dropped: {:?}",
                findings(&b)
            );
        }

        /// #2788: the D63 sequence Cranelift emits at a loop header after rematerializing a reload —
        /// `cmp r9, K` of the index **as it enters the block**, then a fresh reload of the same spill
        /// into the register the `cmov` selects from. The two are one value only because every edge
        /// into the block has just reloaded `r9` from that slot, so the register-slot tie must cross
        /// the edge (`State::copies`). `path_b` is the second edge into the join.
        fn reload_join(path_b: &[u8]) -> Vec<u8> {
            let mut b = vec![
                0x48, 0x83, 0xec, 0x18, // [00] sub rsp, 0x18
                0x4c, 0x89, 0x44, 0x24,
                0x08, // [04] mov [rsp+8], r8      (spill a guest index)
                0x49, 0xba, 0, 0, 0, 0, 0x20, 0, 0, 0, // [09] mov r10, 0x20_0000_0000 (guard)
                0x4d, 0x85, 0xc0, // [13] test r8, r8
                0x0f, 0x84, 0x0a, 0, 0, 0, // [16] je +0x0a → path B
                0x4c, 0x8b, 0x4c, 0x24, 0x08, // [1c] path A: mov r9, [rsp+8]
                0xe9, // [21] jmp → the join
            ];
            b.extend((path_b.len() as i32).to_le_bytes());
            b.extend(path_b); // [26] path B, falling through into the join
            b.extend([
                0x49, 0x81, 0xf9, 0xf0, 0xff, 0xff, 0x7f, // join: cmp r9, 0x7fff_fff0
                0x4c, 0x8b, 0x4c, 0x24, 0x08, // mov r9, [rsp+8]   (the rematerialized reload)
                0x4c, 0x89, 0xc8, // mov rax, r9
                0x49, 0x0f, 0x43, 0xc2, // cmovae rax, r10
                0x8b, 0x04, 0x07, // mov eax, [rdi + rax]
                0x48, 0x83, 0xc4, 0x18, // add rsp, 0x18
                0xc3, // ret
            ]);
            b
        }

        /// Both edges reload `r9` from the spill, so the join's `cmp r9` and its `cmov` of a fresh
        /// reload are one value, and the access is D63-confined.
        #[test]
        fn transfer_a_reload_tie_crosses_a_join() {
            let reload = [0x4c, 0x8b, 0x4c, 0x24, 0x08]; // mov r9, [rsp+8]
            let f = findings(&reload_join(&reload));
            assert!(f.is_empty(), "a tie both edges establish was lost: {f:?}");
        }

        /// The tie is carried only where every edge establishes it: if one edge leaves a different
        /// value in `r9`, or overwrites the slot after reloading it, the compared and selected values
        /// may differ, and the access is unconfined.
        #[test]
        fn transfer_a_reload_tie_needs_every_edge() {
            let other = [0x49, 0x89, 0xc9]; // mov r9, rcx
            assert!(has(&findings(&reload_join(&other)), "unconfined index"));
            let overwritten = [
                0x4c, 0x8b, 0x4c, 0x24, 0x08, // mov r9, [rsp+8]
                0x48, 0x89, 0x4c, 0x24,
                0x08, // mov [rsp+8], rcx  (the slot no longer holds r9)
            ];
            assert!(has(
                &findings(&reload_join(&overwritten)),
                "unconfined index"
            ));
            // The same overwrite by a `pop [mem]`, whose address is taken after the pop.
            let popped = [
                0x4c, 0x8b, 0x4c, 0x24, 0x08, // mov r9, [rsp+8]
                0x51, // push rcx
                0x8f, 0x44, 0x24, 0x08, // pop qword [rsp+8]  (rcx into the slot)
            ];
            assert!(has(&findings(&reload_join(&popped)), "unconfined index"));
        }

        /// The tie is a fact `verify` checks, not one it trusts: a proposal that claims `r9` is tied
        /// to the spill at a join one edge does not establish it on is rejected at that edge.
        #[test]
        fn verify_rejects_a_tie_an_edge_does_not_carry() {
            let other = [0x49, 0x89, 0xc9]; // mov r9, rcx — path B leaves another value in r9
            let bytes = reload_join(&other);
            let ctx = Ctx {
                bytes: &bytes,
                relocs: &[],
                guest: G,
                frame: Frame::UNKNOWN,
                reentry: None,
            };
            let mut fs = Vec::new();
            let cfg = Cfg::build(ctx, &mut fs);
            assert!(fs.is_empty(), "{fs:?}");
            let mut lie = propose(&cfg, ctx);
            let join = cfg
                .leaders
                .iter()
                .position(|&l| l == 0x26 + other.len())
                .expect("the join is a block");
            let mut s = lie[join].clone().expect("the join is reached");
            assert_eq!(
                s.copies[9], None,
                "the honest proposal ties nothing at the join"
            );
            s.set_copy(9, Some(CopyOf::Slot(-0x10, 0))); // the spill `[rsp+8]`, after `sub rsp, 0x18`
            lie[join] = Some(s);
            let mut f = Vec::new();
            verify(&cfg, &lie, &[], ctx, &mut f);
            assert!(has(&f, "does not hold on the edge"), "{f:?}");
        }

        /// Hole 7's `lea` form: a 32-bit `lea` truncates the address, so `lea eax, [rsp + 8]` is no
        /// stack pointer.
        #[test]
        fn policy_a_narrow_lea_is_no_pointer() {
            let bytes = [
                0x8d, 0x44, 0x24, 0x08, // lea eax, [rsp + 8]
                0x48, 0x8b, 0x08, // mov rcx, [rax]
                0xc3,
            ];
            let f = findings(&bytes);
            assert!(has(&f, "unrecognized provenance"), "{f:?}");
            // ... and the `lea` itself, which computes an address, is no access.
            assert!(f.iter().all(|f| f.at != 0), "{f:?}");
        }

        /// A `jmp rel32` whose displacement a relocation patches is a tail call (Cranelift's
        /// `return_call`): it leaves the function, so it is no edge into the bytes after it, which
        /// would carry the torn-down frame into a live block.
        #[test]
        fn cfg_a_patched_jmp_is_a_tail_call() {
            let bytes = [
                0x55, // [00] push rbp
                0x48, 0x89, 0xe5, // [01] mov rbp, rsp
                0x45, 0x85, 0xc0, // [04] test r8d, r8d
                0x0f, 0x84, 0x09, 0, 0, 0, // [07] je +9  (→ 0x16)
                0x48, 0x89, 0xec, // [0d] mov rsp, rbp
                0x5d, // [10] pop rbp
                0xe9, 0, 0, 0, 0, // [11] jmp <callee>  (rel32 patched at 0x12)
                0x48, 0x89, 0xec, // [16] mov rsp, rbp
                0x5d, // [19] pop rbp
                0xc3, // [1a] ret
            ];
            let f = check(
                &bytes,
                &[call_reloc(0x12)],
                Entry::Guest(&G),
                Frame::UNKNOWN,
            );
            assert!(
                f.is_empty(),
                "a tail call fell through into the next block: {f:?}"
            );
        }

        /// A callee's stack effect follows Cranelift x64's `Tail` layout: six integer and eight
        /// float or vector arguments in registers, the rest in 8-byte stack slots, the area rounded
        /// up to 16. SysV-family callees pop nothing, and `PreserveAll` clobbers only its results.
        #[test]
        fn contracts_follow_the_calling_convention() {
            use cranelift_codegen::ir::{types, AbiParam, Signature};
            use cranelift_codegen::isa::CallConv;
            let sig = |cc, params: &[types::Type], returns: &[types::Type]| {
                let mut s = Signature::new(cc);
                s.params = params.iter().map(|&t| AbiParam::new(t)).collect();
                s.returns = returns.iter().map(|&t| AbiParam::new(t)).collect();
                s
            };
            let pops = |params: &[types::Type]| {
                super::super::contract(&sig(CallConv::Tail, params, &[])).and_then(|c| c.pops)
            };
            use types::{F64, I128, I32, I64, I8X16};
            assert_eq!(pops(&[I64; 6]), Some(0));
            assert_eq!(pops(&[I64; 7]), Some(16)); // one 8-byte slot, rounded up to 16
            assert_eq!(pops(&[I64; 9]), Some(32)); // three slots
            assert_eq!(pops(&[I32; 8]), Some(16)); // narrow integers take whole slots
            assert_eq!(pops(&[F64; 9]), Some(16)); // the ninth float spills
            assert_eq!(pops(&[I8X16; 9]), Some(16)); // a 16-byte vector slot
            assert_eq!(pops(&[I64, F64, I64, F64]), Some(0));
            assert_eq!(pops(&[I128]), None); // not modeled: the caller's rsp is left unknown
            let sysv = super::super::contract(&sig(CallConv::SystemV, &[I64; 9], &[I64]));
            assert_eq!(
                sysv,
                Some(Contract {
                    clobbers: SYSV_CLOBBERS,
                    pops: Some(0),
                    abi: CallAbi::SysV,
                    args: &[],
                    safepoint: false,
                    ret: Ret::Unknown,
                })
            );
            let win64 = super::super::contract(&sig(CallConv::WindowsFastcall, &[I64; 9], &[I64]));
            assert_eq!(
                win64,
                Some(Contract {
                    clobbers: super::super::WIN64_CLOBBERS,
                    pops: Some(0),
                    abi: CallAbi::Win64,
                    args: &[],
                    safepoint: false,
                    ret: Ret::Unknown,
                })
            );
            let preserve = |r: &[types::Type]| {
                super::super::contract(&sig(CallConv::PreserveAll, &[I64], r)).map(|c| c.clobbers)
            };
            assert_eq!(preserve(&[]), Some(0));
            assert_eq!(preserve(&[I64]), Some(0b0101));
            assert_eq!(
                super::super::contract(&sig(CallConv::Winch, &[], &[])),
                None
            );
        }

        /// Hole 14's relocation rule: every relocation sits on a call's `rel32` or a `movabs`'s
        /// `imm64` and names an allowed callee, and every `call rel32` carries one.
        #[test]
        fn relocs_must_sit_on_a_recognized_field() {
            // The relocation offsets ride on the body, which `checked` places at `CHECK_LEN`.
            let c = CHECK_LEN as u32;
            let call = checked(&[0xe8, 0, 0, 0, 0, 0xc3]); // call <rel32>; ret
            assert!(has(&findings(&call), "direct call without a relocation"));
            let f = check(
                &call,
                &[call_reloc(1 + c)],
                Entry::Guest(&G),
                Frame::UNKNOWN,
            );
            assert!(f.is_empty(), "a relocated call was flagged: {f:?}");
            let disallowed = Reloc {
                callee: None,
                ..call_reloc(1 + c)
            };
            let f = check(&call, &[disallowed], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(has(&f, "does not allow code to call"), "{f:?}");
            let shifted = Reloc {
                addend: 0,
                ..call_reloc(1 + c)
            };
            let f = check(&call, &[shifted], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(has(&f, "outside a call target"), "{f:?}");
            let misplaced = call_reloc(2 + c);
            let f = check(&call, &[misplaced], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(has(&f, "outside a call target"), "{f:?}");
            let data = checked(&[0xc3, 0, 0, 0, 0, 0, 0, 0, 0]); // ret; then 8 bytes no code reaches
            let f = check(
                &data,
                &[data_reloc(1 + c, R::Abs8)],
                Entry::Guest(&G),
                Frame::UNKNOWN,
            );
            assert!(has(&f, "patches no instruction"), "{f:?}");
        }

        /// A call runs its callee's contract. Through a `movabs` of a relocated symbol, `call rax`
        /// reaches that callee: a SysV one clobbers mem_base in rdi and pops nothing, a `Tail` one
        /// pops its stack arguments, a `PreserveAll` one clobbers nothing. A call through a register
        /// that names no callee is a finding.
        #[test]
        fn calls_run_their_callees_contract() {
            let bytes = [
                0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, // [0] movabs rax, <sym>   (Abs8 at 2)
                0xff, 0xd0, // [10] call rax
            ];
            let with = |c: Contract| {
                let r = Reloc {
                    at: 2,
                    kind: R::Abs8,
                    addend: 0,
                    callee: Some(c),
                };
                run_with(&bytes, &[r])
            };
            let sysv = with(Contract {
                clobbers: SYSV_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::SysV,
                args: &[],
                safepoint: false,
                ret: Ret::Unknown,
            });
            assert_eq!(sysv.regs[reg::RDI as usize], Fact::Unknown);
            assert_eq!(sysv.regs[reg::RSP as usize], Fact::Stack(Some(0)));
            let tail = with(Contract {
                clobbers: SYSV_CLOBBERS,
                pops: Some(16),
                abi: CallAbi::SysV,
                args: &[],
                safepoint: false,
                ret: Ret::Unknown,
            });
            assert_eq!(tail.regs[reg::RSP as usize], Fact::Stack(Some(16)));
            let preserve = with(Contract {
                clobbers: 0,
                pops: Some(0),
                abi: CallAbi::SysV,
                args: &[],
                safepoint: false,
                ret: Ret::Unknown,
            });
            assert_eq!(preserve.regs[reg::RDI as usize], Fact::MemBase);
            let unknown = [0x48, 0x89, 0xf0, 0xff, 0xd0, 0xc3]; // mov rax, rsi; call rax; ret
            assert!(has(&findings(&unknown), "unidentified callee"));
        }

        /// #2534 — a host call's argument registers are checked against its contract: the context
        /// must be the real `vmctx`, never another value a backend bug left in the register, since
        /// the host finds through it the window and every runtime object it acts on.
        #[test]
        fn a_host_call_argument_must_match_its_contract() {
            // A callee that wants the context in its second argument register (rsi).
            const CAP: Contract = Contract {
                clobbers: SYSV_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::SysV,
                args: &[ArgTag::Any, ArgTag::Vmctx],
                safepoint: false,
                ret: Ret::Unknown,
            };
            let reloc = |at: u32| Reloc {
                at,
                kind: R::Abs8,
                addend: 0,
                callee: Some(CAP),
            };
            let c = CHECK_LEN as u32;
            // mov rsi, rdx (rsi := the context); movabs rax, <sym>; call rax; ret
            let ok = checked(&[
                0x48, 0x89, 0xd6, 0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xd0, 0xc3,
            ]);
            let f = check(&ok, &[reloc(c + 5)], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                f.is_empty(),
                "a correct context argument was flagged: {f:?}"
            );
            // Without the move, rsi is still fn_table_base — not the context.
            let bad = checked(&[0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xd0, 0xc3]);
            let f = check(&bad, &[reloc(c + 2)], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(has(&f, "call argument 1"), "{f:?}");
        }

        /// #2534 — `_setjmp` saves the frame's registers into its argument, so it must be the host
        /// `jmp_buf` `rt_setjmp_slot` returned (`Ret::JmpBuf`), carried through any register move;
        /// any other value, a window pointer included, is a finding.
        #[test]
        fn setjmp_takes_only_the_slot_the_host_returned() {
            const SLOT: Contract = Contract {
                clobbers: SYSV_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::SysV,
                args: &[ArgTag::Vmctx],
                safepoint: false,
                ret: Ret::JmpBuf,
            };
            const SETJMP: Contract = Contract {
                clobbers: SYSV_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::SysV,
                args: &[ArgTag::JmpBuf],
                safepoint: false,
                ret: Ret::Unknown,
            };
            let c = CHECK_LEN as u32;
            let relocs = |at: [u32; 2]| {
                [SLOT, SETJMP].map(|callee| Reloc {
                    at: at[usize::from(callee == SETJMP)],
                    kind: R::Abs8,
                    addend: 0,
                    callee: Some(callee),
                })
            };
            // mov rdi, rdx (vmctx); movabs rax, <slot>; call rax; mov rdi, rax; movabs rax, <setjmp>;
            // call rax; ret
            let ok = checked(&[
                0x48, 0x89, 0xd7, 0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xd0, 0x48, 0x89, 0xc7,
                0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xd0, 0xc3,
            ]);
            let f = check(
                &ok,
                &relocs([c + 5, c + 20]),
                Entry::Guest(&G),
                Frame::UNKNOWN,
            );
            assert!(f.is_empty(), "the host slot was flagged: {f:?}");
            // mov rdi, rbx instead: a value the call kept (the caller's rbx), not the slot it returned.
            let mut forged = ok.clone();
            forged[CHECK_LEN + 15..CHECK_LEN + 18].copy_from_slice(&[0x48, 0x89, 0xdf]);
            let f = check(
                &forged,
                &relocs([c + 5, c + 20]),
                Entry::Guest(&G),
                Frame::UNKNOWN,
            );
            assert!(has(&f, "call argument 0 is Saved(3), not JmpBuf"), "{f:?}");
        }

        /// #2801 — `_setjmp` returns twice. On the second return, through a `_longjmp`, `rsp` and the
        /// callee-saved registers are as at the call, but each frame slot holds its latest write,
        /// which can come after the first return. So a slot keeps a fact across the call only when
        /// every write to it in the function implies the fact: the JIT's save area, which only the
        /// stores before the call write, and the prologue's callee-saved saves.
        #[test]
        fn setjmp_returns_twice() {
            const SETJMP: Contract = Contract {
                clobbers: SYSV_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::SysV,
                args: &[],
                safepoint: false,
                ret: Ret::Twice,
            };
            const CALL: [u8; 12] = [0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xd0]; // movabs; call rax
            const FRAME: [u8; 4] = [0x48, 0x83, 0xec, 0x10]; // sub rsp, 16
            const SAVE: [u8; 5] = [0x48, 0x89, 0x7c, 0x24, 0x08]; // mov [rsp+8], rdi   (mem_base)
            const RELOAD: [u8; 5] = [0x48, 0x8b, 0x7c, 0x24, 0x08]; // mov rdi, [rsp+8]
            const STORE: [u8; 2] = [0x89, 0x0f]; // mov [rdi], ecx: a window store through it
            const LEAVE: [u8; 5] = [0x48, 0x83, 0xc4, 0x10, 0xc3]; // add rsp, 16; ret
                                                                   // `pre`, the call, `post`, with the call's relocation.
            let code = |pre: &[u8], post: &[u8]| {
                let body = [pre, &CALL, post].concat();
                let reloc = Reloc {
                    at: (CHECK_LEN + pre.len() + 2) as u32,
                    kind: R::Abs8,
                    addend: 0,
                    callee: Some(SETJMP),
                };
                (checked(&body), reloc)
            };
            let run = |pre: &[u8], post: &[u8]| {
                let (bytes, reloc) = code(pre, post);
                check(&bytes, &[reloc], Entry::Guest(&G), Frame::UNKNOWN)
            };
            let pre = [&FRAME[..], &SAVE].concat();
            // The JIT's save: written only before the call, so it is still mem_base on both returns.
            let f = run(&pre, &[&RELOAD[..], &STORE, &LEAVE].concat());
            assert!(f.is_empty(), "{f:?}");
            // The issue's escape: the first return overwrites the slot with a guest value and then
            // `_longjmp`s back (here a `ud2` ends that path), so the second return reloads it.
            let overwrite = [0x4c, 0x89, 0x44, 0x24, 0x08]; // mov [rsp+8], r8
            let again = [&[0x85, 0xc0, 0x75, 0x07][..], &overwrite, &[0x0f, 0x0b]].concat(); // test eax, eax; jne +7; …; ud2
            let escape = [&again[..], &RELOAD, &STORE, &LEAVE].concat();
            assert!(has(&run(&pre, &escape), "unrecognized provenance"));
            // A save the JIT repeats each time round a loop keeps its fact: the facts are proposed
            // from above, so the save that feeds on the reload holds.
            let back = -((CALL.len() + RELOAD.len() + STORE.len() + SAVE.len() + 5) as i8);
            let looped = [
                &RELOAD[..],
                &STORE,
                &SAVE,
                &[0x45, 0x85, 0xc9, 0x75, back as u8],
                &LEAVE,
            ];
            let f = run(&pre, &looped.concat()); // …; test r9d, r9d; jne <the call>
            assert!(f.is_empty(), "{f:?}");
            // The prologue's callee-saved save is written once, so the epilogue still restores it.
            let push = [0x53, 0x48, 0x83, 0xec, 0x08]; // push rbx; sub rsp, 8
            let pop = [0x48, 0x83, 0xc4, 0x08, 0x5b, 0xc3]; // add rsp, 8; pop rbx; ret
            let f = run(&push, &pop);
            assert!(f.is_empty(), "{f:?}");
            // And verify holds a proposal to every write: claiming the escape's slot keeps mem_base
            // is caught at the overwrite.
            let (bytes, reloc) = code(&pre, &escape);
            let relocs = [reloc];
            let lie = [Slot {
                off: -8,
                fact: Fact::MemBase,
            }];
            let ctx = Ctx {
                bytes: &bytes,
                relocs: &relocs,
                guest: G,
                frame: Frame::UNKNOWN,
                reentry: Some(&lie),
            };
            let mut fs = Vec::new();
            let cfg = Cfg::build(ctx, &mut fs);
            let states = propose(&cfg, ctx);
            let mut f = Vec::new();
            verify(&cfg, &states, &lie, ctx, &mut f);
            assert!(has(&f, "breaks a slot fact"), "{f:?}");
            // No register stays tied to a slot across the call. Here the first return overwrites
            // r12's spill and `_longjmp`s back, so the second return's `cmp r12` and the `cmov` of a
            // reload of the spill compare and select different values: the access is unconfined.
            let pre = [
                0x48, 0x83, 0xec, 0x18, // sub rsp, 0x18
                0x48, 0x89, 0x3c,
                0x24, // mov [rsp], rdi        (mem_base, for after the call)
                0x4c, 0x89, 0x64, 0x24,
                0x08, // mov [rsp+8], r12  (spill r12: a register-slot tie)
            ];
            let post = [
                &[0x85, 0xc0, 0x75, 0x07][..], // test eax, eax; jne +7   (the second return)
                &[0x48, 0x89, 0x4c, 0x24, 0x08, 0x0f, 0x0b], // mov [rsp+8], rcx; ud2  (overwrite; …)
                &[0x48, 0x8b, 0x3c, 0x24],                   // mov rdi, [rsp]
                &[0x49, 0xba, 0, 0, 0, 0, 0x20, 0, 0, 0],    // mov r10, guard
                &[0x49, 0x81, 0xfc, 0xf0, 0xff, 0xff, 0x7f], // cmp r12, 0x7fff_fff0
                &[0x4c, 0x8b, 0x4c, 0x24, 0x08],             // mov r9, [rsp+8]
                &[0x4c, 0x89, 0xc8, 0x49, 0x0f, 0x43, 0xc2], // mov rax, r9; cmovae rax, r10
                &[0x8b, 0x04, 0x07, 0x48, 0x83, 0xc4, 0x18, 0xc3], // mov eax, [rdi + rax]; …; ret
            ]
            .concat();
            assert!(has(&run(&pre, &post), "unconfined index"));
        }

        /// #2801 — the rules a frame write meets a `_setjmp`'s re-entry facts by, and the facts the
        /// writes give: a write that fills a slot exactly must imply its fact; a partial write, a
        /// write anywhere, or a callee handed a frame pointer breaks it, except that last spares the
        /// callee-saved save area.
        #[test]
        fn frame_writes_against_reentry_facts() {
            let at = |lo: i64, hi: i64, fact: Fact| FrameWrite::At { lo, hi, fact };
            let base = [Slot {
                off: -8,
                fact: Fact::MemBase,
            }];
            let saved = [Slot {
                off: -8,
                fact: Fact::Saved(3),
            }];
            assert!(keeps(&base, at(-8, 0, Fact::MemBase)));
            assert!(keeps(&base, at(-16, -8, Fact::Unknown))); // the slot below: no overlap
            assert!(!keeps(&base, at(-8, 0, Fact::Unknown)));
            assert!(!keeps(&base, at(-4, 0, Fact::Unknown))); // half of it
            assert!(!keeps(&base, at(-8, 8, Fact::MemBase))); // more than it
            assert!(!keeps(&base, FrameWrite::Anywhere));
            assert!(!keeps(&base, FrameWrite::DataAnywhere));
            assert!(keeps(&saved, FrameWrite::DataAnywhere));
            let twice = [at(-8, 0, Fact::MemBase), at(-8, 0, Fact::MemBase)];
            assert!(reentry_facts(&twice) == base);
            assert!(reentry_facts(&[twice[0], at(-8, 0, Fact::Unknown)]).is_empty());
            assert!(reentry_facts(&[twice[0], at(-2, 6, Fact::Unknown)]).is_empty());
            assert!(reentry_facts(&[twice[0], FrameWrite::DataAnywhere]).is_empty());
            let callee_saved = [at(-8, 0, Fact::Saved(3)), FrameWrite::DataAnywhere];
            assert!(reentry_facts(&callee_saved) == saved);
        }

        /// #2534 — the `-g` trap capture walks the frame chain from its argument, so it must be this
        /// frame's pointer: `rbp` after `push rbp; mov rbp, rsp`, the saved-`rbp` slot.
        #[test]
        fn the_trap_capture_takes_this_frames_pointer() {
            const CAPTURE: Contract = Contract {
                clobbers: SYSV_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::SysV,
                args: &[ArgTag::FramePointer],
                safepoint: true,
                ret: Ret::Unknown,
            };
            let reloc = |at: u32| Reloc {
                at,
                kind: R::Abs8,
                addend: 0,
                callee: Some(CAPTURE),
            };
            // push rbp; mov rbp, rsp; mov rdi, rbp; movabs rax, <capture>; call rax; pop rbp; ret
            let ok = [
                0x55, 0x48, 0x89, 0xe5, 0x48, 0x89, 0xef, 0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff,
                0xd0, 0x5d, 0xc3,
            ];
            let f = check(&ok, &[reloc(9)], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(f.is_empty(), "this frame's pointer was flagged: {f:?}");
            // lea rdi, [rbp - 8] instead: a pointer into the frame, but not its frame pointer.
            let mut inner = ok.to_vec();
            inner.splice(4..7, [0x48, 0x8d, 0x7d, 0xf8]);
            let f = check(&inner, &[reloc(10)], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(has(&f, "not FramePointer"), "{f:?}");
        }

        /// #2534 — a host call's frame buffer lies in the caller's allocated frame, `[rsp, 0)`: a
        /// status pointer aimed at the return address, or one that runs into it, is a finding, not a
        /// buffer the host may write.
        #[test]
        fn a_frame_buffer_stays_in_the_frame() {
            const STATUS: Contract = Contract {
                clobbers: SYSV_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::SysV,
                args: &[
                    ArgTag::Any,
                    ArgTag::Any,
                    ArgTag::StackSlot {
                        len: 8,
                        write: true,
                    },
                ],
                safepoint: false,
                ret: Ret::Unknown,
            };
            let c = CHECK_LEN as u32;
            // sub rsp, 0x20; lea rdx, [rsp + disp8]; movabs rax, <sym>; call rax; add rsp, 0x20; ret
            let at = |disp: u8| {
                checked(&[
                    0x48, 0x83, 0xec, 0x20, 0x48, 0x8d, 0x54, 0x24, disp, 0x48, 0xb8, 0, 0, 0, 0,
                    0, 0, 0, 0, 0xff, 0xd0, 0x48, 0x83, 0xc4, 0x20, 0xc3,
                ])
            };
            let reloc = Reloc {
                at: c + 11,
                kind: R::Abs8,
                addend: 0,
                callee: Some(STATUS),
            };
            let f = check(&at(0x18), &[reloc], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                f.is_empty(),
                "a status word in the frame was flagged: {f:?}"
            );
            for (disp, why) in [
                (0x20, "the return address"),
                (0x1c, "a word over the return address"),
            ] {
                let f = check(&at(disp), &[reloc], Entry::Guest(&G), Frame::UNKNOWN);
                assert!(has(&f, "call argument 2"), "{why}: {f:?}");
            }
        }

        /// #2534 — a host call that writes a caller-frame buffer clears only that buffer's slots, so
        /// a context-pointer spill (here `mem_base`) survives; a frame pointer the contract doesn't
        /// model forces a full clear, the sound fallback.
        #[test]
        fn a_write_buffer_call_spares_the_context_spills() {
            // sub rsp,0x20; mov [rsp+0x10],rdi (spill mem_base at −0x10); lea rdx,[rsp] (an 8-byte
            // buffer at −0x20); movabs rax,<sym>; call rax; mov rax,[rsp+0x10] (reload); add rsp,0x20; ret
            let body = [
                0x48, 0x83, 0xec, 0x20, // sub rsp, 0x20
                0x48, 0x89, 0x7c, 0x24, 0x10, // mov [rsp+0x10], rdi
                0x48, 0x8d, 0x14, 0x24, // lea rdx, [rsp]
                0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, // movabs rax, <sym>   (Abs8 at 15)
                0xff, 0xd0, // call rax
                0x48, 0x8b, 0x44, 0x24, 0x10, // mov rax, [rsp+0x10]
                0x48, 0x83, 0xc4, 0x20, // add rsp, 0x20
                0xc3, // ret
            ];
            let with = |c: Contract| {
                run_with(
                    &body,
                    &[Reloc {
                        at: 15,
                        kind: R::Abs8,
                        addend: 0,
                        callee: Some(c),
                    }],
                )
            };
            // Writes an 8-byte buffer through its third argument (rdx): only [−0x20,−0x18) is dropped.
            let status = with(Contract {
                clobbers: SYSV_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::SysV,
                args: &[
                    ArgTag::Any,
                    ArgTag::Any,
                    ArgTag::StackSlot {
                        len: 8,
                        write: true,
                    },
                ],
                safepoint: false,
                ret: Ret::Unknown,
            });
            assert_eq!(
                status.regs[0],
                Fact::MemBase,
                "the mem_base spill did not survive a write-buffer call"
            );
            // An identified callee with no argument contract (a Tail-CC guest callee) writes no
            // caller buffer, so the frame pointer in `rdx` is caller scratch and the spill survives
            // (#2739). An *unidentified* callee is the conservative case: the spill is cleared.
            let plain = with(Contract {
                clobbers: SYSV_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::SysV,
                args: &[],
                safepoint: false,
                ret: Ret::Unknown,
            });
            assert_eq!(
                plain.regs[0],
                Fact::MemBase,
                "an identified empty-contract call must keep the spill under a scratch frame pointer"
            );
            let unident = run_with(
                &body,
                &[Reloc {
                    at: 15,
                    kind: R::Abs8,
                    addend: 0,
                    callee: None,
                }],
            );
            assert_eq!(
                unident.regs[0],
                Fact::Unknown,
                "an unidentified frame-pointer call must clear the spill"
            );
        }

        /// #2534 — a host call that only *reads* a caller-frame buffer (GcRoots' marshalling struct)
        /// clears nothing: the host does not write our stack through a read buffer, so even the
        /// buffer's own slot survives — unlike a write buffer, whose bytes are dropped. The pointer
        /// must still be a known frame slot, never a guest value forged into the argument register.
        #[test]
        fn a_read_buffer_call_spares_the_buffer_itself() {
            // sub rsp,0x20; mov [rsp],rdi (a tracked value at −0x20, inside the buffer); lea rdi,[rsp]
            // (the buffer pointer); movabs rax,<sym>; call rax; mov rax,[rsp] (reload −0x20); add; ret
            let body = [
                0x48, 0x83, 0xec, 0x20, // sub rsp, 0x20
                0x48, 0x89, 0x3c, 0x24, // mov [rsp], rdi       (mem_base at −0x20)
                0x48, 0x8d, 0x3c, 0x24, // lea rdi, [rsp]       (the buffer in rdi)
                0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, // movabs rax, <sym>   (Abs8 at 14)
                0xff, 0xd0, // call rax
                0x48, 0x8b, 0x04, 0x24, // mov rax, [rsp]       (reload −0x20)
                0x48, 0x83, 0xc4, 0x20, // add rsp, 0x20
                0xc3, // ret
            ];
            let with = |c: Contract| {
                run_with(
                    &body,
                    &[Reloc {
                        at: 14,
                        kind: R::Abs8,
                        addend: 0,
                        callee: Some(c),
                    }],
                )
            };
            // A read buffer (rdi): the host does not write it, so [−0x20] keeps the value we stored.
            let read = with(Contract {
                clobbers: SYSV_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::SysV,
                args: &[ArgTag::StackSlot {
                    len: 80,
                    write: false,
                }],
                safepoint: false,
                ret: Ret::Unknown,
            });
            assert_eq!(
                read.regs[0],
                Fact::MemBase,
                "a read-buffer call must not clear the buffer's own slot"
            );
            // The same call tagged as a *write* buffer drops the overlapping bytes (the control).
            let write = with(Contract {
                clobbers: SYSV_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::SysV,
                args: &[ArgTag::StackSlot {
                    len: 80,
                    write: true,
                }],
                safepoint: false,
                ret: Ret::Unknown,
            });
            assert_eq!(
                write.regs[0],
                Fact::Unknown,
                "a write-buffer call must drop the buffer's bytes"
            );
            // The pointer must be a real frame slot: with rdi left at its entry value (the window
            // base, not a slot), the read-buffer argument is rejected.
            let bad = checked(&[0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xd0, 0xc3]);
            let f = check(
                &bad,
                &[Reloc {
                    at: CHECK_LEN as u32 + 2,
                    kind: R::Abs8,
                    addend: 0,
                    callee: Some(Contract {
                        clobbers: SYSV_CLOBBERS,
                        pops: Some(0),
                        abi: CallAbi::SysV,
                        args: &[ArgTag::StackSlot {
                            len: 80,
                            write: false,
                        }],
                        safepoint: false,
                        ret: Ret::Unknown,
                    }),
                }],
                Entry::Guest(&G),
                Frame::UNKNOWN,
            );
            assert!(has(&f, "call argument 0"), "a forged read buffer: {f:?}");
        }

        #[test]
        fn an_identified_call_keeps_a_context_spill_under_a_scratch_frame_pointer() {
            // #2739: a context pointer (here mem_base) is spilled to a frame slot and reloaded across
            // an identified call that happens to hold a frame pointer in an argument register (a
            // `lea rsi,[rsp]` scratch). An identified callee writes the caller's frame only through a
            // tagged write buffer — a Tail-CC guest callee (empty-args contract, like a `call.dyn`
            // result) tags none — so the spill must survive. Keying the conservative clear on
            // `args.is_empty()` instead of callee identification dropped it, which cascaded a whole
            // function to `rsp = Stack(None)` once the reload (e.g. a fuel cell) came back `Unknown`.
            let body = [
                0x48, 0x83, 0xec, 0x20, // sub rsp, 0x20
                0x48, 0x89, 0x7c, 0x24, 0x18, // mov [rsp+0x18], rdi   (mem_base at −8)
                0x48, 0x8d, 0x34,
                0x24, // lea rsi, [rsp]        (a frame pointer in an arg reg)
                0xe8, 0, 0, 0,
                0, // call rel32                 (X86CallPCRel4 at 14 → TAIL0)
                0x48, 0x8b, 0x44, 0x24, 0x18, // mov rax, [rsp+0x18]   (reload −8)
                0x48, 0x83, 0xc4, 0x20, // add rsp, 0x20
                0xc3, // ret
            ];
            // An identified callee (TAIL0): the spill survives, so the reload is still mem_base.
            let ident = run_with(&body, &[call_reloc(14)]);
            assert_eq!(
                ident.regs[0],
                Fact::MemBase,
                "an identified call must keep a context spill under a scratch frame pointer"
            );
            // The control: the same call with an unidentified callee clears the data slots, so the
            // reload reads Unknown — the sound fallback when the target (and thus its writes) is
            // unknown.
            let unident = run_with(
                &body,
                &[Reloc {
                    at: 14,
                    kind: R::X86CallPCRel4,
                    addend: -4,
                    callee: None,
                }],
            );
            assert_eq!(
                unident.regs[0],
                Fact::Unknown,
                "an unidentified call must still clear the data slots conservatively"
            );
        }

        /// br_table's dispatch as Cranelift emits it (`JmpTableSeq` behind the index clamp), with
        /// the table's four entries pointing at four `ret`s after it. `entries` overrides them and
        /// `n` the clamp's bound, for the rejections below.
        fn jump_table(n: u8, entries: [i32; 4]) -> Vec<u8> {
            let mut bytes = vec![
                0xb8, n, 0, 0, 0, // [00] mov eax, n
                0x41, 0x8b, 0xc8, // [05] mov ecx, r8d
                0x3b, 0xc8, // [08] cmp ecx, eax
                0x0f, 0x42, 0xc1, // [0a] cmovb eax, ecx      (eax ∈ [0, n])
                0x48, 0x8d, 0x0d, 0x09, 0, 0, 0, // [0d] lea rcx, [rip + 9]  (→ +1d)
                0x48, 0x63, 0x04, 0x81, // [14] movsxd rax, [rcx + rax*4]
                0x48, 0x03, 0xc8, // [18] add rcx, rax
                0xff, 0xe1, // [1b] jmp rcx
            ];
            for e in entries {
                bytes.extend_from_slice(&e.to_le_bytes()); // [1d] the table
            }
            bytes.extend_from_slice(&[0xc3; 4]); // [2d] four `ret`s
            bytes
        }

        /// Hole 11: a jump table's targets are read from the bytes. The clamp confines the index
        /// to `[0, 3]`, so the `jmp` reaches exactly the four blocks the table lists.
        #[test]
        fn cfg_reads_the_jump_table_from_the_bytes() {
            let bytes = jump_table(3, [0x10, 0x11, 0x12, 0x13]);
            let f = findings(&bytes);
            assert!(f.is_empty(), "a well-formed jump table was flagged: {f:?}");
            let ctx = Ctx {
                bytes: &bytes,
                relocs: &[],
                guest: G,
                frame: Frame::UNKNOWN,
                reentry: None,
            };
            let mut fs = Vec::new();
            let cfg = Cfg::build(ctx, &mut fs);
            let targets: Vec<usize> = cfg.succs(0).iter().map(|&s| cfg.leaders[s]).collect();
            assert_eq!(targets, [0x2d, 0x2e, 0x2f, 0x30]);
        }

        /// Hole 11's rejections: a `jmp` through a register that holds no table target, one whose
        /// index the clamp doesn't bound, a table that runs past the function, an entry that leaves
        /// the function or splits an instruction, and an entry a relocation patches.
        #[test]
        fn cfg_flags_a_jump_it_cannot_read_a_table_for() {
            let not_a_table = [0x48, 0x89, 0xf8, 0xff, 0xe0]; // mov rax, rdi; jmp rax
            assert!(has(&findings(&not_a_table), "holds no jump-table target"));
            let through_memory = [0xff, 0x20]; // jmp [rax]
            assert!(has(
                &findings(&through_memory),
                "indirect jmp through memory"
            ));
            let mut unclamped = jump_table(3, [0x10, 0x11, 0x12, 0x13]);
            unclamped[10..13].copy_from_slice(&[0x8b, 0xc1, 0x90]); // mov eax, ecx; nop
            assert!(has(&findings(&unclamped), "holds no jump-table target"));
            let past_the_end = jump_table(9, [0x10, 0x11, 0x12, 0x13]); // ten entries
            assert!(has(&findings(&past_the_end), "holds no jump-table target"));
            let outside = jump_table(3, [0x10, 0x11, 0x12, 0x400]);
            assert!(has(&findings(&outside), "targets outside the function"));
            let split = jump_table(3, [0x10, 0x11, 0x12, -0x0e]); // → +0f, inside the `lea`
            assert!(has(&findings(&split), "overruns its block"));
            let bytes = jump_table(3, [0x10, 0x11, 0x12, 0x13]);
            let patched = [data_reloc(0x21, R::Abs4)];
            let f = check(&bytes, &patched, Entry::Guest(&G), Frame::UNKNOWN);
            assert!(has(&f, "holds no jump-table target"), "{f:?}");
        }

        /// Hole 1: a call clobbers the caller-saved registers. Here both `rdi` (mem_base) and the
        /// confined `r8` are dead after it, so the access through them is flagged.
        #[test]
        fn policy_a_call_clobbers_the_caller_saved_registers() {
            let bytes = after_guard(&[
                0x4c, 0x3b, 0xc0, // cmp r8, rax
                0x4c, 0x0f, 0x43, 0xc0, // cmovae r8, rax
                0xe8, 0, 0, 0, 0, // call
                0x4a, 0x8b, 0x04, 0x07, // mov rax, [rdi + r8*1]
                0xc3,
            ]);
            assert!(has(&findings(&bytes), "unrecognized provenance"));
            // Callee-saved registers survive: mem_base parked in rbx is still mem_base.
            let s = run(&[0x48, 0x89, 0xfb, 0xe8, 0, 0, 0, 0]); // mov rbx, rdi; call
            assert_eq!(s.regs[3], Fact::MemBase);
            assert_eq!(s.regs[reg::RDI as usize], Fact::Unknown);
        }

        /// Hole 2: the `cmov`'s condition matters. `cmovb` takes the guard when the index is in
        /// bounds and keeps it when it is not — the opposite of a confinement.
        #[test]
        fn policy_an_inverted_cmov_does_not_confine() {
            let bytes = after_guard(&[
                0x4c, 0x3b, 0xc0, // cmp r8, rax
                0x4c, 0x0f, 0x42, 0xc0, // cmovb r8, rax
                0x4a, 0x8b, 0x04, 0x07, // mov rax, [rdi + r8*1]
                0xc3,
            ]);
            assert!(has(&findings(&bytes), "unconfined index"));
        }

        /// Hole 3: a flag write between the `cmp` and the `cmov` means the `cmov` tests other flags.
        #[test]
        fn policy_a_flag_write_between_cmp_and_cmov_breaks_the_confinement() {
            let bytes = after_guard(&[
                0x4c, 0x3b, 0xc0, // cmp r8, rax
                0x48, 0x83, 0xc1, 0x01, // add rcx, 1   (writes CF)
                0x4c, 0x0f, 0x43, 0xc0, // cmovae r8, rax
                0x4a, 0x8b, 0x04, 0x07, // mov rax, [rdi + r8*1]
                0xc3,
            ]);
            assert!(has(&findings(&bytes), "unconfined index"));
        }

        /// Hole 4: the compare's bound is what bounds the index. An unknown bound confines nothing,
        /// and a bound past the reservation confines to past the reservation.
        #[test]
        fn policy_the_cmp_bound_must_be_known_and_inside_the_reservation() {
            let unknown = after_guard(&[
                0x4d, 0x3b, 0xc1, // cmp r8, r9   (r9: a guest argument)
                0x4c, 0x0f, 0x43, 0xc0, // cmovae r8, rax
                0x4a, 0x8b, 0x04, 0x07, // mov rax, [rdi + r8*1]
                0xc3,
            ]);
            assert!(has(&findings(&unknown), "unconfined index"));
            let huge = after_guard(&[
                0x49, 0xb9, 0, 0, 0, 0, 0, 0, 0x10, 0, // mov r9, 2^52
                0x4d, 0x3b, 0xc1, // cmp r8, r9
                0x4c, 0x0f, 0x43, 0xc0, // cmovae r8, rax
                0x4a, 0x8b, 0x04, 0x07, // mov rax, [rdi + r8*1]
                0xc3,
            ]);
            assert!(has(&findings(&huge), "past the reservation"));
        }

        /// Spill-slot tracking carries `mem_base` across a stack round-trip: spill rdi to `[rsp]`,
        /// confine r8, reload rdi from `[rsp]`, then access `[mem_base + confined]` — clean.
        #[test]
        fn policy_tracks_membase_through_a_spill_slot() {
            let mut bytes = vec![
                0x48, 0x83, 0xec, 0x10, // sub rsp, 16
                0x48, 0x89, 0x3c, 0x24, // mov [rsp], rdi  (spill mem_base)
            ];
            bytes.extend(GUARD);
            bytes.extend([
                0x4c, 0x3b, 0xc0, // cmp r8, rax
                0x4c, 0x0f, 0x43, 0xc0, // cmovae r8, rax
                0x48, 0x8b, 0x3c, 0x24, // mov rdi, [rsp]  (reload mem_base)
                0x4a, 0x8b, 0x04, 0x07, // mov rax, [rdi + r8*1]
                0x48, 0x83, 0xc4, 0x10, // add rsp, 16
                0xc3, // ret
            ]);
            let f = findings(&bytes);
            assert!(
                f.is_empty(),
                "spilled-then-reloaded mem_base was flagged: {f:?}"
            );
        }

        /// Soundness of slot tracking: a store that overwrites the slot must drop the stale fact, so
        /// the reload reads `Unknown` and the access is flagged — not silently admitted as the window.
        #[test]
        fn policy_slot_overwrite_drops_the_stale_fact() {
            let bytes = [
                0x48, 0x89, 0x3c, 0x24, // mov [rsp], rdi            (slot := mem_base)
                0x48, 0xc7, 0x04, 0x24, 0x00, 0x00, 0x00,
                0x00, // mov qword [rsp], 0  (overwrites it)
                0x48, 0x8b, 0x3c, 0x24, // mov rdi, [rsp]            (reload ⇒ Unknown)
                0x4a, 0x8b, 0x04, 0x07, // mov rax, [rdi + r8*1]
                0xc3, // ret
            ];
            assert!(has(&findings(&bytes), "unrecognized provenance"));
        }

        /// Hole 5 — the CVE-2021-32629 class: a slot holds a 64-bit fact only if a 64-bit store wrote
        /// it, and only a 64-bit load restores one.
        #[test]
        fn policy_a_narrow_spill_or_reload_restores_nothing() {
            let narrow_store = [
                0x48, 0x83, 0xec, 0x10, // sub rsp, 16
                0x89, 0x3c, 0x24, // mov [rsp], edi   (the low half of mem_base)
                0x48, 0x8b, 0x3c, 0x24, // mov rdi, [rsp]   (a 64-bit reload)
                0x48, 0x8b, 0x07, // mov rax, [rdi]
                0xc3,
            ];
            assert!(has(&findings(&narrow_store), "unrecognized provenance"));
            let narrow_load = [
                0x48, 0x83, 0xec, 0x10, // sub rsp, 16
                0x48, 0x89, 0x3c, 0x24, // mov [rsp], rdi
                0x8b, 0x3c, 0x24, // mov edi, [rsp]   (a 32-bit reload: zero-extends)
                0x48, 0x8b, 0x07, // mov rax, [rdi]
                0xc3,
            ];
            assert!(has(&findings(&narrow_load), "unrecognized provenance"));
        }

        /// Hole 6: slots are keyed by the offset from the entry rsp, so a `push` that moves rsp does
        /// not make `[rsp]` read the old slot, and a store that overlaps half a slot forgets it.
        #[test]
        fn policy_slots_follow_rsp_and_forget_overlapping_stores() {
            let push = [
                0x48, 0x83, 0xec, 0x10, // sub rsp, 16
                0x48, 0x89, 0x3c, 0x24, // mov [rsp], rdi   (slot −16 := mem_base)
                0x50, // push rax          (rsp → −24)
                0x48, 0x8b, 0x0c, 0x24, // mov rcx, [rsp]   (slot −24: rax, unknown)
                0x48, 0x8b, 0x01, // mov rax, [rcx]
                0xc3,
            ];
            assert!(has(&findings(&push), "unrecognized provenance"));
            let overlap = [
                0x48, 0x83, 0xec, 0x10, // sub rsp, 16
                0x48, 0x89, 0x3c, 0x24, // mov [rsp], rdi            (slot −16 := mem_base)
                0xc7, 0x44, 0x24, 0x04, 0, 0, 0, 0, // mov dword [rsp + 4], 0
                0x48, 0x8b, 0x3c, 0x24, // mov rdi, [rsp]
                0x48, 0x8b, 0x07, // mov rax, [rdi]
                0xc3,
            ];
            assert!(has(&findings(&overlap), "unrecognized provenance"));
            // `push rdi; pop rcx` moves mem_base through the stack.
            let s = run(&[0x57, 0x59]);
            assert_eq!(s.regs[1], Fact::MemBase);
            assert_eq!(s.regs[reg::RSP as usize], Fact::Stack(Some(0)));
        }

        /// #2603 PR 3 — a stack access stays inside the function's own frame `[rsp, 0)`: a store
        /// below the entry `rsp` is the frame; one at or above the return address escapes it.
        #[test]
        fn frame_extent_bounds_stack_writes() {
            let within = [
                0x48, 0x83, 0xec, 0x10, // sub rsp, 0x10
                0x48, 0x89, 0x04, 0x24, // mov [rsp], rax     (offset -0x10, in the frame)
                0x48, 0x83, 0xc4, 0x10, // add rsp, 0x10
                0xc3, // ret
            ];
            let f = findings(&within);
            assert!(f.is_empty(), "a write inside the frame was flagged: {f:?}");
            let above = [
                0x48, 0x83, 0xec, 0x10, // sub rsp, 0x10
                0x48, 0x89, 0x44, 0x24,
                0x20, // mov [rsp + 0x20], rax   (offset +0x10, above ret addr)
                0x48, 0x83, 0xc4, 0x10, // add rsp, 0x10
                0xc3, // ret
            ];
            assert!(
                has(&findings(&above), "outside the frame"),
                "{:?}",
                findings(&above)
            );
        }

        /// #2603 PR 3 (claim item 4) — a function exit restores `rsp` to the return address and every
        /// callee-saved register to its entry value. The `Saved` fact rides through the prologue
        /// spill slot and the epilogue reload.
        #[test]
        fn exit_restores_rsp_and_callee_saved() {
            let ok = [
                0x53, // push rbx         (Saved(rbx) → slot -8)
                0x48, 0x89, 0xfb, // mov rbx, rdi     (rbx clobbered in the body)
                0x5b, // pop rbx          (Saved(rbx) reloaded)
                0xc3, // ret
            ];
            assert!(
                findings(&ok).is_empty(),
                "a clean exit was flagged: {:?}",
                findings(&ok)
            );
            // rbx is clobbered and never reloaded: its entry value is lost at the exit.
            let lost_reg = [
                0x53, // push rbx
                0x48, 0x89, 0xfb, // mov rbx, rdi
                0x48, 0x83, 0xc4, 0x08, // add rsp, 8   (balance rsp without reloading rbx)
                0xc3, // ret
            ];
            assert!(
                has(&findings(&lost_reg), "callee-saved r3"),
                "{:?}",
                findings(&lost_reg)
            );
            // rsp left below the return address at the exit.
            let lost_rsp = [
                0x48, 0x83, 0xec, 0x10, // sub rsp, 0x10
                0xc3, // ret   (rsp still −0x10)
            ];
            assert!(
                has(&findings(&lost_rsp), "rsp not restored"),
                "{:?}",
                findings(&lost_rsp)
            );
        }

        /// #2603 PR 3 — a function returning more than `MAX_REG_RESULTS` results writes them through
        /// the caller's result-area pointer in r8 (`sret`). `[0, n·8)` is writable; past it is not.
        #[test]
        fn sret_result_area_is_writable_within_its_bounds() {
            let frame = Frame {
                stack_args: None,
                sret_results: Some(2),
            };
            let within = [
                0x49, 0x89, 0x00, // mov [r8], rax        (slot 0)
                0x49, 0x89, 0x40, 0x08, // mov [r8 + 8], rax    (slot 1)
                0xc3, // ret
            ];
            let f = check(&within, &[], Entry::Guest(&G), frame);
            assert!(
                f.is_empty(),
                "a write to the result area was flagged: {f:?}"
            );
            let past = [
                0x49, 0x89, 0x40, 0x10, // mov [r8 + 0x10], rax   (slot 2, past the 2 granted)
                0xc3, // ret
            ];
            let f = check(&past, &[], Entry::Guest(&G), frame);
            assert!(has(&f, "sret result-area access"), "{f:?}");
        }

        /// I5 — a body `call` must be dominated by the prologue's stack-overflow check: the same call
        /// is clean under the check [`checked`] prepends and flagged without it.
        #[test]
        fn i5_a_body_call_must_be_dominated_by_the_overflow_check() {
            let call = [0xe8, 0, 0, 0, 0, 0xc3]; // call <rel32>; ret
            let dominated = check(
                &checked(&call),
                &[call_reloc(1 + CHECK_LEN as u32)],
                Entry::Guest(&G),
                Frame::UNKNOWN,
            );
            assert!(
                dominated.is_empty(),
                "a dominated call was flagged: {dominated:?}"
            );
            let bare = check(&call, &[call_reloc(1)], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                has(&bare, "not dominated by the stack-overflow check"),
                "{bare:?}"
            );
        }

        /// I5 — the frame may not descend more than `RED_ZONE` below entry (the overflow check's
        /// reservation; closes `STACK_GUARD.md`'s deferred frame-size bound).
        #[test]
        fn i5_frame_may_not_exceed_the_red_zone() {
            let ok = [
                0x48, 0x81, 0xec, 0x00, 0x10, 0x00, 0x00, // sub rsp, 0x1000
                0x48, 0x81, 0xc4, 0x00, 0x10, 0x00, 0x00, // add rsp, 0x1000
                0xc3, // ret
            ];
            assert!(
                findings(&ok).is_empty(),
                "an in-bounds frame was flagged: {:?}",
                findings(&ok)
            );
            let huge = [
                0x48, 0x81, 0xec, 0x00, 0x50, 0x00, 0x00, // sub rsp, 0x5000  (> RED_ZONE)
                0x48, 0x81, 0xc4, 0x00, 0x50, 0x00, 0x00, // add rsp, 0x5000
                0xc3, // ret
            ];
            assert!(
                has(&findings(&huge), "past the red zone"),
                "{:?}",
                findings(&huge)
            );
        }

        /// I5 — the fuel refill rides the prologue fuel safepoint, before the stack check, so it is
        /// exempt from the dominance rule (the `RED_ZONE` margin covers it, like the pre-check
        /// spills). A plain refill sequence with no stack check is clean.
        #[test]
        fn i5_the_fuel_refill_call_is_exempt_from_dominance() {
            let refill = [
                0x48, 0x8b, 0x42, 0x18, // mov rax, [rdx + 0x18]   (vmctx.fuel cell)
                0x48, 0x8b, 0x48, 0x08, // mov rcx, [rax + 8]      (the refill fn pointer)
                0x48, 0x89, 0xc7, // mov rdi, rax            (the cell, its argument)
                0xff,
                0xd1, // call rcx                (PreserveAll; identified as the fuel refill)
                0xc3, // ret
            ];
            let f = findings(&refill);
            assert!(f.is_empty(), "the fuel refill call was flagged: {f:?}");
        }

        /// I5 / claim item 4 — a callee-saved register spilled to its save slot survives a call that
        /// hands the callee a native frame pointer (which clears the *data* slots but keeps the save
        /// slots): the reload still reads `Saved`, so the exit is clean.
        #[test]
        fn callee_saved_slot_survives_a_frame_pointer_call() {
            let body = [
                0x53, // [00] push rbx            (Saved(rbx) → slot -8)
                0x48, 0x8d, 0x3c,
                0x24, // [01] lea rdi, [rsp]     (a native frame pointer in an arg reg)
                0xe8, 0, 0, 0,
                0,    // [05] call <rel32>      (passes the frame ptr → clears data slots)
                0x5b, // [0a] pop rbx            (Saved(rbx) reloaded — must have survived)
                0xc3, // [0b] ret
            ];
            let f = check(
                &checked(&body),
                &[call_reloc(6 + CHECK_LEN as u32)],
                Entry::Guest(&G),
                Frame::UNKNOWN,
            );
            assert!(
                f.is_empty(),
                "a saved slot did not survive a frame-pointer call: {f:?}"
            );
        }

        /// Hole 7: `mov ax, 5` keeps rax's upper 48 bits, so it is no constant.
        #[test]
        fn policy_a_16_bit_immediate_is_not_a_constant() {
            let bytes = [
                0x48, 0xc7, 0xc0, 0xff, 0xff, 0xff, 0xff, // mov rax, -1
                0x66, 0xb8, 0x05, 0x00, // mov ax, 5   (rax = 0xffff_ffff_ffff_0005)
                0x48, 0x8b, 0x04, 0x07, // mov rax, [rdi + rax*1]
                0xc3,
            ];
            assert!(has(&findings(&bytes), "unconfined index"));
        }

        /// Holes 8–9: forms whose address is not the `[base + index*scale + disp]` the policy checks,
        /// and far transfers, are forbidden outright.
        #[test]
        fn decoder_forbids_forms_the_policy_cannot_check() {
            let cases: [(&[u8], &str); 5] = [
                (&[0x65, 0x48, 0x8b, 0x04, 0x07, 0xc3], "fs/gs"), // mov rax, gs:[rdi + rax]
                (&[0x67, 0x48, 0x8b, 0x04, 0x07, 0xc3], "address-size"), // mov rax, [edi + eax]
                (&[0xd7, 0xc3], "xlat"),                          // xlat: [rbx + al]
                (&[0x48, 0x0f, 0xab, 0x07, 0xc3], "bit offset"),  // bts [rdi], rax
                (&[0xff, 0x1f, 0xc3], "far call"),                // call far [rdi]
            ];
            for (bytes, why) in cases {
                assert!(
                    has(&findings(bytes), why),
                    "{bytes:02x?} not forbidden as {why}"
                );
            }
        }

        /// Hole 13: control may not run past the function's last byte.
        #[test]
        fn policy_flags_falling_off_the_end() {
            assert!(has(&findings(&[0x48, 0x8b, 0x07]), "off the end")); // mov rax, [rdi]
        }

        /// Hole 12 — the split: `verify` trusts no proposal. A state claiming `rdi` still holds
        /// mem_base after `xor rdi, rdi` is rejected at the edge, whatever produced it; and an entry
        /// state the contract doesn't imply is rejected at the entry.
        #[test]
        fn verify_rejects_a_proposal_that_is_not_inductive() {
            let bytes = [
                0x48, 0x31, 0xff, // xor rdi, rdi
                0xeb, 0x00, // jmp +0   (to the next block)
                0x48, 0x8b, 0x07, // mov rax, [rdi]
                0xc3, // ret
            ];
            let ctx = Ctx {
                bytes: &bytes,
                relocs: &[],
                guest: G,
                frame: Frame::UNKNOWN,
                reentry: None,
            };
            let mut fs = Vec::new();
            let cfg = Cfg::build(ctx, &mut fs);
            assert!(fs.is_empty());
            let honest = propose(&cfg, ctx);
            let mut f = Vec::new();
            verify(&cfg, &honest, &[], ctx, &mut f);
            assert!(has(&f, "unrecognized provenance"), "{f:?}");

            let mut lie = honest.clone();
            lie[1] = Some(State::entry(Frame::UNKNOWN));
            let mut f = Vec::new();
            verify(&cfg, &lie, &[], ctx, &mut f);
            assert!(has(&f, "does not hold on the edge"), "{f:?}");

            let mut bad_entry = honest;
            let mut s = State::entry(Frame::UNKNOWN);
            s.regs[0] = Fact::MemBase;
            bad_entry[0] = Some(s);
            let mut f = Vec::new();
            verify(&cfg, &bad_entry, &[], ctx, &mut f);
            assert!(has(&f, "entry contract"), "{f:?}");
        }

        /// Rodata: a rip-relative operand reads the function's own bytes, all of them inside it, and
        /// never writes them. A displacement a relocation patches names another symbol.
        #[test]
        fn regions_rodata_is_read_only_and_inside_the_function() {
            let load = |disp: u8| {
                let mut b = vec![0x48, 0x8b, 0x05, disp, 0, 0, 0]; // [0] mov rax, [rip + disp]
                b.push(0xc3); // [7] ret
                b.extend([0; 8]); // [8] the constant
                b
            };
            let f = findings(&load(1));
            assert!(
                f.is_empty(),
                "a read of the constant pool was flagged: {f:?}"
            );
            assert!(has(
                &findings(&load(5)),
                "reaches past the function's 16 bytes"
            ));
            let mut store = load(1);
            store[1] = 0x89; // mov [rip + 1], rax
            assert!(has(
                &findings(&store),
                "store to the function's rodata at +0x8"
            ));
            let patched = [data_reloc(3, R::X86PCRel4)];
            let f = check(&load(1), &patched, Entry::Guest(&G), Frame::UNKNOWN);
            assert!(has(&f, "relocated symbol"), "{f:?}");
        }

        /// The fn table is read a whole 8-byte slot at a time, inside the table, and never written. A
        /// slot holds a record's address, and a record is read only for its type id (4 bytes at 0)
        /// or its code pointer (8 bytes at 8), never written.
        #[test]
        fn regions_the_fn_table_is_read_by_whole_slot() {
            let read = |access: &[u8]| {
                let mut b = vec![
                    0x4c, 0x89, 0xc0, // mov rax, r8
                    0x48, 0x83, 0xe0, 0x03, // and rax, 3
                ];
                b.extend(access);
                b.push(0xc3);
                b
            };
            let slot = [0x48, 0x8b, 0x0c, 0xc6]; // mov rcx, [rsi + rax*8]
            let f = findings(&read(&slot));
            assert!(f.is_empty(), "a slot read was flagged: {f:?}");
            let cases: [(&[u8], &str); 4] = [
                (&[0x48, 0x8b, 0x4c, 0xc6, 0x04], "between two slots"), // [rsi + rax*8 + 4]
                (&[0x8b, 0x0c, 0xc6], "fn-table access of 4 bytes"),    // mov ecx, [rsi + rax*8]
                (&[0x48, 0x8b, 0x0c, 0x06], "selects no whole slot"),   // [rsi + rax*1]
                (&[0x48, 0x89, 0x0c, 0xc6], "write to the fn table"),   // mov [rsi + rax*8], rcx
            ];
            for (access, why) in cases {
                let f = findings(&read(access));
                assert!(has(&f, why), "{access:02x?} not flagged as {why}: {f:?}");
            }
            let last = [0x48, 0x8b, 0x4e, 0x18, 0xc3]; // mov rcx, [rsi + 0x18]: slot 3 of 4
            assert!(findings(&last).is_empty());
            let past = [0x48, 0x8b, 0x4e, 0x20, 0xc3]; // mov rcx, [rsi + 0x20]: slot 4 of 4
            assert!(has(&findings(&past), "past the table's 0x20 bytes"));
            let mut wide = read(&slot);
            wide[6] = 0x07; // and rax, 7: eight slots
            assert!(has(&findings(&wide), "past the table"));

            let record = |access: &[u8]| {
                let mut b = vec![0x48, 0x8b, 0x4e, 0x08]; // mov rcx, [rsi + 8]: slot 1's record
                b.extend(access);
                b.push(0xc3);
                b
            };
            let fields = [
                0x8b, 0x01, // mov eax, [rcx]       (its type id)
                0x48, 0x8b, 0x41, 0x08, // mov rax, [rcx + 8]   (its code pointer)
            ];
            let f = findings(&record(&fields));
            assert!(f.is_empty(), "a record's fields were flagged: {f:?}");
            let cases: [(&[u8], &str); 3] = [
                (&[0x8b, 0x41, 0x04], "neither its type id"), // mov eax, [rcx + 4]
                (&[0x48, 0x8b, 0x01], "neither its type id"), // mov rax, [rcx]: 8 bytes at 0
                (&[0x48, 0x89, 0x41, 0x08], "write to a fn-table record"), // mov [rcx + 8], rax
            ];
            for (access, why) in cases {
                let f = findings(&record(access));
                assert!(has(&f, why), "{access:02x?} not flagged as {why}: {f:?}");
            }
        }

        /// A `call.dyn`: the code loads the slot's record, compares its type id with the expected
        /// one, and on the edge where they are equal the code pointer it loads from that record is a
        /// function of that type (here type 0, which pops nothing), so the call takes that contract.
        /// On the other edge, without the check, or through another value, it is unidentified. A
        /// record never changes, so its check holds across a call in a callee-saved register (the
        /// prologue saved it); in a caller-saved one, the call clobbers it.
        #[test]
        fn calls_through_the_fn_table_take_the_checked_type() {
            let bytes = [
                0x4c, 0x89, 0xc0, // [00] mov rax, r8
                0x48, 0x83, 0xe0, 0x03, // [03] and rax, 3
                0x48, 0x8b, 0x0c, 0xc6, // [07] mov rcx, [rsi + rax*8]
                0x8b, 0x11, // [0b] mov edx, [rcx]
                0x83, 0xfa, 0x00, // [0d] cmp edx, 0
                0x75, 0x0a, // [10] jne +0a  (→ 1c)
                0x48, 0x8b, 0x41, 0x08, // [12] mov rax, [rcx + 8]
                0xff, 0xd0, // [16] call rax
                0x48, 0x89, 0xe1, // [18] mov rcx, rsp
                0xc3, // [1b] ret
                0x0f, 0x0b, // [1c] ud2
            ];
            let f = findings(&checked(&bytes));
            assert!(f.is_empty(), "a checked call.dyn was flagged: {f:?}");
            let mut wrong_edge = bytes;
            wrong_edge[0x10] = 0x74; // je: the call runs where the type ids differ
            assert!(has(&findings(&checked(&wrong_edge)), "unidentified callee"));
            let mut unchecked = bytes;
            unchecked[0x0d..0x12].copy_from_slice(&[0x90; 5]); // no cmp, no jne
            assert!(has(&findings(&checked(&unchecked)), "unidentified callee"));
            let mut other_value = bytes;
            other_value[0x0e] = 0xf8; // cmp eax, 0: not the loaded type id
            assert!(has(
                &findings(&checked(&other_value)),
                "unidentified callee"
            ));

            // The record in rbx (saved in the prologue, restored before the ret) survives a call;
            // the same in caller-saved rcx would not.
            let across = [
                0x53, // [00] push rbx
                0x4c, 0x89, 0xc0, // [01] mov rax, r8
                0x48, 0x83, 0xe0, 0x03, // [04] and rax, 3
                0x48, 0x8b, 0x1c, 0xc6, // [08] mov rbx, [rsi + rax*8]
                0x8b, 0x13, // [0c] mov edx, [rbx]
                0x83, 0xfa, 0x00, // [0e] cmp edx, 0
                0x75, 0x0d, // [11] jne +0d  (→ 20)
                0xe8, 0, 0, 0, 0, // [13] call <callee>   (rel32 patched at 0x14)
                0x48, 0x8b, 0x43, 0x08, // [18] mov rax, [rbx + 8]
                0xff, 0xd0, // [1c] call rax
                0x5b, // [1e] pop rbx
                0xc3, // [1f] ret
                0x0f, 0x0b, // [20] ud2
            ];
            let c = CHECK_LEN as u32;
            let f = check(
                &checked(&across),
                &[call_reloc(0x14 + c)],
                Entry::Guest(&G),
                Frame::UNKNOWN,
            );
            assert!(
                f.is_empty(),
                "a checked record in rbx did not survive a call: {f:?}"
            );
            let mut caller_saved = across;
            caller_saved[0x0a] = 0x0c; // mov rcx, [rsi + rax*8]
            caller_saved[0x0d] = 0x11; // mov edx, [rcx]
            caller_saved[0x1a] = 0x41; // mov rax, [rcx + 8]
            let f = check(
                &checked(&caller_saved),
                &[call_reloc(0x14 + c)],
                Entry::Guest(&G),
                Frame::UNKNOWN,
            );
            assert!(has(&f, "unidentified callee"), "{f:?}");
        }

        /// A `call.dyn` of a constant index loads a slot at a constant offset, and `test eax, eax` is
        /// Cranelift's compare with type id 0. The code pointer of that record — and no other — is
        /// then a function of type 0, through a call or a tail call.
        #[test]
        fn calls_through_a_constant_fn_table_slot_take_the_checked_type() {
            let bytes = [
                0x48, 0x8b, 0x4e, 0x10, // [00] mov rcx, [rsi + 0x10]   (slot 2's record)
                0x8b, 0x01, // [04] mov eax, [rcx]
                0x85, 0xc0, // [06] test eax, eax
                0x74, 0x02, // [08] je +2  (→ 0c)
                0x0f, 0x0b, // [0a] ud2
                0x48, 0x8b, 0x41, 0x08, // [0c] mov rax, [rcx + 8]
                0xff, 0xd0, // [10] call rax
                0xc3, // [12] ret
            ];
            let f = findings(&checked(&bytes));
            assert!(
                f.is_empty(),
                "a checked constant call.dyn was flagged: {f:?}"
            );
            // The check of slot 2's record says nothing of slot 1's.
            let other_record = [
                0x48, 0x8b, 0x4e, 0x10, // [00] mov rcx, [rsi + 0x10]
                0x48, 0x8b, 0x56, 0x08, // [04] mov rdx, [rsi + 0x08]
                0x8b, 0x01, // [08] mov eax, [rcx]
                0x85, 0xc0, // [0a] test eax, eax
                0x74, 0x02, // [0c] je +2  (→ 10)
                0x0f, 0x0b, // [0e] ud2
                0x48, 0x8b, 0x42, 0x08, // [10] mov rax, [rdx + 8]
                0xff, 0xd0, // [14] call rax
                0xc3, // [16] ret
            ];
            assert!(has(
                &findings(&checked(&other_record)),
                "unidentified callee"
            ));
            let mut not_a_compare = bytes;
            not_a_compare[0x07] = 0xc8; // test eax, ecx: no compare with a constant
            assert!(has(
                &findings(&checked(&not_a_compare)),
                "unidentified callee"
            ));
            let mut tail = bytes;
            tail[0x11] = 0xe0; // jmp rax
            let f = findings(&checked(&tail[..0x12]));
            assert!(f.is_empty(), "a checked tail call.dyn was flagged: {f:?}");
            let mut unchecked_tail = tail;
            unchecked_tail[0x06..0x0c].copy_from_slice(&[0x90; 6]); // no test, je or ud2
            let f = findings(&checked(&unchecked_tail[..0x12]));
            assert!(has(&f, "nor a callee"), "{f:?}");
        }

        /// vmctx and the host cells it points to: code reads their fields at fixed offsets and widths
        /// and writes only the ones it owns (the stop word, the domain's end, the fuel left). The fuel cell's refill is
        /// a `PreserveAll` function, so mem_base survives a call to it; its `remaining` is a C
        /// function, so it doesn't.
        #[test]
        fn regions_vmctx_and_its_cells_are_accessed_by_field() {
            let fuel = [
                0x48, 0x8b, 0x42, 0x18, // [00] mov rax, [rdx + 0x18]   (vmctx.fuel)
                0x48, 0x8b, 0x08, // [04] mov rcx, [rax]           (left)
                0x48, 0x83, 0xe9, 0x01, // [07] sub rcx, 1
                0x48, 0x89, 0x08, // [0b] mov [rax], rcx
                0x48, 0x8b, 0x48, 0x08, // [0e] mov rcx, [rax + 8]       (refill)
                0x48, 0x89, 0xc7, // [12] mov rdi, rax            (the cell, its argument)
                0xff, 0xd1, // [15] call rcx
                0x48, 0x8b, 0x0f, // [17] mov rcx, [rdi]           (the cell's `left`, kept)
                0xc3, // [1a] ret
            ];
            let f = findings(&checked(&fuel));
            assert!(f.is_empty(), "the fuel charge was flagged: {f:?}");
            // #2534 — the refill writes the cell it is handed, so it must be the context's.
            let mut not_the_cell = fuel;
            not_the_cell[0x12..0x15].copy_from_slice(&[0x48, 0x89, 0xd7]); // mov rdi, rdx (vmctx)
            assert!(has(
                &findings(&checked(&not_the_cell)),
                "call argument 0 is Vmctx, not FuelCell"
            ));
            let mut remaining = fuel;
            remaining[0x11] = 0x10; // mov rcx, [rax + 16]: `remaining` clobbers rdi
            assert!(has(
                &findings(&checked(&remaining)),
                "unrecognized provenance"
            ));
            let mut narrow = fuel;
            narrow[0x04..0x07].copy_from_slice(&[0x8b, 0x08, 0x90]); // mov ecx, [rax]; nop
            assert!(has(
                &findings(&checked(&narrow)),
                "no field compiled code may access"
            ));
            let mut refill_write = fuel;
            refill_write[0x0f] = 0x89; // mov [rax + 8], rcx
            assert!(has(
                &findings(&checked(&refill_write)),
                "read-only host field at +0x8"
            ));

            let ok = [
                0x31,
                0xc0, // xor eax, eax
                0xb9,
                0x05,
                0,
                0,
                0, // mov ecx, 5
                0xf0,
                0x48,
                0x0f,
                0xb1,
                0x0a, // lock cmpxchg [rdx], rcx   (the stop word)
                0x48,
                0x8b,
                0x42,
                0x10, // mov rax, [rdx + 0x10]   (vmctx.epoch)
                0x48,
                0x8b,
                0x08, // mov rcx, [rax]
                0x48,
                0x8b,
                0x42,
                0x20, // mov rax, [rdx + 0x20]   (vmctx.sig_armed)
                0x80,
                0x38,
                0x00, // cmp byte [rax], 0
                0x48,
                0x8b,
                0x42,
                LEGACY_VMCTX_END as u8, // mov rax, [rdx + END]   (vmctx.end)
                0xf0,
                0x48,
                0x0f,
                0xb1,
                0x08, // lock cmpxchg [rax], rcx   (the domain's end)
                0xc3,
            ];
            let f = findings(&ok);
            assert!(
                f.is_empty(),
                "a raise, or a read of the epoch or signal cell, was flagged: {f:?}"
            );
            let cases: [(&[u8], &str); 4] = [
                (
                    &[0x48, 0x89, 0x42, 0x18, 0xc3],
                    "read-only host field at +0x18",
                ), // mov [rdx+0x18], rax
                (&[0x48, 0x8b, 0x42, 0x30, 0xc3], "no field"), // mov rax, [rdx + 0x30]: the embedder's
                (
                    &[0x48, 0x8b, 0x42, 0x10, 0x48, 0x89, 0x08, 0xc3],
                    "read-only host field at +0x0",
                ),
                (&[0x48, 0x8b, 0x42, 0x20, 0x8b, 0x08, 0xc3], "no field"), // a 4-byte read of a flag
            ];
            for (bytes, why) in cases {
                assert!(
                    has(&findings(bytes), why),
                    "{bytes:02x?} not flagged as {why}"
                );
            }
        }

        /// `lea`, `add` and `sub` compute addresses by one rule: `mem_base` plus a confined or
        /// constant offset is a pointer into the window, which a later access re-proves against the
        /// reservation like any other; plus an unconfined one, or minus anything, is no pointer.
        #[test]
        fn transfer_window_pointers_follow_lea_add_and_sub() {
            let bytes = after_guard(&[
                0x49, 0x39, 0xc0, // cmp r8, rax
                0x4c, 0x0f, 0x43, 0xc0, // cmovae r8, rax
                0x4a, 0x8d, 0x0c, 0x07, // lea rcx, [rdi + r8]
                0x48, 0x8b, 0x41, 0x08, // mov rax, [rcx + 8]
                0x48, 0x89, 0xfa, // mov rdx, rdi
                0x4c, 0x01, 0xc2, // add rdx, r8
                0x48, 0x8b, 0x42, 0x08, // mov rax, [rdx + 8]
                0x48, 0x83, 0xc7, 0x10, // add rdi, 0x10
                0x48, 0x8b, 0x07, // mov rax, [rdi]
                0xc3,
            ]);
            let f = findings(&bytes);
            assert!(f.is_empty(), "window pointers were flagged: {f:?}");
            let s = run(&bytes[..bytes.len() - 4]);
            assert_eq!(s.regs[reg::RCX as usize], Fact::WinPtr(0x20_0000_0000));
            assert_eq!(s.regs[reg::RDI as usize], Fact::WinPtr(0x10));
            let s = run(&[
                0x4a, 0x8d, 0x0c, 0x0f, // lea rcx, [rdi + r9]   (r9 unconfined)
                0x48, 0x89, 0xfa, // mov rdx, rdi
                0x48, 0x83, 0xea, 0x08, // sub rdx, 8
            ]);
            assert_eq!(s.regs[reg::RCX as usize], Fact::Unknown);
            assert_eq!(s.regs[reg::RDX as usize], Fact::Unknown);
            let far = after_guard(&[
                0x49, 0x39, 0xc0, // cmp r8, rax
                0x4c, 0x0f, 0x43, 0xc0, // cmovae r8, rax
                0x4a, 0x8d, 0x0c, 0x07, // lea rcx, [rdi + r8]
                0x48, 0x8d, 0x89, 0x00, 0x00, 0xff, 0x7f, // lea rcx, [rcx + 0x7fff0000]
                0x48, 0x8b, 0x01, // mov rax, [rcx]
                0xc3,
            ]);
            assert!(has(&findings(&far), "past the reservation"));
        }

        /// A mask too wide for an `imm32` comes from the constant pool, `and rax, [rip + k]`, and
        /// bounds the index as `and rax, imm` does — unless a relocation patches it. A register
        /// holding the mask, and the accumulator form, bound it too.
        #[test]
        fn transfer_a_mask_bounds_an_index_from_any_constant_source() {
            let bytes = [
                0x4c, 0x89, 0xc0, // [00] mov rax, r8
                0x48, 0x23, 0x05, 0x04, 0, 0, 0, // [03] and rax, [rip + 4]   (→ 0e)
                0x8a, 0x0c, 0x07, // [0a] mov cl, [rdi + rax]
                0xc3, // [0d] ret
                0xff, 0xff, 0, 0, 0, 0, 0, 0, // [0e] the mask, 0xffff
            ];
            let f = findings(&bytes);
            assert!(
                f.is_empty(),
                "a constant-pool mask was not recognized: {f:?}"
            );
            let patched = [data_reloc(0x0e, R::Abs8)];
            let f = check(&bytes, &patched, Entry::Guest(&G), Frame::UNKNOWN);
            assert!(has(&f, "unconfined index"), "a patched mask bounded: {f:?}");
            let s = run(&[
                0xb9, 0xff, 0xff, 0, 0, // mov ecx, 0xffff
                0x4c, 0x89, 0xc0, // mov rax, r8
                0x48, 0x21, 0xc8, // and rax, rcx
                0x4c, 0x89, 0xc2, // mov rdx, r8
                0x48, 0x81, 0xe2, 0xff, 0xff, 0, 0, // and rdx, 0xffff
            ]);
            assert_eq!(s.regs[0], Fact::Bounded(0x1_0000));
            assert_eq!(s.regs[reg::RDX as usize], Fact::Bounded(0x1_0000));
            let s = run(&[0x48, 0x25, 0xff, 0, 0, 0]); // and rax, 0xff
            assert_eq!(s.regs[0], Fact::Bounded(0x100));
            let s = run(&[0x48, 0x25, 0xff, 0xff, 0xff, 0xff]); // and rax, -1: no bound
            assert_eq!(s.regs[0], Fact::Unknown);
        }

        /// A `movzx` bounds what it writes by its source's width, and a `setcc` byte by 2. Without a
        /// REX prefix, byte register 4 is `ah`, not `spl`, so a `setcc` of `spl` bounds nothing a
        /// `movzx` of `ah` reads.
        #[test]
        fn transfer_bounds_a_movzx_and_a_setcc() {
            let s = run(&[
                0x4d, 0x39, 0xc8, // cmp r8, r9
                0x0f, 0x92, 0xc0, // setb al
                0x0f, 0xb6, 0xc0, // movzx eax, al
                0x0f, 0xb6, 0xca, // movzx ecx, dl
                0x0f, 0xb7, 0xd6, // movzx edx, si
                0x40, 0x0f, 0x92, 0xc4, // setb spl
                0x0f, 0xb6, 0xdc, // movzx ebx, ah
            ]);
            assert_eq!(s.regs[0], Fact::Bounded(2));
            assert_eq!(s.regs[1], Fact::Bounded(0x100));
            assert_eq!(s.regs[2], Fact::Bounded(0x1_0000));
            assert_eq!(s.regs[3], Fact::Bounded(0x100));
        }

        /// `popcnt` writes its destination (the 0F map defaults to writing no GP register).
        #[test]
        fn decoder_popcnt_writes_its_destination() {
            let s = run(&[
                0x48, 0x89, 0xf8, // mov rax, rdi
                0xf3, 0x48, 0x0f, 0xb8, 0xc1, // popcnt rax, rcx
            ]);
            assert_eq!(s.regs[0], Fact::Unknown);
        }

        /// Two reloads of one spill are one value to the `cmov` rule: D63 can compare one copy and
        /// select the other. A store to the slot between them makes the second a different value.
        #[test]
        fn transfer_reloads_of_one_spill_are_one_value() {
            let form = |store_between: bool| {
                let mut b = GUARD.to_vec();
                b.extend([
                    0x48, 0x83, 0xec, 0x10, // sub rsp, 16
                    0x4c, 0x89, 0x04, 0x24, // mov [rsp], r8
                    0x48, 0x8b, 0x0c, 0x24, // mov rcx, [rsp]
                    0x48, 0x39, 0xc1, // cmp rcx, rax
                ]);
                if store_between {
                    b.extend([0x4c, 0x89, 0x0c, 0x24]); // mov [rsp], r9
                }
                b.extend([
                    0x48, 0x8b, 0x14, 0x24, // mov rdx, [rsp]
                    0x48, 0x0f, 0x43, 0xd0, // cmovae rdx, rax
                    0x48, 0x8b, 0x04, 0x17, // mov rax, [rdi + rdx]
                    0x48, 0x83, 0xc4, 0x10, // add rsp, 16
                    0xc3,
                ]);
                b
            };
            let f = findings(&form(false));
            assert!(f.is_empty(), "D63 through two reloads was flagged: {f:?}");
            assert!(has(&findings(&form(true)), "unconfined index"));
        }

        /// A frame write forgets the slots its bytes overlap and no others: a 4-byte `movss` leaves
        /// the slot after it, a 16-byte `movups` or a read-modify-write `add` doesn't.
        #[test]
        fn transfer_a_frame_write_forgets_what_it_overlaps() {
            let form = |write: &[u8]| {
                let mut b = vec![
                    0x48, 0x83, 0xec, 0x20, // sub rsp, 32
                    0x48, 0x89, 0x7c, 0x24, 0x08, // mov [rsp + 8], rdi
                ];
                b.extend(write);
                b.extend([
                    0x48, 0x8b, 0x7c, 0x24, 0x08, // mov rdi, [rsp + 8]
                    0x48, 0x8b, 0x07, // mov rax, [rdi]
                    0x48, 0x83, 0xc4, 0x20, // add rsp, 32
                    0xc3,
                ]);
                b
            };
            let f = findings(&form(&[0xf3, 0x0f, 0x11, 0x04, 0x24])); // movss [rsp], xmm0
            assert!(
                f.is_empty(),
                "a 4-byte store forgot the slot after it: {f:?}"
            );
            let movups = form(&[0x0f, 0x11, 0x04, 0x24]); // movups [rsp], xmm0
            assert!(has(&findings(&movups), "unrecognized provenance"));
            let add = form(&[0x48, 0x01, 0x44, 0x24, 0x08]); // add [rsp + 8], rax
            assert!(has(&findings(&add), "unrecognized provenance"));
        }

        /// An elided constant-displacement window access `[mem_base + 40000]` is re-proven against
        /// the module reservation from the layout hint (#2603): clean when it fits, flagged when the
        /// displacement reaches past the reservation.
        #[test]
        fn policy_reproves_elided_access_against_reservation() {
            let bytes = [
                0x48, 0x8b, 0x87, 0x00, 0x00, 0x02,
                0x00, // mov rax, [rdi + 0x20000 (=128 KiB)]
                0xc3, // ret
            ];
            // A large reservation easily holds offset 128 KiB → no finding.
            let big = Some(WindowLayout {
                mask: (1u64 << 37) - 1,
                guard_offset: 1u64 << 37,
                min_reserved: 0,
                pages: 0,
            });
            assert!(check(
                &bytes,
                &[],
                Entry::Guest(&Guest { window: big, ..G }),
                Frame::UNKNOWN
            )
            .is_empty());
            // A 32 KiB reservation does not → the access reaches past it.
            let small = Some(WindowLayout {
                mask: (1u64 << 15) - 1,
                guard_offset: 1u64 << 15,
                min_reserved: 0,
                pages: 0,
            });
            let f = check(
                &bytes,
                &[],
                Entry::Guest(&Guest { window: small, ..G }),
                Frame::UNKNOWN,
            );
            assert!(has(&f, "past the reservation"), "{f:?}");
        }

        #[test]
        fn gate_rejects_forbidden_bytes_and_accepts_clean_host_ret() {
            use cranelift_codegen::isa::CallConv;
            let ok = super::super::check_bytes(
                16,
                &[0xc3], // ret
                Vec::new(),
                Entry::Host,
                &|_| None,
                CallConv::SystemV,
                Frame::UNKNOWN,
                &[],
                None,
            );
            assert!(ok.is_ok(), "clean ret was rejected: {:?}", ok.err());

            for (name, bytes) in [
                ("syscall", &[0x0f, 0x05, 0xc3][..]),
                ("invalid-in-64 (0x06)", &[0x06, 0xc3][..]),
            ] {
                let err = super::super::check_bytes(
                    16,
                    bytes,
                    Vec::new(),
                    Entry::Host,
                    &|_| None,
                    CallConv::SystemV,
                    Frame::UNKNOWN,
                    &[],
                    None,
                )
                .err()
                .unwrap_or_else(|| panic!("fail-closed gate accepted {name}"));
                assert!(
                    err.contains("machine-code validator rejected function"),
                    "{name}: unexpected message {err}"
                );
            }
        }

        /// 32-bit `lea` (`osz == 4`) zero-extends its GP destination to `< 2^32`, allowing elided
        /// D63 window accesses on a 4 GiB reservation (`saxpy_f32x4`), while 16-bit `lea` merges
        /// the upper 48 bits and stays unconfined.
        #[test]
        fn lea_32bit_zero_extends_to_u32_bound() {
            let big = Some(WindowLayout {
                mask: (1u64 << 32) - 1,
                guard_offset: 1u64 << 32,
                min_reserved: 0,
                pages: 0,
            });
            let g = Guest { window: big, ..G };
            // lea eax, [r8*4 + 0x4020]; mov eax, [rdi + rax]; ret
            let ok32 = [
                0x42, 0x8d, 0x04, 0x85, 0x20, 0x40, 0x00, 0x00, // lea eax, [r8*4 + 0x4020]
                0x8b, 0x04, 0x07, // mov eax, [rdi + rax]
                0xc3, // ret
            ];
            let f = check(&ok32, &[], Entry::Guest(&g), Frame::UNKNOWN);
            assert!(f.is_empty(), "32-bit lea index was flagged: {f:?}");

            // 16-bit lea (`66` prefix) keeps upper 48 bits of rax -> must be rejected!
            let bad16 = [
                0x66, 0x42, 0x8d, 0x04, 0x85, 0x20, 0x40, 0x00,
                0x00, // lea ax, [r8*4 + 0x4020]
                0x8b, 0x04, 0x07, // mov eax, [rdi + rax]
                0xc3, // ret
            ];
            let f = check(&bad16, &[], Entry::Guest(&g), Frame::UNKNOWN);
            assert!(has(&f, "unconfined index"), "16-bit lea accepted: {f:?}");
        }

        /// Cranelift's Tail-CC prologue pre-grows the stack when a function tail-calls a callee
        /// with more stack arguments: it reads the return address from `[0, 8)`, relocates it to
        /// `[-delta, -delta + 8)`, and exits via `ret (self_pops + delta)` (`0xC2`). Overwriting
        /// the return address with a non-`RetAddr` value is still rejected.
        #[test]
        fn tail_cc_relocated_ret_addr_and_forged_ret_addr_rejection() {
            let frame = Frame {
                stack_args: Some(0),
                sret_results: None,
            };
            // Prologue pre-grows by 16 bytes, moves return address from [0, 8) to [-16, -8),
            // returns with `ret 0x10` at rsp = -16 (caller sees rsp = -16 + 8 + 16 = +8).
            let ok = [
                0x48, 0x83, 0xec, 0x10, // sub rsp, 0x10       (rsp = -16)
                0x48, 0x8b, 0x44, 0x24,
                0x10, // mov rax, [rsp+0x10] (load RetAddr from [0, 8))
                0x48, 0x89, 0x04, 0x24, // mov [rsp], rax      (store RetAddr to [-16, -8))
                0xc2, 0x10, 0x00, // ret 0x10
            ];
            let f = check(&ok, &[], Entry::Guest(&G), frame);
            assert!(
                f.is_empty(),
                "valid Tail-CC relocated return address was flagged: {f:?}"
            );

            // Forged return address: overwrites [0, 8) with guest register r8 before `ret`.
            let forged = [
                0x48, 0x83, 0xec, 0x10, // sub rsp, 0x10
                0x4c, 0x89, 0x44, 0x24, 0x10, // mov [rsp+0x10], r8  (clobbers [0, 8)!)
                0x48, 0x83, 0xc4, 0x10, // add rsp, 0x10
                0xc3, // ret
            ];
            let f = check(&forged, &[], Entry::Guest(&G), frame);
            assert!(
                has(&f, "without intact return address"),
                "forged return address was accepted: {f:?}"
            );

            // Wrong `ret imm16` pop count: pops 0x10 with rsp still at 0 (leaks 16 bytes of caller stack).
            let bad_pops = [0xc2, 0x10, 0x00]; // ret 0x10 at rsp = 0
            let f = check(&bad_pops, &[], Entry::Guest(&G), frame);
            assert!(
                has(&f, "rsp not restored"),
                "mismatched ret imm16 was accepted: {f:?}"
            );
        }

        /// Loop-header widening in `propose` must be monotonic and converge on loops that grow a
        /// `Bounded` value (e.g. `shl`) across iterations without oscillating past the round cap.
        #[test]
        fn propose_converges_monotonically_on_growing_bounded_loop() {
            // mov eax, 1; loop: shl rax, 1; test r8, r8; jne loop; ret
            let bytes = [
                0xb8, 0x01, 0x00, 0x00, 0x00, // mov eax, 1  (Bounded(2))
                0x48, 0xd1, 0xe0, // shl rax, 1  (grows bound each iteration)
                0x4d, 0x85, 0xc0, // test r8, r8
                0x75, 0xf8, // jne -8 (back to shl)
                0xc3, // ret
            ];
            let f = check(&bytes, &[], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                f.is_empty(),
                "growing Bounded loop failed to converge cleanly: {f:?}"
            );
        }

        /// D63 confinement where Cranelift rematerializes a scaled address `[b + i*4]` for the
        /// compare and `[b + i*4 + disp]` for the confined index (seen in Lua/Nim compiles).
        #[test]
        fn lea_scaled_sum_ties_d63_compare_and_index() {
            // lea rsi, [r14 + rdx*4]
            // lea r8,  [r14 + rdx*4 + 0x28]
            // movabs r9, 0x20_0000_0000   (WIN's guard_offset)
            // mov eax, 0xffd7
            // cmp rsi, rax
            // cmova r8, r9
            // mov eax, [rdi + r8]
            // ret
            let bytes = [
                0x49, 0x8d, 0x34, 0x96, // lea rsi, [r14 + rdx*4]
                0x4d, 0x8d, 0x44, 0x96, 0x28, // lea r8, [r14 + rdx*4 + 0x28]
                0x49, 0xb9, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00,
                0x00, // movabs r9, 0x20_0000_0000
                0xb8, 0xd7, 0xff, 0x00, 0x00, // mov eax, 0xffd7
                0x48, 0x39, 0xc6, // cmp rsi, rax
                0x4d, 0x0f, 0x47, 0xc1, // cmova r8, r9
                0x42, 0x8b, 0x04, 0x07, // mov eax, [rdi + r8]
                0xc3, // ret
            ];
            let f = check(&bytes, &[], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(f.is_empty(), "scaled LEA D63 pair was rejected: {f:?}");

            // Soundness: mismatched scale (rdx*8 instead of rdx*4) must NOT tie and must be rejected.
            let mut bad = bytes;
            bad[7] = 0xd6; // SIB: scale=8 (11), index=rdx (010), base=r14 (110)
            let f = check(&bad, &[], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                has(&f, "unconfined index"),
                "mismatched-scale LEA pair was erroneously accepted: {f:?}"
            );
        }

        /// 64-bit `imul r, r, imm` with a small positive immediate scales a 32-bit zero-extended
        /// bound inside the 128 GiB reservation, while a negative immediate drops the bound.
        #[test]
        fn imul_imm_scales_bounded_index_and_rejects_negative() {
            // mov eax, r9d; imul rax, rax, 24; mov edx, [rdi + rax + 0x20]; ret
            let bytes = [
                0x41, 0x8b, 0xc1, // mov eax, r9d (Bounded(2^32))
                0x48, 0x6b, 0xc0,
                0x18, // imul rax, rax, 24 (Bounded(24 * 2^32 - 23) < 128 GiB)
                0x8b, 0x54, 0x07, 0x20, // mov edx, [rdi + rax + 0x20]
                0xc3, // ret
            ];
            let f = check(&bytes, &[], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(f.is_empty(), "bounded imul was rejected: {f:?}");

            // Negative immediate (`-1`) must drop the bound and reject the access.
            let mut bad = bytes;
            bad[6] = 0xff; // imm8 = -1
            let f = check(&bad, &[], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                has(&f, "unconfined index"),
                "negative imul was erroneously accepted: {f:?}"
            );
        }

        /// 8-bit `mul r/m8` (`0xF6 /4`) writes `ax` only and must leave `rdx` (e.g. holding D63's
        /// guard offset) intact.
        #[test]
        fn f6_8bit_mul_preserves_rdx_guard_offset() {
            // movabs rdx, 0x20_0000_0000; mul r8b; cmp r9, 0x1000; cmovae r9, rdx; mov eax, [rdi + r9]; ret
            let bytes = [
                0x48, 0xba, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00,
                0x00, // movabs rdx, 0x20_0000_0000
                0x41, 0xf6, 0xe0, // mul r8b (writes ax only, NOT rdx)
                0x49, 0x81, 0xf9, 0x00, 0x10, 0x00, 0x00, // cmp r9, 0x1000
                0x4c, 0x0f, 0x43, 0xca, // cmovae r9, rdx
                0x42, 0x8b, 0x04, 0x0f, // mov eax, [rdi + r9]
                0xc3, // ret
            ];
            let f = check(&bytes, &[], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(f.is_empty(), "8-bit mul clobbered rdx: {f:?}");
        }

        /// Two-register `add dst, src` shares `Vn::Sum` with `lea [dst + src + disp]` for D63.
        #[test]
        fn add_reg_reg_ties_with_lea_sum_for_d63() {
            // mov r10, r8; add r10, r9; lea rax, [r8 + r9 + 0x20];
            // movabs r11, 0x20_0000_0000; cmp r10, 0x1000; cmova rax, r11;
            // mov eax, [rdi + rax]; ret
            let bytes = [
                0x4d, 0x89, 0xc2, // mov r10, r8
                0x4d, 0x01, 0xca, // add r10, r9
                0x4b, 0x8d, 0x44, 0x08, 0x20, // lea rax, [r8 + r9 + 0x20]
                0x49, 0xbb, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00,
                0x00, // movabs r11, 0x20_0000_0000
                0x49, 0x81, 0xfa, 0x00, 0x10, 0x00, 0x00, // cmp r10, 0x1000
                0x49, 0x0f, 0x47, 0xc3, // cmova rax, r11
                0x8b, 0x04, 0x07, // mov eax, [rdi + rax]
                0xc3, // ret
            ];
            let f = check(&bytes, &[], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(f.is_empty(), "add/lea sum pair was rejected: {f:?}");
        }

        /// Cross-block affine register tie (`CopyOf::Reg`): `lea r8, [r9 + 0x20]` in block 0 stays
        /// tied to `r9` across a branch into block 1 where D63 compares `r8` and selects `r9 + 0x40`.
        #[test]
        fn cross_block_affine_reg_copy_ties_d63() {
            // Block 0: lea r8, [r9 + 0x20]; test r10, r10; jne +1; ret
            // Block 1: lea rax, [r9 + 0x40]; movabs r11, 0x20_0000_0000;
            //          cmp r8, 0x1000; cmova rax, r11; mov eax, [rdi + rax]; ret
            let bytes = [
                0x4d, 0x8d, 0x41, 0x20, // lea r8, [r9 + 0x20]
                0x4d, 0x85, 0xd2, // test r10, r10
                0x75, 0x01, // jne +1 (to block 1)
                0xc3, // ret
                0x49, 0x8d, 0x41, 0x40, // lea rax, [r9 + 0x40]
                0x49, 0xbb, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00,
                0x00, // movabs r11, 0x20_0000_0000
                0x49, 0x81, 0xf8, 0x00, 0x10, 0x00, 0x00, // cmp r8, 0x1000
                0x49, 0x0f, 0x47, 0xc3, // cmova rax, r11
                0x8b, 0x04, 0x07, // mov eax, [rdi + rax]
                0xc3, // ret
            ];
            let f = check(&bytes, &[], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                f.is_empty(),
                "cross-block affine reg copy was rejected: {f:?}"
            );
        }

        /// Cross-block affine slot-to-slot tie (`State::slot_copies`): block 0 spills a base into
        /// `[rsp]` and `base + 0x20` into `[rsp + 8]`, then overwrites the live registers; block 1
        /// reloads both slots for D63 (`cmp [rsp + 8], bound; cmova ([rsp] + 0x38), guard`).
        /// Also verifies that clobbering `[rsp + 8]` breaks the tie and rejects the access.
        #[test]
        fn cross_block_affine_slot_copy_ties_d63() {
            // Block 0:
            //   sub rsp, 0x18
            //   mov [rsp], r8
            //   lea r9, [r8 + 0x20]
            //   mov [rsp + 8], r9
            //   xor r8d, r8d; xor r9d, r9d
            //   test r10, r10; jne block1
            //   add rsp, 0x18; ret
            // Block 1:
            //   mov rax, [rsp]
            //   add rax, 0x38
            //   mov r8, [rsp + 8]
            //   movabs r11, 0x20_0000_0000
            //   cmp r8, 0x1000
            //   cmova rax, r11
            //   mov eax, [rdi + rax]
            //   add rsp, 0x18; ret
            let bytes = [
                0x48, 0x83, 0xec, 0x18, // sub rsp, 0x18
                0x4c, 0x89, 0x04, 0x24, // mov [rsp], r8
                0x4d, 0x8d, 0x48, 0x20, // lea r9, [r8 + 0x20]
                0x4c, 0x89, 0x4c, 0x24, 0x08, // mov [rsp + 8], r9
                0x45, 0x31, 0xc0, // xor r8d, r8d
                0x45, 0x31, 0xc9, // xor r9d, r9d
                0x4d, 0x85, 0xd2, // test r10, r10
                0x75, 0x05, // jne +5 (to block 1)
                0x48, 0x83, 0xc4, 0x18, // add rsp, 0x18
                0xc3, // ret
                // block 1:
                0x48, 0x8b, 0x04, 0x24, // mov rax, [rsp]
                0x48, 0x83, 0xc0, 0x38, // add rax, 0x38
                0x4c, 0x8b, 0x44, 0x24, 0x08, // mov r8, [rsp + 8]
                0x49, 0xbb, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00,
                0x00, // movabs r11, 0x20_0000_0000
                0x49, 0x81, 0xf8, 0x00, 0x10, 0x00, 0x00, // cmp r8, 0x1000
                0x49, 0x0f, 0x47, 0xc3, // cmova rax, r11
                0x8b, 0x04, 0x07, // mov eax, [rdi + rax]
                0x48, 0x83, 0xc4, 0x18, // add rsp, 0x18
                0xc3, // ret
            ];
            let f = check(&bytes, &[], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                f.is_empty(),
                "cross-block affine slot copy was rejected: {f:?}"
            );

            // Soundness: if `[rsp + 8]` stores an unrelated register (`r10`) instead of `r9`, the
            // two slots share no symbolic id and the window access must be rejected.
            let mut bad = bytes;
            bad[14] = 0x54; // mov [rsp + 8], r10 (ModRM reg = 2 instead of 1)
            let f = check(&bad, &[], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                has(&f, "unconfined index"),
                "unrelated slot pair was erroneously accepted: {f:?}"
            );
        }

        /// Exact `State::meet` and `implies` on `slot_copies` across different root slots:
        /// path A has `slot[-280] == slot[-360] + 16`, path B roots both at `-392`
        /// (`slot[-360] == slot[-392] - 136`, `slot[-280] == slot[-392] - 120`), and path C ties
        /// `rdx == slot[-280]` alone. The three-way meet keeps `rdx == slot[-280]`, and `implies`
        /// holds for every path in both orders; a path with a mismatched displacement drops the tie.
        #[test]
        fn slot_copies_meet_preserves_common_affine_ties_across_different_roots() {
            let mut a = State::entry(Frame::UNKNOWN);
            a.set_copy(2, Some(CopyOf::Slot(-360, 16)));
            a.slot_copies = vec![(-280, -360, 16), (8, -320, 0)];

            let mut b = State::entry(Frame::UNKNOWN);
            b.set_copy(2, Some(CopyOf::Slot(-392, -120)));
            b.slot_copies = vec![(-360, -392, -136), (-280, -392, -120), (8, -320, 0)];

            let mut c = State::entry(Frame::UNKNOWN);
            c.set_copy(2, Some(CopyOf::Slot(-280, 0)));

            let ab = a.meet(&b);
            let ba = b.meet(&a);
            assert_eq!(ab.slot_copies, vec![(-280, -360, 16), (8, -320, 0)]);
            assert_eq!(ba.slot_copies, ab.slot_copies);
            assert!(implies(&a, &ab) && implies(&b, &ab));

            let abc = ab.meet(&c);
            assert_eq!(abc.copies[2], Some(CopyOf::Slot(-280, 0)));
            assert!(implies(&a, &abc) && implies(&b, &abc) && implies(&c, &abc));

            // Negative: mismatched offset on B (`-112` vs `-120`) must drop `(-280, -360, 16)`.
            let mut bad = b;
            bad.slot_copies[1] = (-280, -392, -112);
            let a_bad = a.meet(&bad);
            assert_eq!(a_bad.slot_copies, vec![(8, -320, 0)]);
            assert!(!implies(&bad, &ab));
        }

        /// Cross-block scaled linear tie (`CopyOf::Lin`) + `implies_lin` across a loop:
        /// block 1 hoists `r11 = [rsp] + r9 * 4` (with `r9 = 0` on entry and `r9 += 1` on the
        /// back-edge, so round 1's constant-folded `Slot` meets round 2's `Lin`), clobbers the
        /// base register `rax`, and branches to block 2 which reloads `[rsp]` and rematerializes
        /// `[rax + r9*4 + 0x20]` for D63 while comparing `r11`. Also verifies that clobbering
        /// either `[rsp]` or `r9` between the hoist and the rematerialization rejects the access.
        #[test]
        fn cross_block_lin_scaled_copy_ties_d63() {
            // Preheader (offset 0, 11 bytes):
            //   0:  sub rsp, 0x18              (4)
            //   4:  mov [rsp], r8              (4)
            //   8:  xor r9d, r9d               (3)  r9 = Const(0) on round 1
            // Loop header / Block 1 (offset 11, 21 bytes):
            //   11: mov rax, [rsp]             (4)
            //   15: lea r11, [rax + r9*4]      (4)  r11 = slot[-24] + r9 * 4
            //   19: xor eax, eax               (2)  clobber base reg
            //   21: nop                        (1)  (padding so negative test can overwrite with 3-byte xor r9d, r9d)
            //   22: test r10, r10              (3)
            //   25: jne +5                     (2)  -> offset 32 (Block 2)
            //   27: add rsp, 0x18              (4)
            //   31: ret                        (1)
            // Block 2 (offset 32, 46 bytes):
            //   32: mov rax, [rsp]             (4)
            //   36: lea rax, [rax + r9*4 + 0x20] (5)
            //   41: movabs rcx, 0x20_0000_0000 (10)
            //   51: cmp r11, 0x1000            (7)
            //   58: cmova rax, rcx             (4)
            //   62: mov eax, [rdi + rax]       (3)
            //   65: add r9, 1                  (4)  widens r9 across loop back-edge
            //   69: test r10, r10              (3)
            //   72: jne -63                    (2)  74 - 63 = 11 (Block 1)
            //   74: add rsp, 0x18              (4)
            //   78: ret                        (1)
            let bytes: [u8; 79] = [
                0x48, 0x83, 0xec, 0x18, // sub rsp, 0x18
                0x4c, 0x89, 0x04, 0x24, // mov [rsp], r8
                0x45, 0x31, 0xc9, // xor r9d, r9d
                // Block 1 (offset 11):
                0x48, 0x8b, 0x04, 0x24, // mov rax, [rsp]
                0x4e, 0x8d, 0x1c, 0x88, // lea r11, [rax + r9*4]
                0x31, 0xc0, // xor eax, eax
                0x90, // nop
                0x4d, 0x85, 0xd2, // test r10, r10
                0x75, 0x05, // jne +5 (to offset 32)
                0x48, 0x83, 0xc4, 0x18, // add rsp, 0x18
                0xc3, // ret
                // Block 2 (offset 32):
                0x48, 0x8b, 0x04, 0x24, // mov rax, [rsp]
                0x4a, 0x8d, 0x44, 0x88, 0x20, // lea rax, [rax + r9*4 + 0x20]
                0x48, 0xb9, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00,
                0x00, // movabs rcx, 0x20_0000_0000
                0x49, 0x81, 0xfb, 0x00, 0x10, 0x00, 0x00, // cmp r11, 0x1000
                0x48, 0x0f, 0x47, 0xc1, // cmova rax, rcx
                0x8b, 0x04, 0x07, // mov eax, [rdi + rax]
                0x49, 0x83, 0xc1, 0x01, // add r9, 1
                0x4d, 0x85, 0xd2, // test r10, r10
                0x75, 0xc1, // jne -63 (to offset 11)
                0x48, 0x83, 0xc4, 0x18, // add rsp, 0x18
                0xc3, // ret
            ];
            let f = check(&bytes, &[], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                f.is_empty(),
                "cross-block scaled linear copy was rejected: {f:?}"
            );

            // Soundness 1: clobbering the index register `r9` after computing `r11` must break
            // `r11`'s `CopyOf::Lin` tie and reject the window access in block 2.
            let mut bad_idx = bytes;
            bad_idx[19] = 0x45;
            bad_idx[20] = 0x31;
            bad_idx[21] = 0xc9; // xor r9d, r9d (replaces `xor eax, eax; nop`)
            let f = check(&bad_idx, &[], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                has(&f, "unconfined index"),
                "clobbered index register was erroneously accepted: {f:?}"
            );

            // Soundness 2: overwriting `[rsp]` with an unrelated register (`r10`) in block 1 after
            // computing `r11` must break `r11`'s `CopyOf::Lin` tie and reject the window access.
            let mut bad_slot = Vec::from(bytes);
            // Insert `mov [rsp], r10` (`4c 89 14 24`, 4 bytes) right before `test r10, r10` at 22,
            // adjusting `jne +5` (still +5) and the back-edge `jne -63` -> `jne -67` (`0xbd`).
            bad_slot.splice(22..22, [0x4c, 0x89, 0x14, 0x24]);
            let back = bad_slot.len() - 6; // imm8 of back-edge `jne`
            assert_eq!(bad_slot[back], 0xc1);
            bad_slot[back] = 0xbd; // -67
            let f = check(&bad_slot, &[], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                has(&f, "unconfined index"),
                "clobbered base slot was erroneously accepted: {f:?}"
            );
        }

        /// `Abi::Kernel { dynamic_window: true }` (`BoundMode::DynamicVmCtx`): proves dynamic
        /// `umax(mem_reserved, page_size)` / `usub_sat(mem_reserved, need - 1)` / `cmovae`
        /// confinement (including Cranelift's zero-address `test excl_lim, excl_lim; cmove`),
        /// rejects accesses wider than the proven margin, and rejects static/unconfined offsets.
        #[cfg(not(loom))]
        #[test]
        fn kernel_abi_dynamic_vmctx_window_access() {
            use crate::kernel_engine as ke;
            let kg = Guest {
                abi: Abi::Kernel {
                    dynamic_window: true,
                },
                ..G
            };
            let page = (crate::mem::page_size() as u32).to_le_bytes();
            let mut prefix = Vec::new();
            prefix.extend_from_slice(&[
                0x48,
                0x8b,
                0x77,
                ke::OFF_MEM_BASE as u8, // mov rsi, [rdi + OFF_MEM_BASE]
                0x48,
                0x8b,
                0x57,
                ke::OFF_MEM_RESERVED as u8, // mov rdx, [rdi + OFF_MEM_RESERVED]
                0xb8,
                page[0],
                page[1],
                page[2],
                page[3], // mov eax, page_size
                0x48,
                0x39,
                0xc2, // cmp rdx, rax
                0x48,
                0x0f,
                0x43,
                0xc2, // cmovae rax, rdx       (rax = MemGuard)
                0x45,
                0x31,
                0xc9, // xor r9d, r9d          (r9 = Const(0))
                0x48,
                0x89,
                0xd1, // mov rcx, rdx
                0x48,
                0x83,
                0xe9,
                0x07, // sub rcx, 7            (sets CF on borrow)
                0x49,
                0x0f,
                0x42,
                0xc9, // cmovb rcx, r9         (rcx = DynLimit(7))
            ]);

            // Positive 1: variable index `r8` confined with margin 8, 8-byte load.
            let mut ok_var = prefix.clone();
            ok_var.extend_from_slice(&[
                0x49, 0x39, 0xc8, // cmp r8, rcx
                0x4c, 0x0f, 0x43, 0xc0, // cmovae r8, rax        (r8 = DynConfined(8))
                0x4a, 0x8b, 0x04, 0x06, // mov rax, [rsi + r8]
                0xc3, // ret
            ]);
            let f = check(&ok_var, &[], Entry::Guest(&kg), Frame::UNKNOWN);
            assert!(f.is_empty(), "DynamicVmCtx variable load rejected: {f:?}");

            // Positive 2: zero-address `test excl_lim, excl_lim; cmove` optimization.
            let mut ok_zero = prefix.clone();
            ok_zero.extend_from_slice(&[
                0x45, 0x31, 0xc0, // xor r8d, r8d          (r8 = Const(0))
                0x48, 0x85, 0xc9, // test rcx, rcx
                0x4c, 0x0f, 0x44, 0xc0, // cmove r8, rax         (r8 = DynConfined(8))
                0x4a, 0x8b, 0x04, 0x06, // mov rax, [rsi + r8]
                0xc3, // ret
            ]);
            let f = check(&ok_zero, &[], Entry::Guest(&kg), Frame::UNKNOWN);
            assert!(
                f.is_empty(),
                "DynamicVmCtx zero-address load rejected: {f:?}"
            );

            // Negative 1: 16-byte `movups` with only 8-byte proven margin.
            let mut too_wide = prefix;
            too_wide.extend_from_slice(&[
                0x49, 0x39, 0xc8, // cmp r8, rcx
                0x4c, 0x0f, 0x43, 0xc0, // cmovae r8, rax        (r8 = DynConfined(8))
                0x42, 0x0f, 0x10, 0x04, 0x06, // movups xmm0, [rsi + r8] (16 bytes > 8!)
                0xc3, // ret
            ]);
            let f = check(&too_wide, &[], Entry::Guest(&kg), Frame::UNKNOWN);
            assert!(
                has(&f, "exceeds proven margin"),
                "over-wide DynamicVmCtx load was accepted: {f:?}"
            );

            // Negative 2: static constant offset bypasses runtime `mem_reserved` under DynamicVmCtx.
            let static_off = [
                0x48,
                0x8b,
                0x77,
                ke::OFF_MEM_BASE as u8, // mov rsi, [rdi + OFF_MEM_BASE]
                0x48,
                0x8b,
                0x46,
                0x10, // mov rax, [rsi + 0x10]
                0xc3, // ret
            ];
            let f = check(&static_off, &[], Entry::Guest(&kg), Frame::UNKNOWN);
            assert!(
                has(&f, "not confined by DynamicVmCtx"),
                "static window offset under DynamicVmCtx was accepted: {f:?}"
            );
        }

        /// `Abi::Kernel { dynamic_window: true }` with guaranteed `min_reserved` (#3285):
        /// - Admits `Bounded`/`Const` offsets strictly inside `[0, min_reserved)` and rejects any
        ///   offset reaching at or past `min_reserved` (never trusts static `guard_offset`).
        /// - Admits D74 `CheckedBases` (`cmp r8, mem_reserved; cmovae r8, mem_guard; lea base,
        ///   [mem_base + r8]; mov rax, [base + disp]`) with `disp + width <= trailing_guard` iff
        ///   `min_reserved >= page_size` is page-aligned, and rejects it when `min_reserved` is
        ///   sub-page or `0` (PIC).
        #[cfg(not(loom))]
        #[test]
        fn kernel_abi_dynamic_vmctx_min_reserved_and_checked_bases() {
            use crate::kernel_engine as ke;
            let page = crate::mem::page_size() as u64;
            let win_64k = Some(WindowLayout {
                mask: 0xffff,
                guard_offset: 0x1_0000,
                min_reserved: 0x1_0000,
                pages: 0,
            });
            let kg_64k = Guest {
                abi: Abi::Kernel {
                    dynamic_window: true,
                },
                window: win_64k,
                ..G
            };
            let kg_subpage = Guest {
                abi: Abi::Kernel {
                    dynamic_window: true,
                },
                window: Some(WindowLayout {
                    mask: 0xff,
                    guard_offset: page,
                    min_reserved: 256,
                    pages: 0,
                }),
                ..G
            };

            // Positive 1: elided static offset +0x10 inside 64 KiB `min_reserved`.
            let static_in = [
                0x48,
                0x8b,
                0x77,
                ke::OFF_MEM_BASE as u8, // mov rsi, [rdi + OFF_MEM_BASE]
                0x48,
                0x8b,
                0x46,
                0x10, // mov rax, [rsi + 0x10]
                0xc3, // ret
            ];
            let f = check(&static_in, &[], Entry::Guest(&kg_64k), Frame::UNKNOWN);
            assert!(f.is_empty(), "in-min_reserved access rejected: {f:?}");

            // Negative 1: static offset at +0x10000 (past 64 KiB `min_reserved`) must fail.
            let static_past = [
                0x48,
                0x8b,
                0x77,
                ke::OFF_MEM_BASE as u8, // mov rsi, [rdi + OFF_MEM_BASE]
                0x48,
                0x8b,
                0x86,
                0x00,
                0x00,
                0x01,
                0x00, // mov rax, [rsi + 0x10000]
                0xc3, // ret
            ];
            let f = check(&static_past, &[], Entry::Guest(&kg_64k), Frame::UNKNOWN);
            assert!(
                has(&f, "past guaranteed min_reserved"),
                "past-min_reserved access was accepted: {f:?}"
            );

            // Positive 2 / Negative 2: D74 CheckedBases against `MemReserved` with +0x40 disp.
            let page32 = (page as u32).to_le_bytes();
            let mut checked_base = Vec::new();
            checked_base.extend_from_slice(&[
                0x48,
                0x8b,
                0x77,
                ke::OFF_MEM_BASE as u8, // mov rsi, [rdi + OFF_MEM_BASE]
                0x48,
                0x8b,
                0x57,
                ke::OFF_MEM_RESERVED as u8, // mov rdx, [rdi + OFF_MEM_RESERVED]
                0xb8,
                page32[0],
                page32[1],
                page32[2],
                page32[3], // mov eax, page_size
                0x48,
                0x39,
                0xc2, // cmp rdx, rax
                0x48,
                0x0f,
                0x43,
                0xc2, // cmovae rax, rdx       (rax = MemGuard)
                0x49,
                0x39,
                0xd0, // cmp r8, rdx           (r8 vs MemReserved)
                0x4c,
                0x0f,
                0x43,
                0xc0, // cmovae r8, rax        (r8 = DynConfined)
                0x4a,
                0x8d,
                0x0c,
                0x06, // lea rcx, [rsi + r8]   (rcx = DynWinPtr)
                0x48,
                0x8b,
                0x41,
                0x40, // mov rax, [rcx + 0x40] (8-byte load at +0x40)
                0xc3, // ret
            ]);
            let f = check(&checked_base, &[], Entry::Guest(&kg_64k), Frame::UNKNOWN);
            assert!(
                f.is_empty(),
                "DynamicVmCtx CheckedBases with page-aligned min_reserved rejected: {f:?}"
            );
            let f_sub = check(
                &checked_base,
                &[],
                Entry::Guest(&kg_subpage),
                Frame::UNKNOWN,
            );
            assert!(
                has(&f_sub, "exceeds proven margin"),
                "DynamicVmCtx CheckedBases with sub-page min_reserved was accepted: {f_sub:?}"
            );

            // Positive 3 / Negative 3: direct `MemReserved` OOB guard without `umax` when
            // `min_reserved` guarantees a page-aligned reservation `>= page_size` (#3578).
            let direct_guard = [
                0x48,
                0x8b,
                0x77,
                ke::OFF_MEM_BASE as u8, // mov rsi, [rdi + OFF_MEM_BASE]
                0x48,
                0x8b,
                0x57,
                ke::OFF_MEM_RESERVED as u8, // mov rdx, [rdi + OFF_MEM_RESERVED]
                0x49,
                0x39,
                0xd0, // cmp r8, rdx           (r8 vs MemReserved)
                0x4c,
                0x0f,
                0x43,
                0xc2, // cmovae r8, rdx        (OOB -> MemReserved directly)
                0x4a,
                0x8d,
                0x0c,
                0x06, // lea rcx, [rsi + r8]   (rcx = DynWinPtr)
                0x48,
                0x8b,
                0x41,
                0x40, // mov rax, [rcx + 0x40]
                0xc3, // ret
            ];
            let f_direct_ok = check(&direct_guard, &[], Entry::Guest(&kg_64k), Frame::UNKNOWN);
            assert!(
                f_direct_ok.is_empty(),
                "direct MemReserved guard with page-aligned min_reserved rejected: {f_direct_ok:?}"
            );
            let f_direct_sub = check(
                &direct_guard,
                &[],
                Entry::Guest(&kg_subpage),
                Frame::UNKNOWN,
            );
            assert!(
                !f_direct_sub.is_empty(),
                "direct MemReserved guard with sub-page min_reserved was accepted!"
            );
            let kg_zero = Guest {
                window: Some(WindowLayout {
                    mask: 0xffff,
                    guard_offset: 0x1_0000,
                    min_reserved: 0,
                    pages: 0,
                }),
                ..kg_64k
            };
            let f_direct_zero = check(&direct_guard, &[], Entry::Guest(&kg_zero), Frame::UNKNOWN);
            assert!(
                !f_direct_zero.is_empty(),
                "direct MemReserved guard with min_reserved == 0 was accepted!"
            );
        }

        /// `Abi::Kernel` pre-guarded `stack_limit` (#3290): direct 64-bit `cmp rsp, [rdi + OFF_STACK_LIMIT]`
        /// satisfies I5 dominance under `Abi::Kernel` (both register and folded memory forms), while
        /// `Abi::Legacy` still requires subtracting `RED_ZONE` and 32-bit compares never qualify.
        #[cfg(not(loom))]
        #[test]
        fn kernel_abi_direct_stack_limit_cmp_i5() {
            use crate::kernel_engine as ke;
            let kg = Guest {
                abi: Abi::Kernel {
                    dynamic_window: true,
                },
                ..G
            };
            // `cmp rsp, [rdi + OFF_STACK_LIMIT]; jb trap; call guest; ret; trap: ret`
            let mem_cmp = [
                0x48,
                0x3b,
                0x67,
                ke::OFF_STACK_LIMIT as u8, // cmp rsp, [rdi + OFF_STACK_LIMIT]
                0x72,
                0x06, // jb +6 (trap)
                0xe8,
                0x00,
                0x00,
                0x00,
                0x00, // call rel32 (at +7)
                0xc3, // ret
                0xc3, // trap: ret
            ];
            let f = check(
                &mem_cmp,
                &[call_reloc(7)],
                Entry::Guest(&kg),
                Frame::UNKNOWN,
            );
            assert!(
                f.is_empty(),
                "Abi::Kernel folded cmp rsp, [rdi + OFF_STACK_LIMIT] rejected: {f:?}"
            );
            // 32-bit `cmp esp, [rdi + OFF_STACK_LIMIT]` must NOT satisfy I5.
            let cmp32 = [
                0x3b,
                0x67,
                ke::OFF_STACK_LIMIT as u8, // cmp esp, [rdi + OFF_STACK_LIMIT]
                0x72,
                0x06, // jb +6
                0xe8,
                0x00,
                0x00,
                0x00,
                0x00, // call rel32 (at +6)
                0xc3, // ret
                0xc3, // trap: ret
            ];
            let f32 = check(&cmp32, &[call_reloc(6)], Entry::Guest(&kg), Frame::UNKNOWN);
            assert!(
                has(&f32, "not dominated by the stack-overflow check"),
                "32-bit cmp esp satisfied I5: {f32:?}"
            );
        }

        /// `Abi::Kernel` `KernelVmCtx` field policy: allows reading/writing only the documented
        /// JIT-visible fields and rejects host-internal pointers (`runtime_ctx`, `trampolines`)
        /// and writes to read-only fields (`mem_base`, `mem_reserved`, `fn_table`).
        #[cfg(not(loom))]
        #[test]
        fn kernel_abi_vmctx_field_policy() {
            use crate::kernel_engine as ke;
            let kg = Guest {
                abi: Abi::Kernel {
                    dynamic_window: false,
                },
                ..G
            };
            let ok = [
                0x48,
                0x8b,
                0x47,
                ke::OFF_DOMAIN_POLL as u8, // mov rax, [rdi + OFF_DOMAIN_POLL]
                0x48,
                0x8b,
                0x47,
                ke::OFF_FUEL as u8, // mov rax, [rdi + OFF_FUEL]
                0x48,
                0x8b,
                0x47,
                ke::OFF_MEM_BASE as u8, // mov rax, [rdi + OFF_MEM_BASE]
                0x48,
                0x8b,
                0x47,
                ke::OFF_MEM_RESERVED as u8, // mov rax, [rdi + OFF_MEM_RESERVED]
                0x48,
                0x8b,
                0x47,
                ke::OFF_FN_TABLE as u8, // mov rax, [rdi + OFF_FN_TABLE]
                0x48,
                0x8b,
                0x47,
                ke::OFF_FN_TABLE_MASK as u8, // mov rax, [rdi + OFF_FN_TABLE_MASK]
                0x48,
                0x89,
                0x47,
                ke::OFF_TRAP_CODE as u8, // mov [rdi + OFF_TRAP_CODE], rax (AtomicI64, writable)
                0x48,
                0x8b,
                0x47,
                ke::OFF_CARRIER_TLS as u8, // mov rax, [rdi + OFF_CARRIER_TLS]
                0x48,
                0x8b,
                0x47,
                ke::OFF_STACK_LIMIT as u8, // mov rax, [rdi + OFF_STACK_LIMIT]
                0xc3,                      // ret
            ];
            let f = check(&ok, &[], Entry::Guest(&kg), Frame::UNKNOWN);
            assert!(
                f.is_empty(),
                "permitted KernelVmCtx accesses rejected: {f:?}"
            );

            // Host-internal fields must be rejected even on read.
            for (name, bytes) in [
                ("runtime_ctx (+16)", &[0x48, 0x8b, 0x47, 0x10, 0xc3][..]),
                ("setjmp_table (+104)", &[0x48, 0x8b, 0x47, 0x68, 0xc3][..]),
                ("trampolines (+120)", &[0x48, 0x8b, 0x47, 0x78, 0xc3][..]),
            ] {
                let f = check(bytes, &[], Entry::Guest(&kg), Frame::UNKNOWN);
                assert!(
                    has(&f, "is no field compiled code may access"),
                    "{name} read was accepted: {f:?}"
                );
            }

            // Read-only fields must be rejected on write.
            for (name, off) in [
                ("mem_base", ke::OFF_MEM_BASE as u8),
                ("mem_reserved", ke::OFF_MEM_RESERVED as u8),
                ("fn_table", ke::OFF_FN_TABLE as u8),
            ] {
                let bytes = [0x48, 0x89, 0x47, off, 0xc3];
                let f = check(&bytes, &[], Entry::Guest(&kg), Frame::UNKNOWN);
                assert!(
                    has(&f, "write to the read-only host field"),
                    "{name} write was accepted: {f:?}"
                );
            }
        }

        /// `Abi::Kernel` `#2680` single-load atomic `KernelFnRecord` indirect dispatch: accepts
        /// dynamic `OFF_FN_TABLE_MASK` + `[FnTableBase + idx*8]` -> `Record` -> `type_id` check
        /// -> `code_ptr` call; rejects missing `type_id` check, OOB static mask, fn-table write,
        /// record write, and using `FnTableIdx` as a guest-window offset.
        #[cfg(not(loom))]
        #[test]
        fn kernel_abi_fn_table_atomic_record_call() {
            use crate::kernel_engine as ke;
            const TYPE_HASH: u64 = 0x1122_3344_5566_7788;
            const CALL_CONTRACT: Contract = Contract {
                clobbers: SYSV_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::SysV,
                args: &[ArgTag::Vmctx],
                safepoint: false,
                ret: Ret::Unknown,
            };
            let types = [Some(CALL_CONTRACT)];
            let hashes = [TYPE_HASH];
            let kg = Guest {
                abi: Abi::Kernel {
                    dynamic_window: false,
                },
                window: G.window,
                table: 4,
                types: &types,
                own: &[],
                type_hashes: &hashes,
                got: None,
            };
            let h = TYPE_HASH.to_le_bytes();
            let ok = [
                // Stack-overflow check dominating the call:
                0x48,
                0x8b,
                0x57,
                ke::OFF_STACK_LIMIT as u8, // 0:  mov rdx, [rdi + OFF_STACK_LIMIT]
                0x48,
                0x8d,
                0x84,
                0x24,
                0x00,
                0xc0,
                0xff,
                0xff, // 4:  lea rax, [rsp - 0x4000]
                0x48,
                0x39,
                0xd0, // 12: cmp rax, rdx
                0x72,
                0x27, // 15: jb +39 (to offset 56 = ret)
                // #2680 atomic record-pointer fn-table lookup + type_id check + indirect call:
                0x48,
                0x8b,
                0x57,
                ke::OFF_FN_TABLE as u8, // 17: mov rdx, [rdi + OFF_FN_TABLE]
                0x4c,
                0x8b,
                0x4f,
                ke::OFF_FN_TABLE_MASK as u8, // 21: mov r9, [rdi + OFF_FN_TABLE_MASK]
                0x4c,
                0x21,
                0xc9, // 25: and rcx, r9           (FnTableIdx)
                0x48,
                0x8b,
                0x14,
                0xca, // 28: mov rdx, [rdx+rcx*8]  (Record(None))
                0x4c,
                0x8b,
                0x02, // 32: mov r8, [rdx]         (type_id at +0)
                0x48,
                0xb8,
                h[0],
                h[1],
                h[2],
                h[3],
                h[4],
                h[5],
                h[6],
                h[7], // 35: movabs rax, TYPE_HASH
                0x49,
                0x39,
                0xc0, // 45: cmp r8, rax
                0x75,
                0x06, // 48: jne +6 (to offset 56 = ret)
                0x48,
                0x8b,
                0x42,
                0x08, // 50: mov rax, [rdx + 8]    (code_ptr at +8)
                0xff,
                0xd0, // 54: call rax
                0xc3, // 56: ret
            ];
            let f = check(&ok, &[], Entry::Guest(&kg), Frame::UNKNOWN);
            assert!(
                f.is_empty(),
                "atomic record kernel call.dyn sequence rejected: {f:?}"
            );

            // Negative 1: bypassing the `jne` leaves `Record(None)` -> rejected.
            let mut unchecked = ok;
            unchecked[48] = 0x90;
            unchecked[49] = 0x90;
            let f = check(&unchecked, &[], Entry::Guest(&kg), Frame::UNKNOWN);
            assert!(
                has(&f, "indirect call to an unidentified callee"),
                "unchecked kernel call.dyn was accepted: {f:?}"
            );

            // Negative 2: static mask wider than `guest.table` (`and rcx, 7` => 8 > 4) -> rejected.
            let oob_mask = [
                0x48,
                0x8b,
                0x57,
                ke::OFF_FN_TABLE as u8, // mov rdx, [rdi + OFF_FN_TABLE]
                0x48,
                0x83,
                0xe1,
                0x07, // and rcx, 7 (Bounded(8) > table 4)
                0x48,
                0x8b,
                0x14,
                0xca, // mov rdx, [rdx + rcx*8]
                0xc3, // ret
            ];
            let f = check(&oob_mask, &[], Entry::Guest(&kg), Frame::UNKNOWN);
            assert!(
                has(&f, "past the table's"),
                "OOB kernel fn-table mask was accepted: {f:?}"
            );

            // Negative 3: writing to the fn table -> rejected.
            let write_tbl = [
                0x48,
                0x8b,
                0x57,
                ke::OFF_FN_TABLE as u8, // mov rdx, [rdi + OFF_FN_TABLE]
                0x4c,
                0x8b,
                0x4f,
                ke::OFF_FN_TABLE_MASK as u8, // mov r9, [rdi + OFF_FN_TABLE_MASK]
                0x4c,
                0x21,
                0xc9, // and rcx, r9
                0x48,
                0x89,
                0x04,
                0xca, // mov [rdx + rcx*8], rax
                0xc3, // ret
            ];
            let f = check(&write_tbl, &[], Entry::Guest(&kg), Frame::UNKNOWN);
            assert!(
                has(&f, "write to the fn table"),
                "kernel fn-table write was accepted: {f:?}"
            );

            // Negative 4: writing to an immutable KernelFnRecord -> rejected.
            let write_rec = [
                0x48,
                0x8b,
                0x57,
                ke::OFF_FN_TABLE as u8, // mov rdx, [rdi + OFF_FN_TABLE]
                0x4c,
                0x8b,
                0x4f,
                ke::OFF_FN_TABLE_MASK as u8, // mov r9, [rdi + OFF_FN_TABLE_MASK]
                0x4c,
                0x21,
                0xc9, // and rcx, r9
                0x48,
                0x8b,
                0x14,
                0xca, // mov rdx, [rdx + rcx*8]
                0x48,
                0x89,
                0x42,
                0x08, // mov [rdx + 8], rax
                0xc3, // ret
            ];
            let f = check(&write_rec, &[], Entry::Guest(&kg), Frame::UNKNOWN);
            assert!(
                has(&f, "write to a fn-table record"),
                "kernel fn-table record write was accepted: {f:?}"
            );

            // Negative 5: `FnTableIdx` cannot be abused as a guest-window offset (soundness).
            let win_abuse = [
                0x48,
                0x8b,
                0x57,
                ke::OFF_MEM_BASE as u8, // mov rdx, [rdi + OFF_MEM_BASE]
                0x4c,
                0x8b,
                0x4f,
                ke::OFF_FN_TABLE_MASK as u8, // mov r9, [rdi + OFF_FN_TABLE_MASK]
                0x4c,
                0x21,
                0xc9, // and rcx, r9 (FnTableIdx)
                0x48,
                0x8b,
                0x04,
                0x0a, // mov rax, [rdx + rcx]
                0xc3, // ret
            ];
            let f = check(&win_abuse, &[], Entry::Guest(&kg), Frame::UNKNOWN);
            assert!(
                has(&f, "not confined by the D63 sequence"),
                "FnTableIdx was accepted as a window offset: {f:?}"
            );
        }

        /// `Abi::Kernel` host thunk contracts (exemplified by `krt_cap_call(vmctx, buf, ...)`):
        /// accepts a caller-owned `StackSlot` buffer and entry `Vmctx`, rejects a forged buffer or
        /// forged `Vmctx`.
        #[cfg(not(loom))]
        #[test]
        fn kernel_abi_host_thunk_arg_contracts() {
            use crate::kernel_engine as ke;
            const CAP_CALL: Contract = Contract {
                clobbers: SYSV_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::SysV,
                args: &[
                    ArgTag::Vmctx,
                    ArgTag::StackSlot {
                        len: 128,
                        write: true,
                    },
                ],
                safepoint: false,
                ret: Ret::Unknown,
            };
            let kg = Guest {
                abi: Abi::Kernel {
                    dynamic_window: false,
                },
                ..G
            };
            let ok = [
                // Stack-overflow check:
                0x48,
                0x8b,
                0x57,
                ke::OFF_STACK_LIMIT as u8, // 0:  mov rdx, [rdi + OFF_STACK_LIMIT]
                0x48,
                0x8d,
                0x84,
                0x24,
                0x00,
                0xc0,
                0xff,
                0xff, // 4:  lea rax, [rsp - 0x4000]
                0x48,
                0x39,
                0xd0, // 12: cmp rax, rdx
                0x72,
                0x19, // 15: jb +25 (to offset 42 = ret)
                // Allocate 128-byte buffer (+8 alignment), pass rsi = rsp, call krt_cap_call:
                0x48,
                0x81,
                0xec,
                0x88,
                0x00,
                0x00,
                0x00, // 17: sub rsp, 0x88
                0x48,
                0x89,
                0xe6, // 24: mov rsi, rsp
                0x90,
                0x90,
                0x90, // 27: nop; nop; nop (slot for negative override)
                0xe8,
                0x00,
                0x00,
                0x00,
                0x00, // 30: call rel32 (reloc at 31)
                0x48,
                0x81,
                0xc4,
                0x88,
                0x00,
                0x00,
                0x00, // 35: add rsp, 0x88
                0xc3, // 42: ret
            ];
            let relocs = [Reloc {
                at: 31,
                kind: cranelift_codegen::binemit::Reloc::X86CallPCRel4,
                addend: -4,
                callee: Some(CAP_CALL),
            }];
            let f = check(&ok, &relocs, Entry::Guest(&kg), Frame::UNKNOWN);
            assert!(f.is_empty(), "valid krt_cap_call was rejected: {f:?}");

            // Negative 1: forged buffer pointer (`mov rsi, r8` overwrites `rsi`).
            let mut bad_buf = ok;
            bad_buf[27..30].copy_from_slice(&[0x4c, 0x89, 0xc6]); // mov rsi, r8
            let f = check(&bad_buf, &relocs, Entry::Guest(&kg), Frame::UNKNOWN);
            assert!(
                has(&f, "call argument 1"),
                "forged krt_cap_call buffer was accepted: {f:?}"
            );

            // Negative 2: forged vmctx (`mov rdi, r8` overwrites `rdi`).
            let mut bad_vmctx = ok;
            bad_vmctx[27..30].copy_from_slice(&[0x4c, 0x89, 0xc7]); // mov rdi, r8
            let f = check(&bad_vmctx, &relocs, Entry::Guest(&kg), Frame::UNKNOWN);
            assert!(
                has(&f, "call argument 0"),
                "forged krt_cap_call vmctx was accepted: {f:?}"
            );
        }

        /// Stage 4 (`#3192`) fail-closed PIC Global Offset Table (GOT) validator rules:
        /// accepts valid `GotLayout` header/call_syms reads, `Fact::Got` `vmctx.got` swap/restore,
        /// and indirect `CallSym`; rejects forged `vmctx.got` stores, writes into `LibraryGot`,
        /// OOB or unaligned GOT reads, GOT dereference when `guest.got == None`, calling a header
        /// or `callee_got` word, and unconfined dereference of a GOT-loaded data address.
        #[cfg(not(loom))]
        #[test]
        fn kernel_abi_pic_got_security_rules() {
            use crate::kernel_engine as ke;
            const CALL_CONTRACT: Contract = Contract {
                clobbers: SYSV_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::SysV,
                args: &[ArgTag::Vmctx],
                safepoint: false,
                ret: Ret::Unknown,
            };
            let types = [Some(CALL_CONTRACT)];
            let call_sigs = [0u32];
            let got_layout = crate::validate::GotLayout {
                total_bytes: 64, // 5 header words (40) + 1 data_sym (8) + 1 call_sym pair (16)
                call_start: 48,
                call_sigs: &call_sigs,
            };
            let pic_guest = Guest {
                abi: Abi::Kernel {
                    dynamic_window: true,
                },
                window: G.window,
                table: 4,
                types: &types,
                own: &[],
                type_hashes: &[0x1122_3344_5566_7788],
                got: Some(got_layout),
            };
            let non_pic_guest = Guest {
                got: None,
                ..pic_guest
            };

            // Positive control: save rbx/r12, stack check, load got -> rbx, load header [rbx+0],
            // load fn_ptr [rbx+48] & callee_got [rbx+56], swap [rdi+OFF_GOT]=callee_got, call
            // fn_ptr, restore [rdi+OFF_GOT]=rbx, pop r12/rbx, ret.
            let ok = [
                0x53, // push rbx
                0x41,
                0x54, // push r12
                // Save vmctx in r12 so we can restore vmctx.got after the call:
                0x49,
                0x89,
                0xfc, // mov r12, rdi
                // Stack-overflow check dominating the call:
                0x48,
                0x8b,
                0x57,
                ke::OFF_STACK_LIMIT as u8, // mov rdx, [rdi + OFF_STACK_LIMIT]
                0x48,
                0x8d,
                0x84,
                0x24,
                0x00,
                0xc0,
                0xff,
                0xff, // lea rax, [rsp - 0x4000]
                0x48,
                0x39,
                0xd0, // cmp rax, rdx
                0x73,
                0x02, // jae +2
                0x0f,
                0x0b, // ud2
                // Load GOT into callee-saved rbx:
                0x48,
                0x8b,
                0x5f,
                ke::OFF_GOT as u8, // mov rbx, [rdi + OFF_GOT]
                // Read header word (dbase) at [rbx + 0]:
                0x48,
                0x8b,
                0x03, // mov rax, [rbx]
                // Load call_syms[0] = (fn_ptr at +48, callee_got at +56):
                0x48,
                0x8b,
                0x4b,
                48, // mov rcx, [rbx + 48]  -> Fact::FnPtr(0)
                0x48,
                0x8b,
                0x53,
                56, // mov rdx, [rbx + 56]  -> Fact::Got
                // Swap vmctx.got = callee_got:
                0x48,
                0x89,
                0x57,
                ke::OFF_GOT as u8, // mov [rdi + OFF_GOT], rdx
                // CallSym indirect call (vmctx already in rdi):
                0xff,
                0xd1, // call rcx
                // Restore vmctx.got = saved_got (rbx) via saved vmctx (r12):
                0x49,
                0x89,
                0x5c,
                0x24,
                ke::OFF_GOT as u8, // mov [r12 + OFF_GOT], rbx
                0x41,
                0x5c, // pop r12
                0x5b, // pop rbx
                0xc3, // ret
            ];
            let f = check(&ok, &[], Entry::Guest(&pic_guest), Frame::UNKNOWN);
            assert!(f.is_empty(), "valid PIC GOT sequence was rejected: {f:?}");

            // Negative 1: forged `vmctx.got` store (`mov [rdi + OFF_GOT], rsi`, where rsi is Unknown).
            let forged_got_write = [
                0x48,
                0x89,
                0x77,
                ke::OFF_GOT as u8, // mov [rdi + OFF_GOT], rsi
                0xc3,
            ];
            let f = check(
                &forged_got_write,
                &[],
                Entry::Guest(&pic_guest),
                Frame::UNKNOWN,
            );
            assert!(
                !f.is_empty(),
                "forged non-Got write to vmctx.got was accepted!"
            );

            // Negative 2: writing into read-only `LibraryGot` (`mov [rax + 0], rsi`).
            let got_write = [
                0x48,
                0x8b,
                0x47,
                ke::OFF_GOT as u8, // mov rax, [rdi + OFF_GOT]
                0x48,
                0x89,
                0x30, // mov [rax], rsi
                0xc3,
            ];
            let f = check(&got_write, &[], Entry::Guest(&pic_guest), Frame::UNKNOWN);
            assert!(!f.is_empty(), "write into LibraryGot was accepted!");

            // Negative 3: OOB `LibraryGot` read (`[rax + 64]` when `total_bytes = 64`).
            let got_oob = [
                0x48,
                0x8b,
                0x47,
                ke::OFF_GOT as u8, // mov rax, [rdi + OFF_GOT]
                0x48,
                0x8b,
                0x48,
                64, // mov rcx, [rax + 64]
                0xc3,
            ];
            let f = check(&got_oob, &[], Entry::Guest(&pic_guest), Frame::UNKNOWN);
            assert!(!f.is_empty(), "OOB LibraryGot read was accepted!");

            // Negative 4: unaligned `LibraryGot` read (`[rax + 4]`).
            let got_unaligned = [
                0x48,
                0x8b,
                0x47,
                ke::OFF_GOT as u8, // mov rax, [rdi + OFF_GOT]
                0x48,
                0x8b,
                0x48,
                4, // mov rcx, [rax + 4]
                0xc3,
            ];
            let f = check(
                &got_unaligned,
                &[],
                Entry::Guest(&pic_guest),
                Frame::UNKNOWN,
            );
            assert!(!f.is_empty(), "unaligned LibraryGot read was accepted!");

            // Negative 5: dereferencing `Fact::Got` in a non-PIC guest (`got: None`).
            let got_in_non_pic = [
                0x48,
                0x8b,
                0x47,
                ke::OFF_GOT as u8, // mov rax, [rdi + OFF_GOT]
                0x48,
                0x8b,
                0x08, // mov rcx, [rax]
                0xc3,
            ];
            let f = check(
                &got_in_non_pic,
                &[],
                Entry::Guest(&non_pic_guest),
                Frame::UNKNOWN,
            );
            assert!(
                !f.is_empty(),
                "LibraryGot dereference in non-PIC guest was accepted!"
            );

            // Negative 6: calling a header word (`[rbx + 0]`, yields Fact::Unknown, NOT FnPtr).
            let mut call_header = ok;
            // Replace `mov rcx, [rbx + 48]` disp byte `48` with `0`.
            let pos = call_header
                .windows(4)
                .position(|w| w == [0x48, 0x8b, 0x4b, 48])
                .unwrap();
            call_header[pos + 3] = 0;
            let f = check(&call_header, &[], Entry::Guest(&pic_guest), Frame::UNKNOWN);
            assert!(!f.is_empty(), "calling a GOT header word was accepted!");

            // Negative 7: calling `callee_got` (`[rbx + 56]`, yields Fact::Got, NOT FnPtr).
            let mut call_got_ptr = ok;
            call_got_ptr[pos + 3] = 56;
            let f = check(&call_got_ptr, &[], Entry::Guest(&pic_guest), Frame::UNKNOWN);
            assert!(
                !f.is_empty(),
                "calling a GOT callee_got pointer was accepted!"
            );

            // Negative 8: dereferencing GOT-loaded `data_base` directly as a host pointer (no D63).
            let unconfined_dbase = [
                0x48,
                0x8b,
                0x47,
                ke::OFF_GOT as u8, // mov rax, [rdi + OFF_GOT]
                0x48,
                0x8b,
                0x08, // mov rcx, [rax]   -> Fact::Unknown
                0x48,
                0x8b,
                0x01, // mov rax, [rcx]   -> UNCONFINED!
                0xc3,
            ];
            let f = check(
                &unconfined_dbase,
                &[],
                Entry::Guest(&pic_guest),
                Frame::UNKNOWN,
            );
            assert!(
                !f.is_empty(),
                "unconfined dereference of GOT data_base was accepted!"
            );
        }

        /// `#3392`: validating a function with thousands of conditional-branch blocks and call
        /// relocations (as emitted by per-safepoint `TRAP_FREEZE` capture stubs) must scale
        /// linearly rather than $O(B^2 \cdot R)$, and must handle unsorted input relocations.
        #[test]
        fn many_blocks_and_relocs_validate_linearly_3392() {
            use cranelift_codegen::binemit::Reloc as R;
            const N: usize = 2_500;
            // Each step is:
            //   je +7        (0x74, 0x07) -> skips `call rel32; jmp next`
            //   call rel32   (0xe8, 0,0,0,0) with relocation at pos + 3
            //   jmp +0       (0xeb, 0x00) -> falls to next step
            // Total 9 bytes per step, followed by `ret` (0xc3).
            let mut bytes = Vec::with_capacity(N * 9 + 1);
            let mut relocs = Vec::with_capacity(N);
            let callee = Some(Contract {
                clobbers: SYSV_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::SysV,
                args: &[],
                safepoint: true,
                ret: Ret::Unknown,
            });
            for i in 0..N {
                let base = i * 9;
                bytes.extend_from_slice(&[0x74, 0x07, 0xe8, 0, 0, 0, 0, 0xeb, 0x00]);
                relocs.push(Reloc {
                    at: (base + 3) as u32,
                    kind: R::X86CallPCRel4,
                    addend: -4,
                    callee,
                });
            }
            bytes.push(0xc3);
            // Reverse relocs to also exercise x86::check's sort path.
            relocs.reverse();
            let t0 = std::time::Instant::now();
            let f = check(&bytes, &relocs, Entry::Guest(&G), Frame::UNKNOWN);
            let elapsed = t0.elapsed();
            assert!(f.is_empty(), "unexpected findings: {f:?}");
            assert!(
                elapsed.as_secs() < 5,
                "validate::x86 took {elapsed:?} for {N} blocks + relocs (expected << 5s)"
            );
        }

        /// `#3399`: cold slow-path blocks placed at high byte offsets that rejoin earlier hot
        /// blocks must converge cleanly via reverse-postorder traversal instead of exhausting the
        /// worklist budget on repeated byte-order re-propagations.
        #[test]
        fn propose_converges_with_high_offset_cold_rejoins_3399() {
            // Build N hot blocks (`mov rax, rdi; test r8d, r8d; je cold_i; <next>`) followed by
            // `ret`, followed by N cold blocks (`xor eax, eax; jmp hot_{i+1}`) at the end of the
            // function. Every cold block lowers `rax` from MemBase to Unknown at its rejoin, so a
            // byte-order worklist re-propagates the suffix O(N^2) times and runs out of budget,
            // whereas RPO converges in a single pass.
            const N: usize = 80;
            const HOT_SZ: usize = 12; // 3 (mov rax,rdi) + 3 (test r8d,r8d) + 6 (je rel32)
            const RET_AT: usize = N * HOT_SZ;
            const COLD_BASE: usize = RET_AT + 1;
            const COLD_SZ: usize = 7; // 2 (xor eax,eax) + 5 (jmp rel32)
            let mut bytes = Vec::with_capacity(COLD_BASE + N * COLD_SZ);
            for i in 0..N {
                let next_ip = (i + 1) * HOT_SZ;
                let cold_at = COLD_BASE + i * COLD_SZ;
                let rel = (cold_at as isize - next_ip as isize) as i32;
                bytes.extend_from_slice(&[0x48, 0x89, 0xf8]); // mov rax, rdi
                bytes.extend_from_slice(&[0x45, 0x85, 0xc0]); // test r8d, r8d
                bytes.extend_from_slice(&[0x0f, 0x84]); // je rel32
                bytes.extend_from_slice(&rel.to_le_bytes());
            }
            bytes.push(0xc3); // ret
            for i in 0..N {
                let rejoin_at = if i + 1 < N { (i + 1) * HOT_SZ } else { RET_AT };
                let cold_end = COLD_BASE + (i + 1) * COLD_SZ;
                let rel = (rejoin_at as isize - cold_end as isize) as i32;
                bytes.extend_from_slice(&[0x31, 0xc0]); // xor eax, eax
                bytes.push(0xe9); // jmp rel32
                bytes.extend_from_slice(&rel.to_le_bytes());
            }
            let f = check(&bytes, &[], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                f.is_empty(),
                "high-offset cold-block rejoins failed validation: {f:?}"
            );
        }

        /// `#3400`: a loop whose body has `K` branches each modifying a distinct stack spill slot
        /// and jumping back to the loop header must converge in O(1) passes via the two-pass RPO
        /// bitset worklist, rather than immediately re-popping the header after each individual
        /// branch (`O(K^2)` re-propagation cascade that previously exhausted `propose`'s budget).
        #[test]
        fn propose_converges_linearly_on_multi_case_loop_spills_3400() {
            const K: usize = 96;
            const FRAME: i32 = (K as i32) * 8; // 768 bytes, well within RED_ZONE
            let mut bytes = Vec::new();
            // Prologue: `sub rsp, FRAME`, initialize every slot `[rsp + 8*i]` with `0` (Const(0)).
            bytes.extend_from_slice(&[0x48, 0x81, 0xec]); // sub rsp, imm32
            bytes.extend_from_slice(&FRAME.to_le_bytes());
            bytes.extend_from_slice(&[0x31, 0xc0]); // xor eax, eax (Const(0))
            for i in 0..K {
                let disp = (i as i32) * 8;
                // mov [rsp + disp32], rax
                bytes.extend_from_slice(&[0x48, 0x89, 0x84, 0x24]);
                bytes.extend_from_slice(&disp.to_le_bytes());
            }
            // Loop header: chain of K conditional branches `test r8d, r8d; je case_i`, followed by
            // epilogue `add rsp, FRAME; ret`.
            let header_at = bytes.len();
            let mut je_patch_offs = Vec::with_capacity(K);
            for _ in 0..K {
                bytes.extend_from_slice(&[0x45, 0x85, 0xc0]); // test r8d, r8d
                bytes.extend_from_slice(&[0x0f, 0x84, 0, 0, 0, 0]); // je rel32 (patched below)
                je_patch_offs.push(bytes.len());
            }
            // Epilogue.
            bytes.extend_from_slice(&[0x48, 0x81, 0xc4]); // add rsp, imm32
            bytes.extend_from_slice(&FRAME.to_le_bytes());
            bytes.push(0xc3); // ret

            // K cases: case `i` writes `r9` (`Unknown`) to `[rsp + 8*i]` and jumps back to header.
            for (i, &patch_end) in je_patch_offs.iter().enumerate() {
                let case_at = bytes.len();
                let rel_je = (case_at as isize - patch_end as isize) as i32;
                bytes[patch_end - 4..patch_end].copy_from_slice(&rel_je.to_le_bytes());

                let disp = (i as i32) * 8;
                // mov [rsp + disp32], r9
                bytes.extend_from_slice(&[0x4c, 0x89, 0x8c, 0x24]);
                bytes.extend_from_slice(&disp.to_le_bytes());
                // jmp header_at
                bytes.push(0xe9);
                let back_end = bytes.len() + 4;
                let rel_back = (header_at as isize - back_end as isize) as i32;
                bytes.extend_from_slice(&rel_back.to_le_bytes());
            }

            let f = check(&bytes, &[], Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                f.is_empty(),
                "multi-case loop updating {K} distinct spill slots failed to converge: {f:?}"
            );
        }

        #[test]
        fn compact_eff_and_sorted_slots_invariants_3438() {
            // `Eff` stays compact (<= 16 bytes) so `Decoded` stays cache-friendly across large CFGs.
            assert!(
                std::mem::size_of::<Eff>() <= 16,
                "Eff grew to {} bytes",
                std::mem::size_of::<Eff>()
            );

            // `State::slots` stays strictly sorted across inserts, in-place overwrites, overlaps,
            // and `clobber`, and `slot_get` matches linear scan.
            let mut s = State::top();
            s.slot_write_8(-32, Fact::MemBase);
            s.slot_write_8(-8, Fact::Vmctx);
            s.slot_write_8(-16, Fact::StackLimit);
            assert!(s.slots.windows(2).all(|w| w[0].off < w[1].off));
            assert_eq!(s.slot_get(-32), Fact::MemBase);
            assert_eq!(s.slot_get(-16), Fact::StackLimit);
            assert_eq!(s.slot_get(-8), Fact::Vmctx);
            assert_eq!(s.slot_get(-24), Fact::Unknown);

            // In-place aligned overwrite updates fact without duplicating or disturbing sort order.
            s.slot_write_8(-16, Fact::Const(42));
            assert_eq!(s.slots.len(), 3);
            assert_eq!(s.slot_get(-16), Fact::Const(42));
            assert!(s.slots.windows(2).all(|w| w[0].off < w[1].off));

            // Overlapping unaligned write removes both covered 8-byte slots and inserts cleanly.
            s.slot_write_8(-12, Fact::Got);
            assert_eq!(s.slot_get(-16), Fact::Unknown);
            assert_eq!(s.slot_get(-8), Fact::Unknown);
            assert_eq!(s.slot_get(-12), Fact::Got);
            assert_eq!(s.slot_get(-32), Fact::MemBase);
            assert!(s.slots.windows(2).all(|w| w[0].off < w[1].off));

            // Writing `Fact::Unknown` removes the slot without inserting a tombstone.
            s.slot_write_8(-12, Fact::Unknown);
            assert_eq!(s.slots.len(), 1);
            assert_eq!(s.slot_get(-12), Fact::Unknown);
            assert_eq!(s.slot_get(-32), Fact::MemBase);

            // `copy_from` produces an exact replica while preserving sorted order.
            let mut copy = State::top();
            copy.slot_write_8(-64, Fact::FnTableBase);
            copy.copy_from(&s);
            assert!(copy == s);
        }

        /// #2820: Win64 (`WindowsFastcall`) host calls pass arguments 0..3 in `rcx, rdx, r8, r9`,
        /// arguments `>= 4` at `[rsp + 32 + (i - 4) * 8]` above a 32-byte home/shadow space,
        /// preserve `rdi`/`rsi`, and may clobber `[rsp, rsp + 32)` + outgoing stack arg slots.
        #[test]
        fn win64_call_checks_rcx_rdx_r8_r9_shadow_space_and_preserves_rdi_rsi() {
            const WIN64_5ARG: Contract = Contract {
                clobbers: super::super::WIN64_CLOBBERS,
                pops: Some(0),
                abi: CallAbi::Win64,
                args: &[
                    ArgTag::Vmctx,
                    ArgTag::StackSlot {
                        len: 16,
                        write: true,
                    },
                    ArgTag::Any,
                    ArgTag::Any,
                    ArgTag::StackSlot {
                        len: 8,
                        write: true,
                    },
                ],
                safepoint: false,
                ret: Ret::Unknown,
            };

            let build_fn =
                |alloc: u8, put_vmctx_in_rcx: bool, forge_arg4: bool, read_shadow_spill: bool| {
                    // Frame: sub rsp, alloc
                    // [rsp + 0..32)  = Win64 shadow space
                    // [rsp + 32..40) = arg 4 (status ptr)
                    // [rsp + 40..48) = status buffer (8 bytes)
                    // [rsp + 48..64) = write buffer (16 bytes)
                    // [rsp + 64..72) = spill of vmctx (must survive Win64 call)
                    let mut body = vec![0x48, 0x83, 0xec, alloc]; // sub rsp, alloc
                                                                  // Spill vmctx at [rsp + 64] (when alloc >= 72) and also inside shadow space [rsp + 8]
                    if alloc >= 72 {
                        body.extend([0x48, 0x89, 0x54, 0x24, 64]); // mov [rsp+64], rdx (vmctx in Legacy ABI)
                    }
                    if read_shadow_spill && alloc >= 32 {
                        body.extend([0x48, 0x89, 0x54, 0x24, 8]); // mov [rsp+8], rdx (inside shadow space!)
                    }
                    // Arg 0 (rcx) = vmctx (rdx in Legacy ABI) or forged (r11, Unknown)
                    if put_vmctx_in_rcx {
                        body.extend([0x48, 0x89, 0xd1]); // mov rcx, rdx
                    } else {
                        body.extend([0x4c, 0x89, 0xd9]); // mov rcx, r11 (forged Unknown)
                    }
                    // Arg 1 (rdx) = lea rdx, [rsp + 48] (16-byte write buffer)
                    body.extend([0x48, 0x8d, 0x54, 0x24, 48]);
                    // Arg 4 ([rsp + 32]) = lea r10, [rsp + 40] (or forged r11); mov [rsp + 32], ...
                    // (Use scratch r10 rather than arg-2 r8 so arg 2, tagged Any, stays non-Stack.)
                    if forge_arg4 {
                        body.extend([0x4c, 0x89, 0x5c, 0x24, 32]); // mov [rsp+32], r11 (forged Unknown)
                    } else {
                        body.extend([0x4c, 0x8d, 0x54, 0x24, 40]); // lea r10, [rsp+40]
                        body.extend([0x4c, 0x89, 0x54, 0x24, 32]); // mov [rsp+32], r10
                    }
                    let call_at = CHECK_LEN + body.len();
                    body.extend([0xe8, 0, 0, 0, 0]); // call rel32
                                                     // After Win64 call, rdi (MemBase) and rsi (FnTableBase) must STILL be live!
                                                     // Load from [rdi + 0] (0-offset window access, valid since rdi == MemBase and G has window).
                    body.extend([0x48, 0x8b, 0x07]); // mov rax, [rdi]
                                                     // Reload vmctx from either [rsp + 8] (clobbered shadow space) or [rsp + 64] (preserved spill)
                                                     // and read vmctx field 0 to prove whether the spill survived.
                    if read_shadow_spill {
                        body.extend([0x48, 0x8b, 0x4c, 0x24, 8]); // mov rcx, [rsp+8]
                        body.extend([0x48, 0x8b, 0x01]); // mov rax, [rcx]
                    } else if alloc >= 72 {
                        body.extend([0x48, 0x8b, 0x4c, 0x24, 64]); // mov rcx, [rsp+64]
                        body.extend([0x48, 0x8b, 0x01]); // mov rax, [rcx]
                    }
                    body.extend([0x48, 0x83, 0xc4, alloc]); // add rsp, alloc
                    body.push(0xc3); // ret
                    let bytes = checked(&body);
                    let reloc = Reloc {
                        at: (call_at + 1) as u32,
                        kind: R::X86CallPCRel4,
                        addend: -4,
                        callee: Some(WIN64_5ARG),
                    };
                    (bytes, [reloc])
                };

            // 1. Valid 5-arg Win64 call: rdi preserved across call, spill at [rsp+64] preserved.
            let (ok_bytes, ok_relocs) = build_fn(72, true, false, false);
            let f = check(&ok_bytes, &ok_relocs, Entry::Guest(&G), Frame::UNKNOWN);
            assert!(f.is_empty(), "valid Win64 5-arg call rejected: {f:?}");

            // 2. Forged arg 0 (vmctx not in rcx, even though rdi still held MemBase / rdx had vmctx before).
            let (bad_rcx, relocs) = build_fn(72, false, false, false);
            let f = check(&bad_rcx, &relocs, Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                has(&f, "call argument 0 is Unknown, not Vmctx"),
                "forged Win64 rcx was accepted: {f:?}"
            );

            // 3. Forged arg 4 at [rsp + 32].
            let (bad_arg4, relocs) = build_fn(72, true, true, false);
            let f = check(&bad_arg4, &relocs, Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                has(&f, "call argument 4 is Unknown, not StackSlot"),
                "forged Win64 stack arg 4 was accepted: {f:?}"
            );

            // 4. Spill placed inside Win64 32-byte shadow space [rsp, rsp+32) is clobbered by call.
            let (shadow_spill, relocs) = build_fn(72, true, false, true);
            let f = check(&shadow_spill, &relocs, Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                has(&f, "unrecognized provenance"),
                "spill inside Win64 shadow space survived call: {f:?}"
            );

            // 5. Missing 32-byte shadow space (alloc = 16 -> rsp = -16 > -32) is rejected.
            let (no_shadow, relocs) = build_fn(16, true, false, false);
            let f = check(&no_shadow, &relocs, Entry::Guest(&G), Frame::UNKNOWN);
            assert!(
                has(&f, "Win64 call without 32-byte shadow space"),
                "Win64 call without shadow space was accepted: {f:?}"
            );
        }

        /// #2820: Cross-compile real Cranelift CLIF targeting `x86_64-pc-windows-msvc` on any
        /// x86-64 host and validate (a) a `CallConv::Tail` guest function calling a 5-argument
        /// `CallConv::WindowsFastcall` host thunk (`krt_fiber_resume` shape) with live `vmctx`
        /// across the call, (b) a `CallConv::WindowsFastcall` `Entry::Host` trampoline saving
        /// Win64 callee-saved XMM registers, and (c) a `CallConv::PreserveAll` trampoline calling
        /// a `CallConv::WindowsFastcall` C helper.
        #[test]
        fn cranelift_win64_cross_compiled_guest_and_trampoline_validate_clean() {
            use cranelift_codegen::ir::{
                types, AbiParam, ExtFuncData, ExternalName, InstBuilder, MemFlags, Signature,
                StackSlotData, StackSlotKind, UserExternalName,
            };
            use cranelift_codegen::isa::CallConv;
            use cranelift_codegen::settings::{self, Configurable};
            use cranelift_codegen::Context;
            use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};

            let mut flag_builder = settings::builder();
            flag_builder.set("opt_level", "speed").unwrap();
            flag_builder.set("enable_probestack", "false").unwrap();
            let isa = cranelift_codegen::isa::lookup_by_name("x86_64-pc-windows-msvc")
                .expect("x86_64-pc-windows-msvc ISA available on x86-64 host")
                .finish(settings::Flags::new(flag_builder))
                .expect("finish win64 isa");

            // Host thunk signature: krt_fiber_resume(vmctx, handle, val, has_val, status_out) -> i32
            let mut resume_sig = Signature::new(CallConv::WindowsFastcall);
            for ty in [types::I64, types::I64, types::I64, types::I32, types::I64] {
                resume_sig.params.push(AbiParam::new(ty));
            }
            resume_sig.returns.push(AbiParam::new(types::I32));
            let mut resume_contract = super::super::contract(&resume_sig).expect("win64 contract");
            assert_eq!(resume_contract.abi, CallAbi::Win64);
            assert_eq!(resume_contract.clobbers, super::super::WIN64_CLOBBERS);
            resume_contract.args = &[
                ArgTag::Vmctx,
                ArgTag::Any,
                ArgTag::Any,
                ArgTag::Any,
                ArgTag::StackSlot {
                    len: 8,
                    write: true,
                },
            ];

            // (a) Tail-CC guest function (Abi::Kernel: rdi = vmctx) calling Win64 krt_fiber_resume,
            // then reading OFF_TRAP_CODE from vmctx (which stays live in rdi across the Win64 call!).
            let mut ctx = Context::new();
            ctx.func.signature = Signature::new(CallConv::Tail);
            ctx.func.signature.params.push(AbiParam::new(types::I64)); // vmctx
            ctx.func.signature.params.push(AbiParam::new(types::I64)); // handle
            ctx.func.signature.returns.push(AbiParam::new(types::I64));
            let mut fb_ctx = FunctionBuilderContext::new();
            {
                let mut fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
                let entry_blk = fb.create_block();
                let ok_blk = fb.create_block();
                let ovf_blk = fb.create_block();
                fb.append_block_params_for_function_params(entry_blk);
                fb.switch_to_block(entry_blk);
                let vmctx = fb.block_params(entry_blk)[0];
                let handle = fb.block_params(entry_blk)[1];

                // Prologue stack-overflow check (I5): sp - RED_ZONE < [vmctx + OFF_STACK_LIMIT]
                let limit = fb.ins().load(
                    types::I64,
                    MemFlags::trusted(),
                    vmctx,
                    crate::kernel_engine::OFF_STACK_LIMIT,
                );
                let sp = fb.ins().get_stack_pointer(types::I64);
                let margin = fb
                    .ins()
                    .iadd_imm(sp, -(crate::stack_check::RED_ZONE as i64));
                let oob = fb.ins().icmp(
                    cranelift_codegen::ir::condcodes::IntCC::UnsignedLessThan,
                    margin,
                    limit,
                );
                fb.ins().brif(oob, ovf_blk, &[], ok_blk, &[]);

                fb.switch_to_block(ovf_blk);
                fb.ins()
                    .trap(cranelift_codegen::ir::TrapCode::STACK_OVERFLOW);

                fb.switch_to_block(ok_blk);
                let slot = fb.create_sized_stack_slot(StackSlotData::new(
                    StackSlotKind::ExplicitSlot,
                    8,
                    3,
                ));
                let status_ptr = fb.ins().stack_addr(types::I64, slot, 0);
                let sig_ref = fb.import_signature(resume_sig.clone());
                let name = fb.func.declare_imported_user_function(UserExternalName {
                    namespace: 0,
                    index: 1,
                });
                let callee = fb.import_function(ExtFuncData {
                    name: ExternalName::user(name),
                    signature: sig_ref,
                    colocated: false,
                    patchable: false,
                });
                let zero64 = fb.ins().iconst(types::I64, 0);
                let zero32 = fb.ins().iconst(types::I32, 0);
                let call = fb
                    .ins()
                    .call(callee, &[vmctx, handle, zero64, zero32, status_ptr]);
                let rc = fb.inst_results(call)[0];
                let rc64 = fb.ins().sextend(types::I64, rc);
                // Read status and vmctx.trap_code after the Win64 call.
                let st = fb.ins().stack_load(types::I64, slot, 0);
                let tc = fb.ins().load(
                    types::I64,
                    MemFlags::trusted(),
                    vmctx,
                    crate::kernel_engine::OFF_TRAP_CODE,
                );
                let sum = fb.ins().iadd(rc64, st);
                let out = fb.ins().iadd(sum, tc);
                fb.ins().return_(&[out]);
                fb.seal_all_blocks();
                fb.finalize();
            }

            let mut ctrl = cranelift_codegen::control::ControlPlane::default();
            ctx.compile(&*isa, &mut ctrl).expect("compile win64 guest");
            let code = ctx.take_compiled_code().expect("compiled code");
            let relocs: Vec<Reloc> = code
                .buffer
                .relocs()
                .iter()
                .map(|r| Reloc {
                    at: r.offset,
                    kind: r.kind,
                    addend: r.addend,
                    callee: Some(resume_contract),
                })
                .collect();
            let guest = Guest {
                abi: Abi::Kernel {
                    dynamic_window: false,
                },
                window: None,
                table: 0,
                types: &[],
                own: &[],
                type_hashes: &[],
                got: None,
            };
            let findings = check(
                code.code_buffer(),
                &relocs,
                Entry::Guest(&guest),
                Frame {
                    stack_args: Some(0),
                    sret_results: None,
                },
            );
            assert!(
                findings.is_empty(),
                "real Cranelift Win64 guest function rejected: {findings:?}"
            );

            // (b) Win64 Entry::Host trampoline touching an XMM register across a Tail-CC call
            // (forces Cranelift to emit Win64 xmm6..15 save/restore instructions).
            let mut tctx = Context::new();
            tctx.func.signature = Signature::new(CallConv::WindowsFastcall);
            tctx.func.signature.params.push(AbiParam::new(types::I64));
            tctx.func.signature.params.push(AbiParam::new(types::F64));
            tctx.func.signature.returns.push(AbiParam::new(types::F64));
            {
                let mut fb = FunctionBuilder::new(&mut tctx.func, &mut fb_ctx);
                let blk = fb.create_block();
                fb.append_block_params_for_function_params(blk);
                fb.switch_to_block(blk);
                let p0 = fb.block_params(blk)[0];
                let f0 = fb.block_params(blk)[1];
                let mut gsig = Signature::new(CallConv::Tail);
                gsig.params.push(AbiParam::new(types::I64));
                gsig.returns.push(AbiParam::new(types::F64));
                let sig_ref = fb.import_signature(gsig);
                let name = fb.func.declare_imported_user_function(UserExternalName {
                    namespace: 0,
                    index: 2,
                });
                let callee = fb.import_function(ExtFuncData {
                    name: ExternalName::user(name),
                    signature: sig_ref,
                    colocated: false,
                    patchable: false,
                });
                let call = fb.ins().call(callee, &[p0]);
                let r = fb.inst_results(call)[0];
                let sum = fb.ins().fadd(f0, r);
                fb.ins().return_(&[sum]);
                fb.seal_all_blocks();
                fb.finalize();
            }
            tctx.compile(&*isa, &mut ctrl)
                .expect("compile win64 host trampoline");
            let tcode = tctx.take_compiled_code().expect("trampoline code");
            let trelocs: Vec<Reloc> = tcode
                .buffer
                .relocs()
                .iter()
                .map(|r| Reloc {
                    at: r.offset,
                    kind: r.kind,
                    addend: r.addend,
                    callee: Some(TAIL0),
                })
                .collect();
            let tfindings = check(tcode.code_buffer(), &trelocs, Entry::Host, Frame::UNKNOWN);
            assert!(
                tfindings.is_empty(),
                "real Cranelift Win64 Entry::Host trampoline rejected: {tfindings:?}"
            );

            // (c) PreserveAll trampoline forwarding to a WindowsFastcall C helper (Entry::Host).
            let mut pctx = Context::new();
            pctx.func.signature = Signature::new(CallConv::PreserveAll);
            pctx.func.signature.params.push(AbiParam::new(types::I64));
            {
                let mut fb = FunctionBuilder::new(&mut pctx.func, &mut fb_ctx);
                let blk = fb.create_block();
                fb.append_block_params_for_function_params(blk);
                fb.switch_to_block(blk);
                let vmctx = fb.block_params(blk)[0];
                let mut csig = Signature::new(CallConv::WindowsFastcall);
                csig.params.push(AbiParam::new(types::I64));
                let sig_ref = fb.import_signature(csig);
                let name = fb.func.declare_imported_user_function(UserExternalName {
                    namespace: 0,
                    index: 3,
                });
                let callee = fb.import_function(ExtFuncData {
                    name: ExternalName::user(name),
                    signature: sig_ref,
                    colocated: false,
                    patchable: false,
                });
                fb.ins().call(callee, &[vmctx]);
                fb.ins().return_(&[]);
                fb.seal_all_blocks();
                fb.finalize();
            }
            pctx.compile(&*isa, &mut ctrl)
                .expect("compile win64 preserve_all trampoline");
            let pcode = pctx.take_compiled_code().expect("preserve_all code");
            let prelocs: Vec<Reloc> = pcode
                .buffer
                .relocs()
                .iter()
                .map(|r| Reloc {
                    at: r.offset,
                    kind: r.kind,
                    addend: r.addend,
                    callee: Some(Contract {
                        clobbers: super::super::WIN64_CLOBBERS,
                        pops: Some(0),
                        abi: CallAbi::Win64,
                        args: &[ArgTag::Vmctx],
                        safepoint: true,
                        ret: Ret::Unknown,
                    }),
                })
                .collect();
            let pfindings = check(pcode.code_buffer(), &prelocs, Entry::Host, Frame::UNKNOWN);
            assert!(
                pfindings.is_empty(),
                "real Cranelift Win64 PreserveAll trampoline rejected: {pfindings:?}"
            );
        }

        /// #2831 — multi-byte NOP (`0F 1F /0`, e.g. `nopw [rax + rax*1]`) never dereferences its
        /// ModRM operand, so unknown registers in the addressing mode must not be flagged as a
        /// memory write, while non-`/0` `0F 1F` encodings stay rejected by default-deny.
        #[test]
        fn multibyte_nop_does_not_access_memory() {
            // `66 0F 1F 44 00 00` = `nopw [rax + rax*1 + 0]`, followed by `ret` (`C3`).
            // `rax` is `Fact::Unknown` at Guest entry, so treating this as a memory access flags it.
            let code = [0x66u8, 0x0F, 0x1F, 0x44, 0x00, 0x00, 0xC3];
            let d = decode(&code, 0);
            assert_eq!(d.len, 6);
            assert_eq!(d.eff, Eff::Nop);
            assert!(d.keeps_flags);
            let guest = Guest {
                abi: Abi::Legacy,
                window: None,
                table: 0,
                types: &[],
                own: &[],
                type_hashes: &[],
                got: None,
            };
            let findings = check(&code, &[], Entry::Guest(&guest), Frame::UNKNOWN);
            assert!(
                findings.is_empty(),
                "multi-byte NOP must not reach access policy: {findings:?}"
            );
            // Non-`/0` (`0F 1F /1` = ModRM 0x08) is not a Cranelift NOP and stays rejected.
            let bad = decode(&[0x0F, 0x1F, 0x08, 0xC3], 0);
            assert!(
                matches!(bad.kind, Kind::Forbidden(_)),
                "non-/0 0F 1F must be rejected, got {bad:?}"
            );
        }

        /// #3475 — proof-carrying witness codec round-trips every serializable `Fact` / `CopyOf`
        /// variant, rejects every truncated/malformed/out-of-order byte sequence, and `verify_rpo`
        /// rejects a forged witness on unsafe code fail-closed (never admitting unconfined memory).
        #[test]
        fn pcc_witness_round_trips_and_rejects_malformed_or_forged() {
            let mut s1 = State::top();
            s1.checked = true;
            s1.regs[0] = Fact::MemBase;
            s1.regs[1] = Fact::FnTableBase;
            s1.regs[2] = Fact::Vmctx;
            s1.regs[3] = Fact::StackLimit;
            s1.regs[4] = Fact::Stack(Some(-0x28));
            s1.regs[5] = Fact::Const(-42);
            s1.regs[6] = Fact::Confined {
                bound: 4096,
                guard: 65536,
            };
            s1.regs[7] = Fact::Bounded(1 << 20);
            s1.regs[8] = Fact::RipRel(128);
            s1.regs[9] = Fact::TableEntry { at: 64, n: 8 };
            s1.regs[10] = Fact::TableTarget { at: 64, n: 8 };
            s1.regs[11] = Fact::Record(Some(3));
            s1.regs[12] = Fact::FnPtr(5);
            s1.regs[13] = Fact::Cell(Cell::KernelFuel);
            s1.regs[14] = Fact::DynConfined {
                margin: 8,
                bound: Some(1024),
            };
            s1.regs[15] = Fact::Got;
            s1.slots = vec![
                Slot {
                    off: -32,
                    fact: Fact::DynWinPtr(16),
                },
                Slot {
                    off: -24,
                    fact: Fact::MemReserved,
                },
                Slot {
                    off: -16,
                    fact: Fact::Saved(12),
                },
                Slot {
                    off: -8,
                    fact: Fact::LowByte(128),
                },
                Slot {
                    off: 0,
                    fact: Fact::RetAddr,
                },
            ];
            s1.set_copy(1, Some(CopyOf::Slot(-16, 4)));
            s1.set_copy(2, Some(CopyOf::Reg(1, -8)));
            s1.set_copy(
                3,
                Some(CopyOf::Lin {
                    base: Some(Atom::Reg(1)),
                    index: Atom::Slot(-8),
                    scale: 4,
                    disp: 12,
                }),
            );
            s1.slot_copies = vec![(-8, -16, 4)];
            s1.slot_lin = vec![(
                -24,
                CopyOf::Lin {
                    base: None,
                    index: Atom::Slot(-16),
                    scale: 8,
                    disp: 0,
                },
            )];
            let mut s2 = State::top();
            s2.regs[0] = Fact::Stack(None);
            s2.regs[1] = Fact::Record(None);
            s2.regs[2] = Fact::PageTable;
            s2.regs[3] = Fact::WinPtr(128);
            s2.regs[4] = Fact::PagePtr(64);
            s2.regs[5] = Fact::Low32(256);
            s2.regs[6] = Fact::ReturnArea(4);
            s2.regs[7] = Fact::JmpBuf;
            s2.regs[8] = Fact::MemGuard;
            s2.regs[9] = Fact::DynLimit(7);
            s2.regs[10] = Fact::DynConfined {
                margin: 4,
                bound: None,
            };
            s2.regs[11] = Fact::FnTableMask;
            s2.regs[12] = Fact::FnTableIdx;
            s2.regs[13] = Fact::FnTableOff;
            s2.regs[14] = Fact::FnTableSlot;

            let mut s3 = s1.clone();
            s3.regs[0] = Fact::Unknown; // same slots as s1 -> reuse_prev_slots
            let mut s4 = s3.clone();
            s4.slots.pop(); // same regs as s3 -> reuse_prev_regs
            let states = vec![
                Some(s1.clone()),
                Some(s1),
                Some(s3),
                Some(s4),
                None,
                Some(s2),
            ];
            let reentry = vec![Slot {
                off: 0,
                fact: Fact::RetAddr,
            }];
            let enc = encode_witness(&states, &reentry);
            assert!(!enc.is_empty());

            let mut dec_store = WitnessStore::default();
            let mut dec_reentry = Vec::new();
            assert!(decode_witness(
                &enc,
                states.len(),
                true,
                &mut dec_store,
                &mut dec_reentry
            ));
            assert_eq!(dec_store.len(), states.len());
            for (i, expected) in states.iter().enumerate() {
                assert!(dec_store.get(i) == expected.as_ref());
            }
            assert!(dec_reentry == reentry);

            // SAME_AS_PREV / reuse_* on the first state (no prior Some) must fail closed.
            for bad_first in [2u8, 1 | 32, 1 | 64] {
                let raw = [WITNESS_VERSION, 1, 0, bad_first];
                assert!(
                    !decode_witness(&raw, 1, false, &mut dec_store, &mut dec_reentry),
                    "first-state reuse tag 0x{bad_first:x} must be rejected"
                );
            }

            // Disallowing reentry rejects non-empty reentry witness.
            assert!(!decode_witness(
                &enc,
                states.len(),
                false,
                &mut dec_store,
                &mut dec_reentry
            ));
            // Wrong block count rejected.
            assert!(!decode_witness(
                &enc,
                states.len() + 1,
                true,
                &mut dec_store,
                &mut dec_reentry
            ));
            // Every truncated prefix and trailing byte rejected.
            for n in 0..enc.len() {
                assert!(
                    !decode_witness(
                        &enc[..n],
                        states.len(),
                        true,
                        &mut dec_store,
                        &mut dec_reentry
                    ),
                    "truncated witness at {n} bytes must fail"
                );
            }
            let mut trailing = enc.clone();
            trailing.push(0);
            assert!(!decode_witness(
                &trailing,
                states.len(),
                true,
                &mut dec_store,
                &mut dec_reentry
            ));
            // Wrong version rejected.
            let mut bad_ver = enc.clone();
            bad_ver[0] = WITNESS_VERSION + 1;
            assert!(!decode_witness(
                &bad_ver,
                states.len(),
                true,
                &mut dec_store,
                &mut dec_reentry
            ));
            // Unsorted slots rejected (must preserve strictly-sorted invariant).
            let mut unsorted = State::top();
            unsorted.slots = vec![
                Slot {
                    off: 0,
                    fact: Fact::RetAddr,
                },
                Slot {
                    off: -8,
                    fact: Fact::Saved(3),
                },
            ];
            let bad_slots = encode_witness(&[Some(unsorted)], &[]);
            assert!(!decode_witness(
                &bad_slots,
                1,
                false,
                &mut dec_store,
                &mut dec_reentry
            ));

            // Fail-closed check directly on `verify_rpo`: a diamond join where path A leaves
            // `r8` unconfined (`Unknown`), followed by `mov rax, [rdi + r8]`. Forging a witness
            // claiming `r8 = Bounded(8)` at the join MUST be rejected by `verify_rpo`!
            let bytes = [
                0x85, 0xc0, // test eax, eax
                0x74, 0x05, // je +5 (join at +9)
                0x49, 0x31, 0xc0, // xor r8, r8 (bounded on path B)
                0xeb, 0x00, // jmp +0 (join at +9)
                // join (+9): unconfined on path A!
                0x4a, 0x8b, 0x04, 0x07, // mov rax, [rdi + r8*1]
                0xc3, // ret
            ];
            let ctx = Ctx {
                bytes: &bytes,
                relocs: &[],
                guest: G,
                frame: Frame::UNKNOWN,
                reentry: None,
            };
            let mut fs = Vec::new();
            let cfg = Cfg::build(ctx, &mut fs);
            assert!(fs.is_empty(), "{fs:?}");
            let mut rpo = RpoInfo::default();
            rpo.build(&cfg);
            assert_eq!(
                rpo.witness_blocks.len(),
                1,
                "join block is the sole witness"
            );

            let mut forged = State::entry(Frame::UNKNOWN);
            forged.regs[8] = Fact::Bounded(8);
            let forged_bytes = encode_witness(&[Some(forged)], &[]);
            assert!(decode_witness(
                &forged_bytes,
                rpo.witness_blocks.len(),
                false,
                &mut dec_store,
                &mut dec_reentry
            ));
            let mut v_findings = Vec::new();
            let mut single_idx = Vec::new();
            let mut state_pool = StatePool::default();
            let mut cur_state = State::top();
            let mut witness_has_ties = Vec::new();
            let mut tscratch = TransferScratch::default();
            verify_rpo(
                &cfg,
                &rpo,
                &dec_store,
                &dec_reentry,
                ctx,
                &mut v_findings,
                &mut single_idx,
                &mut state_pool,
                &mut cur_state,
                &mut witness_has_ties,
                &mut tscratch,
            );
            assert!(
                has(&v_findings, "does not hold on the edge"),
                "forged witness at join must fail inductiveness check: {v_findings:?}"
            );
            // And `check_with_options` with the forged witness MUST also reject the unsafe code.
            let mut cscratch = CheckScratch::default();
            let (full_findings, out_w) = check_with_options(
                &bytes,
                &[],
                Entry::Guest(&G),
                Frame::UNKNOWN,
                Some(&forged_bytes),
                true,
                &mut cscratch,
            );
            assert!(!full_findings.is_empty());
            assert!(out_w.is_empty(), "rejected code must never emit a witness");
        }
    }
}
