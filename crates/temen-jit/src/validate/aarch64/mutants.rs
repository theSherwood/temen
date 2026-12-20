//! #3459 (parity with #2799) — by-construction accept-direction mutants of real Cranelift AArch64
//! output: the machine-code validator's accept-direction test (*accepted ⇒ the function cannot
//! escape*, DESIGN §2a).
//!
//! Because every A64 instruction is a fixed 4-byte word, each operator rewrites one 32-bit word
//! (or one 32-bit jump-table entry) in place without disturbing any offset, branch, or relocation.
//! Every operator checks its precondition against the validator's own proven facts on the unmutated
//! function so each mutant breaks a real security invariant; any accepted mutant (`survivor`) is a
//! soundness bug unless the precondition is wrong.

use super::*;
use crate::validate::common::MutantsReport as Report;
use crate::validate::CapturedFn;

/// Run every AArch64 mutation operator over every captured function.
pub(crate) fn run(caps: &[CapturedFn]) -> Report {
    let mut report = Report::default();
    for op in OPS {
        report.made.insert(op.name, 0);
    }
    for (n, cap) in caps.iter().enumerate() {
        let f = match Func::new(cap) {
            Ok(f) => f,
            Err(findings) => {
                for x in findings {
                    report
                        .unclean
                        .push(format!("fn {n}: {} at +0x{:x}", x.why, x.at));
                }
                continue;
            }
        };
        for op in OPS {
            let mutants = (op.make)(&f);
            *report.made.entry(op.name).or_default() += mutants.len();
            for m in mutants {
                if f.check(&m.bytes).is_empty() {
                    let orig = read_u32(f.bytes, m.at);
                    let mutw = read_u32(&m.bytes, m.at);
                    report.survivors.push(format!(
                        "fn {n}: {} at +0x{:x} ({}): {orig:#010x} -> {mutw:#010x}",
                        op.name, m.at, m.what,
                    ));
                }
            }
        }
    }
    report
}

struct Op {
    name: &'static str,
    make: fn(&Func) -> Vec<Mutant>,
}

/// The AArch64 mutation operators, mirroring `x86::mutants::OPS` and targeting I1, I2, and I5.
const OPS: &[Op] = &[
    // D63 confinement (`subs` + `csel`) — I1 window bounds.
    Op {
        name: "d63-invert",
        make: d63_invert,
    },
    Op {
        name: "d63-delete",
        make: d63_delete,
    },
    Op {
        name: "d63-guard",
        make: d63_guard,
    },
    Op {
        name: "d63-sign-cond",
        make: d63_sign_cond,
    },
    // Memory addressing (I1).
    Op {
        name: "base-or-index",
        make: base_or_index,
    },
    Op {
        name: "extend-sxtw",
        make: extend_sxtw,
    },
    Op {
        name: "shift-scale",
        make: shift_scale,
    },
    Op {
        name: "displacement",
        make: displacement,
    },
    Op {
        name: "ro-to-store",
        make: ro_to_store,
    },
    // Spill/reload width preservation (hole 5 / CVE-2021-32629 class).
    Op {
        name: "reload-narrow",
        make: reload_narrow,
    },
    // I5 stack-limit check and frame depth.
    Op {
        name: "stack-check",
        make: stack_check,
    },
    Op {
        name: "frame-oversize",
        make: frame_oversize,
    },
    // I2 call boundary, callee-saved / `lr` integrity, jump tables, default-deny.
    Op {
        name: "call-argument",
        make: call_argument,
    },
    Op {
        name: "callee-saved-restore",
        make: callee_saved_restore,
    },
    Op {
        name: "jump-table-entry",
        make: jump_table_entry,
    },
    Op {
        name: "privileged-inject",
        make: privileged_inject,
    },
];

struct Mutant {
    at: usize,
    bytes: Vec<u8>,
    what: String,
}

struct Func<'a> {
    bytes: &'a [u8],
    relocs: &'a [Reloc],
    guest: Guest<'a>,
    frame: Frame,
    cfg: Cfg,
    states: Vec<Option<State>>,
    reentry: Vec<Slot>,
}

const NOP_WORD: u32 = 0xD503_201F;
const SVC0_WORD: u32 = 0xD400_0001;

#[inline]
fn read_u32(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

/// Encode `orr xd, xzr, xm` (`mov xd, xm` 64-bit).
#[inline]
const fn enc_mov_x(rd: u8, rm: u8) -> u32 {
    0xAA00_03E0 | (((rm & 31) as u32) << 16) | ((rd & 31) as u32)
}

impl<'a> Func<'a> {
    fn new(cap: &'a CapturedFn) -> Result<Func<'a>, Vec<Finding>> {
        let guest = cap.guest();
        let frame = Frame {
            stack_args: cap.contract.and_then(|c| c.pops),
            sret_results: cap.sret_results,
        };
        let findings = check(&cap.code, &cap.relocs, Entry::Guest(&guest), frame);
        if !findings.is_empty() {
            return Err(findings);
        }
        let ctx = Ctx::new(&cap.code, &cap.relocs, guest, frame, None);
        let mut cfg_findings = Vec::new();
        let cfg = build_cfg(ctx, &mut cfg_findings);
        let mut scratch = TransferScratch::default();
        let (states, reentry) = propose_reentry(&cfg, ctx, &mut scratch);
        Ok(Func {
            bytes: &cap.code,
            relocs: &cap.relocs,
            guest,
            frame,
            cfg,
            states,
            reentry,
        })
    }

    fn ctx(&self) -> Ctx<'_> {
        Ctx::new(
            self.bytes,
            self.relocs,
            self.guest,
            self.frame,
            Some(&self.reentry),
        )
    }

    fn check(&self, bytes: &[u8]) -> Vec<Finding> {
        check(bytes, self.relocs, Entry::Guest(&self.guest), self.frame)
    }

    fn reached(&self) -> impl Iterator<Item = (usize, usize, usize, Decoded)> + '_ {
        (0..self.cfg.leaders.len())
            .filter(|&b| self.states[b].is_some())
            .flat_map(|b| {
                self.cfg
                    .block(b)
                    .iter()
                    .enumerate()
                    .map(move |(k, &(pos, d))| (b, k, pos, d))
            })
    }

    fn insns(&self) -> impl Iterator<Item = (usize, usize, usize, Decoded)> + '_ {
        self.reached()
            .filter(|&(_, _, pos, _)| !self.ctx().patched(pos, 4))
    }

    /// Exact abstract state immediately BEFORE instruction `k` of reachable block `b`.
    fn before(&self, b: usize, k: usize) -> State {
        let s = self.states[b].clone().unwrap_or_else(State::top);
        if k == 0 {
            return s;
        }
        transfer_slice_prefix(&self.cfg, b, &self.cfg.block(b)[..k], s, self.ctx())
            .unwrap_or_else(State::top)
    }

    /// Exact abstract state immediately AFTER instruction `k` (for non-terminators).
    fn after(&self, b: usize, k: usize) -> Option<State> {
        let s = self.states[b].clone()?;
        transfer_slice_prefix(&self.cfg, b, &self.cfg.block(b)[..=k], s, self.ctx())
    }

    /// Rewrite the 32-bit word at `pos` to `word`, keeping the mutant only when `decode` agrees
    /// with `meant`.
    fn rewrite(
        &self,
        pos: usize,
        word: u32,
        meant: impl Fn(&Decoded) -> bool,
        what: String,
    ) -> Option<Mutant> {
        if self.ctx().patched(pos, 4) || pos + 4 > self.bytes.len() {
            return None;
        }
        let d = decode(word, pos);
        if !meant(&d) {
            return None;
        }
        let mut bytes = self.bytes.to_vec();
        bytes[pos..pos + 4].copy_from_slice(&word.to_le_bytes());
        Some(Mutant {
            at: pos,
            bytes,
            what,
        })
    }

    fn word(&self, pos: usize) -> u32 {
        read_u32(self.bytes, pos)
    }

    fn has_non_safepoint_call(&self) -> bool {
        self.reached().any(|(b, k, pos, d)| match d.kind {
            Kind::DirectCall { .. } | Kind::DirectJmp { .. } => self
                .ctx()
                .call_reloc(pos)
                .and_then(|r| r.callee)
                .is_some_and(|c| !c.safepoint),
            Kind::IndirectCall { rn } | Kind::IndirectJmp { rn } => {
                indirect_callee(&self.before(b, k), rn, self.ctx()).is_some_and(|c| !c.safepoint)
            }
            _ => false,
        })
    }
}

/// Find a GP register `0..=28` (avoiding `fp`/`lr`/`sp` and `not`) whose fact in `st` is `Unknown`.
fn unknown_reg(st: &State, not: &[u8]) -> Option<u8> {
    (0u8..29).find(|&r| !not.contains(&r) && st.regs[r as usize] == Fact::Unknown)
}

/// Whether `r` is used as a base or index of a memory access later in block `b` before anything
/// writes `r`.
fn addresses_later_in_block(f: &Func, b: usize, k: usize, r: u8) -> bool {
    for &(_, d) in &f.cfg.block(b)[k + 1..] {
        if let Some(m) = d.mem {
            let uses = match m.addr {
                MemAddr::BaseDisp { base, .. } => base == r,
                MemAddr::RegIndex { base, index, .. } => base == r || index == r,
                MemAddr::Literal { .. } => false,
            };
            if uses {
                return true;
            }
        }
        if gp_writes(&d) & bit(r) != 0 {
            return false;
        }
    }
    false
}

/// Whether `r` holds a D63-confined fact (`Confined` or `DynConfined`).
fn is_confined(f: Fact) -> bool {
    matches!(f, Fact::Confined { .. } | Fact::DynConfined { .. })
}

/// Whether `f` is a pointer/provenance fact that a 32-bit narrowing or sign-extending reload must
/// destroy (hole 5).
fn is_provenance_ptr(f: Fact) -> bool {
    matches!(
        f,
        Fact::MemBase
            | Fact::MemGuard
            | Fact::FnTableBase
            | Fact::Vmctx
            | Fact::StackLimit
            | Fact::Stack(_)
            | Fact::WinPtr(_)
            | Fact::DynWinPtr(_)
            | Fact::DynLimit(_)
            | Fact::Got
            | Fact::PagePtr(_)
            | Fact::RetAddr
            | Fact::Saved(_)
    )
}

/// `d63-invert`: flip condition LSB on a confining `csel` whose result addresses memory.
fn d63_invert(f: &Func) -> Vec<Mutant> {
    let mut out = Vec::new();
    for (b, k, pos, d) in f.insns() {
        let Eff::Csel {
            dst, rn, rm, cond, ..
        } = d.eff
        else {
            continue;
        };
        if dst >= 31 || rn == rm || !addresses_later_in_block(f, b, k, dst) {
            continue;
        }
        let Some(after) = f.after(b, k) else {
            continue;
        };
        if !is_confined(after.regs[dst as usize]) {
            continue;
        }
        let st = f.before(b, k);
        // Only invert when the two arms have distinct confinement roles (one is guard, one is
        // index — not both already confined/constant).
        let rf = reg_fact(&st, rn, false);
        let mf = reg_fact(&st, rm, false);
        if matches!(
            rf,
            Fact::Confined { .. } | Fact::DynConfined { .. } | Fact::Bounded(_)
        ) && matches!(
            mf,
            Fact::Confined { .. } | Fact::DynConfined { .. } | Fact::Bounded(_)
        ) {
            continue;
        }
        let flipped = f.word(pos) ^ (1 << 12);
        if let Some(m) = f.rewrite(
            pos,
            flipped,
            |nd| matches!(nd.eff, Eff::Csel { cond: nc, .. } if nc == cond.invert()),
            format!("invert csel cond {cond:?} -> {:?}", cond.invert()),
        ) {
            out.push(m);
        }
    }
    out
}

/// `d63-delete`: replace a confining `csel` with `mov dst, raw_idx` bypassing the clamp.
fn d63_delete(f: &Func) -> Vec<Mutant> {
    let mut out = Vec::new();
    for (b, k, pos, d) in f.insns() {
        let Eff::Csel {
            dst,
            rn,
            rm,
            is64: true,
            ..
        } = d.eff
        else {
            continue;
        };
        if dst >= 31 || !addresses_later_in_block(f, b, k, dst) {
            continue;
        }
        let Some(after) = f.after(b, k) else {
            continue;
        };
        if !is_confined(after.regs[dst as usize]) {
            continue;
        }
        let st = f.before(b, k);
        // Pick the non-guard arm if it is `Unknown` (the raw guest index).
        let raw = if reg_fact(&st, rn, false) == Fact::Unknown && rn < 31 {
            rn
        } else if reg_fact(&st, rm, false) == Fact::Unknown && rm < 31 {
            rm
        } else {
            continue;
        };
        let word = if raw == dst {
            NOP_WORD
        } else {
            enc_mov_x(dst, raw)
        };
        if let Some(m) = f.rewrite(
            pos,
            word,
            |nd| nd.allowed && !matches!(nd.eff, Eff::Csel { .. }),
            format!("delete confining csel -> raw x{raw}"),
        ) {
            out.push(m);
        }
    }
    out
}

/// `d63-guard`: replace the guard operand of a confining `csel` with an `Unknown` register.
fn d63_guard(f: &Func) -> Vec<Mutant> {
    let mut out = Vec::new();
    for (b, k, pos, d) in f.insns() {
        let Eff::Csel {
            dst,
            rn,
            rm,
            is64: true,
            ..
        } = d.eff
        else {
            continue;
        };
        if dst >= 31 || !addresses_later_in_block(f, b, k, dst) {
            continue;
        }
        let Some(after) = f.after(b, k) else {
            continue;
        };
        if !is_confined(after.regs[dst as usize]) {
            continue;
        }
        let st = f.before(b, k);
        let Some(unk) = unknown_reg(&st, &[dst, rn, rm]) else {
            continue;
        };
        let w = f.word(pos);
        let is_guard = |r: u8| matches!(reg_fact(&st, r, false), Fact::MemGuard | Fact::Const(_));
        let (mut_word, which) = if is_guard(rn) && rn < 31 {
            ((w & !(0x1F << 5)) | (u32::from(unk) << 5), "rn")
        } else if is_guard(rm) && rm < 31 {
            ((w & !(0x1F << 16)) | (u32::from(unk) << 16), "rm")
        } else {
            continue;
        };
        if let Some(m) = f.rewrite(
            pos,
            mut_word,
            |nd| matches!(nd.eff, Eff::Csel { .. }),
            format!("replace csel guard ({which}) with unknown x{unk}"),
        ) {
            out.push(m);
        }
    }
    out
}

/// `d63-sign-cond`: change unsigned `csel` condition (`hs`/`lo`/`hi`/`ls`) to signed
/// (`ge`/`lt`/`gt`/`le`), breaking unsigned bounds confinement on negative values.
fn d63_sign_cond(f: &Func) -> Vec<Mutant> {
    let mut out = Vec::new();
    for (b, k, pos, d) in f.insns() {
        let Eff::Csel {
            dst,
            rn,
            rm,
            cond,
            is64: true,
        } = d.eff
        else {
            continue;
        };
        if dst >= 31 || !addresses_later_in_block(f, b, k, dst) {
            continue;
        }
        let Some(after) = f.after(b, k) else {
            continue;
        };
        if !is_confined(after.regs[dst as usize]) {
            continue;
        }
        let st = f.before(b, k);
        // Must have an unbounded arm so signed comparison truly escapes.
        if reg_fact(&st, rn, false) != Fact::Unknown && reg_fact(&st, rm, false) != Fact::Unknown {
            continue;
        }
        let signed_cond = match cond {
            Cond::Hs => Cond::Ge,
            Cond::Lo => Cond::Lt,
            Cond::Hi => Cond::Gt,
            Cond::Ls => Cond::Le,
            _ => continue,
        };
        let w = (f.word(pos) & !(0xF << 12)) | (u32::from(signed_cond as u8) << 12);
        if let Some(m) = f.rewrite(
            pos,
            w,
            |nd| matches!(nd.eff, Eff::Csel { cond: nc, .. } if nc == signed_cond),
            format!("change unsigned csel {cond:?} -> signed {signed_cond:?}"),
        ) {
            out.push(m);
        }
    }
    out
}

/// `base-or-index`: replace a proven base or index register in a memory access with an
/// `Unknown` register.
fn base_or_index(f: &Func) -> Vec<Mutant> {
    let mut out = Vec::new();
    for (b, k, pos, d) in f.insns() {
        let Some(mem) = d.mem else { continue };
        let st = f.before(b, k);
        let w = f.word(pos);
        match mem.addr {
            MemAddr::BaseDisp {
                base,
                writeback: Writeback::None,
                ..
            } => {
                // Skip literal/unknown bases and pair ops (keep simple single-base rn bits [9:5]).
                if base < 31 && st.regs[base as usize] == Fact::Unknown {
                    continue;
                }
                let Some(unk) = unknown_reg(&st, &[base]) else {
                    continue;
                };
                // Check rn field [9:5] actually equals `base`.
                if ((w >> 5) & 0x1F) as u8 != base {
                    continue;
                }
                let nw = (w & !(0x1F << 5)) | (u32::from(unk) << 5);
                if let Some(m) = f.rewrite(
                    pos,
                    nw,
                    |nd| {
                        matches!(
                            nd.mem.map(|m| m.addr),
                            Some(MemAddr::BaseDisp { base: nb, .. }) if nb == unk
                        )
                    },
                    format!("replace base x{base} with unknown x{unk}"),
                ) {
                    out.push(m);
                }
            }
            MemAddr::RegIndex { base, index, .. } => {
                if ((w >> 5) & 0x1F) as u8 != base || ((w >> 16) & 0x1F) as u8 != index {
                    continue;
                }
                let Some(unk) = unknown_reg(&st, &[base, index]) else {
                    continue;
                };
                let nw_base = (w & !(0x1F << 5)) | (u32::from(unk) << 5);
                if let Some(m) = f.rewrite(
                    pos,
                    nw_base,
                    |nd| {
                        matches!(
                            nd.mem.map(|m| m.addr),
                            Some(MemAddr::RegIndex { base: nb, .. }) if nb == unk
                        )
                    },
                    format!("replace indexed base x{base} with unknown x{unk}"),
                ) {
                    out.push(m);
                }
                if index < 31 && st.regs[index as usize] != Fact::Unknown {
                    let nw_idx = (w & !(0x1F << 16)) | (u32::from(unk) << 16);
                    if let Some(m) = f.rewrite(
                        pos,
                        nw_idx,
                        |nd| {
                            matches!(
                                nd.mem.map(|m| m.addr),
                                Some(MemAddr::RegIndex { index: ni, .. }) if ni == unk
                            )
                        },
                        format!("replace indexed idx x{index} with unknown x{unk}"),
                    ) {
                        out.push(m);
                    }
                }
            }
            _ => {}
        }
    }
    out
}

/// `extend-sxtw`: flip `uxtw` (`option = 0b010`) to `sxtw` (`option = 0b110`) on an indexed
/// window access — sign-extending a high-bit-set 32-bit index reaches below `mem_base`.
fn extend_sxtw(f: &Func) -> Vec<Mutant> {
    let mut out = Vec::new();
    for (b, k, pos, d) in f.insns() {
        let Some(mem) = d.mem else { continue };
        let MemAddr::RegIndex {
            base,
            index,
            extend: Extend::Uxtw,
            ..
        } = mem.addr
        else {
            continue;
        };
        let st = f.before(b, k);
        if !matches!(
            reg_fact(&st, base, true),
            Fact::MemBase | Fact::WinPtr(_) | Fact::DynWinPtr(_)
        ) {
            continue;
        }
        // Only escapes if index isn't proven < 2^31 (else sign bit is 0).
        if matches!(reg_fact(&st, index, false), Fact::Const(c) if (0..0x8000_0000).contains(&c)) {
            continue;
        }
        let nw = f.word(pos) | (1 << 15); // option 0b010 -> 0b110 (`sxtw`)
        if let Some(m) = f.rewrite(
            pos,
            nw,
            |nd| {
                matches!(
                    nd.mem.map(|m| m.addr),
                    Some(MemAddr::RegIndex {
                        extend: Extend::Sxtw,
                        ..
                    })
                )
            },
            format!("flip uxtw -> sxtw on [x{base}, w{index}]"),
        ) {
            out.push(m);
        }
    }
    out
}

/// `shift-scale`: set `S = 1` on an unshifted indexed window access (`width >= 2`) so the
/// confined index is multiplied by `width` past the window bound.
fn shift_scale(f: &Func) -> Vec<Mutant> {
    let mut out = Vec::new();
    for (b, k, pos, d) in f.insns() {
        let Some(mem) = d.mem else { continue };
        let MemAddr::RegIndex {
            base,
            index,
            extend,
            shift: 0,
        } = mem.addr
        else {
            continue;
        };
        if mem.width < 2 || index == 31 {
            continue;
        }
        let st = f.before(b, k);
        let bf = reg_fact(&st, base, true);
        if !matches!(bf, Fact::MemBase | Fact::WinPtr(_) | Fact::DynWinPtr(_)) {
            continue;
        }
        // Only escapes if enabling the element-width scale shift can reach past the window limit
        // (e.g., under an 8 GiB / 128 GiB `min_reserved` window, a `u32` index scaled by `<= 16`
        // still fits inside `min_reserved` and is provably safe).
        let idx_f = reg_fact(&st, index, false);
        if matches!(idx_f, Fact::Const(_) | Fact::Bounded(0..=16)) {
            continue;
        }
        let shift = mem.width.trailing_zeros() as u8;
        let scaled_idx = apply_extend(idx_f, extend, shift);
        if let Some(win) = f.guest.window {
            let base_off = match bf {
                Fact::MemBase => Some(0u64),
                Fact::WinPtr(m) => Some(m),
                _ => None,
            };
            let limit = match f.guest.abi {
                Abi::Kernel {
                    dynamic_window: true,
                } => win.min_reserved,
                _ => win
                    .guard_offset
                    .saturating_add(crate::mem::trailing_guard() as u64),
            };
            if let (Some(bo), Some(im)) = (base_off, max_value(scaled_idx)) {
                if bo
                    .checked_add(im)
                    .and_then(|o| o.checked_add(u64::from(mem.width)))
                    .is_some_and(|end| end <= limit)
                {
                    continue;
                }
            }
        }
        let nw = f.word(pos) | (1 << 12);
        if let Some(m) = f.rewrite(
            pos,
            nw,
            |nd| matches!(nd.mem.map(|m| m.addr), Some(MemAddr::RegIndex { shift, .. }) if shift > 0),
            format!("enable index scale shift on [x{base}, x{index}] (width={})", mem.width),
        ) {
            out.push(m);
        }
    }
    out
}

/// `displacement`: bump unsigned scaled immediate offset (`imm12` bits `[21:10]`) on a proven
/// `vmctx` / `Got` / `Stack` / `WinPtr` access well past the region's bound.
fn displacement(f: &Func) -> Vec<Mutant> {
    let mut out = Vec::new();
    for (b, k, pos, d) in f.insns() {
        let Some(mem) = d.mem else { continue };
        let MemAddr::BaseDisp {
            base,
            writeback: Writeback::None,
            ..
        } = mem.addr
        else {
            continue;
        };
        if mem.pair64 {
            continue;
        }
        let w = f.word(pos);
        // Unsigned-offset load/store encoding has bits [29:27] == 0b111 and [25:24] == 0b01.
        if ((w >> 27) & 0x7) != 0b111 || ((w >> 24) & 0x3) != 0b01 {
            continue;
        }
        let st = f.before(b, k);
        let bf = reg_fact(&st, base, true);
        if !matches!(
            bf,
            Fact::Vmctx | Fact::Got | Fact::Stack(Some(_)) | Fact::FnTableBase
        ) {
            continue;
        }
        // Set imm12 = 0xFFF (max scaled offset: >= 4095 bytes — well past vmctx/GOT/frame top).
        let nw = (w & !(0xFFF << 10)) | (0xFFF << 10);
        if nw == w {
            continue;
        }
        if let Some(m) = f.rewrite(
            pos,
            nw,
            |nd| matches!(nd.mem.map(|m| m.addr), Some(MemAddr::BaseDisp { disp, .. }) if disp >= 4095),
            format!("bump imm12 disp on {bf:?} base x{base}"),
        ) {
            out.push(m);
        }
    }
    out
}

/// `ro-to-store`: flip an unsigned-offset `ldr` from a read-only region (`Vmctx` RO field,
/// `FnTableBase`, `Got`, or `RipRel` rodata) into a `str` (`opc` `01` -> `00`).
fn ro_to_store(f: &Func) -> Vec<Mutant> {
    let mut out = Vec::new();
    for (b, k, pos, d) in f.insns() {
        let Some(mem) = d.mem else { continue };
        if mem.writes || mem.pair64 {
            continue;
        }
        let MemAddr::BaseDisp {
            base,
            disp,
            writeback: Writeback::None,
        } = mem.addr
        else {
            continue;
        };
        let w = f.word(pos);
        // Unsigned-offset integer load (`size` in [31:30], `V=0`, `opc=01` in [23:22]).
        if ((w >> 24) & 0x3F) != 0x39 || ((w >> 22) & 0x3) != 0b01 {
            continue;
        }
        let st = f.before(b, k);
        let bf = reg_fact(&st, base, true);
        let is_ro = match bf {
            Fact::FnTableBase | Fact::Got | Fact::RipRel(_) => true,
            Fact::Vmctx => vmctx_field(disp, &f.guest).is_some_and(|(writable, _)| !writable),
            _ => false,
        };
        if !is_ro {
            continue;
        }
        // Clear bit 22 (`opc` 0b01 load -> 0b00 store).
        let nw = w & !(1 << 22);
        if let Some(m) = f.rewrite(
            pos,
            nw,
            |nd| nd.mem.is_some_and(|m| m.writes),
            format!("flip RO load to store on {bf:?} +{disp:#x}"),
        ) {
            out.push(m);
        }
    }
    out
}

/// `reload-narrow`: narrow a 64-bit `ldr xt, [sp, #imm]` reloading a tracked provenance slot
/// to a 32-bit `ldr wt, [sp, #imm]` or sign-extending `ldrsw xt, [sp, #imm]`.
fn reload_narrow(f: &Func) -> Vec<Mutant> {
    let mut out = Vec::new();
    for (b, k, pos, d) in f.insns() {
        let Eff::LoadGp {
            dst,
            width: 8,
            signed: false,
            is64: true,
        } = d.eff
        else {
            continue;
        };
        if dst >= 31 {
            continue;
        }
        let used_later = addresses_later_in_block(f, b, k, dst)
            || f.cfg.block(b)[k + 1..].iter().any(|&(cpos, cd)| {
                let is_call_arg = match cd.kind {
                    Kind::DirectCall { .. } | Kind::DirectJmp { .. } => f
                        .ctx()
                        .call_reloc(cpos)
                        .and_then(|r| r.callee)
                        .is_some_and(|c| {
                            c.args.iter().enumerate().any(|(i, tag)| {
                                !matches!(tag, ArgTag::Any) && c.arg_regs().get(i) == Some(&dst)
                            })
                        }),
                    Kind::IndirectCall { rn } | Kind::IndirectJmp { rn } => rn == dst,
                    _ => false,
                };
                is_call_arg
            });
        if !used_later {
            continue;
        }
        let Some(mem) = d.mem else { continue };
        let MemAddr::BaseDisp {
            base: reg::SP,
            disp,
            writeback: Writeback::None,
        } = mem.addr
        else {
            continue;
        };
        let st = f.before(b, k);
        let Fact::Stack(Some(sp_off)) = st.regs[reg::SP as usize] else {
            continue;
        };
        let Some(slot_off) = sp_off.checked_add(disp) else {
            continue;
        };
        let slot_fact = st.slot_get(slot_off);
        if !is_provenance_ptr(slot_fact) {
            continue;
        }
        let w = f.word(pos);
        // Unsigned-offset 64-bit `ldr xt, [sp, #imm12*8]`: bits [31:22] == 0b11_111_0_01_01 (0x3E5).
        if (w >> 22) != 0x3E5 {
            continue;
        }
        let imm12 = (w >> 10) & 0xFFF;
        let imm12_w = imm12.saturating_mul(2);
        if imm12_w <= 0xFFF {
            // 32-bit `ldr wt, [sp, #imm12_w*4]` (bits [31:22] = 0b10_111_0_01_01 = 0x2E5).
            let nw32 = (0x2E5 << 22) | (imm12_w << 10) | (w & 0x3FF);
            if let Some(m) = f.rewrite(
                pos,
                nw32,
                |nd| {
                    matches!(
                        nd.eff,
                        Eff::LoadGp {
                            width: 4,
                            is64: false,
                            ..
                        }
                    )
                },
                format!("narrow 64-bit reload of {slot_fact:?} to 32-bit ldr w{dst}"),
            ) {
                out.push(m);
            }
            // Sign-extending `ldrsw xt, [sp, #imm12_w*4]` (bits [31:22] = 0b10_111_0_01_10 = 0x2E6).
            let nw_sw = (0x2E6 << 22) | (imm12_w << 10) | (w & 0x3FF);
            if let Some(m) = f.rewrite(
                pos,
                nw_sw,
                |nd| {
                    matches!(
                        nd.eff,
                        Eff::LoadGp {
                            width: 4,
                            signed: true,
                            is64: true,
                            ..
                        }
                    )
                },
                format!("sign-extend 64-bit reload of {slot_fact:?} to ldrsw x{dst}"),
            ) {
                out.push(m);
            }
        }
    }
    out
}

/// `stack-check`: delete (`nop`) or invert (`b.lo` -> `b.hs`) the prologue stack-limit branch
/// in a function that makes a non-safepoint call (I5).
fn stack_check(f: &Func) -> Vec<Mutant> {
    if !f.has_non_safepoint_call() {
        return Vec::new();
    }
    let mut out = Vec::new();
    for (b, k, pos, d) in f.insns() {
        let Kind::CondBr {
            cond: BranchCond::Flags(cond),
            ..
        } = d.kind
        else {
            continue;
        };
        let st = f.before(b, k);
        if st.checked {
            continue;
        }
        // Confirm this branch actually sets `checked = true` on its fall-through or taken edge.
        let mut work_state = f.states[b].clone().unwrap();
        let mut scratch = TransferScratch::default();
        let edges = transfer_block_into(
            &f.cfg,
            b,
            &mut work_state,
            &mut scratch,
            None,
            f.ctx(),
            None,
        );
        let mut any_checked = false;
        for_each_out_edge(edges, &work_state, &scratch, |_, ev| {
            any_checked |= ev.checked;
        });
        if !any_checked {
            continue;
        }
        if let Some(m) = f.rewrite(
            pos,
            NOP_WORD,
            |nd| nd.allowed && matches!(nd.kind, Kind::Fall),
            "delete prologue stack-check branch".into(),
        ) {
            out.push(m);
        }
        // Invert `b.cond` (bits [3:0] ^= 1).
        let inv = f.word(pos) ^ 1;
        if let Some(m) = f.rewrite(
            pos,
            inv,
            |nd| matches!(nd.kind, Kind::CondBr { cond: BranchCond::Flags(nc), .. } if nc == cond.invert()),
            format!("invert prologue stack-check {cond:?} -> {:?}", cond.invert()),
        ) {
            out.push(m);
        }
    }
    out
}

/// `frame-oversize`: bump a prologue `sub sp, sp, #imm` past `RED_ZONE` (`0x4000`, I5).
fn frame_oversize(f: &Func) -> Vec<Mutant> {
    let mut out = Vec::new();
    for (_, _, pos, d) in f.insns() {
        let Eff::AddSubImm {
            dst: reg::SP,
            rn: reg::SP,
            is_sub: true,
            is64: true,
            sets_flags: false,
            ..
        } = d.eff
        else {
            continue;
        };
        // `sub sp, sp, #(5 << 12)` = `0x5000` (20 KiB > `RED_ZONE = 0x4000`):
        // sf=1, op=1, S=0, 100010, sh=1 (LSL #12), imm12=5, Rn=31, Rd=31 -> `0xD140_17FF`.
        let oversize = 0xD140_17FFu32;
        if let Some(m) = f.rewrite(
            pos,
            oversize,
            |nd| {
                matches!(
                    nd.eff,
                    Eff::AddSubImm {
                        dst: reg::SP,
                        rn: reg::SP,
                        imm: 0x5000,
                        is_sub: true,
                        ..
                    }
                )
            },
            "bump sub sp, sp past RED_ZONE (0x5000)".into(),
        ) {
            out.push(m);
            break; // one per function is plenty
        }
    }
    out
}

/// `call-argument`: clobber a tagged call argument (e.g., `x2 = Vmctx`) right before a call
/// by rewriting the immediately preceding non-branching instruction to `mov x_arg, x_unk`.
fn call_argument(f: &Func) -> Vec<Mutant> {
    let mut out = Vec::new();
    for (b, k, pos, d) in f.insns() {
        let callee = match d.kind {
            Kind::DirectCall { .. } | Kind::DirectJmp { .. } => {
                f.ctx().call_reloc(pos).and_then(|r| r.callee)
            }
            Kind::IndirectCall { rn } => {
                let st = f.before(b, k);
                indirect_callee(&st, rn, f.ctx())
            }
            _ => None,
        };
        let Some(c) = callee else { continue };
        if k == 0 {
            continue;
        }
        let (prev_pos, prev_d) = f.cfg.block(b)[k - 1];
        if f.ctx().patched(prev_pos, 4) || !matches!(prev_d.kind, Kind::Fall) {
            continue;
        }
        // Only overwrite a preceding instruction that doesn't touch `sp` or `lr`.
        if gp_writes(&prev_d) & (bit(reg::SP) | bit(reg::LR)) != 0 {
            continue;
        }
        let st_prev = f.before(b, k - 1);
        let arg_regs = c.arg_regs();
        for (i, tag) in c.args.iter().enumerate() {
            let Some(&arg_r) = arg_regs.get(i) else {
                continue;
            };
            if matches!(tag, ArgTag::Any) {
                continue;
            }
            let Some(unk) = unknown_reg(&st_prev, &[arg_r]) else {
                continue;
            };
            if let Some(m) = f.rewrite(
                prev_pos,
                enc_mov_x(arg_r, unk),
                |nd| matches!(nd.eff, Eff::MovReg { dst, src, .. } if dst == arg_r && src == unk),
                format!("clobber call arg x{arg_r} ({tag:?}) with unknown x{unk}"),
            ) {
                out.push(m);
                break;
            }
        }
    }
    out
}

/// `callee-saved-restore`: `nop` out a load restoring a callee-saved register (`x19..=x29`)
/// or `lr` (`x30`) in a block ending in `ret`.
fn callee_saved_restore(f: &Func) -> Vec<Mutant> {
    let mut out = Vec::new();
    for (b, k, pos, d) in f.insns() {
        let Some(&(_, last_d)) = f.cfg.block(b).last() else {
            continue;
        };
        if !matches!(last_d.kind, Kind::Ret) {
            continue;
        }
        // Skip writeback pops (`ldp ..., [sp], #16`) — deleting those also changes `sp`, which
        // is already tested by `frame-oversize`; only check non-writeback restores OR check
        // writeback pops (deleting `ldp x19, x20, [sp], #16` breaks BOTH `sp` and `Saved`).
        let restored_regs: [Option<u8>; 2] = match d.eff {
            Eff::LoadGp { dst, width: 8, .. } => [Some(dst), None],
            Eff::LoadPair64 { rt, rt2 } => [Some(rt), Some(rt2)],
            _ => continue,
        };
        let st_before = f.before(b, k);
        let Some(st_after) = f.after(b, k) else {
            continue;
        };
        let restores_saved = restored_regs.into_iter().flatten().any(|r| {
            let is_exit_reg = reg::CALLEE_SAVED.contains(&r) || r == reg::LR;
            if !is_exit_reg {
                return false;
            }
            let before_ok = (r == reg::LR && st_before.regs[r as usize] == Fact::RetAddr)
                || st_before.regs[r as usize] == Fact::Saved(r);
            let after_ok = (r == reg::LR && st_after.regs[r as usize] == Fact::RetAddr)
                || st_after.regs[r as usize] == Fact::Saved(r);
            !before_ok && after_ok
        });
        if !restores_saved {
            continue;
        }
        if let Some(m) = f.rewrite(
            pos,
            NOP_WORD,
            |nd| nd.allowed && matches!(nd.kind, Kind::Fall),
            format!("delete callee-saved/lr restore ({restored_regs:?})"),
        ) {
            out.push(m);
        }
    }
    out
}

/// `jump-table-entry`: corrupt a `JTSequence` jump-table offset entry so it jumps past the
/// end of the function's code buffer (I2).
fn jump_table_entry(f: &Func) -> Vec<Mutant> {
    let mut out = Vec::new();
    for (b, k, _, d) in f.insns() {
        let Kind::IndirectJmp { rn } = d.kind else {
            continue;
        };
        let st = f.before(b, k);
        let Fact::TableTarget { at, n } = reg_fact(&st, rn, false) else {
            continue;
        };
        if n == 0 {
            continue;
        }
        // Corrupt the first `i32` jump-table offset entry to point far outside `bytes.len()`.
        let entry_at = at as usize;
        if entry_at + 4 > f.bytes.len() || f.ctx().patched(entry_at, 4) {
            continue;
        }
        let mut bytes = f.bytes.to_vec();
        let bad_off = (f.bytes.len() as i32).saturating_add(0x400);
        bytes[entry_at..entry_at + 4].copy_from_slice(&bad_off.to_le_bytes());
        out.push(Mutant {
            at: entry_at,
            bytes,
            what: format!("corrupt JTSequence entry[0] at +0x{entry_at:x} -> OOB"),
        });
    }
    out
}

/// `privileged-inject`: overwrite one normal non-branching instruction per function with
/// `svc #0` (`0xD400_0001`) to pin default-deny enforcement on real functions.
fn privileged_inject(f: &Func) -> Vec<Mutant> {
    let mut out = Vec::new();
    for (_, _, pos, d) in f.insns() {
        if !matches!(d.kind, Kind::Fall) {
            continue;
        }
        if let Some(m) = f.rewrite(
            pos,
            SVC0_WORD,
            |nd| !nd.allowed,
            "inject privileged svc #0".into(),
        ) {
            out.push(m);
            break; // one per function is sufficient
        }
    }
    out
}
