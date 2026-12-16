//! #3459 — AArch64 decoder completeness oracle (parity with `validate/x86/tests/oracle.rs`).
//!
//! 1. [`aarch64_decoder_vcode_completeness_oracle`] compiles a comprehensive CLIF suite covering
//!    Cranelift's AArch64 integer, rotated-bitmask, shift/bitfield, memory (all widths, extends,
//!    pre/post-index), atomic/LSE, scalar FP, FP↔GP conversions (`fcvtzs`/`fcvtzu`/`fmov`),
//!    NEON SIMD (`umov`/`smov`/`ins`/`dup`/`tbl`/arithmetic), call, and Apple Silicon PAC
//!    emissions with `ctx.set_disasm(true)`, aligns each VCode instruction 1-to-1 with its emitted
//!    32-bit machine word, and cross-checks [`decode`] independently on:
//!    - default-deny acceptance (`d.allowed`),
//!    - GP write-set soundness (`expected_gp & !gp_writes(&d) == 0`, including writeback base & `lr`),
//!    - memory direction & exact access width (`1/2/4/8/16/32`, and `None` for non-memory ops),
//!    - immediate value exactness (`and`/`orr`/`eor` bitmask immediates, `add`/`sub`, `movz`/`movn`),
//!    - control-flow classification (`Kind`).
//! 2. [`aarch64_decoder_default_deny_encoding_sweep`] sweeps all 65,536 top-16-bit opcode prefixes
//!    across representative low-16 templates (262,144 words) and pins privileged/system/non-hint
//!    PAC/MTE/SVE/SME encodings as rejected (`!d.allowed`).

use super::*;
use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::types;
use cranelift_codegen::ir::{
    AbiParam, AtomicRmwOp, ExternalName, InstBuilder, MemFlags, Signature, UserExternalName,
};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_codegen::Context;
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use std::collections::BTreeSet;

fn make_oracle_isa(triple: &str) -> cranelift_codegen::isa::OwnedTargetIsa {
    let mut sb = settings::builder();
    sb.set("opt_level", "speed").unwrap();
    sb.set("preserve_frame_pointers", "true").unwrap();
    sb.set("enable_probestack", "false").unwrap();
    let flags = settings::Flags::new(sb);
    let mut isa_b = cranelift_codegen::isa::lookup_by_name(triple).unwrap();
    if triple.contains("apple") {
        // Mirror Apple Silicon `cranelift-native` feature flags (LSE, FP16, PAC B-key).
        for feat in [
            "has_lse",
            "has_pauth",
            "has_fp16",
            "sign_return_address",
            "sign_return_address_with_bkey",
        ] {
            isa_b.enable(feat).unwrap();
        }
    }
    isa_b.finish(flags).unwrap()
}

/// Parse an AArch64 GP register token (`x0`..`x30`, `w0`..`w30`, `fp`, `lr`, `sp`, `xzr`, `wzr`).
/// Returns `Some(0..=31)` for real GP registers (`31` = `sp`), or `None` for `xzr`/`wzr`/FP/SIMD/other.
fn parse_gp_reg(tok: &str) -> Option<u8> {
    let t = tok
        .trim()
        .trim_end_matches(',')
        .trim_start_matches('[')
        .trim_end_matches(']')
        .trim_end_matches('!');
    match t {
        "fp" => Some(29),
        "lr" => Some(30),
        "sp" => Some(31),
        "xzr" | "wzr" => None,
        _ => {
            let rest = t.strip_prefix('x').or_else(|| t.strip_prefix('w'))?;
            let n: u8 = rest.parse().ok()?;
            (n <= 30).then_some(n)
        }
    }
}

/// Parse a `#imm` literal from Cranelift VCode (`#123`, `#-16`, `#0x10`, `#18446744073709551608`).
fn parse_imm(tok: &str) -> Option<i128> {
    let t = tok
        .trim()
        .trim_end_matches(',')
        .trim_end_matches(']')
        .trim_end_matches('!');
    let s = t.strip_prefix('#')?;
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i128::from_str_radix(hex, 16).ok()
    } else if let Some(neg_hex) = s.strip_prefix("-0x").or_else(|| s.strip_prefix("-0X")) {
        i128::from_str_radix(neg_hex, 16).ok().map(|v| -v)
    } else {
        s.parse::<i128>().ok()
    }
}

/// Width (bytes) of a scalar/vector register token (`wN`=4, `xN`/`dN`=8, `bN`=1, `hN`=2, `sN`=4, `qN`=16).
fn reg_width(tok: &str) -> Option<u8> {
    let t = tok.trim().trim_end_matches(',');
    match t {
        "fp" | "lr" | "sp" | "xzr" => return Some(8),
        "wzr" => return Some(4),
        _ => {}
    }
    let first = t.as_bytes().first().copied()?;
    let rest = &t[1..];
    if rest.parse::<u8>().is_err() {
        return None;
    }
    match first {
        b'b' => Some(1),
        b'h' => Some(2),
        b'w' | b's' => Some(4),
        b'x' | b'd' => Some(8),
        b'q' => Some(16),
        _ => None,
    }
}

/// Split VCode lines into clean single-word instruction strings, skipping `blockN:` labels and
/// `unwind ...` pseudo-directives, splitting compound `b.cc L1 ; b L2` lines, and eliding
/// fall-through `b labelK` branches immediately preceding `blockK:` (which Cranelift's
/// `MachBuffer` elides during emission).
fn vcode_lines(vcode: &str) -> Vec<String> {
    let raw_lines: Vec<&str> = vcode
        .lines()
        .map(str::trim)
        .filter(|s| {
            !s.is_empty()
                && !s.starts_with("unwind ")
                && !s.starts_with(";;")
                && !s.starts_with("data ")
        })
        .collect();
    let mut out = Vec::new();
    let mut cold_traps = 0usize;
    for (idx, &s) in raw_lines.iter().enumerate() {
        if s.ends_with(':') {
            continue;
        }
        let next_block_num: Option<&str> = raw_lines
            .get(idx + 1)
            .and_then(|next| next.strip_prefix("block"))
            .and_then(|rest| rest.strip_suffix(':'));
        // Cranelift prints dual-branch terminators on one line: `b.eq label1 ; b label2`.
        let parts: Vec<&str> = s
            .split(';')
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .collect();
        for (pi, &p) in parts.iter().enumerate() {
            let is_last = pi + 1 == parts.len();
            if is_last {
                if let (Some(target), Some(next_b)) = (p.strip_prefix("b label"), next_block_num) {
                    if target == next_b {
                        continue; // fall-through branch elided by MachBuffer
                    }
                }
            }
            // Cranelift's conditional trap pseudos (`cbz x0, #trap=...`, `b.vs #trap=...`) emit
            // the branch inline and append an out-of-line `udf #code` cold stub at function end.
            if p.contains("#trap=") && !p.starts_with("udf") {
                cold_traps += 1;
            }
            out.push(p.to_string());
        }
    }
    for _ in 0..cold_traps {
        out.push("udf #0".to_string());
    }
    out
}

/// Independent check of one aligned `(vcode_line, word)` pair against [`decode`].
fn check_vcode_insn(line: &str, pos: usize, word: u32) -> Result<String, String> {
    let d = decode(word, pos);
    if !d.allowed {
        return Err(format!(
            "decoder rejected Cranelift insn `{line}` ({word:#010x}): {}",
            d.why
        ));
    }

    let mut parts = line.splitn(2, char::is_whitespace);
    let mnem = parts.next().unwrap_or("").to_ascii_lowercase();
    let ops_str = parts.next().unwrap_or("").trim();
    let ops: Vec<&str> = if ops_str.is_empty() {
        Vec::new()
    } else {
        ops_str.split(',').map(str::trim).collect()
    };

    // 1. Control flow classification.
    let cf_ok = match mnem.as_str() {
        "b" => matches!(d.kind, Kind::DirectJmp { .. }),
        m if m.starts_with("b.") => matches!(d.kind, Kind::CondBr { .. }),
        "cbz" | "cbnz" | "tbz" | "tbnz" => matches!(d.kind, Kind::CondBr { .. }),
        "bl" => matches!(d.kind, Kind::DirectCall { .. }),
        "blr" => matches!(d.kind, Kind::IndirectCall { .. }),
        "br" => matches!(d.kind, Kind::IndirectJmp { .. }),
        "ret" | "retaa" | "retab" | "retaasp" | "retabsp" => matches!(d.kind, Kind::Ret),
        "udf" | "brk" => matches!(d.kind, Kind::Trap),
        _ => matches!(d.kind, Kind::Fall),
    };
    if !cf_ok {
        return Err(format!(
            "`{line}` ({word:#010x}): control flow mismatch, got {:?}",
            d.kind
        ));
    }

    // 2. Expected GP writes (must be a subset of `gp_writes(&d)`).
    let mut expected_gp = 0u32;
    let is_store = matches!(
        mnem.as_str(),
        "str" | "strb" | "strh" | "stur" | "sturb" | "sturh" | "stp" | "stlr" | "stlrb" | "stlrh"
    );
    let is_cmp_only = matches!(
        mnem.as_str(),
        "cmp" | "cmn" | "tst" | "fcmp" | "fcmpe" | "ccmp" | "ccmn" | "fccmp"
    );
    let is_branch = matches!(
        mnem.as_str(),
        "b" | "bl"
            | "blr"
            | "br"
            | "ret"
            | "retaa"
            | "retab"
            | "retaasp"
            | "retabsp"
            | "cbz"
            | "cbnz"
            | "tbz"
            | "tbnz"
            | "udf"
            | "brk"
    ) || mnem.starts_with("b.");
    let is_hint_no_gp = matches!(
        mnem.as_str(),
        "nop"
            | "dmb"
            | "dsb"
            | "isb"
            | "csdb"
            | "sb"
            | "pacibz"
            | "paciaz"
            | "pacibsp"
            | "paciasp"
            | "autibz"
            | "autiaz"
            | "autibsp"
            | "autiasp"
            | "xpaclri"
    );

    if matches!(mnem.as_str(), "bl" | "blr") {
        expected_gp |= bit(reg::LR);
    } else if matches!(mnem.as_str(), "ldp") {
        if let Some(r0) = ops.first().and_then(|t| parse_gp_reg(t)) {
            expected_gp |= bit(r0);
        }
        if let Some(r1) = ops.get(1).and_then(|t| parse_gp_reg(t)) {
            expected_gp |= bit(r1);
        }
    } else if mnem.starts_with("stxr") || mnem.starts_with("stlxr") {
        // `stlxr ws, xt, [xn]` writes status GP register `ws`.
        if let Some(r0) = ops.first().and_then(|t| parse_gp_reg(t)) {
            expected_gp |= bit(r0);
        }
    } else if mnem.starts_with("cas") {
        // `casal ws, wt, [xn]` writes `ws` (first operand) with the old memory value.
        if let Some(r0) = ops.first().and_then(|t| parse_gp_reg(t)) {
            expected_gp |= bit(r0);
        }
    } else if mnem.starts_with("ldadd")
        || mnem.starts_with("ldclr")
        || mnem.starts_with("ldeor")
        || mnem.starts_with("ldset")
        || mnem.starts_with("ldsmax")
        || mnem.starts_with("ldsmin")
        || mnem.starts_with("ldumax")
        || mnem.starts_with("ldumin")
        || mnem.starts_with("swp")
    {
        // `ldaddal xs, xt, [xn]` / `swpal xs, xt, [xn]` writes second operand `xt`.
        if let Some(r1) = ops.get(1).and_then(|t| parse_gp_reg(t)) {
            expected_gp |= bit(r1);
        }
    } else if !is_store && !is_cmp_only && !is_branch && !is_hint_no_gp {
        // First operand is the destination; if it's a GP reg (`xN`/`wN`/`fp`/`lr`/`sp`), decoder
        // MUST record a write to it! (Catches missed FP/SIMD->GP writes like `umov`, `smov`,
        // `fcvtzs`, `fcvtzu`, `fjcvtzs`, `fmov x, d`!)
        if let Some(r0) = ops.first().and_then(|t| parse_gp_reg(t)) {
            expected_gp |= bit(r0);
        }
    }

    // Pre-index (`[base, #imm]!`) or post-index (`[base], #imm`) writeback writes `base`!
    if let Some(br_start) = ops_str.find('[') {
        if let Some(br_end) = ops_str[br_start..].find(']') {
            let after_br = &ops_str[br_start + br_end + 1..];
            let is_wb = after_br.starts_with('!') || after_br.starts_with(',');
            if is_wb {
                let inside = &ops_str[br_start + 1..br_start + br_end];
                let base_tok = inside.split(',').next().unwrap_or("");
                if let Some(rb) = parse_gp_reg(base_tok) {
                    expected_gp |= bit(rb);
                }
            }
        }
    }

    let got_gp = gp_writes(&d);
    if expected_gp & !got_gp != 0 {
        return Err(format!(
            "`{line}` ({word:#010x}): missed GP write! vcode={expected_gp:#010x}, decoder={got_gp:#010x}, eff={:?}",
            d.eff
        ));
    }

    // 3. Memory direction and exact width.
    let expected_mem: Option<(bool, u8)> = match mnem.as_str() {
        "ldrb" | "ldrsb" | "ldurb" | "ldursb" | "ldarb" | "ldaxrb" => Some((false, 1)),
        "ldrh" | "ldrsh" | "ldurh" | "ldursh" | "ldarh" | "ldaxrh" => Some((false, 2)),
        "ldrsw" | "ldursw" => Some((false, 4)),
        "ldr" | "ldur" | "ldar" | "ldaxr" => Some((false, reg_width(ops[0]).unwrap_or(8))),
        "ldp" => Some((false, reg_width(ops[0]).unwrap_or(8).saturating_mul(2))),
        "ld1r" => {
            // `ld1r { v0.16b }, [x0]` loads 1/2/4/8 bytes according to lane suffix.
            let w = if ops_str.contains(".16b") || ops_str.contains(".8b") {
                1
            } else if ops_str.contains(".8h") || ops_str.contains(".4h") {
                2
            } else if ops_str.contains(".4s") || ops_str.contains(".2s") {
                4
            } else {
                8
            };
            Some((false, w))
        }
        "strb" | "sturb" | "stlrb" => Some((true, 1)),
        "strh" | "sturh" | "stlrh" => Some((true, 2)),
        "str" | "stur" | "stlr" => Some((true, reg_width(ops[0]).unwrap_or(8))),
        "stp" => Some((true, reg_width(ops[0]).unwrap_or(8).saturating_mul(2))),
        "stxrb" | "stlxrb" => Some((true, 1)),
        "stxrh" | "stlxrh" => Some((true, 2)),
        "stxr" | "stlxr" => Some((true, reg_width(ops[1]).unwrap_or(8))),
        m if m.starts_with("ldadd")
            || m.starts_with("ldclr")
            || m.starts_with("ldeor")
            || m.starts_with("ldset")
            || m.starts_with("ldsmax")
            || m.starts_with("ldsmin")
            || m.starts_with("ldumax")
            || m.starts_with("ldumin")
            || m.starts_with("swp")
            || m.starts_with("cas") =>
        {
            let w = if m.ends_with('b') {
                1
            } else if m.ends_with('h') {
                2
            } else {
                reg_width(ops[0]).unwrap_or(8)
            };
            Some((true, w))
        }
        _ => None,
    };

    match (expected_mem, d.mem) {
        (Some((exp_w, exp_bytes)), Some(m)) => {
            if m.writes != exp_w || m.width != exp_bytes {
                return Err(format!(
                    "`{line}` ({word:#010x}): mem mismatch: expected writes={exp_w} width={exp_bytes}, got {m:?}"
                ));
            }
        }
        (Some((exp_w, exp_bytes)), None) => {
            return Err(format!(
                "`{line}` ({word:#010x}): missed memory access (expected writes={exp_w} width={exp_bytes})"
            ));
        }
        (None, Some(m)) => {
            return Err(format!(
                "`{line}` ({word:#010x}): spurious memory access {m:?} on non-memory op"
            ));
        }
        (None, None) => {}
    }

    // 4. Immediate value exactness (catches `decode_bitmask_imm` and arithmetic immediate bugs!).
    if matches!(mnem.as_str(), "and" | "orr" | "eor" | "ands") && ops.len() == 3 {
        if let Some(exp_imm) = parse_imm(ops[2]) {
            match d.eff {
                Eff::LogicImm { imm, .. } => {
                    if imm != exp_imm as u64 {
                        return Err(format!(
                            "`{line}` ({word:#010x}): bitmask imm mismatch: vcode={exp_imm:#x}, decoder={imm:#x}"
                        ));
                    }
                }
                other => {
                    return Err(format!(
                        "`{line}` ({word:#010x}): expected Eff::LogicImm, got {other:?}"
                    ));
                }
            }
        }
    }
    if matches!(mnem.as_str(), "add" | "sub" | "adds" | "subs") && ops.len() >= 3 {
        if let Some(raw_imm) = parse_imm(ops[2]) {
            let shifted = if ops
                .get(3)
                .is_some_and(|s| s.to_ascii_lowercase().contains("lsl #12"))
            {
                (raw_imm as u64) << 12
            } else {
                raw_imm as u64
            };
            match d.eff {
                Eff::AddSubImm { imm, .. } => {
                    if imm != shifted {
                        return Err(format!(
                            "`{line}` ({word:#010x}): add/sub imm mismatch: vcode={shifted:#x}, decoder={imm:#x}"
                        ));
                    }
                }
                Eff::MovReg { .. } if shifted == 0 && mnem == "add" => {}
                other => {
                    return Err(format!(
                        "`{line}` ({word:#010x}): expected Eff::AddSubImm, got {other:?}"
                    ));
                }
            }
        }
    }
    if matches!(mnem.as_str(), "movz" | "movn") && ops.len() >= 2 {
        if let Some(raw_imm) = parse_imm(ops[1]) {
            let shift: u32 = ops
                .get(2)
                .and_then(|s| s.split('#').nth(1))
                .and_then(|n| n.trim().parse().ok())
                .unwrap_or(0);
            let is64 = ops[0].starts_with('x') || ops[0] == "fp" || ops[0] == "lr";
            let raw = (raw_imm as u64) << shift;
            let expected = if mnem == "movn" {
                if is64 {
                    !raw
                } else {
                    (!raw) & 0xFFFF_FFFF
                }
            } else {
                raw
            };
            match d.eff {
                Eff::MovConst { val, .. } => {
                    if (val as u64) != expected {
                        return Err(format!(
                            "`{line}` ({word:#010x}): movz/movn imm mismatch: vcode={expected:#x}, decoder={:#x}",
                            val as u64
                        ));
                    }
                }
                other => {
                    return Err(format!(
                        "`{line}` ({word:#010x}): expected Eff::MovConst, got {other:?}"
                    ));
                }
            }
        }
    }

    Ok(mnem)
}

/// Compile one CLIF function with `set_disasm(true)` and cross-check every aligned VCode
/// instruction against [`decode`].
fn verify_clif_fn(
    name: &str,
    isa: &dyn cranelift_codegen::isa::TargetIsa,
    sig: Signature,
    build: impl FnOnce(&mut FunctionBuilder),
    seen_mnems: &mut BTreeSet<String>,
) -> usize {
    let mut ctx = Context::new();
    ctx.func.signature = sig;
    let mut fb_ctx = FunctionBuilderContext::new();
    {
        let mut fb = FunctionBuilder::new(&mut ctx.func, &mut fb_ctx);
        let blk = fb.create_block();
        fb.append_block_params_for_function_params(blk);
        fb.switch_to_block(blk);
        build(&mut fb);
        fb.seal_all_blocks();
        fb.finalize();
    }
    ctx.set_disasm(true);
    let mut ctrl = Default::default();
    ctx.compile(isa, &mut ctrl)
        .unwrap_or_else(|e| panic!("{name} on {}: compile failed: {e:?}", isa.triple()));
    let code = ctx.take_compiled_code().expect("compiled code");
    let vcode = code.vcode.as_deref().expect("vcode disassembly enabled");
    let lines = vcode_lines(vcode);
    let bytes = code.code_buffer();
    assert!(
        bytes.len().is_multiple_of(4),
        "{name}: non-4-byte aligned buffer"
    );
    let nwords = bytes.len() / 4;
    assert_eq!(
        lines.len(),
        nwords,
        "{name} on {}: vcode line count ({}) != word count ({nwords}):\n{vcode}",
        isa.triple(),
        lines.len()
    );
    for (idx, line) in lines.iter().enumerate() {
        let pos = idx * 4;
        let word = u32::from_le_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]);
        match check_vcode_insn(line, pos, word) {
            Ok(mnem) => {
                seen_mnems.insert(mnem);
            }
            Err(msg) => panic!("{name} on {} at +0x{pos:x}: {msg}\n{vcode}", isa.triple()),
        }
    }
    nwords
}

/// #3459 — AArch64 decoder completeness oracle over real Cranelift VCode disassembly (both Linux
/// AAPCS64 and Apple Silicon Darwin with LSE/PAC).
#[test]
fn aarch64_decoder_vcode_completeness_oracle() {
    let mut seen_mnems = BTreeSet::new();
    let mut total_insns = 0usize;

    for triple in ["aarch64-unknown-linux-gnu", "aarch64-apple-darwin"] {
        let isa = make_oracle_isa(triple);
        let cc = isa.default_call_conv();

        // 1. Integer ALU, 64-bit rotated bitmask immediates, shifts, bitfields, mul/div, csel.
        {
            let mut sig = Signature::new(cc);
            for _ in 0..4 {
                sig.params.push(AbiParam::new(types::I64));
            }
            sig.returns.push(AbiParam::new(types::I64));
            total_insns += verify_clif_fn(
                "int_alu_bitmask",
                &*isa,
                sig,
                |fb| {
                    let p = fb.block_params(fb.current_block().unwrap()).to_vec();
                    let (a, b, c, d) = (p[0], p[1], p[2], p[3]);
                    // 64-bit rotated bitmask immediates (esize=64, r!=0 — regression for #2642!).
                    let m1 = fb.ins().band_imm(a, !7i64);
                    let m2 = fb.ins().band_imm(b, 0x00FF_00FF_00FF_00FFu64 as i64);
                    let m3 = fb.ins().bor_imm(m1, 0xF000_0000_0000_000Fu64 as i64);
                    let m4 = fb.ins().bxor_imm(m2, 0x0FFF_FFFF_FFFF_FFF0u64 as i64);
                    let sh1 = fb.ins().ishl(m3, c);
                    let sh2 = fb.ins().ushr_imm(m4, 7);
                    let sh3 = fb.ins().sshr_imm(d, 13);
                    let rot = fb.ins().rotr_imm(sh1, 19);
                    let clz = fb.ins().clz(rot);
                    let rev = fb.ins().bitrev(sh2);
                    let bsw = fb.ins().bswap(sh3);
                    let mul = fb.ins().imul(clz, rev);
                    let mulh = fb.ins().umulhi(mul, bsw);
                    let add = fb.ins().iadd_imm(mulh, 4096);
                    let sub = fb.ins().iadd_imm(add, -17);
                    let cmp = fb.ins().icmp(IntCC::UnsignedLessThan, sub, d);
                    let sel = fb.ins().select(cmp, sub, c);
                    let nz = fb.ins().bor_imm(d, 1);
                    let q = fb.ins().udiv(sel, nz);
                    let sq = fb.ins().sdiv(q, nz);
                    fb.ins().return_(&[sq]);
                },
                &mut seen_mnems,
            );
        }

        // 2. All memory widths, signed/unsigned loads, stores, and atomic RMW/CAS/load/store.
        {
            let mut sig = Signature::new(cc);
            sig.params.push(AbiParam::new(types::I64)); // base ptr
            sig.params.push(AbiParam::new(types::I64)); // val
            sig.returns.push(AbiParam::new(types::I64));
            total_insns += verify_clif_fn(
                "mem_and_atomics",
                &*isa,
                sig,
                |fb| {
                    let p = fb.block_params(fb.current_block().unwrap()).to_vec();
                    let (base, val) = (p[0], p[1]);
                    let mf = MemFlags::trusted();
                    let u8v = fb.ins().uload8(types::I64, mf, base, 0);
                    let s8v = fb.ins().sload8(types::I64, mf, base, 1);
                    let u16v = fb.ins().uload16(types::I64, mf, base, 2);
                    let s16v = fb.ins().sload16(types::I64, mf, base, 4);
                    let u32v = fb.ins().uload32(mf, base, 8);
                    let s32v = fb.ins().sload32(mf, base, 12);
                    let u64v = fb.ins().load(types::I64, mf, base, 16);
                    fb.ins().istore8(mf, val, base, 24);
                    fb.ins().istore16(mf, val, base, 26);
                    fb.ins().istore32(mf, val, base, 28);
                    fb.ins().store(mf, val, base, 32);
                    let p40 = fb.ins().iadd_imm(base, 40);
                    let al = fb.ins().atomic_load(types::I64, mf, p40);
                    let p48 = fb.ins().iadd_imm(base, 48);
                    fb.ins().atomic_store(mf, al, p48);
                    let a3 = if triple.contains("apple") {
                        // Apple Silicon enables LSE (`has_lse`): single-instruction `ldaddal`/`ldsetal`/`casal`.
                        let a1 = fb
                            .ins()
                            .atomic_rmw(types::I64, mf, AtomicRmwOp::Add, p48, val);
                        let a2 = fb
                            .ins()
                            .atomic_rmw(types::I64, mf, AtomicRmwOp::Or, p48, a1);
                        fb.ins().atomic_cas(mf, p48, a2, val)
                    } else {
                        al
                    };
                    let s1 = fb.ins().iadd(u8v, s8v);
                    let s2 = fb.ins().iadd(u16v, s16v);
                    let s3 = fb.ins().iadd(u32v, s32v);
                    let s4 = fb.ins().iadd(u64v, a3);
                    let r1 = fb.ins().iadd(s1, s2);
                    let r2 = fb.ins().iadd(s3, s4);
                    let r = fb.ins().iadd(r1, r2);
                    fb.ins().return_(&[r]);
                },
                &mut seen_mnems,
            );
        }

        // 3. Scalar FP arithmetic & FP↔GP conversions (`fcvtzs`/`fcvtzu`/`scvtf`/`ucvtf`/`fmov`).
        {
            let mut sig = Signature::new(cc);
            sig.params.push(AbiParam::new(types::F64));
            sig.params.push(AbiParam::new(types::F32));
            sig.params.push(AbiParam::new(types::I64));
            sig.returns.push(AbiParam::new(types::I64));
            total_insns += verify_clif_fn(
                "fp_and_converts",
                &*isa,
                sig,
                |fb| {
                    let p = fb.block_params(fb.current_block().unwrap()).to_vec();
                    let (fd, fs, ix) = (p[0], p[1], p[2]);
                    let d1 = fb.ins().fcvt_from_sint(types::F64, ix);
                    let d2 = fb.ins().fcvt_from_uint(types::F64, ix);
                    let d3 = fb.ins().fadd(fd, d1);
                    let d4 = fb.ins().fmul(d3, d2);
                    let d5 = fb.ins().sqrt(d4);
                    let d6 = fb.ins().fdiv(d5, d1);
                    let s1 = fb.ins().fdemote(types::F32, d6);
                    let s2 = fb.ins().fsub(s1, fs);
                    let d7 = fb.ins().fpromote(types::F64, s2);
                    let i1 = fb.ins().fcvt_to_sint_sat(types::I64, d7);
                    let i2 = fb.ins().fcvt_to_uint_sat(types::I64, d7);
                    let i3 = fb.ins().fcvt_to_sint_sat(types::I32, s2);
                    let i3x = fb.ins().uextend(types::I64, i3);
                    let b64 = fb.ins().bitcast(types::I64, MemFlags::new(), d7);
                    let b32 = fb.ins().bitcast(types::I32, MemFlags::new(), s2);
                    let b32x = fb.ins().uextend(types::I64, b32);
                    let fc = fb.ins().fcmp(FloatCC::LessThan, d7, fd);
                    let sel = fb.ins().select(fc, i1, i2);
                    let r1 = fb.ins().iadd(sel, i3x);
                    let r2 = fb.ins().iadd(b64, b32x);
                    let r = fb.ins().iadd(r1, r2);
                    fb.ins().return_(&[r]);
                },
                &mut seen_mnems,
            );
        }

        // 4. NEON v128 SIMD + `umov`/`ins`/`dup`/`tbl`/loads/stores (regression for #2642 `UMOV`!).
        {
            let mut sig = Signature::new(cc);
            sig.params.push(AbiParam::new(types::I64)); // ptr
            sig.params.push(AbiParam::new(types::I64)); // scalar
            sig.returns.push(AbiParam::new(types::I64));
            total_insns += verify_clif_fn(
                "simd_umov_neon",
                &*isa,
                sig,
                |fb| {
                    let p = fb.block_params(fb.current_block().unwrap()).to_vec();
                    let (ptr, sc) = (p[0], p[1]);
                    let mf = MemFlags::trusted();
                    let v0 = fb.ins().load(types::I32X4, mf, ptr, 0);
                    let v1 = fb.ins().load(types::I32X4, mf, ptr, 16);
                    let vadd = fb.ins().iadd(v0, v1);
                    let vsub = fb.ins().isub(vadd, v1);
                    let sc32 = fb.ins().ireduce(types::I32, sc);
                    let vsplat = fb.ins().splat(types::I32X4, sc32);
                    let vins = fb.ins().insertlane(vsub, sc32, 2);
                    let vxor = fb.ins().bxor(vins, vsplat);
                    fb.ins().store(mf, vxor, ptr, 32);
                    // Extract lanes of widths 1, 2, 4, 8 -> emits `umov w/x, v.b/h/s/d[lane]`!
                    let le =
                        MemFlags::new().with_endianness(cranelift_codegen::ir::Endianness::Little);
                    let v_b = fb.ins().bitcast(types::I8X16, le, vxor);
                    let v_h = fb.ins().bitcast(types::I16X8, le, vxor);
                    let v_d = fb.ins().bitcast(types::I64X2, le, vxor);
                    let lb = fb.ins().extractlane(v_b, 3);
                    let lh = fb.ins().extractlane(v_h, 2);
                    let ls = fb.ins().extractlane(vxor, 1);
                    let ld = fb.ins().extractlane(v_d, 1);
                    let any = fb.ins().vany_true(v_b);
                    let lb64 = fb.ins().uextend(types::I64, lb);
                    let lh64 = fb.ins().uextend(types::I64, lh);
                    let ls64 = fb.ins().uextend(types::I64, ls);
                    let any64 = fb.ins().uextend(types::I64, any);
                    let s1 = fb.ins().iadd(lb64, lh64);
                    let s2 = fb.ins().iadd(ls64, ld);
                    let s3 = fb.ins().iadd(s1, s2);
                    let r = fb.ins().iadd(s3, any64);
                    fb.ins().return_(&[r]);
                },
                &mut seen_mnems,
            );
        }

        // 5. Direct call (`bl`) + indirect call (`blr`) + conditional branches (`b.cc`, `cbz`)
        //    + callee-saved `stp`/`ldp` pre/post-index writeback + PAC (`pacibz`/`autibz` on macOS).
        {
            let mut sig = Signature::new(cc);
            sig.params.push(AbiParam::new(types::I64));
            sig.params.push(AbiParam::new(types::I64));
            sig.returns.push(AbiParam::new(types::I64));
            total_insns += verify_clif_fn(
                "calls_and_branches",
                &*isa,
                sig,
                |fb| {
                    let entry = fb.current_block().unwrap();
                    let p = fb.block_params(entry).to_vec();
                    let (fn_ptr, x) = (p[0], p[1]);
                    let b_then = fb.create_block();
                    let b_else = fb.create_block();
                    let b_join = fb.create_block();
                    fb.append_block_param(b_join, types::I64);

                    let mut csig = Signature::new(cc);
                    csig.params.push(AbiParam::new(types::I64));
                    csig.returns.push(AbiParam::new(types::I64));
                    let sig_ref = fb.import_signature(csig);
                    let ext = fb.func.declare_imported_user_function(UserExternalName {
                        namespace: 0,
                        index: 1,
                    });
                    let callee = fb.import_function(cranelift_codegen::ir::ExtFuncData {
                        name: ExternalName::user(ext),
                        signature: sig_ref,
                        colocated: true,
                        patchable: false,
                    });

                    fb.ins().brif(x, b_then, &[], b_else, &[]);

                    fb.switch_to_block(b_then);
                    let c1 = fb.ins().call(callee, &[x]);
                    let r1 = fb.inst_results(c1)[0];
                    fb.ins().jump(b_join, &[r1.into()]);

                    fb.switch_to_block(b_else);
                    let c2 = fb.ins().call_indirect(sig_ref, fn_ptr, &[x]);
                    let r2 = fb.inst_results(c2)[0];
                    fb.ins().jump(b_join, &[r2.into()]);

                    fb.switch_to_block(b_join);
                    let res = fb.block_params(b_join)[0];
                    let out = fb.ins().iadd(res, x);
                    fb.ins().return_(&[out]);
                },
                &mut seen_mnems,
            );
        }

        // 6. Indexed addressing (`[base, idx, uxtw/sxtw/uxtx]`), wide constants (`movz`/`movk`/
        //    `movn`), `fma`/`fabs`/`fneg`, `cset`/`csinv`/`csneg`, and 32-bit `w` ALU.
        {
            let mut sig = Signature::new(cc);
            sig.params.push(AbiParam::new(types::I64)); // base
            sig.params.push(AbiParam::new(types::I32)); // idx32
            sig.params.push(AbiParam::new(types::F64)); // f0
            sig.params.push(AbiParam::new(types::F64)); // f1
            sig.returns.push(AbiParam::new(types::I64));
            total_insns += verify_clif_fn(
                "indexed_and_wide_const",
                &*isa,
                sig,
                |fb| {
                    let p = fb.block_params(fb.current_block().unwrap()).to_vec();
                    let (base, idx32, f0, f1) = (p[0], p[1], p[2], p[3]);
                    let mf = MemFlags::trusted();
                    let ux = fb.ins().uextend(types::I64, idx32);
                    let sx = fb.ins().sextend(types::I64, idx32);
                    let a1 = fb.ins().iadd(base, ux);
                    let a2 = fb.ins().iadd(base, sx);
                    let l1 = fb.ins().load(types::I64, mf, a1, 0);
                    let l2 = fb.ins().load(types::I64, mf, a2, 0);
                    let big = fb.ins().iconst(types::I64, 0x1234_5678_9ABC_DEF0u64 as i64);
                    let neg = fb.ins().iconst(types::I64, -0x0001_0002i64);
                    let fma = fb.ins().fma(f0, f1, f0);
                    let fab = fb.ins().fabs(fma);
                    let fng = fb.ins().fneg(fab);
                    let fi = fb.ins().fcvt_to_sint_sat(types::I64, fng);
                    let eq = fb.ins().icmp(IntCC::Equal, l1, l2);
                    let eq64 = fb.ins().uextend(types::I64, eq);
                    let s1 = fb.ins().iadd(l1, big);
                    let s2 = fb.ins().iadd(l2, neg);
                    let s3 = fb.ins().iadd(s1, s2);
                    let s4 = fb.ins().iadd(s3, fi);
                    let out = fb.ins().iadd(s4, eq64);
                    fb.ins().return_(&[out]);
                },
                &mut seen_mnems,
            );
        }
    }

    assert!(
        seen_mnems.len() >= 45,
        "oracle covered too few distinct A64 mnemonics ({}): {seen_mnems:?}",
        seen_mnems.len()
    );
    assert!(
        total_insns >= 280,
        "oracle checked too few A64 instructions ({total_insns})"
    );
}

/// #3459 — Systematic default-deny sweep across all 65,536 top-16-bit A64 opcode prefixes (4
/// representative low-16 templates = 262,144 words), plus explicit rejection pins for privileged,
/// system, non-hint PAC, MTE, SVE, and SME encodings.
#[test]
fn aarch64_decoder_default_deny_encoding_sweep() {
    // 1. Exhaustive top-16-bit sweep across 4 low-16 bit patterns: never panics, and every
    //    accepted word obeys structural invariants (valid memory width, no empty why on reject).
    let mut accepted = 0usize;
    for lo16 in [0x0000u32, 0x0021, 0x8421, 0xFFFF] {
        for hi16 in 0u32..=0xFFFF {
            let word = (hi16 << 16) | lo16;
            let d = decode(word, 0);
            if d.allowed {
                accepted += 1;
                if let Some(m) = d.mem {
                    assert!(
                        matches!(m.width, 1 | 2 | 4 | 8 | 16 | 32),
                        "accepted word {word:#010x} has invalid mem width {}",
                        m.width
                    );
                }
            } else {
                assert!(
                    !d.why.is_empty(),
                    "rejected word {word:#010x} has empty reason"
                );
            }
        }
    }
    // Sanity check: default-deny rejects the vast majority of the 262,144-word encoding space.
    assert!(
        accepted > 1000 && accepted < 150_000,
        "unexpected accepted count in 262,144-word sweep: {accepted}"
    );

    // 2. Explicit pins for privileged, exception, system, non-hint PAC, MTE, and SVE encodings.
    let must_reject: &[(&str, u32)] = &[
        ("svc #0", 0xD400_0001),
        ("hvc #0", 0xD400_0002),
        ("smc #0", 0xD400_0003),
        ("hlt #0", 0xD440_0000),
        ("dcps1 #0", 0xD4A0_0001),
        ("eret", 0xD69F_03E0),
        ("drps", 0xD6BF_03E0),
        ("mrs x0, tpidr_el0", 0xD53B_D040),
        ("msr tpidr_el0, x0", 0xD51B_D040),
        ("sys #0, c7, c5, #0, x0", 0xD508_7500),
        ("sysl x0, #0, c7, c5, #0", 0xD528_7500),
        ("msr spsel, #1", 0xD500_41BF),
        ("pacia x0, x1 (non-hint reg form)", 0xDAC1_0020),
        ("pacib x0, x1 (non-hint reg form)", 0xDAC1_0420),
        ("autia x0, x1 (non-hint reg form)", 0xDAC1_1020),
        ("autib x0, x1 (non-hint reg form)", 0xDAC1_1420),
        ("braa x0, x1", 0xD71F_0801),
        ("blraa x0, x1", 0xD73F_0801),
        ("ret x0 (non-lr ret)", 0xD65F_0000),
        ("ret x1 (non-lr ret)", 0xD65F_0020),
        ("ldraa x0, [x1]", 0xF820_0420),
        ("stg x0, [x1]", 0xD920_0820),
        ("ldg x0, [x1]", 0xD960_0020),
        ("sve add z0.s, z1.s, z2.s", 0x04A2_0020),
        ("unallocated 0x00010000 (non-UDF)", 0x0001_0000),
        ("unallocated 0xFFFFFFFF", 0xFFFF_FFFF),
    ];
    for &(name, word) in must_reject {
        let d = decode(word, 0);
        assert!(
            !d.allowed,
            "default-deny must reject `{name}` ({word:#010x}), got {d:?}"
        );
    }
}
