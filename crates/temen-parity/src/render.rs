//! Render the two canonical parity & compatibility manifests:
//!
//! 1. **Pure ISA Parity** (`OPS_PARITY.md` + `browser/web/assets/ops_parity.json`) — exhaustive
//!    over `temen_ir::Inst` across `temen-spec` (`OpOracle`), `temen-bytecode`, `temen-jit`, and
//!    `temen-wasm-jit` (`#3355`).
//! 2. **Unified Runtime Compatibility** (`COMPATIBILITY.md` + `browser/web/assets/compatibility.json`)
//!    — capabilities, runtime mechanics, and mode compositions across the `INVARIANTS.md` #14 axes
//!    (`#3356`).

use crate::compat::{
    capability_axes, composition_row, mechanic_axis_cell, summary_counts, Axis, BrowserRunner,
    Capability, Composition, Runner,
};
use crate::probes::Mechanic;
use crate::{catalog, Backend, Status};

// ---- 1. Pure ISA Parity (OPS_PARITY.md + ops_parity.json) ----------------------------------------

/// Render `OPS_PARITY.md` deterministically (pinned by `tests/golden.rs`).
pub fn render_markdown() -> String {
    let ops = catalog();
    let mut s = String::new();

    s.push_str("# Op × backend parity matrix\n\n");
    s.push_str(
        "**Generated — do not edit by hand.** Regenerate with `cargo run -p temen-parity` after \
         changing the manifest (`crates/temen-parity/src/`). This file is the human-readable view \
         of the exhaustive, test-checked classifier in `temen-parity`; `tests/conformance.rs` pins \
         every non-skipped row against what the backends actually compile.\n\n",
    );
    s.push_str(
        "Pure-ISA positions (DESIGN.md §3, INVARIANTS.md #9): **`temen-spec`** (`OpOracle`) \
         defines pure-IR op semantics; **`temen-bytecode`** is the canonical reference executor; \
         **`temen-jit`** (Cranelift) and **`temen-wasm-jit`** are fail-closed accelerators that \
         fold unsupported ops to `Engine::Bytecode`. Runtime capability, durability, concurrency, \
         and mode-composition compatibility live in [`COMPATIBILITY.md`](COMPATIBILITY.md).\n\n",
    );

    s.push_str("## Legend\n\n");
    s.push_str(&format!(
        "- {} **Full** — lowers and executes identically to `OpOracle` / `Bytecode` (modulo unpinned float-NaN bits / backend-local handle indices; DESIGN §3/§3a).\n",
        Status::Full.glyph()
    ));
    s.push_str(&format!(
        "- {} **Declines (parity not expected)** — folds to `Engine::Bytecode` by design (e.g. wasm-JIT leaf accelerator, or ops with no target counterpart).\n",
        Status::Declines.glyph()
    ));
    s.push_str(&format!(
        "- {} **Not yet (parity not achieved)** — a real lowering gap tracked by a cited issue.\n",
        Status::NotYet.glyph()
    ));
    s.push_str(&format!(
        "- {} **Conditional** — Full where a target/build cfg holds, Declines elsewhere (the note names the condition).\n\n",
        Status::Conditional.glyph()
    ));

    let (mut full, mut declines, mut notyet, mut cond, mut unaudited) = (0, 0, 0, 0, 0);
    for op in &ops {
        for b in [Backend::Cranelift, Backend::WasmJit] {
            match op.cells()[b as usize].status {
                Status::Full => full += 1,
                Status::Declines => declines += 1,
                Status::NotYet => notyet += 1,
                Status::Conditional => cond += 1,
                Status::Unaudited => unaudited += 1,
            }
        }
    }
    s.push_str(&format!(
        "**{} ops.** Across the two JIT columns: {} {} Full · {} {} Declines · {} {} Not-yet · {} {} Conditional.\n\n",
        ops.len(),
        full, Status::Full.glyph(),
        declines, Status::Declines.glyph(),
        notyet, Status::NotYet.glyph(),
        cond, Status::Conditional.glyph(),
    ));
    assert_eq!(
        unaudited, 0,
        "every op × backend cell must be classified (zero Unaudited)"
    );

    let mut families: Vec<&'static str> = Vec::new();
    for op in &ops {
        if !families.contains(&op.family) {
            families.push(op.family);
        }
    }

    for fam in families {
        s.push_str(&format!("## {fam}\n\n"));
        s.push_str("| op | temen-spec | temen-bytecode | temen-jit | temen-wasm-jit | notes |\n");
        s.push_str("|----|:----:|:----:|:----:|:----:|-------|\n");
        for op in ops.iter().filter(|o| o.family == fam) {
            let cells = op.cells();
            let mut notes: Vec<&str> = Vec::new();
            for c in &cells {
                if !c.note.is_empty() && !notes.contains(&c.note) {
                    notes.push(c.note);
                }
            }
            s.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | {} |\n",
                op.mnemonic,
                cells[Backend::OpOracle as usize].status.glyph(),
                cells[Backend::Bytecode as usize].status.glyph(),
                cells[Backend::Cranelift as usize].status.glyph(),
                cells[Backend::WasmJit as usize].status.glyph(),
                notes.join("; "),
            ));
        }
        s.push('\n');
    }

    s
}

fn val_type_name(ty: temen_ir::ValType) -> &'static str {
    match ty {
        temen_ir::ValType::I32 => "i32",
        temen_ir::ValType::I64 => "i64",
        temen_ir::ValType::F32 => "f32",
        temen_ir::ValType::F64 => "f64",
        temen_ir::ValType::V128 => "v128",
        temen_ir::ValType::Ref => "ref",
        temen_ir::ValType::Cap => "cap",
    }
}

/// Mechanically format an op's SSA type signature (`(param, ...) -> result`) from its verified
/// catalog module entry, or canonical form for terminators and host/concurrency ops whose catalog
/// row carries a placeholder module.
fn op_signature(op: &crate::Op) -> String {
    use temen_ir::*;
    match &op.focus {
        crate::Focus::Term(t) => match t {
            Terminator::Br { .. } => "(args...) -> !".to_string(),
            Terminator::BrIf { .. } => "(i32, args...) -> !".to_string(),
            Terminator::BrTable { .. } => "(i32) -> !".to_string(),
            Terminator::Return(_) => "(results...) -> !".to_string(),
            Terminator::ReturnCall { .. } => "(args...) -> !".to_string(),
            Terminator::ReturnCallIndirect { .. } => "(i32, args...) -> !".to_string(),
            Terminator::LongJmp { .. } => "(i64, i32) -> !".to_string(),
            Terminator::Unreachable => "() -> !".to_string(),
        },
        crate::Focus::Inst(inst) => {
            if let Some(f) = op.module.funcs.get(op.entry as usize) {
                let params: Vec<&str> = f.params.iter().copied().map(val_type_name).collect();
                let results: Vec<&str> = f.results.iter().copied().map(val_type_name).collect();
                let lhs = format!("({})", params.join(", "));
                let rhs = match results.as_slice() {
                    [] => "()".to_string(),
                    [one] => (*one).to_string(),
                    many => format!("({})", many.join(", ")),
                };
                return format!("{lhs} -> {rhs}");
            }
            match inst {
                Inst::ExportHandle { .. } => "() -> i32".to_string(),
                Inst::ImportAttach { .. } => "(i32) -> ()".to_string(),
                Inst::CapSelfTypeId { .. } => "() -> i64".to_string(),
                Inst::CapSelfCovers { .. } => "(i32) -> i32".to_string(),
                Inst::CallImport { .. } => "(args...) -> results...".to_string(),
                Inst::CallImportDyn { .. } => "(i32, args...) -> results...".to_string(),
                Inst::CallSym { .. } => "(i32, args...) -> results...".to_string(),
                Inst::CapCall { .. } => {
                    let self_ty = CAP_SELF_TYPE_ID;
                    match op.cap_call.unwrap_or((0, 0)) {
                        (crate::capcall::INSTANTIATOR, 0) => "(i32, i64, i64) -> i64".to_string(),
                        (crate::capcall::INSTANTIATOR, 1) => "(i32, i32) -> i64".to_string(),
                        (crate::capcall::INSTANTIATOR, 2) => "(i32, i32) -> i64".to_string(),
                        (crate::capcall::INSTANTIATOR, 3) => "(i32, i32) -> i64".to_string(),
                        (crate::capcall::INSTANTIATOR, 4) => "(i32, i32) -> i64".to_string(),
                        (crate::capcall::INSTANTIATOR, 5) => "(i32, i32, i32) -> i64".to_string(),
                        (crate::capcall::INSTANTIATOR, 6) => {
                            "(i32, i32, i32, i64, i64) -> i64".to_string()
                        }
                        (crate::capcall::INSTANTIATOR, 7) => {
                            "(i32, i32, i64, i64, i32, i64, i64) -> i64".to_string()
                        }
                        (crate::capcall::INSTANTIATOR, 8) => {
                            "(i32, i64, i32, i64, i64) -> i32".to_string()
                        }
                        (crate::capcall::INSTANTIATOR, 9) => "(i32, i32, i32) -> i32".to_string(),
                        (t, o) if t == self_ty && o == crate::capcall::SVC_WAIT => {
                            "(i32, i64) -> i64".to_string()
                        }
                        (t, o) if t == self_ty && o == crate::capcall::CLONE_CALLER => {
                            "(i32) -> i64".to_string()
                        }
                        (t, o) if t == self_ty && o == crate::capcall::REAP => {
                            "(i32, i64, i64) -> i64".to_string()
                        }
                        (t, o) if t == self_ty && o == crate::capcall::FUEL_REMAINING => {
                            "(i32) -> i64".to_string()
                        }
                        (t, o) if t == self_ty && o == crate::capcall::EXEC => {
                            "(i32, i32, i64, i64) -> i64".to_string()
                        }
                        (t, o) if t == self_ty && o == crate::capcall::PARALLELISM => {
                            "(i32) -> i64".to_string()
                        }
                        _ => "(i32, args...) -> results...".to_string(),
                    }
                }
                Inst::ContNew { .. } => "(i32, i64) -> i32".to_string(),
                Inst::ContResume { .. } => "(i32, i64) -> (i32, i64)".to_string(),
                Inst::Suspend { .. } => "(i64) -> i64".to_string(),
                Inst::ThreadSpawn { .. } => "(i32, i64, i64) -> i32".to_string(),
                Inst::ThreadJoin { .. } => "(i32) -> i64".to_string(),
                Inst::SetJmp { .. } => "(i64) -> i32".to_string(),
                _ => "(...) -> (...)".to_string(),
            }
        }
    }
}

/// Concise, exhaustive one-line summary for every `temen_ir::Inst` and `Terminator` variant.
fn op_summary(op: &crate::Op) -> &'static str {
    use temen_ir::*;
    match &op.focus {
        crate::Focus::Inst(inst) => match inst {
            Inst::ConstI32(_) => "32-bit integer constant",
            Inst::ConstI64(_) => "64-bit integer constant",
            Inst::ConstF32(_) => "32-bit IEEE-754 float constant",
            Inst::ConstF64(_) => "64-bit IEEE-754 float constant",
            Inst::ConstV128(_) => "128-bit SIMD vector constant",
            Inst::IntBin { op, .. } => match op {
                BinOp::Add => "wrapping integer addition",
                BinOp::Sub => "wrapping integer subtraction",
                BinOp::Mul => "wrapping integer multiplication",
                BinOp::DivS => "signed integer division (traps on /0 or overflow)",
                BinOp::DivU => "unsigned integer division (traps on /0)",
                BinOp::RemS => "signed integer remainder (traps on /0)",
                BinOp::RemU => "unsigned integer remainder (traps on /0)",
                BinOp::And => "bitwise AND",
                BinOp::Or => "bitwise OR",
                BinOp::Xor => "bitwise XOR",
                BinOp::Shl => "shift left (shift count masked to width)",
                BinOp::ShrS => "arithmetic shift right (sign-extending)",
                BinOp::ShrU => "logical shift right (zero-filling)",
                BinOp::Rotl => "rotate bits left",
                BinOp::Rotr => "rotate bits right",
            },
            Inst::IntBinImm { .. } => "integer binary op with inline immediate",
            Inst::IntCmp { .. } => "integer comparison (returns i32 0 or 1)",
            Inst::IntCmpImm { .. } => "integer comparison against inline immediate",
            Inst::IntUn { op, .. } => match op {
                IntUnOp::Clz => "count leading zero bits",
                IntUnOp::Ctz => "count trailing zero bits",
                IntUnOp::Popcnt => "count set bits (population count)",
                IntUnOp::Extend8S => "sign-extend low 8 bits",
                IntUnOp::Extend16S => "sign-extend low 16 bits",
                IntUnOp::Extend32S => "sign-extend low 32 bits",
            },
            Inst::Convert { op, .. } => match op {
                ConvOp::WrapI64 => "truncate i64 to low 32 bits",
                ConvOp::ExtendI32S => "sign-extend i32 to i64",
                ConvOp::ExtendI32U => "zero-extend i32 to i64",
            },
            Inst::Select { .. } => "branchless conditional select (cond != 0 ? a : b)",
            Inst::FBin { op, .. } => match op {
                FBinOp::Add => "IEEE-754 float addition",
                FBinOp::Sub => "IEEE-754 float subtraction",
                FBinOp::Mul => "IEEE-754 float multiplication",
                FBinOp::Div => "IEEE-754 float division",
                FBinOp::Min => "IEEE-754 minimum (propagates NaN)",
                FBinOp::Max => "IEEE-754 maximum (propagates NaN)",
                FBinOp::Copysign => "copy sign bit from second operand",
            },
            Inst::FUn { op, .. } => match op {
                FUnOp::Abs => "floating-point absolute value",
                FUnOp::Neg => "floating-point negation",
                FUnOp::Sqrt => "floating-point square root",
                FUnOp::Ceil => "round toward +infinity",
                FUnOp::Floor => "round toward -infinity",
                FUnOp::Trunc => "round toward zero",
                FUnOp::Nearest => "round to nearest, ties to even",
            },
            Inst::FCmp { .. } => "IEEE-754 floating-point comparison",
            Inst::Fma { .. } => "fused multiply-add (a * b + c, single rounding)",
            Inst::WideMul { signed: false, .. } => {
                "unsigned 64×64→128 widening multiply returning (lo, hi)"
            }
            Inst::WideMul { signed: true, .. } => {
                "signed 64×64→128 widening multiply returning (lo, hi)"
            }
            Inst::WideAddSub { sub: false, .. } => {
                "128-bit wrapping addition (a_lo, a_hi) + (b_lo, b_hi) -> (lo, hi)"
            }
            Inst::WideAddSub { sub: true, .. } => {
                "128-bit wrapping subtraction (a_lo, a_hi) - (b_lo, b_hi) -> (lo, hi)"
            }
            Inst::FToISat { .. } => "saturating float-to-integer conversion (never traps)",
            Inst::FToITrap { .. } => "trapping float-to-integer conversion (traps on NaN/overflow)",
            Inst::IToFConv { .. } => "integer-to-float or float-width conversion",
            Inst::Cast { .. } => "raw bit-preserving reinterpret between int and float",
            Inst::Load {
                op: LoadOp::V128, ..
            } => "SIMD 128-bit vector load (full, extend, splat, or lane)",
            Inst::Store {
                op: StoreOp::V128, ..
            } => "SIMD 128-bit vector or lane store",
            Inst::Load { .. } => "confined load from guest linear memory",
            Inst::Store { .. } => "confined store to guest linear memory",
            Inst::MemCopy { .. } => "overlap-safe bulk copy bytes within confined linear memory",
            Inst::MemFill { .. } => "bulk fill byte range in confined linear memory",
            Inst::AtomicLoad { .. } => "atomic load from guest memory",
            Inst::AtomicStore { .. } => "atomic store to guest memory",
            Inst::AtomicRmw { .. } => "atomic read-modify-write returning prior value",
            Inst::AtomicCmpxchg { .. } => "atomic compare-and-exchange returning prior value",
            Inst::AtomicFence { .. } => "memory ordering fence",
            Inst::Call { .. } => "direct function call within module",
            Inst::CallIndirect { .. } => "indirect call through function table",
            Inst::RefFunc { .. } => "materialise function reference index",
            Inst::CapCall { .. } => {
                let self_ty = CAP_SELF_TYPE_ID;
                match op.cap_call.unwrap_or((0, 0)) {
                    (crate::capcall::INSTANTIATOR, 0) => "§14 spawn isolated child domain",
                    (crate::capcall::INSTANTIATOR, 1) => "§14 join child domain and collect result",
                    (crate::capcall::INSTANTIATOR, 2) => "§14 non-blocking poll of child domain",
                    (crate::capcall::INSTANTIATOR, 3) => "§14 detach child domain",
                    (crate::capcall::INSTANTIATOR, 4) => "§14 forcibly terminate child domain",
                    (crate::capcall::INSTANTIATOR, 5) => {
                        "§14 obtain handle to child-exported offer"
                    }
                    (crate::capcall::INSTANTIATOR, 6) => {
                        "§14 dynamically grant capability to child"
                    }
                    (crate::capcall::INSTANTIATOR, 7) => {
                        "§14 freeze or live-checkpoint child domain (FREEZE_AUTHORITY)"
                    }
                    (crate::capcall::INSTANTIATOR, 8) => {
                        "§14 thaw snapshot artifact as isolated child domain (FREEZE_AUTHORITY)"
                    }
                    (crate::capcall::INSTANTIATOR, 9) => {
                        "§14 pause or unpause child domain subtree (FREEZE_AUTHORITY)"
                    }
                    (t, o) if t == self_ty && o == crate::capcall::SVC_WAIT => {
                        "§3.6 wait for / poll incoming offer call (timeout=0 polls)"
                    }
                    (t, o) if t == self_ty && o == crate::capcall::CLONE_CALLER => {
                        "POSIX fork: clone caller domain with COW memory"
                    }
                    (t, o) if t == self_ty && o == crate::capcall::REAP => {
                        "POSIX waitpid: reap exited cloned child domain"
                    }
                    (t, o) if t == self_ty && o == crate::capcall::FUEL_REMAINING => {
                        "read remaining instruction fuel in current budget"
                    }
                    (t, o) if t == self_ty && o == crate::capcall::EXEC => {
                        "POSIX execve: replace current domain image in place"
                    }
                    (t, o) if t == self_ty && o == crate::capcall::PARALLELISM => {
                        "query available hardware worker threads for this domain"
                    }
                    _ => "typed capability invocation across domain/host boundary",
                }
            }
            Inst::CallImport { .. } => "call statically declared imported capability op",
            Inst::CallImportDyn { .. } => "call capability op via dynamic handle register",
            Inst::CallSym { .. } => "call linked external symbol (PIC / shared unit)",
            Inst::DataSym { .. } => "resolve address of linked data symbol",
            Inst::DataSelf { .. } => "resolve offset relative to module data base",
            Inst::DataTop => "read end-of-static-data address",
            Inst::RefSym { .. } => "resolve function reference to linked external symbol",
            Inst::ExportHandle { .. } => "obtain handle to module-exported interface",
            Inst::ImportAttach { .. } => "attach runtime capability handle to import slot",
            Inst::CapSelfTypeId { .. } => "§3.5 inspect interface type_id of a capability handle",
            Inst::CapSelfCovers { .. } => "§3.5 check whether handle satisfies required type_id",
            Inst::VcpuTlsGet => "read per-vCPU thread-local word",
            Inst::VcpuTlsSet { .. } => "write per-vCPU thread-local word",
            Inst::ContNew { .. } => "§12 allocate new stackful fiber/continuation",
            Inst::ContResume { .. } => "§12 resume suspended fiber until yield or return",
            Inst::Suspend { .. } => "§12 suspend current fiber and yield values to resumer",
            Inst::ThreadSpawn { .. } => "§12 spawn OS/scheduled guest thread in same domain",
            Inst::ThreadJoin { .. } => "§12 join guest thread and receive its result",
            Inst::MemoryWait { .. } => "§12 futex wait while memory word equals expected",
            Inst::MemoryNotify { .. } => "§12 futex wake up to N waiters on memory address",
            Inst::SetJmp { .. } => "save non-local jump state (C setjmp)",
            Inst::Splat { .. } => "broadcast scalar value to all SIMD lanes",
            Inst::ExtractLane { .. } => "extract scalar lane from v128 vector",
            Inst::ReplaceLane { .. } => "replace single lane in v128 vector",
            Inst::VShift { .. } => "lane-wise SIMD integer shift",
            Inst::VUn { op, .. } => match op {
                VUnOp::Int(..) => "lane-wise SIMD integer unary op (abs / neg)",
                VUnOp::Float(..) => "lane-wise SIMD floating-point unary op",
                VUnOp::Widen(..) => "widen half of SIMD integer lanes to 2× width",
                VUnOp::Convert(_) => "lane-wise SIMD int↔float or float-width conversion",
                VUnOp::Popcnt => "lane-wise i8x16 population count",
                VUnOp::ExtAddPairwise { .. } => "pairwise widening adjacent-lane sum",
                VUnOp::Not => "128-bit bitwise NOT",
            },
            Inst::VBin { op, .. } => match op {
                VBinOp::Int(..) => "lane-wise SIMD integer arithmetic / min / max",
                VBinOp::IntCmp(..) => "lane-wise SIMD integer comparison (mask of 0 / -1)",
                VBinOp::Float(..) => "lane-wise SIMD floating-point binary op",
                VBinOp::FloatCmp(..) => "lane-wise SIMD float comparison (mask of 0 / -1)",
                VBinOp::Sat(..) => "lane-wise saturating SIMD integer add/sub",
                VBinOp::Narrow(..) => "saturating narrow of two SIMD vectors into half-width lanes",
                VBinOp::PMinMax(..) => "lane-wise pseudo-min / pseudo-max (a < b ? a : b)",
                VBinOp::Avgr(_) => "lane-wise unsigned rounding average ((a + b + 1) >> 1)",
                VBinOp::Dot => "pairwise i16x8 signed multiply-add into i32x4",
                VBinOp::DotI8 => "relaxed-SIMD i8x16 dot product into i16x8 / i32x4",
                VBinOp::ExtMul(..) => "widening lane-wise SIMD integer multiply",
                VBinOp::Q15MulrSat => "saturating Q15 fixed-point rounding multiply",
                VBinOp::Bit(_) => "128-bit bitwise vector op (and / andnot / or / xor)",
                VBinOp::Swizzle => "dynamic byte-lane permute (out-of-range index → 0)",
            },
            Inst::VTernary { op, .. } => match op {
                VTernaryOp::Bitselect => "per-bit conditional select using mask vector",
                VTernaryOp::Fma { .. } => "relaxed-SIMD fused multiply-add across float lanes",
            },
            Inst::VReduce { op, .. } => match op {
                VReduceOp::AnyTrue => "return 1 if any bit in v128 is non-zero",
                VReduceOp::AllTrue(_) => "return 1 if every lane in v128 is non-zero",
                VReduceOp::Bitmask(_) => "pack top sign bit of each SIMD lane into an i32",
            },
            Inst::Shuffle { .. } => "permute 16 bytes from two v128 vectors via constant indices",
        },
        crate::Focus::Term(term) => match term {
            Terminator::Br { .. } => "unconditional branch to target block with SSA args",
            Terminator::BrIf { .. } => "conditional branch on non-zero i32 condition",
            Terminator::BrTable { .. } => "indexed jump table branch (out-of-range → default)",
            Terminator::Return(_) => "return values from current function",
            Terminator::ReturnCall { .. } => "guaranteed direct tail call",
            Terminator::ReturnCallIndirect { .. } => "guaranteed indirect tail call via table",
            Terminator::LongJmp { .. } => "restore non-local jump state (C longjmp)",
            Terminator::Unreachable => "unconditional trap (unreachable control flow)",
        },
    }
}

/// Render `browser/web/assets/ops_parity.json` (pinned by `tests/golden.rs`).
pub fn render_json() -> String {
    let ops = catalog();
    let mut s = String::new();

    s.push_str("{\n");
    s.push_str("  \"_generated\": \"do not edit by hand — `cargo run -p temen-parity`\",\n");
    s.push_str("  \"backends\": [");
    for (i, b) in Backend::ALL.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&format!("\"{}\"", b.short()));
    }
    s.push_str("],\n");
    write_statuses(&mut s);
    s.push_str("  \"ops\": [\n");
    for (i, op) in ops.iter().enumerate() {
        let cells = op.cells();
        let sig = op_signature(op);
        let summary = op_summary(op);
        s.push_str("    { \"op\": ");
        json_str(&mut s, &op.mnemonic);
        s.push_str(", \"family\": ");
        json_str(&mut s, op.family);
        s.push_str(", \"sig\": ");
        json_str(&mut s, &sig);
        s.push_str(", \"summary\": ");
        json_str(&mut s, summary);
        s.push_str(", \"cells\": [");
        for (j, c) in cells.iter().enumerate() {
            if j > 0 {
                s.push_str(", ");
            }
            s.push_str(&format!("\"{}\"", c.status.id()));
        }
        s.push_str("], \"notes\": [");
        let mut notes: Vec<&str> = Vec::new();
        for c in &cells {
            if !c.note.is_empty() && !notes.contains(&c.note) {
                notes.push(c.note);
            }
        }
        for (j, n) in notes.iter().enumerate() {
            if j > 0 {
                s.push_str(", ");
            }
            json_str(&mut s, n);
        }
        s.push_str("] }");
        s.push_str(if i + 1 == ops.len() { "\n" } else { ",\n" });
    }
    s.push_str("  ]\n}\n");
    s
}

// ---- 2. Unified Runtime Compatibility (COMPATIBILITY.md + compatibility.json) --------------------

/// Render `COMPATIBILITY.md` — the single post-consolidation runtime compatibility matrix
/// replacing both `FRONTIER.md` and `RUN_MODES.md` (`#3356`, `INVARIANTS.md` #14 & #15).
pub fn render_compat_markdown() -> String {
    let mut s = String::new();
    let (full, cond, decl, notyet, unau) = summary_counts();
    let total = full + cond + decl + notyet + unau;
    let audited = total - unau;

    s.push_str("# Runtime compatibility matrix\n\n");
    s.push_str(
        "**Generated — do not edit by hand.** Regenerate with `cargo run -p temen-parity`. The \
         manifest and portable `wasm32`-clean probe definitions live in \
         `crates/temen-parity/src/compat.rs` and `crates/temen-parity/src/probes.rs`; \
         `crates/temen-parity/tests/compat_conformance.rs` pins every audited native cell \
         bidirectionally (unexpected failures break CI, and passing runs with a stale 🚧 gap \
         break CI).\n\n",
    );
    s.push_str(
        "This matrix replaces the pre-consolidation `FRONTIER.md` and `RUN_MODES.md` split with \
         one canonical view over `temen-runtime` (`INVARIANTS.md` #14, #15). Pure-ISA op lowering \
         lives in [`OPS_PARITY.md`](OPS_PARITY.md).\n\n",
    );
    s.push_str(&format!(
        "**{audited} of {total} cells audited** ({full} {} Full · {cond} {} Conditional · {decl} {} Declines · {notyet} {} Not-yet · {unau} {} Unaudited — enforced across Linux x86-64, macOS aarch64, Windows x86-64, and wasm32 Node/Chromium). Every 🚧 cell cites its open issue.\n\n",
        Status::Full.glyph(),
        Status::Conditional.glyph(),
        Status::Declines.glyph(),
        Status::NotYet.glyph(),
        Status::Unaudited.glyph(),
    ));

    // Legend.
    s.push_str("## Legend\n\n");
    s.push_str(&format!(
        "- {} **Full** — verified identical to the reference `Bytecode (Coop)` executor\n",
        Status::Full.glyph()
    ));
    s.push_str(&format!(
        "- {} **Conditional** — holds where the noted target/grant condition holds\n",
        Status::Conditional.glyph()
    ));
    s.push_str(&format!("- {} **Declines** — deliberately unsupported by design (leaf fold, cut boundary, or capability isolation)\n", Status::Declines.glyph()));
    s.push_str(&format!(
        "- {} **Not yet** — a real gap citing its open GitHub issue\n",
        Status::NotYet.glyph()
    ));
    s.push_str(&format!(
        "- {} **Unaudited** — no automated conformance runner enforces this column yet\n\n",
        Status::Unaudited.glyph()
    ));

    // Axes legend.
    s.push_str("## Axes (`INVARIANTS.md` #14)\n\n");
    for a in Axis::ALL {
        let tag = if a.conformed() {
            " *(conformance-tested)*"
        } else {
            " *(planned: `#3357`)*"
        };
        s.push_str(&format!("- **{}** — {}{tag}\n", a.short(), a.question()));
    }
    s.push('\n');

    // Section 1: Capabilities.
    s.push_str("## 1. Capabilities (exhaustive over `temen_ir::cap_id` + powerbox kinds)\n\n");
    s.push_str("| capability |");
    for a in Axis::ALL {
        s.push_str(&format!(" {} |", a.short()));
    }
    s.push('\n');
    s.push_str("|----|");
    for _ in Axis::ALL {
        s.push_str(":----:|");
    }
    s.push('\n');
    for cap in Capability::ALL {
        let cells = capability_axes(cap);
        s.push_str(&format!("| `{}` |", cap.name()));
        for c in cells {
            s.push_str(&format!(" {} |", c.status.glyph()));
        }
        s.push('\n');
    }
    s.push('\n');

    // Capability notes (non-empty, non-trivial).
    s.push_str("### Capability notes\n\n");
    for cap in Capability::ALL {
        let cells = capability_axes(cap);
        let noted: Vec<(Axis, crate::Cell)> = Axis::ALL
            .into_iter()
            .zip(cells)
            .filter(|(a, c)| {
                !c.note.is_empty() && !matches!(a, Axis::Browser | Axis::WasmJit | Axis::Targets)
            })
            .collect();
        if noted.is_empty() {
            continue;
        }
        s.push_str(&format!("**`{}`**\n", cap.name()));
        for (axis, c) in noted {
            s.push_str(&format!(
                "- *{}* {} — {}\n",
                axis.short(),
                c.status.glyph(),
                c.note
            ));
        }
        s.push('\n');
    }

    // Section 2: Runtime Mechanics.
    s.push_str("## 2. Runtime mechanics (portable probes across execution axes)\n\n");
    s.push_str("| a guest that… |");
    for a in Axis::EXEC {
        s.push_str(&format!(" {} |", a.short()));
    }
    s.push('\n');
    s.push_str("|----|");
    for _ in Axis::EXEC {
        s.push_str(":----:|");
    }
    s.push('\n');
    for m in Mechanic::ALL {
        s.push_str(&format!("| {} |", m.label()));
        for a in Axis::EXEC {
            let (st, _) = mechanic_axis_cell(m, a);
            s.push_str(&format!(" {} |", st.glyph()));
        }
        s.push('\n');
    }
    s.push('\n');

    // Mechanic notes.
    s.push_str("### Mechanic notes\n\n");
    for m in Mechanic::ALL {
        let noted: Vec<(Axis, Status, String)> = Axis::EXEC
            .into_iter()
            .filter(|a| !matches!(a, Axis::Browser | Axis::WasmJit | Axis::Targets))
            .filter_map(|a| {
                let (st, note) = mechanic_axis_cell(m, a);
                (!note.is_empty()).then_some((a, st, note))
            })
            .collect();
        if noted.is_empty() {
            continue;
        }
        s.push_str(&format!("**{}**\n", m.label()));
        for (a, st, note) in noted {
            s.push_str(&format!("- *{}* {} — {note}\n", a.short(), st.glyph()));
        }
        s.push('\n');
    }

    // Section 3: Mode Compositions.
    s.push_str("## 3. Mode compositions\n\n");
    s.push_str(
        "Explicit orthogonal mode combinations, with `passed / total` probe counts derived \
         mechanically from the same conformance runners (no hand-maintained `config_exception` \
         prose).\n\n",
    );
    s.push_str("| composition | status | probes | notes |\n");
    s.push_str("|----|:----:|:----:|-------|\n");
    for comp in Composition::ALL {
        let row = composition_row(comp);
        let counts = match row.counts {
            Some((p, t)) => format!("{p}/{t}"),
            None => "—".to_string(),
        };
        s.push_str(&format!(
            "| {} | {} | {} | {} |\n",
            row.composition.label(),
            row.status.glyph(),
            counts,
            row.note,
        ));
    }
    s.push('\n');

    // Active native & browser conformance runners.
    s.push_str("## Conformance runners\n\n");
    s.push_str("### Native (`crates/temen-parity/tests/compat_conformance.rs` · Linux / macOS / Windows)\n\n");
    for r in Runner::NATIVE_ALL {
        s.push_str(&format!("- **{}**\n", r.label()));
    }
    s.push_str(
        "\n### Browser (`browser/src/compat_runner.rs` · wasm32 Node / Chromium / wasmi)\n\n",
    );
    for br in BrowserRunner::ALL {
        s.push_str(&format!("- **{}**\n", br.label()));
    }
    s.push('\n');

    s
}

/// Render `browser/web/assets/compatibility.json` for `browser/web/parity.html` (pinned by
/// `tests/golden.rs`).
pub fn render_compat_json() -> String {
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str("  \"_generated\": \"do not edit by hand — `cargo run -p temen-parity`\",\n");

    // Axes.
    s.push_str("  \"axes\": [\n");
    for (i, a) in Axis::ALL.iter().enumerate() {
        s.push_str("    { \"id\": ");
        json_str(&mut s, a.id());
        s.push_str(", \"short\": ");
        json_str(&mut s, a.short());
        s.push_str(", \"question\": ");
        json_str(&mut s, a.question());
        s.push_str(", \"conformed\": ");
        s.push_str(if a.conformed() { "true" } else { "false" });
        s.push_str(" }");
        s.push_str(if i + 1 == Axis::ALL.len() {
            "\n"
        } else {
            ",\n"
        });
    }
    s.push_str("  ],\n");

    write_statuses(&mut s);

    // Capabilities.
    s.push_str("  \"capabilities\": [\n");
    for (i, &cap) in Capability::ALL.iter().enumerate() {
        let cells = capability_axes(cap);
        s.push_str("    { \"id\": ");
        json_str(&mut s, cap.id());
        s.push_str(", \"name\": ");
        json_str(&mut s, cap.name());
        s.push_str(", \"cells\": [");
        for (j, c) in cells.iter().enumerate() {
            if j > 0 {
                s.push_str(", ");
            }
            s.push_str("{ \"status\": \"");
            s.push_str(c.status.id());
            s.push_str("\", \"note\": ");
            json_str(&mut s, c.note);
            s.push_str(" }");
        }
        s.push_str("] }");
        s.push_str(if i + 1 == Capability::ALL.len() {
            "\n"
        } else {
            ",\n"
        });
    }
    s.push_str("  ],\n");

    // Exec axes indices for Mechanics.
    s.push_str("  \"exec_axes\": [");
    for (i, a) in Axis::EXEC.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        json_str(&mut s, a.id());
    }
    s.push_str("],\n");

    // Mechanics.
    s.push_str("  \"mechanics\": [\n");
    for (i, &m) in Mechanic::ALL.iter().enumerate() {
        s.push_str("    { \"id\": ");
        json_str(&mut s, m.id());
        s.push_str(", \"label\": ");
        json_str(&mut s, m.label());
        s.push_str(", \"description\": ");
        json_str(&mut s, m.description());
        s.push_str(", \"cells\": [");
        for (j, &a) in Axis::EXEC.iter().enumerate() {
            if j > 0 {
                s.push_str(", ");
            }
            let (st, note) = mechanic_axis_cell(m, a);
            s.push_str("{ \"status\": \"");
            s.push_str(st.id());
            s.push_str("\", \"note\": ");
            json_str(&mut s, &note);
            s.push_str(" }");
        }
        s.push_str("] }");
        s.push_str(if i + 1 == Mechanic::ALL.len() {
            "\n"
        } else {
            ",\n"
        });
    }
    s.push_str("  ],\n");

    // Compositions.
    s.push_str("  \"compositions\": [\n");
    for (i, &comp) in Composition::ALL.iter().enumerate() {
        let row = composition_row(comp);
        s.push_str("    { \"id\": ");
        json_str(&mut s, row.composition.id());
        s.push_str(", \"label\": ");
        json_str(&mut s, row.composition.label());
        s.push_str(", \"status\": \"");
        s.push_str(row.status.id());
        s.push('"');
        if let Some((p, t)) = row.counts {
            s.push_str(&format!(", \"passed\": {p}, \"total\": {t}"));
        } else {
            s.push_str(", \"passed\": null, \"total\": null");
        }
        s.push_str(", \"note\": ");
        json_str(&mut s, &row.note);
        s.push_str(" }");
        s.push_str(if i + 1 == Composition::ALL.len() {
            "\n"
        } else {
            ",\n"
        });
    }
    s.push_str("  ]\n}\n");
    s
}

// ---- Shared JSON helpers -------------------------------------------------------------------------

fn write_statuses(s: &mut String) {
    s.push_str("  \"statuses\": {\n");
    let all = [
        (
            Status::Full,
            "Full",
            "Verified identical to the canonical Bytecode (Coop) reference.",
        ),
        (
            Status::Declines,
            "Declines (by design)",
            "Deliberately unsupported on this tier or boundary (leaf fold, isolation, or non-durable external state).",
        ),
        (
            Status::NotYet,
            "Not yet",
            "Known gap tracked by a cited GitHub issue.",
        ),
        (
            Status::Conditional,
            "Conditional",
            "Full where the noted target, grant, or build condition holds.",
        ),
        (
            Status::Unaudited,
            "Unaudited",
            "No automated conformance runner enforces this cell yet.",
        ),
    ];
    for (i, (st, label, desc)) in all.iter().enumerate() {
        s.push_str(&format!(
            "    \"{}\": {{ \"glyph\": \"{}\", \"label\": ",
            st.id(),
            st.glyph(),
        ));
        json_str(s, label);
        s.push_str(", \"desc\": ");
        json_str(s, desc);
        s.push_str(" }");
        s.push_str(if i + 1 == all.len() { "\n" } else { ",\n" });
    }
    s.push_str("  },\n");
}

fn json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}
