//! Cooperative freeze preemption and multi-frame `FrameSnap` unwind for `temen-wasm-jit` (`#3547`).
//!
//! Because Wasm call stacks cannot be walked from outside Wasm, a freezable emitted module
//! (`BounceHost::freezable == true`) cooperatively unwinds its own frames into a bounded host-owned
//! linear-memory capture buffer whenever a freeze is requested:
//!
//! 1. **Zero extra hot-path branches in loops:** `emit_fuel_check` already runs at every function
//!    entry and taken back-edge. When `fuel < 0`, `env.trap(TRAP_OUT_OF_FUEL)` runs; if a freeze is
//!    pending, the host writes `ENV_FREEZE_STATE_OFF = 1`, arms `ENV_FREEZE_CUR_OFF` /
//!    `ENV_FREEZE_END_OFF`, and returns without refilling `fuel`.
//! 2. **Leaf capture:** the cold `fuel < 0` block checks `i32.load(env + ENV_FREEZE_STATE_OFF) == 1`,
//!    serializes the canonical live SSA values for `(unit_id, func, block, inst)` into linear
//!    memory (bounds-checked against `ENV_FREEZE_END_OFF`), and `return`s dummy zero values while
//!    leaving `fuel < 0` and `ENV_FREEZE_STATE_OFF == 1`.
//! 3. **Caller unwind:** after every `Call` / `CallIndirect` / cross-tier bounce, one predicted-not-
//!    taken `fuel < 0` check enters a cold block that checks `ENV_FREEZE_STATE_OFF == 1`, appends
//!    that caller frame `(unit_id, func, block, call_inst_idx)` with all SSA values live strictly
//!    after the call, and `return`s dummy zeroes up the chain until the outermost call returns to
//!    the host.
//! 4. **Host decode:** [`decode_freeze_frames`] reads the linear-memory buffer, reverses the
//!    leaf-first records into canonical bottom-to-top `[entry, ..., leaf]` order, and omits zero
//!    values to match `temen-bytecode` / Cranelift's canonical sparse `FrameSnap`.

use super::*;
use temen_ir::frame_layout::{compute_func_regs, FuncRegLayout};

/// Fixed 20-byte header per captured frame in the linear-memory freeze buffer:
/// `[unit_id: u32, func: u32, block: u32, inst: u32, n_entries: u32]`.
pub const FREEZE_FRAME_HEADER_BYTES: usize = 20;
/// Fixed 24-byte slot per captured live SSA value:
/// `[reg_idx: u32, tag: u32, lo: u64, hi: u64]`.
pub const FREEZE_ENTRY_BYTES: usize = 24;

/// `ENV_FREEZE_STATE_OFF` value: normal execution.
pub const FREEZE_STATE_NONE: i32 = 0;
/// `ENV_FREEZE_STATE_OFF` value: cooperative freeze unwind in progress.
pub const FREEZE_STATE_UNWINDING: i32 = 1;
/// `ENV_FREEZE_STATE_OFF` value: linear-memory capture buffer overflowed (fail-closed trap).
pub const FREEZE_STATE_OVERFLOW: i32 = 2;

const TAG_I32: u32 = 0;
const TAG_I64: u32 = 1;
const TAG_F32: u32 = 2;
const TAG_F64: u32 = 3;
const TAG_V128: u32 = 4;
const TAG_REF: u32 = 5;
const TAG_CAP: u32 = 6;

/// Dependency-free decoded SSA register value matching `temen_snapshot::runtime::FrameVal` 1:1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawCapturedVal {
    I32(i32),
    I64(i64),
    F32(u32),
    F64(u64),
    V128([u8; 16]),
    Ref(u64),
    Cap(i32),
}

/// Dependency-free decoded frame matching `temen_snapshot::runtime::FrameSnap` 1:1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawCapturedFrame {
    pub unit_id: u32,
    pub func: u32,
    pub block: u32,
    pub inst: u32,
    pub values: Vec<(u32, RawCapturedVal)>,
}

/// Decode a linear-memory freeze capture buffer written by cooperative `temen-wasm-jit` unwind
/// into canonical bottom-to-top `[entry, ..., leaf]` frames with sparse non-zero values.
pub fn decode_freeze_frames(buf: &[u8]) -> Result<Vec<RawCapturedFrame>, &'static str> {
    let mut off = 0usize;
    let mut frames = Vec::new();
    while off < buf.len() {
        if buf.len() - off < FREEZE_FRAME_HEADER_BYTES {
            return Err("truncated wasm-jit freeze frame header");
        }
        let unit_id = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
        let func = u32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap());
        let block = u32::from_le_bytes(buf[off + 8..off + 12].try_into().unwrap());
        let inst = u32::from_le_bytes(buf[off + 12..off + 16].try_into().unwrap());
        let n_entries = u32::from_le_bytes(buf[off + 16..off + 20].try_into().unwrap()) as usize;
        off += FREEZE_FRAME_HEADER_BYTES;

        let entries_bytes = n_entries
            .checked_mul(FREEZE_ENTRY_BYTES)
            .ok_or("wasm-jit freeze frame entry count overflow")?;
        if buf.len() - off < entries_bytes {
            return Err("truncated wasm-jit freeze frame entries");
        }
        let mut values = Vec::with_capacity(n_entries);
        for _ in 0..n_entries {
            let reg = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
            let tag = u32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap());
            let payload = &buf[off + 8..off + 24];
            off += FREEZE_ENTRY_BYTES;
            match tag {
                TAG_I32 => {
                    let v = i32::from_le_bytes(payload[0..4].try_into().unwrap());
                    if v != 0 {
                        values.push((reg, RawCapturedVal::I32(v)));
                    }
                }
                TAG_I64 => {
                    let v = i64::from_le_bytes(payload[0..8].try_into().unwrap());
                    if v != 0 {
                        values.push((reg, RawCapturedVal::I64(v)));
                    }
                }
                TAG_F32 => {
                    let bits = u32::from_le_bytes(payload[0..4].try_into().unwrap());
                    if bits != 0 {
                        values.push((reg, RawCapturedVal::F32(bits)));
                    }
                }
                TAG_F64 => {
                    let bits = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                    if bits != 0 {
                        values.push((reg, RawCapturedVal::F64(bits)));
                    }
                }
                TAG_V128 => {
                    let bytes: [u8; 16] = payload.try_into().unwrap();
                    if bytes != [0u8; 16] {
                        values.push((reg, RawCapturedVal::V128(bytes)));
                    }
                }
                TAG_REF => {
                    let v = u64::from_le_bytes(payload[0..8].try_into().unwrap());
                    if v != 0 {
                        values.push((reg, RawCapturedVal::Ref(v)));
                    }
                }
                TAG_CAP => {
                    let v = i32::from_le_bytes(payload[0..4].try_into().unwrap());
                    if v != 0 {
                        values.push((reg, RawCapturedVal::Cap(v)));
                    }
                }
                _ => return Err("invalid value tag in wasm-jit freeze buffer"),
            }
        }
        frames.push(RawCapturedFrame {
            unit_id,
            func,
            block,
            inst,
            values,
        });
    }
    if frames.is_empty() {
        return Err("empty wasm-jit freeze capture buffer");
    }
    // Frames are pushed leaf-first -> caller-last during cooperative unwind; reverse to canonical
    // bottom-to-top `[entry, ..., leaf]` order matching `ContextFramesSnap`.
    frames.reverse();
    Ok(frames)
}

/// Specific IR point where a cold wasm-JIT freeze stub captures live SSA values.
pub(crate) enum WasmFreezeSite<'a> {
    /// Function-entry safepoint before block 0: captures `(0, 0)` with function params.
    Entry,
    /// Taken back-edge safepoint `from_block -> target(args)`: captures `(target, 0)` with
    /// `target`'s block params (still in `args` source locals) and dominating live-in captures.
    BackEdge {
        target: u32,
        args: &'a [temen_ir::ValIdx],
    },
    /// Post-call unwind site at `(block_idx, inst_idx)` for `Call` / `CallIndirect`: captures all
    /// SSA values live strictly after `inst_idx` in `block_idx` (results are not live yet; the
    /// callee frame sits above this frame on thaw and supplies them upon return).
    PostCall {
        block_idx: usize,
        inst_idx: usize,
        next_val: usize,
        last_use: &'a [usize],
        anc_last: &'a [(usize, usize)],
        through: &'a [usize],
    },
}

/// Per-function precomputed register layout and CFG liveness for cold cooperative freeze capture.
pub(crate) struct WasmFreezeCtx {
    pub func_idx: u32,
    pub unit_id: u32,
    pub layout: FuncRegLayout,
    pub params: Vec<ValType>,
    pub results: Vec<ValType>,
    pub value_types: Vec<ValType>,
    /// Immediate dominator per block (`idom[0] == 0`; `u32::MAX` if unreachable).
    idom: Vec<u32>,
    /// Deduplicated sorted flat `ValIdx`s used in a block other than their defining block.
    captures: Vec<u32>,
    words: usize,
    live_in: Vec<u64>,
}

impl WasmFreezeCtx {
    pub(crate) fn new(
        m: &Module,
        func_idx: u32,
        f: &Func,
        unit_id: u32,
        value_types: Vec<ValType>,
    ) -> Option<Self> {
        let layout = compute_func_regs(m, f)?;
        let n = f.blocks.len();
        let idom = compute_idom(f);

        let mut captures: Vec<u32> = Vec::new();
        for (bi, blk) in f.blocks.iter().enumerate() {
            let bi_u32 = bi as u32;
            let mut note = |v: &u32| {
                if let Some(&ab) = layout.val_def_blk.get(*v as usize) {
                    if ab != bi_u32 && (ab as usize) < n {
                        captures.push(*v);
                    }
                }
            };
            for inst in f.insts_of(blk) {
                inst.for_each_operand(&f.vals, &f.cap_calls, &mut note);
            }
            blk.term.for_each_operand(&f.vals, &f.edges, &mut note);
        }
        captures.sort_unstable();
        captures.dedup();
        let words = captures.len().div_ceil(64);
        let mut live_in = vec![0u64; n * words];
        if words > 0 {
            let mut use_bits = vec![0u64; n * words];
            let mut def_bits = vec![0u64; n * words];
            for (k, &v) in captures.iter().enumerate() {
                let ab = layout.val_def_blk[v as usize] as usize;
                def_bits[ab * words + (k / 64)] |= 1u64 << (k % 64);
            }
            for (bi, blk) in f.blocks.iter().enumerate() {
                let bi_u32 = bi as u32;
                let row = bi * words;
                let mut note = |v: &u32| {
                    if let Some(&ab) = layout.val_def_blk.get(*v as usize) {
                        if ab != bi_u32 {
                            if let Ok(k) = captures.binary_search(v) {
                                use_bits[row + (k / 64)] |= 1u64 << (k % 64);
                            }
                        }
                    }
                };
                for inst in f.insts_of(blk) {
                    inst.for_each_operand(&f.vals, &f.cap_calls, &mut note);
                }
                blk.term.for_each_operand(&f.vals, &f.edges, &mut note);
            }
            let mut live_out = vec![0u64; n * words];
            let mut succs: Vec<Vec<usize>> = Vec::with_capacity(n);
            for blk in &f.blocks {
                let mut s = Vec::new();
                for (target, _) in blk.term.edges(&f.vals, &f.edges) {
                    let t = target as usize;
                    if t < n && !s.contains(&t) {
                        s.push(t);
                    }
                }
                succs.push(s);
            }
            let mut changed = true;
            while changed {
                changed = false;
                for bi in (0..n).rev() {
                    let row = bi * words;
                    for w in 0..words {
                        let mut out_w = 0u64;
                        for &s in &succs[bi] {
                            out_w |= live_in[s * words + w];
                        }
                        let in_w = use_bits[row + w] | (out_w & !def_bits[row + w]);
                        if out_w != live_out[row + w] || in_w != live_in[row + w] {
                            live_out[row + w] = out_w;
                            live_in[row + w] = in_w;
                            changed = true;
                        }
                    }
                }
            }
        }

        Some(Self {
            func_idx,
            unit_id,
            layout,
            params: f.params.clone(),
            results: f.results.clone(),
            value_types,
            idom,
            captures,
            words,
            live_in,
        })
    }

    fn strictly_dominates(&self, a: usize, mut b: usize) -> bool {
        if a == b || b >= self.idom.len() || self.idom[b] == u32::MAX {
            return false;
        }
        while b != 0 {
            let p = self.idom[b] as usize;
            if p == a {
                return true;
            }
            if p == b || p == u32::MAX as usize {
                return false;
            }
            b = p;
        }
        false
    }

    fn for_each_live_in(&self, bi: usize, mut cb: impl FnMut(u32)) {
        if self.words == 0 {
            return;
        }
        let row = bi * self.words;
        for w in 0..self.words {
            let mut bits = self.live_in[row + w];
            while bits != 0 {
                let tz = bits.trailing_zeros() as usize;
                let k = w * 64 + tz;
                if let Some(&v) = self.captures.get(k) {
                    cb(v);
                }
                bits &= bits - 1;
            }
        }
    }
}

/// Cooper–Harvey–Kennedy iterative immediate dominator algorithm on `f`'s CFG.
fn compute_idom(f: &Func) -> Vec<u32> {
    let n = f.blocks.len();
    if n == 0 {
        return Vec::new();
    }
    let mut rpo = Vec::with_capacity(n);
    let mut visited = vec![false; n];
    let mut stack: Vec<(usize, usize)> = Vec::new();
    let mut succs: Vec<Vec<usize>> = Vec::with_capacity(n);
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, blk) in f.blocks.iter().enumerate() {
        let mut s = Vec::new();
        for (target, _) in blk.term.edges(&f.vals, &f.edges) {
            let t = target as usize;
            if t < n && !s.contains(&t) {
                s.push(t);
                preds[t].push(bi);
            }
        }
        succs.push(s);
    }
    visited[0] = true;
    stack.push((0, 0));
    while let Some((u, idx)) = stack.last_mut() {
        let u = *u;
        if *idx < succs[u].len() {
            let v = succs[u][*idx];
            *idx += 1;
            if !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            rpo.push(u);
            stack.pop();
        }
    }
    rpo.reverse();
    let mut rpo_num = vec![usize::MAX; n];
    for (pos, &b) in rpo.iter().enumerate() {
        rpo_num[b] = pos;
    }

    let mut idom = vec![u32::MAX; n];
    idom[0] = 0;
    let intersect = |mut a: usize, mut b: usize, idom: &[u32]| -> usize {
        while a != b {
            while rpo_num[a] > rpo_num[b] {
                a = idom[a] as usize;
            }
            while rpo_num[b] > rpo_num[a] {
                b = idom[b] as usize;
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in rpo.iter().skip(1) {
            let mut new_idom = u32::MAX;
            for &p in &preds[b] {
                if idom[p] != u32::MAX {
                    new_idom = if new_idom == u32::MAX {
                        p as u32
                    } else {
                        intersect(p, new_idom as usize, &idom) as u32
                    };
                }
            }
            if new_idom != u32::MAX && idom[b] != new_idom {
                idom[b] = new_idom;
                changed = true;
            }
        }
    }
    idom
}

fn val_type_tag(ty: ValType) -> u32 {
    match ty {
        ValType::I32 => TAG_I32,
        ValType::I64 => TAG_I64,
        ValType::F32 => TAG_F32,
        ValType::F64 => TAG_F64,
        ValType::V128 => TAG_V128,
        ValType::Ref => TAG_REF,
        ValType::Cap => TAG_CAP,
    }
}

fn emit_dummy_zero(code: &mut Vec<u8>, ty: ValType) {
    match ty {
        ValType::I32 | ValType::Cap => {
            code.push(OP_I32_CONST);
            sleb32(code, 0);
        }
        ValType::I64 | ValType::Ref => {
            code.push(OP_I64_CONST);
            sleb64(code, 0);
        }
        ValType::F32 => {
            code.push(0x43); // f32.const 0.0
            code.extend_from_slice(&0u32.to_le_bytes());
        }
        ValType::F64 => {
            code.push(0x44); // f64.const 0.0
            code.extend_from_slice(&0u64.to_le_bytes());
        }
        ValType::V128 => {
            emit_simd(code, 12); // v128.const 0
            code.extend_from_slice(&[0u8; 16]);
        }
    }
}

/// Emit the cold capture-and-unwind body for `site` (must be called only when `cx.freeze` is
/// `Some` and `ENV_FREEZE_STATE_OFF == FREEZE_STATE_UNWINDING`). Writes the frame record into the
/// bounded linear-memory freeze buffer and executes `return` with dummy zero results.
pub(crate) fn emit_freeze_capture_and_return(
    cx: &FnCtx,
    code: &mut Vec<u8>,
    site: WasmFreezeSite<'_>,
) {
    let Some(fctx) = cx.freeze.as_ref() else {
        return;
    };
    let cur_l = cx
        .freeze_cur_l
        .expect("freeze_cur_l allocated whenever cx.freeze is Some");

    // Collect `(canonical_reg_idx, wasm_local_idx, ValType)` entries deduplicated by `reg_idx`.
    let mut entries: std::collections::BTreeMap<u32, (u32, ValType)> =
        std::collections::BTreeMap::new();
    let (block_idx, inst_idx): (u32, u32) = match site {
        WasmFreezeSite::Entry => {
            for (i, &ty) in fctx.params.iter().enumerate() {
                if let Some(reg) = fctx.layout.val_reg(i) {
                    entries.insert(reg, (cx.local_of[i], ty));
                }
            }
            (0, 0)
        }
        WasmFreezeSite::BackEdge { target, args } => {
            let t = target as usize;
            if let Some(base) = fctx.layout.param_base(t) {
                for (m, &arg_v) in args.iter().enumerate() {
                    let vi = arg_v as usize;
                    entries.insert(base + m as u32, (cx.local_of[vi], fctx.value_types[vi]));
                }
            }
            fctx.for_each_live_in(t, |v| {
                let vi = v as usize;
                let anc = fctx.layout.val_def_blk[vi] as usize;
                if fctx.strictly_dominates(anc, t) {
                    if let Some(reg) = fctx.layout.val_reg(vi) {
                        entries
                            .entry(reg)
                            .or_insert((cx.local_of[vi], fctx.value_types[vi]));
                    }
                }
            });
            (target, 0)
        }
        WasmFreezeSite::PostCall {
            block_idx,
            inst_idx,
            next_val,
            last_use,
            anc_last,
            through,
        } => {
            let bs = cx.block_starts[block_idx];
            // Block-local values defined before this call and used strictly after it.
            for (rel, &lu) in last_use.iter().enumerate() {
                let vi = bs + rel;
                if vi >= next_val {
                    break;
                }
                if lu > inst_idx {
                    if let Some(reg) = fctx.layout.val_reg(vi) {
                        entries.insert(reg, (cx.local_of[vi], fctx.value_types[vi]));
                    }
                }
            }
            // Dominating ancestor captures used later in this block or live through this block.
            for &(d, lu) in anc_last {
                if lu > inst_idx {
                    let vi = cx.captured.def[d] as usize;
                    if let Some(reg) = fctx.layout.val_reg(vi) {
                        entries
                            .entry(reg)
                            .or_insert((cx.pinned[d].0, fctx.value_types[vi]));
                    }
                }
            }
            for &d in through {
                let vi = cx.captured.def[d] as usize;
                if let Some(reg) = fctx.layout.val_reg(vi) {
                    entries
                        .entry(reg)
                        .or_insert((cx.pinned[d].0, fctx.value_types[vi]));
                }
            }
            (block_idx as u32, inst_idx as u32)
        }
    };

    let n_entries = entries.len();
    let frame_bytes = (FREEZE_FRAME_HEADER_BYTES + n_entries * FREEZE_ENTRY_BYTES) as i32;

    // cur = i32.load(env + ENV_FREEZE_CUR_OFF)
    code.push(OP_LOCAL_GET);
    uleb(code, 1); // env
    code.push(0x28); // i32.load
    uleb(code, 2);
    uleb(code, ENV_FREEZE_CUR_OFF as u64);
    code.push(OP_LOCAL_TEE);
    uleb(code, cur_l as u64);

    // Bounds check: cur + frame_bytes > end (unsigned) || cur + frame_bytes < cur (wrap).
    code.push(OP_I32_CONST);
    sleb32(code, frame_bytes);
    code.push(0x6a); // next_cur = cur + frame_bytes
    code.push(OP_LOCAL_GET);
    uleb(code, 1); // env
    code.push(0x28); // i32.load
    uleb(code, 2);
    uleb(code, ENV_FREEZE_END_OFF as u64);
    code.push(0x4b); // i32.gt_u: next_cur > end
    code.push(OP_LOCAL_GET);
    uleb(code, cur_l as u64);
    code.push(OP_I32_CONST);
    sleb32(code, frame_bytes);
    code.push(0x6a);
    code.push(OP_LOCAL_GET);
    uleb(code, cur_l as u64);
    code.push(0x49); // i32.lt_u: wrap
    code.push(0x72); // i32.or
    code.push(OP_IF);
    code.push(BLOCKTYPE_VOID);
    code.push(OP_LOCAL_GET);
    uleb(code, 1);
    code.push(OP_I32_CONST);
    sleb32(code, FREEZE_STATE_OVERFLOW);
    code.push(0x36); // i32.store
    uleb(code, 2);
    uleb(code, ENV_FREEZE_STATE_OFF as u64);
    emit_trap(code, TRAP_SPILL_OVERFLOW);
    code.push(OP_END);

    // Advance ENV_FREEZE_CUR_OFF = cur + frame_bytes.
    code.push(OP_LOCAL_GET);
    uleb(code, 1); // env
    code.push(OP_LOCAL_GET);
    uleb(code, cur_l as u64);
    code.push(OP_I32_CONST);
    sleb32(code, frame_bytes);
    code.push(0x6a);
    code.push(0x36); // i32.store
    uleb(code, 2);
    uleb(code, ENV_FREEZE_CUR_OFF as u64);

    // Store 20-byte header at [cur + 0 .. cur + 20]: unit_id, func_idx, block_idx, inst_idx, n_entries.
    for (field_off, val) in [
        (0u64, fctx.unit_id),
        (4u64, fctx.func_idx),
        (8u64, block_idx),
        (12u64, inst_idx),
        (16u64, n_entries as u32),
    ] {
        code.push(OP_LOCAL_GET);
        uleb(code, cur_l as u64);
        code.push(OP_I32_CONST);
        sleb32(code, val as i32);
        code.push(0x36); // i32.store
        uleb(code, 2);
        uleb(code, field_off);
    }

    // Store each 24-byte entry at cur + 20 + idx * 24.
    for (idx, (reg, (local, ty))) in entries.into_iter().enumerate() {
        let base = (FREEZE_FRAME_HEADER_BYTES + idx * FREEZE_ENTRY_BYTES) as u64;
        // +0: reg
        code.push(OP_LOCAL_GET);
        uleb(code, cur_l as u64);
        code.push(OP_I32_CONST);
        sleb32(code, reg as i32);
        code.push(0x36);
        uleb(code, 2);
        uleb(code, base);
        // +4: tag
        code.push(OP_LOCAL_GET);
        uleb(code, cur_l as u64);
        code.push(OP_I32_CONST);
        sleb32(code, val_type_tag(ty) as i32);
        code.push(0x36);
        uleb(code, 2);
        uleb(code, base + 4);
        // +8: value payload
        code.push(OP_LOCAL_GET);
        uleb(code, cur_l as u64);
        code.push(OP_LOCAL_GET);
        uleb(code, local as u64);
        match ty {
            ValType::I32 | ValType::Cap => {
                code.push(0x36); // i32.store
                uleb(code, 2);
                uleb(code, base + 8);
            }
            ValType::I64 | ValType::Ref => {
                code.push(0x37); // i64.store
                uleb(code, 2); // align=4 (cur_l is 4-aligned)
                uleb(code, base + 8);
            }
            ValType::F32 => {
                code.push(0xbc); // i32.reinterpret_f32
                code.push(0x36); // i32.store
                uleb(code, 2);
                uleb(code, base + 8);
            }
            ValType::F64 => {
                code.push(0xbd); // i64.reinterpret_f64
                code.push(0x37); // i64.store
                uleb(code, 2);
                uleb(code, base + 8);
            }
            ValType::V128 => {
                emit_simd(code, 11); // v128.store
                uleb(code, 2);
                uleb(code, base + 8);
            }
        }
    }

    // Return dummy zero values matching the function's Wasm return signature.
    for &rt in &fctx.results {
        emit_dummy_zero(code, rt);
    }
    code.push(0x0f); // return
}

/// Emit the single post-call freeze unwind check (`#3547`): one predicted-not-taken `fuel < 0`
/// check on the hot path; only when `fuel < 0 && ENV_FREEZE_STATE_OFF == 1` does it capture this
/// caller frame and return dummy zeroes up the stack.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_post_call_freeze_check(
    cx: &mut FnCtx,
    code: &mut Vec<u8>,
    block_idx: usize,
    inst_idx: usize,
    next_val: usize,
    last_use: &[usize],
    anc_last: &[(usize, usize)],
    through: &[usize],
) {
    if cx.freeze.is_none() {
        return;
    }
    code.push(0x23); // global.get FUEL
    uleb(code, FUEL_GLOBAL_IDX as u64);
    code.push(OP_I64_CONST);
    sleb64(code, 0);
    code.push(0x53); // i64.lt_s
    code.push(OP_IF);
    code.push(BLOCKTYPE_VOID);
    cx.depth += 1;
    code.push(OP_LOCAL_GET);
    uleb(code, 1); // env
    code.push(0x28); // i32.load
    uleb(code, 2);
    uleb(code, ENV_FREEZE_STATE_OFF as u64);
    code.push(OP_I32_CONST);
    sleb32(code, FREEZE_STATE_UNWINDING);
    code.push(0x46); // i32.eq
    code.push(OP_IF);
    code.push(BLOCKTYPE_VOID);
    cx.depth += 1;
    emit_freeze_capture_and_return(
        cx,
        code,
        WasmFreezeSite::PostCall {
            block_idx,
            inst_idx,
            next_val,
            last_use,
            anc_last,
            through,
        },
    );
    code.push(OP_END);
    cx.depth -= 1;
    code.push(OP_END);
    cx.depth -= 1;
}
