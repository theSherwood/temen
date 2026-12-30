//! The **reference verifier** (SPEC.md suite 2): an independent second implementation
//! of the DESIGN.md §3b/§3c validity rules, written from the prose and the `temen-ir`
//! type documentation — deliberately *not* from `temen-verify`'s code. The conformance
//! suite (`crates/temen/tests/spec_verify.rs`) asserts the two implementations agree on
//! accept/reject over the row modules, directed rule mutations, and an `irgen` sweep —
//! closing the accept-direction gap: a production-verifier bug now needs the *same*
//! bug here, independently, to survive.
//!
//! Errors are plain strings naming the violated rule — agreement is on accept/reject;
//! pinning `temen-verify`'s precise error *variants* is the directed mutation tests' job.

use temen_ir::*;

type R = Result<(), String>;

/// Verify a whole module against the §3b/§3c rules. `Ok(())` ⇔ the module is valid.
pub fn verify(m: &Module) -> R {
    // §3a: a declared window must have a representable power-of-two size.
    if let Some(mem) = &m.memory {
        if mem.size_log2 >= 64 {
            return Err(format!(
                "memory size_log2 {} unrepresentable",
                mem.size_log2
            ));
        }
    }
    // §3a/D40: every data segment needs a window and must fit `[0, size)` without
    // offset+len overflow.
    for (i, d) in m.data.iter().enumerate() {
        let Some(mem) = &m.memory else {
            return Err(format!("data segment {i} without declared memory"));
        };
        match d.offset.checked_add(d.bytes.len() as u64) {
            Some(end) if end <= mem.size() => {}
            _ => return Err(format!("data segment {i} outside the window")),
        }
    }
    // §7 / IMPORTS.md phase 1: import names must be uniquely resolvable (the instantiation
    // policy binds by name), mirroring the export-name rule below.
    for (i, imp) in m.imports.iter().enumerate() {
        if m.imports[..i].iter().any(|o| o.name == imp.name) {
            return Err(format!("duplicate import name {:?}", imp.name));
        }
    }
    // §3.5 import shapes: every import references a well-formed type-section entry of its
    // declared kind.
    for (i, imp) in m.imports.iter().enumerate() {
        let ok = match imp.shape {
            temen_ir::ImportShape::Func(t) => {
                matches!(m.types.get(t as usize), Some(temen_ir::TypeEntry::Func(_)))
            }
            temen_ir::ImportShape::Interface(t) => m.interface_ops(t).is_some(),
        };
        if !ok {
            return Err(format!("import {i} shape reference is not well-formed"));
        }
    }
    for (fi, f) in m.funcs.iter().enumerate() {
        verify_func(
            f,
            &m.funcs,
            &m.imports,
            &m.types,
            m.impl_exports.len(),
            m.memory.is_some(),
        )
        .map_err(|e| format!("fn{fi}: {e}"))?;
    }
    // Exports name real functions, uniquely.
    for (i, e) in m.exports.iter().enumerate() {
        if e.func as usize >= m.funcs.len() {
            return Err(format!("export {i} names function {} out of range", e.func));
        }
        if m.exports[..i].iter().any(|o| o.name == e.name) {
            return Err(format!("duplicate export name {:?}", e.name));
        }
    }
    // Interface offers (IMPORTS.md §3.2): non-empty op lists, every op names a real function,
    // and one name namespace across function exports and offers.
    for (i, e) in m.impl_exports.iter().enumerate() {
        if e.ops.is_empty() {
            return Err(format!("impl export {i} has no ops"));
        }
        for (oi, &f) in e.ops.iter().enumerate() {
            if f as usize >= m.funcs.len() {
                return Err(format!(
                    "impl export {i} op {oi} names function {f} out of range"
                ));
            }
        }
        // v6 (OQ3): the offer implements its declared interface exactly — op count and each
        // op's function type equal to the interface's signature, resolved through the type
        // section's one index space (an interface is a tuple of Func-entry indices).
        let Some(iface) = m.interface_ops(e.interface) else {
            return Err(format!(
                "impl export {i} interface {} is not a well-formed interface entry",
                e.interface
            ));
        };
        if e.ops.len() != iface.len() {
            return Err(format!(
                "impl export {i} implements {} ops but its interface declares {}",
                e.ops.len(),
                iface.len()
            ));
        }
        for (oi, (&f, want)) in e.ops.iter().zip(&iface).enumerate() {
            let ft = &m.funcs[f as usize];
            if ft.params != want.params || ft.results != want.results {
                return Err(format!(
                    "impl export {i} op {oi} does not match its declared interface signature"
                ));
            }
        }
        if m.impl_exports[..i].iter().any(|o| o.name == e.name)
            || m.exports.iter().any(|o| o.name == e.name)
        {
            return Err(format!("duplicate export name {:?}", e.name));
        }
    }
    Ok(())
}

fn verify_func(
    f: &Func,
    funcs: &[Func],
    imports: &[Import],
    tsec: &[temen_ir::TypeEntry],
    n_impl: usize,
    has_memory: bool,
) -> R {
    // §3b rule 2: the entry block's params equal the function signature's params.
    match f.blocks.first() {
        Some(entry) if f.params_of(entry) == f.params.as_slice() => {}
        _ => return Err("entry block params != function params (or no blocks)".into()),
    }
    // The dominance certificate (#2454): the entry names no parent, every other block an earlier
    // one. Rule 1 is checked on each edge, rule 2 on each capture.
    for (bi, b) in f.blocks.iter().enumerate() {
        let earlier = (b.parent as usize) < bi || (bi == 0 && b.parent == 0);
        if !earlier {
            return Err(format!(
                "block{bi}'s parent block{} is not earlier",
                b.parent
            ));
        }
    }
    // Whether `a` is `b` or an ancestor of it: `b`'s parents, each earlier than its child, lead to
    // the entry.
    let ancestor = |a: usize, mut b: usize| loop {
        if a == b {
            return true;
        }
        if b == 0 {
            return false;
        }
        b = f.blocks[b].parent as usize;
    };
    let mut types: Vec<ValType> = Vec::new();
    let mut def_blk: Vec<usize> = Vec::new();
    for (bi, b) in f.blocks.iter().enumerate() {
        types.extend_from_slice(f.params_of(b));
        def_blk.resize(types.len(), bi);
        for inst in f.insts_of(b) {
            let push = {
                let scope = ValScope {
                    bi,
                    parent: b.parent as usize,
                    types: &types,
                    def_blk: &def_blk,
                    ancestor: &ancestor,
                };
                check_inst(f, inst, &scope, funcs, imports, tsec, n_impl, has_memory)?
            };
            types.extend_from_slice(&push);
            def_blk.resize(types.len(), bi);
        }
        let scope = ValScope {
            bi,
            parent: b.parent as usize,
            types: &types,
            def_blk: &def_blk,
            ancestor: &ancestor,
        };
        check_term(&b.term, &scope, f, funcs, tsec, has_memory, &|t| {
            // Rule 1: a non-entry target's parent is this block or an ancestor of it.
            t == 0 || ancestor(f.blocks[t].parent as usize, bi)
        })?;
    }
    Ok(())
}

/// Read-only flat SSA value scope for the current block, enforcing Rule 2 (dominance).
struct ValScope<'a> {
    bi: usize,
    parent: usize,
    types: &'a [ValType],
    def_blk: &'a [usize],
    ancestor: &'a dyn Fn(usize, usize) -> bool,
}

impl ValScope<'_> {
    fn type_of(&self, v: ValIdx) -> Result<ValType, String> {
        let Some(&t) = self.types.get(v as usize) else {
            return Err(format!(
                "value v{v} not defined yet ({} defined)",
                self.types.len()
            ));
        };
        let db = self.def_blk[v as usize];
        if db != self.bi && (self.bi == 0 || !(self.ancestor)(db, self.parent)) {
            return Err(format!(
                "block{} uses v{v} from non-ancestor block{db}",
                self.bi
            ));
        }
        Ok(t)
    }

    fn want(&self, v: ValIdx, want: ValType) -> R {
        let t = self.type_of(v)?;
        let ok = t == want
            || matches!(
                (t, want),
                (ValType::I32 | ValType::Cap, ValType::I32 | ValType::Cap)
            );
        if ok {
            Ok(())
        } else {
            Err(format!("v{v}: expected {want:?}, found {t:?}"))
        }
    }
}

/// Resolve interface entry `t`'s op-`op` signature through the type section, or `None` when
/// `t` is not a well-formed interface reference or `op` is out of range (§3.5).
/// Resolve an interned call type index (#922) to its `FuncType` — the index a call variant
/// (`call_indirect`, `cap.call`, `call.import`, …) carries in place of an inline signature. `None`
/// if `t` is out of range or names an `Interface` rather than a `Func` (the verifier rejects it).
fn func_sig(tsec: &[temen_ir::TypeEntry], t: u32) -> Option<&temen_ir::FuncType> {
    match tsec.get(t as usize)? {
        temen_ir::TypeEntry::Func(ft) => Some(ft),
        temen_ir::TypeEntry::Interface(_) => None,
    }
}

fn iface_op_sig(tsec: &[temen_ir::TypeEntry], t: u32, op: u32) -> Option<&temen_ir::FuncType> {
    match tsec.get(t as usize)? {
        temen_ir::TypeEntry::Interface(elems) => {
            match tsec.get(elems.get(op as usize)?.ty as usize)? {
                temen_ir::TypeEntry::Func(ft) => Some(ft),
                temen_ir::TypeEntry::Interface(_) => None,
            }
        }
        temen_ir::TypeEntry::Func(_) => None,
    }
}

/// Whether `t` names a well-formed interface entry (every element a `Func` reference).
fn iface_well_formed(tsec: &[temen_ir::TypeEntry], t: u32) -> bool {
    match tsec.get(t as usize) {
        Some(temen_ir::TypeEntry::Interface(elems)) => elems
            .iter()
            .all(|e| matches!(tsec.get(e.ty as usize), Some(temen_ir::TypeEntry::Func(_)))),
        _ => false,
    }
}

fn need_memory(has_memory: bool) -> R {
    if has_memory {
        Ok(())
    } else {
        Err("memory op without a declared window".into())
    }
}

/// One instruction: check operands, return result type(s) to append. Exhaustive over `Inst`, so
/// a new instruction forces a rule decision here (the same forcing function as
/// [`crate::coverage`]).
#[allow(clippy::too_many_arguments)]
fn check_inst(
    f: &Func,
    inst: &Inst,
    scope: &ValScope<'_>,
    funcs: &[Func],
    imports: &[Import],
    tsec: &[temen_ir::TypeEntry],
    n_impl: usize,
    has_memory: bool,
) -> Result<Vec<ValType>, String> {
    use ValType as V;
    let w = |v: ValIdx, t: V| scope.want(v, t);
    // DESIGN.md §3c (#2534): a host-dispatched call passes at most `CAP_MAX_ARITY` arguments and
    // results, each way.
    if let Some((sig, _)) = inst.host_call(f.pools(), imports, tsec) {
        if let Some(ft) = func_sig(tsec, sig) {
            let max = temen_ir::CAP_MAX_ARITY;
            if ft.params.len() > max || ft.results.len() > max {
                return Err(format!(
                    "host call type {sig} has {} params and {} results, over {max}",
                    ft.params.len(),
                    ft.results.len()
                ));
            }
        }
    }
    // The type(s) this instruction appends; computed before mutating `types`.
    let push: Vec<V> = match inst {
        Inst::ConstI32(_) => vec![V::I32],
        Inst::ConstI64(_) => vec![V::I64],
        Inst::ConstF32(_) => vec![V::F32],
        Inst::ConstF64(_) => vec![V::F64],
        // Link-form data/function addresses are object-dialect only; surviving into a runnable
        // module fails verification (#3488).
        Inst::DataSym { .. } | Inst::DataSelf { .. } | Inst::DataTop | Inst::RefSym { .. } => {
            return Err("link-only instruction in runnable module".into());
        }
        Inst::IntBin { ty, a, b, .. } => {
            w(*a, ty.val())?;
            w(*b, ty.val())?;
            vec![ty.val()]
        }
        Inst::IntCmp { ty, a, b, .. } => {
            w(*a, ty.val())?;
            w(*b, ty.val())?;
            vec![V::I32]
        }
        // §3b: an immediate operand stands in for the constant `b`; an `i32` one is that `i32`,
        // sign-extended, so it has exactly one spelling.
        Inst::IntBinImm { ty, a, imm, .. } | Inst::IntCmpImm { ty, a, imm, .. } => {
            w(*a, ty.val())?;
            if ty.val() == V::I32 && *imm != *imm as i32 as i64 {
                return Err(format!("i32 immediate {imm} is not a sign-extended i32"));
            }
            match inst {
                Inst::IntBinImm { .. } => vec![ty.val()],
                _ => vec![V::I32],
            }
        }
        Inst::IntUn { ty, a, .. } => {
            w(*a, ty.val())?;
            vec![ty.val()]
        }
        Inst::Convert { op, a } => {
            let (_, src, dst) = op.sig();
            w(*a, src)?;
            vec![dst]
        }
        // §3b: the one polymorphic op — `a` fixes the type, `b` must match exactly.
        Inst::Select { cond, a, b } => {
            w(*cond, V::I32)?;
            let t = scope.type_of(*a)?;
            w(*b, t)?;
            vec![t]
        }
        Inst::FBin { ty, a, b, .. } => {
            w(*a, ty.val())?;
            w(*b, ty.val())?;
            vec![ty.val()]
        }
        Inst::FUn { ty, a, .. } => {
            w(*a, ty.val())?;
            vec![ty.val()]
        }
        Inst::WideMul { a, b, .. } => {
            w(*a, V::I64)?;
            w(*b, V::I64)?;
            vec![V::I64, V::I64]
        }
        Inst::WideAddSub {
            a_lo,
            a_hi,
            b_lo,
            b_hi,
            ..
        } => {
            w(*a_lo, V::I64)?;
            w(*a_hi, V::I64)?;
            w(*b_lo, V::I64)?;
            w(*b_hi, V::I64)?;
            vec![V::I64, V::I64]
        }
        Inst::Fma { ty, a, b, c } => {
            w(*a, ty.val())?;
            w(*b, ty.val())?;
            w(*c, ty.val())?;
            vec![ty.val()]
        }
        Inst::FCmp { ty, a, b, .. } => {
            w(*a, ty.val())?;
            w(*b, ty.val())?;
            vec![V::I32]
        }
        Inst::FToISat { op, a } | Inst::FToITrap { op, a } => {
            let (from, to, _) = op.parts();
            w(*a, from.val())?;
            vec![to.val()]
        }
        Inst::IToFConv { op, a } => {
            let (from, to, _) = op.parts();
            w(*a, from.val())?;
            vec![to.val()]
        }
        Inst::Cast { op, a } => {
            let (_, src, dst) = op.sig();
            w(*a, src)?;
            vec![dst]
        }

        // ----- memory (§3b/§4): addresses are i64; every access needs a window -----
        Inst::Load { op, addr, .. } => {
            need_memory(has_memory)?;
            w(*addr, V::I64)?;
            vec![op.info().1]
        }
        Inst::Store {
            op, addr, value, ..
        } => {
            need_memory(has_memory)?;
            w(*addr, V::I64)?;
            w(*value, op.info().1)?;
            vec![]
        }
        Inst::MemCopy { dst, src, len } => {
            need_memory(has_memory)?;
            w(*dst, V::I64)?;
            w(*src, V::I64)?;
            w(*len, V::I64)?;
            vec![]
        }
        Inst::MemFill { dst, val, len } => {
            need_memory(has_memory)?;
            w(*dst, V::I64)?;
            w(*val, V::I32)?;
            w(*len, V::I64)?;
            vec![]
        }

        // ----- atomics (§12, #3494): carry explicit memory ordering -----
        Inst::AtomicLoad {
            ty, order, addr, ..
        } => {
            need_memory(has_memory)?;
            if !order.valid_for_load() {
                return Err(format!("invalid atomic load ordering {order:?}"));
            }
            w(*addr, V::I64)?;
            vec![ty.val()]
        }
        Inst::AtomicStore {
            ty,
            order,
            addr,
            value,
            ..
        } => {
            need_memory(has_memory)?;
            if !order.valid_for_store() {
                return Err(format!("invalid atomic store ordering {order:?}"));
            }
            w(*addr, V::I64)?;
            w(*value, ty.val())?;
            vec![]
        }
        Inst::AtomicRmw {
            ty, addr, value, ..
        } => {
            need_memory(has_memory)?;
            w(*addr, V::I64)?;
            w(*value, ty.val())?;
            vec![ty.val()]
        }
        Inst::AtomicCmpxchg {
            ty,
            addr,
            expected,
            replacement,
            ..
        } => {
            need_memory(has_memory)?;
            w(*addr, V::I64)?;
            w(*expected, ty.val())?;
            w(*replacement, ty.val())?;
            vec![ty.val()]
        }
        Inst::AtomicFence { .. } => vec![],
        Inst::MemoryWait {
            ty,
            addr,
            expected,
            timeout,
        } => {
            need_memory(has_memory)?;
            w(*addr, V::I64)?;
            w(*expected, ty.val())?;
            w(*timeout, V::I64)?;
            vec![V::I32]
        }
        Inst::MemoryNotify { addr, count } => {
            need_memory(has_memory)?;
            w(*addr, V::I64)?;
            w(*count, V::I32)?;
            vec![V::I32]
        }

        // ----- calls (§3b rule 5 / §3c): args match the signature exactly -----
        Inst::Call { func, args } => {
            let callee = funcs
                .get(*func as usize)
                .ok_or_else(|| format!("call to out-of-range fn{func}"))?;
            check_args(scope, f.vals(*args), &callee.params)?;
            callee.results.clone()
        }
        Inst::CallIndirect { ty, idx, args } => {
            w(*idx, V::I32)?;
            let sig = func_sig(tsec, *ty)
                .ok_or_else(|| format!("call_indirect type {ty} is not a func type"))?;
            check_args(scope, f.vals(*args), &sig.params)?;
            sig.results.clone()
        }
        Inst::RefFunc { func } => {
            if *func as usize >= funcs.len() {
                return Err(format!("ref.func to out-of-range fn{func}"));
            }
            vec![V::I32] // a funcref is a plain i32 table index (§3c/D37)
        }
        Inst::CapCall { sig, idx } => {
            let temen_ir::CapCall { handle, args, .. } = *f.cap_call(*idx);
            w(handle, V::I32)?; // forgeable index; safety is the runtime check (D37)
            let sig = func_sig(tsec, *sig)
                .ok_or_else(|| format!("cap.call type {sig} is not a func type"))?;
            check_args(scope, f.vals(args), &sig.params)?;
            sig.results.clone()
        }
        // §7/§22 symbolic call (v8, #3492): derives signature from the import manifest.
        Inst::CallSym {
            import,
            handle,
            args,
        } => {
            let Some(decl) = imports.get(*import as usize) else {
                return Err(format!(
                    "unresolved import {import} (out of manifest range)"
                ));
            };
            let sig = match decl.shape {
                temen_ir::ImportShape::Func(t) => match tsec.get(t as usize) {
                    Some(temen_ir::TypeEntry::Func(ft)) => Some(ft),
                    _ => None,
                },
                temen_ir::ImportShape::Interface(t) => iface_op_sig(tsec, t, 0),
            };
            let Some(sig) = sig else {
                return Err(format!("import {import} op 0 out of range for its shape"));
            };
            w(*handle, V::I32)?;
            check_args(scope, f.vals(*args), &sig.params)?;
            sig.results.clone()
        }
        // §7 / IMPORTS.md phase 1 (#3492): derives signature from the import manifest.
        Inst::CallImport { import, op, args } => {
            let Some(decl) = imports.get(*import as usize) else {
                return Err(format!(
                    "unresolved import {import} (out of manifest range)"
                ));
            };
            let sig = match decl.shape {
                temen_ir::ImportShape::Func(t) => match (op, tsec.get(t as usize)) {
                    (0, Some(temen_ir::TypeEntry::Func(ft))) => Some(ft),
                    _ => None,
                },
                temen_ir::ImportShape::Interface(t) => iface_op_sig(tsec, t, *op),
            };
            let Some(sig) = sig else {
                return Err(format!(
                    "import {import} op {op} out of range for its shape"
                ));
            };
            check_args(scope, f.vals(*args), &sig.params)?;
            sig.results.clone()
        }
        // §3.5 dynamic-mode dispatch by type-section reference (#3492): derives sig from (ty, op).
        Inst::CallImportDyn {
            ty,
            op,
            handle,
            args,
        } => {
            let Some(sig) = iface_op_sig(tsec, *ty, *op) else {
                return Err(format!(
                    "call.import.dyn type {ty} op {op} is not a well-formed interface op"
                ));
            };
            w(*handle, V::I32)?;
            check_args(scope, f.vals(*args), &sig.params)?;
            sig.results.clone()
        }
        // §3.5 `export.handle`: index must name a declared impl export; appends the handle.
        Inst::ExportHandle { export } => {
            if *export as usize >= n_impl {
                return Err(format!("export.handle {export} out of range"));
            }
            vec![V::I32]
        }
        // §3.5 reflection: both reference a well-formed interface of this module.
        Inst::CapSelfTypeId { ty } => {
            if !iface_well_formed(tsec, *ty) {
                return Err(format!(
                    "cap.self.type_id {ty} is not a well-formed interface"
                ));
            }
            vec![V::I32]
        }
        Inst::CapSelfCovers { handle, ty } => {
            if !iface_well_formed(tsec, *ty) {
                return Err(format!(
                    "cap.self.covers {ty} is not a well-formed interface"
                ));
            }
            w(*handle, V::I32)?;
            vec![V::I32]
        }
        // Phase-2 `import.attach` (IMPORTS.md): the index must name a declared **rebindable**
        // import; the handle operand is a forgeable i32 (validity is the runtime §3c check).
        Inst::ImportAttach { import, handle } => {
            let Some(decl) = imports.get(*import as usize) else {
                return Err(format!("attach to unresolved import {import}"));
            };
            if decl.mode != ImportMode::Rebindable {
                return Err(format!("attach to non-rebindable import {import}"));
            }
            w(*handle, V::I32)?;
            vec![V::I32]
        }
        // `cap.self.count`/`get`/`resolve`/`label`/`attest` are now `cap.call CAP_SELF op N` — verified
        // by the generic `CapCall` arm above.

        // ----- fibers / threads / TLS (§12) -----
        Inst::ContNew { func, arg0 } => {
            w(*func, V::I32)?;
            w(*arg0, V::I64)?;
            vec![V::I64]
        }
        Inst::ContResume { k, arg, block: _ } => {
            w(*k, V::I64)?;
            w(*arg, V::I64)?;
            vec![V::I32, V::I64] // (status, value) — the I48 blocking form types identically
        }
        Inst::Suspend { value } => {
            w(*value, V::I64)?;
            vec![V::I64]
        }
        Inst::ThreadSpawn { func, arg0, arg1 } => {
            let callee = funcs
                .get(*func as usize)
                .ok_or_else(|| format!("thread.spawn of out-of-range fn{func}"))?;
            // §12: the thread entry signature is fixed — (i64, i64) -> i64.
            if callee.params != [V::I64, V::I64] || callee.results != [V::I64] {
                return Err(format!("thread.spawn entry fn{func} has wrong signature"));
            }
            w(*arg0, V::I64)?;
            w(*arg1, V::I64)?;
            vec![V::I32]
        }
        Inst::ThreadJoin { handle } => {
            w(*handle, V::I32)?;
            vec![V::I64, V::I64] // (status, value), the shape of `Instantiator.join` (#2667)
        }
        Inst::VcpuTlsGet => vec![V::I64],
        Inst::VcpuTlsSet { val } => {
            w(*val, V::I64)?;
            vec![]
        }

        // ----- setjmp: touches the guest jmp_buf, so it needs a window -----
        Inst::SetJmp { buf } => {
            need_memory(has_memory)?;
            w(*buf, V::I64)?;
            vec![V::I32]
        }

        // ----- SIMD (§17/D58): total lane typing -----
        Inst::ConstV128(_) => vec![V::V128],
        Inst::Splat { shape, a } => {
            w(*a, shape.lane_val())?;
            vec![V::V128]
        }
        Inst::ExtractLane { shape, lane, a, .. } => {
            if *lane >= shape.lanes() {
                return Err(format!("lane {lane} out of range for {shape:?}"));
            }
            w(*a, V::V128)?;
            vec![shape.lane_val()]
        }
        Inst::ReplaceLane {
            shape, lane, a, b, ..
        } => {
            if *lane >= shape.lanes() {
                return Err(format!("lane {lane} out of range for {shape:?}"));
            }
            w(*a, V::V128)?;
            w(*b, shape.lane_val())?;
            vec![V::V128]
        }
        Inst::VShift { shape, a, amt, .. } => {
            if shape.is_float() {
                return Err("shift with a float shape".into());
            }
            w(*a, V::V128)?;
            w(*amt, V::I32)?;
            vec![V::V128]
        }
        Inst::VUn { op, a } => {
            if !op.shape_ok() {
                return Err(format!("invalid SIMD unary shape for {op:?}"));
            }
            w(*a, V::V128)?;
            vec![V::V128]
        }
        Inst::VBin { op, a, b } => {
            if !op.shape_ok() {
                return Err(format!("invalid SIMD binary shape for {op:?}"));
            }
            w(*a, V::V128)?;
            w(*b, V::V128)?;
            vec![V::V128]
        }
        Inst::VTernary { op, a, b, c } => {
            if !op.shape_ok() {
                return Err(format!("invalid SIMD ternary shape for {op:?}"));
            }
            w(*a, V::V128)?;
            w(*b, V::V128)?;
            w(*c, V::V128)?;
            vec![V::V128]
        }
        Inst::VReduce { op, a } => {
            if !op.shape_ok() {
                return Err(format!("invalid SIMD reduction shape for {op:?}"));
            }
            w(*a, V::V128)?;
            vec![V::I32]
        }
        Inst::Shuffle { lanes, a, b } => {
            if f.shuffle(*lanes).iter().any(|&l| l >= 32) {
                return Err("shuffle lane index >= 32".into());
            }
            w(*a, V::V128)?;
            w(*b, V::V128)?;
            vec![V::V128]
        }
    };
    Ok(push)
}

fn check_args(scope: &ValScope<'_>, args: &[ValIdx], params: &[ValType]) -> R {
    if args.len() != params.len() {
        return Err(format!(
            "call arg count {} != param count {}",
            args.len(),
            params.len()
        ));
    }
    for (a, p) in args.iter().zip(params) {
        scope.want(*a, *p)?;
    }
    Ok(())
}

/// §3b rule 4 + terminator typing: exactly-one-terminator is structural in `temen-ir`
/// (`Block::term`), so what remains is edge/return/tail-call/longjmp checking.
fn check_term(
    term: &Terminator,
    scope: &ValScope<'_>,
    f: &Func,
    funcs: &[Func],
    tsec: &[temen_ir::TypeEntry],
    has_memory: bool,
    dominated: &dyn Fn(usize) -> bool,
) -> R {
    use ValType as V;
    let edge = |target: BlockIdx, args: &[ValIdx]| -> R {
        let tb = f
            .blocks
            .get(target as usize)
            .ok_or_else(|| format!("branch to out-of-range block{target}"))?;
        if !dominated(target as usize) {
            return Err(format!(
                "block{target}'s parent is not the branch's block or above it"
            ));
        }
        let params = f.params_of(tb);
        if args.len() != params.len() {
            return Err(format!(
                "branch to block{target}: {} args for {} params",
                args.len(),
                params.len()
            ));
        }
        for (a, p) in args.iter().zip(params) {
            scope.want(*a, *p)?;
        }
        Ok(())
    };
    match term {
        Terminator::Br { target, args } => edge(*target, f.vals(*args)),
        Terminator::BrIf {
            cond,
            then_blk,
            then_args,
            else_blk,
            else_args,
        } => {
            scope.want(*cond, V::I32)?;
            edge(*then_blk, f.vals(*then_args))?;
            edge(*else_blk, f.vals(*else_args))
        }
        Terminator::BrTable {
            idx,
            targets,
            default,
        } => {
            scope.want(*idx, V::I32)?;
            for (t, args) in f.edges(*targets) {
                edge(*t, f.vals(*args))?;
            }
            edge(default.0, f.vals(default.1))
        }
        Terminator::Return(vals) => {
            let vals = f.vals(*vals);
            if vals.len() != f.results.len() {
                return Err(format!(
                    "return of {} values from a {}-result function",
                    vals.len(),
                    f.results.len()
                ));
            }
            for (v, r) in vals.iter().zip(&f.results) {
                scope.want(*v, *r)?;
            }
            Ok(())
        }
        // A tail call's args match the callee, and the callee's results must equal
        // THIS function's results exactly (§3b — the callee returns on our behalf).
        Terminator::ReturnCall { func, args } => {
            let callee = funcs
                .get(*func as usize)
                .ok_or_else(|| format!("return_call to out-of-range fn{func}"))?;
            check_args(scope, f.vals(*args), &callee.params)?;
            if callee.results != f.results {
                return Err("tail-callee results != function results".into());
            }
            Ok(())
        }
        Terminator::ReturnCallIndirect { ty, idx, args } => {
            scope.want(*idx, V::I32)?;
            let sig = func_sig(tsec, *ty)
                .ok_or_else(|| format!("return_call_indirect type {ty} is not a func type"))?;
            check_args(scope, f.vals(*args), &sig.params)?;
            if sig.results != f.results {
                return Err("tail-callee results != function results".into());
            }
            Ok(())
        }
        Terminator::LongJmp { buf, val } => {
            need_memory(has_memory)?;
            scope.want(*buf, V::I64)?;
            scope.want(*val, V::I32)?;
            Ok(())
        }
        Terminator::Unreachable => Ok(()),
    }
}
