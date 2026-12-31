//! #2961 — **interfaces from C and Rust**: a module serves an interface its children call by name,
//! or imports one, through the substrate's own ops. Nothing here is a second serving mechanism: a
//! served interface is an [`temen_ir::ImplExport`], an imported one a grouped manifest import that a
//! `call.import` dispatches through, and a handle among an op's arguments or results is a `cap`
//! slot, which every engine translates between the two domains (INVARIANTS #8).
//!
//! The source names an interface with a **descriptor**: a constant byte string under the symbol
//! `__temen_iface__<tag>`, holding the interface's name and its ops in order,
//!
//! ```text
//! exec.host { run: (i64, i64) -> (i64); pass: (cap) -> (cap); ping: () -> () }
//! ```
//!
//! each op's shape in the text IR's own function-type syntax ([`temen_text::parse_func_type`]), its
//! slots drawn from `i32 i64 f32 f64 cap`. The name is what the manifest and the grant say, dots and
//! all; the tag is any identifier, only tying the ops to their descriptor. Each op is a function named
//! `__temen_op__<tag>__<op>`. A module that **defines** every op serves the interface; one that only
//! **declares** them imports it, and a call of a declared op is a `call.import` of that op. A mix is
//! refused. A `cap` is an `int` / `i32` in the source; two or more results are a small struct
//! returned by value (the §3a multi-result convention).
//!
//! A served op runs on a data stack of its own: the serve loop that dispatches it is suspended
//! mid-frame, so the op cannot share the loop's stack.
//!
//! - When **no served op can park** ([`temen_ir::seams::handler_never_parks`]), every trampoline
//!   uses one static 256 KiB serve stack ([`ServeLayout::Single`]), preserving `handler_never_parks`
//!   so §10.2 direct handoff stays active with zero overhead.
//! - When **any served op can park** (`#2964`: I/O, `malloc`, futexes, spawns/joins, indirect
//!   calls), the module reserves an 8-byte atomic bitmap plus 64 demand-zero 64 KiB stack slots
//!   ([`ServeLayout::Pool`]). Because `temen_kernel::ServeQueue` caps `queued + in_flight <= 64`
//!   (`SVC_QUEUE_CAP`), each live dispatch atomically claims a free bit (`ctz(!old)` +
//!   `i64.atomic.cmpxchg`), runs on its dedicated slot, and clears the bit (`i64.atomic.rmw.and`)
//!   on return — zero new IR ops, zero escape-TCB, durable-clean.

use std::cell::RefCell;
use std::collections::HashMap;

use temen_ir::seams::handler_never_parks;
use temen_ir::{
    AtomicRmwOp, BinOp, CmpOp, Func, FuncType, IfaceOp, ImplExport, Inst, IntTy, IntUnOp, Ordering,
    Terminator, TypeEntry, ValType,
};

use crate::ll::ast::{Module as LModule, Parameter, Type};
use crate::{param_vtypes, result_types, unsup, Error, Types};

/// The descriptor symbol prefix: `__temen_iface__<tag>`.
pub(crate) const IFACE_PREFIX: &str = "__temen_iface__";
/// The op symbol prefix: `__temen_op__<tag>__<op>`.
pub(crate) const OP_PREFIX: &str = "__temen_op__";
/// Single static serve stack size when no served op can park (256 KiB).
pub(crate) const SERVE_STACK_SIZE: u64 = 256 * 1024;
/// Number of per-dispatch stack slots in the lock-free pool (matches `SVC_QUEUE_CAP = 64`).
pub(crate) const SERVE_POOL_SLOTS: u64 = 64;
/// Log2 byte size of each pool slot (`64 KiB`; 64 slots = 4 MiB demand-zero VA).
pub(crate) const SERVE_POOL_SLOT_LOG2: u32 = 16;
/// Byte size of one pool slot (`64 KiB`).
pub(crate) const SERVE_POOL_SLOT_SIZE: u64 = 1u64 << SERVE_POOL_SLOT_LOG2;
/// Total byte span of the 64 demand-zero stack slots (`4 MiB`).
pub(crate) const SERVE_POOL_SIZE: u64 = SERVE_POOL_SLOTS * SERVE_POOL_SLOT_SIZE;

/// Data-stack layout reserved for a module's served interface trampolines (`#2961`, `#2964`).
#[derive(Clone, Copy, Debug)]
pub(crate) enum ServeLayout {
    /// No served op can park: one static 256 KiB data stack growing up from `sp`.
    Single { sp: u64 },
    /// At least one served op can park: an 8-byte zero-initialized atomic `u64` slot mask at
    /// `mask_addr` followed by 64 demand-zero 64 KiB data stacks growing up from
    /// `pool_base + (slot_idx << SERVE_POOL_SLOT_LOG2)`.
    Pool { mask_addr: u64, pool_base: u64 },
}

impl ServeLayout {
    /// End byte offset (exclusive) of the reserved serve stack area in the guest window.
    pub(crate) fn end(self) -> u64 {
        match self {
            ServeLayout::Single { sp } => sp + SERVE_STACK_SIZE,
            ServeLayout::Pool { pool_base, .. } => pool_base + SERVE_POOL_SIZE,
        }
    }
}

/// One interface a module names.
pub(crate) struct Iface {
    /// The interface's name, as the descriptor states it: the impl-export's or the import's.
    pub name: String,
    /// The descriptor symbol's tag, which names the op functions ([`op_symbol`]).
    pub tag: String,
    /// The ops in declaration order: their names and signatures, a handle slot typed `cap`.
    pub ops: Vec<(String, FuncType)>,
    /// Each op's signature in the source, where a `cap` slot is the `i32` (or, widened by the
    /// frontend's struct-return coercion, the `i64`) holding the handle: what the op's function
    /// takes and answers ([`check_sig`]). An imported op never declared is the `i32` form.
    pub storage: Vec<FuncType>,
    /// Whether this module serves it (defines its ops) rather than importing it.
    pub served: bool,
    /// Whether an imported interface is optional (`optional name { ... }`).
    pub optional: bool,
}

/// Every interface a module names, sorted by descriptor symbol, so a served interface's export index (the
/// handle a grant names it by) does not depend on symbol order.
#[derive(Default)]
pub(crate) struct Ifaces {
    pub list: Vec<Iface>,
    /// An imported op's symbol → `(interface, op)`.
    pub imported_ops: HashMap<String, (usize, u32)>,
}

impl Ifaces {
    pub fn any_served(&self) -> bool {
        self.list.iter().any(|i| i.served)
    }
}

/// The op function's symbol.
pub(crate) fn op_symbol(tag: &str, op: &str) -> String {
    format!("{OP_PREFIX}{tag}__{op}")
}

/// Collect the module's interfaces from its descriptors (`gbytes`: each constant global's bytes).
pub(crate) fn collect(
    m: &LModule,
    gbytes: &HashMap<String, Vec<u8>>,
    defined: &HashMap<String, u32>,
) -> Result<Ifaces, Error> {
    let mut list = Vec::new();
    let mut names: Vec<(&String, &Vec<u8>)> = gbytes
        .iter()
        .filter(|(n, _)| n.starts_with(IFACE_PREFIX))
        .collect();
    names.sort();
    for (sym, bytes) in names {
        let tag = &sym[IFACE_PREFIX.len()..];
        if !is_ident(tag) {
            return unsup(format!(
                "interface descriptor `{sym}`: `{tag}` is not a tag"
            ));
        }
        let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
        let text = std::str::from_utf8(&bytes[..end]).map_err(|_| {
            Error::Unsupported(format!("interface descriptor `{sym}` is not UTF-8"))
        })?;
        let ParsedDescriptor {
            optional,
            name,
            ops,
        } = parse_descriptor(text)
            .map_err(|e| Error::Unsupported(format!("interface descriptor `{sym}`: {e}")))?;
        if list.iter().any(|i: &Iface| i.name == name) {
            return unsup(format!("interface `{name}` has two descriptors"));
        }
        let defs = ops
            .iter()
            .filter(|(op, _)| defined.contains_key(&op_symbol(tag, op)))
            .count();
        if defs != 0 && defs != ops.len() {
            return unsup(format!(
                "interface `{name}`: {defs} of its {} ops are defined here; a module serves an \
                 interface (defines every op) or imports it (defines none)",
                ops.len()
            ));
        }
        if defs != 0 && optional {
            return unsup(format!(
                "interface `{name}`: a served interface cannot be `optional`"
            ));
        }
        let mut storage = Vec::with_capacity(ops.len());
        for (op, sig) in &ops {
            let sym = op_symbol(tag, op);
            let src = match m.functions.iter().find(|f| f.name == sym) {
                Some(f) => Some((&f.parameters, f.return_type.as_ref())),
                None => m
                    .func_declarations
                    .iter()
                    .find(|d| d.name == sym)
                    .map(|d| (&d.parameters, d.return_type.as_ref())),
            };
            storage.push(match src {
                Some((ps, ret)) => check_sig(&sym, ps, ret, &m.types, sig)?,
                None => FuncType {
                    params: narrow(&sig.params),
                    results: narrow(&sig.results),
                },
            });
        }
        list.push(Iface {
            name,
            tag: tag.to_string(),
            ops,
            storage,
            served: defs != 0,
            optional,
        });
    }
    // An op symbol with no descriptor is a typo or a missing header: refused, never a plain call.
    let mut known: HashMap<String, (usize, u32)> = HashMap::new();
    for (i, iface) in list.iter().enumerate() {
        for (k, (op, _)) in iface.ops.iter().enumerate() {
            known.insert(op_symbol(&iface.tag, op), (i, k as u32));
        }
    }
    let fn_names = m
        .functions
        .iter()
        .map(|f| f.name.as_str())
        .chain(m.func_declarations.iter().map(|d| d.name.as_str()));
    for f in fn_names {
        if f.starts_with(OP_PREFIX) && !known.contains_key(f) {
            return unsup(format!("`{f}` names no op of any interface descriptor"));
        }
    }
    let imported_ops = known
        .into_iter()
        .filter(|(_, (i, _))| !list[*i].served)
        .collect();
    Ok(Ifaces { list, imported_ops })
}

/// What the call lowering needs of a module's interfaces.
#[derive(Default)]
pub(crate) struct Lowering {
    /// A served interface's descriptor symbol → its impl-export index.
    pub grants: HashMap<String, u32>,
    /// An imported op's symbol → `(interface, op, signature, source signature)`.
    pub ops: HashMap<String, (String, u32, FuncType, FuncType)>,
}

impl Lowering {
    pub fn new(ifaces: &Ifaces) -> Lowering {
        let grants = ifaces
            .list
            .iter()
            .filter(|i| i.served)
            .enumerate()
            .map(|(k, i)| (format!("{IFACE_PREFIX}{}", i.tag), k as u32))
            .collect();
        let ops = ifaces
            .imported_ops
            .iter()
            .map(|(sym, &(i, k))| {
                let iface = &ifaces.list[i];
                let sig = iface.ops[k as usize].1.clone();
                let storage = iface.storage[k as usize].clone();
                (sym.clone(), (iface.name.clone(), k, sig, storage))
            })
            .collect();
        Lowering { grants, ops }
    }
}

/// Intern an interface's op list into the module's type section: each op's signature as a `Func`
/// entry, then the `Interface` entry naming them (deduped, like [`crate::intern_sig`]).
pub(crate) fn intern_iface(types: &RefCell<Vec<TypeEntry>>, ops: &[(String, FuncType)]) -> u32 {
    let elems: Vec<IfaceOp> = ops
        .iter()
        .map(|(name, sig)| IfaceOp {
            name: name.clone(),
            ty: crate::intern_sig(types, sig.clone()),
        })
        .collect();
    let mut t = types.borrow_mut();
    if let Some(i) = t
        .iter()
        .position(|e| matches!(e, TypeEntry::Interface(x) if *x == elems))
    {
        return i as u32;
    }
    t.push(TypeEntry::Interface(elems));
    (t.len() - 1) as u32
}

/// Whether any served op of any served interface in `ifaces` can park (evaluated on the already
/// translated target functions via [`handler_never_parks`]).
pub(crate) fn any_handler_can_park(
    ifaces: &Ifaces,
    name2idx: &HashMap<String, u32>,
    funcs: &[Func],
) -> bool {
    ifaces.list.iter().filter(|i| i.served).any(|iface| {
        iface.ops.iter().any(|(op, _)| {
            let target = name2idx[&op_symbol(&iface.tag, op)];
            !handler_never_parks(funcs, target)
        })
    })
}

/// Each served interface's impl-export. Its ops are trampolines appended to `funcs`: each takes the
/// op's own signature, `cap` slots and all, and calls the op's source function with the data-SP
/// every translated function takes first (§3d) — either the single static stack
/// ([`ServeLayout::Single`]) or a per-dispatch slot claimed from the lock-free 64-slot bitmap
/// ([`ServeLayout::Pool`], `#2964`).
pub(crate) fn impl_exports(
    ifaces: &Ifaces,
    name2idx: &HashMap<String, u32>,
    layout: Option<ServeLayout>,
    types: &RefCell<Vec<TypeEntry>>,
    funcs: &mut Vec<Func>,
) -> Vec<ImplExport> {
    let mut out = Vec::new();
    for iface in ifaces.list.iter().filter(|i| i.served) {
        let layout = layout.expect("served interfaces require a ServeLayout");
        let mut ops = Vec::with_capacity(iface.ops.len());
        for ((op, sig), storage) in iface.ops.iter().zip(&iface.storage) {
            let target = name2idx[&op_symbol(&iface.tag, op)];
            ops.push(funcs.len() as u32);
            let f = match layout {
                ServeLayout::Single { sp } => trampoline_single(target, sig, storage, sp),
                ServeLayout::Pool {
                    mask_addr,
                    pool_base,
                } => trampoline_pool(target, sig, storage, mask_addr, pool_base),
            };
            funcs.push(f);
        }
        out.push(ImplExport {
            name: iface.name.clone(),
            interface: intern_iface(types, &iface.ops),
            ops,
            threaded: false,
        });
    }
    out
}

fn trampoline_single(target: u32, sig: &FuncType, storage: &FuncType, serve_sp: u64) -> Func {
    let mut func = Func::new(sig.params.clone(), sig.results.clone());
    // v0..n are the op's arguments; `next` is the next value an instruction defines.
    let n = sig.params.len() as u32;
    let mut b = Body::new(n);
    let sp = b.push(Inst::ConstI64(serve_sp as i64));
    let mut args = vec![sp];
    for (k, (&want, &have)) in storage.params.iter().zip(&sig.params).enumerate() {
        args.push(b.convert(k as u32, have, want));
    }
    let call = func.call(target, &args);
    let first = b.push_multi(call, sig.results.len() as u32);
    let mut results = Vec::with_capacity(sig.results.len());
    for (k, (&have, &want)) in storage.results.iter().zip(&sig.results).enumerate() {
        results.push(b.convert(first + k as u32, have, want));
    }
    let term = func.ret(&results);
    func.push_block(0, &sig.params, &b.insts, term);
    func
}

/// Lock-free 64-slot stack pool trampoline (`#2964`):
///
/// - `block 0 (v0..n)`: materialize constants (`mask_addr`, `-1`, `1`, `pool_base`, `slot_log2`),
///   branch to `block 1`.
/// - `block 1 ()`: `old = atomic.load i64 [mask_addr]`; if `old == -1` branch to `block 4`
///   (`unreachable`, fail closed — impossible under `SVC_QUEUE_CAP = 64`), else `block 2 (old)`.
/// - `block 2 (old)`: `idx = ctz(!old)`, `bit = 1 << idx`, `prev = atomic.cmpxchg [mask_addr] old (old | bit)`;
///   if `prev == old` branch to `block 3 (idx, bit)`, else retry `block 1`.
/// - `block 3 (idx, bit)`: compute `sp = pool_base + (idx << SERVE_POOL_SLOT_LOG2)`, invoke
///   `target(sp, converted_params...)`, release slot with `atomic.rmw.and [mask_addr] !bit`, and
///   return converted results.
/// - `block 4 ()`: `unreachable`.
fn trampoline_pool(
    target: u32,
    sig: &FuncType,
    storage: &FuncType,
    mask_addr: u64,
    pool_base: u64,
) -> Func {
    let mut func = Func::new(sig.params.clone(), sig.results.clone());
    let n = sig.params.len() as u32;
    let mut next_val = n;

    // block 0: constants (strictly dominates blocks 1..=4).
    let mut b0 = Body::new(next_val);
    let v_mask = b0.push(Inst::ConstI64(mask_addr as i64));
    let v_neg1 = b0.push(Inst::ConstI64(-1));
    let v_one = b0.push(Inst::ConstI64(1));
    let v_base = b0.push(Inst::ConstI64(pool_base as i64));
    let v_sh = b0.push(Inst::ConstI64(SERVE_POOL_SLOT_LOG2 as i64));
    next_val = b0.next;
    let t0 = func.br(1, &[]);
    func.push_block(0, &sig.params, &b0.insts, t0);

    // block 1: load current slot mask and fail closed if all 64 bits are occupied.
    let mut b1 = Body::new(next_val);
    let v_old = b1.push(Inst::AtomicLoad {
        ty: IntTy::I64,
        order: Ordering::Acquire,
        addr: v_mask,
        offset: 0,
    });
    let v_full = b1.push(Inst::IntCmp {
        ty: IntTy::I64,
        op: CmpOp::Eq,
        a: v_old,
        b: v_neg1,
    });
    next_val = b1.next;
    let t1 = func.br_if(v_full, 4, &[], 2, &[v_old]);
    func.push_block(0, &[], &b1.insts, t1);

    // block 2 (v_old2: i64): claim first free bit with CAS, retrying block 1 on contention.
    let v_old2 = next_val;
    next_val += 1;
    let mut b2 = Body::new(next_val);
    let v_inv = b2.push(Inst::IntBin {
        ty: IntTy::I64,
        op: BinOp::Xor,
        a: v_old2,
        b: v_neg1,
    });
    let v_idx = b2.push(Inst::IntUn {
        ty: IntTy::I64,
        op: IntUnOp::Ctz,
        a: v_inv,
    });
    let v_bit = b2.push(Inst::IntBin {
        ty: IntTy::I64,
        op: BinOp::Shl,
        a: v_one,
        b: v_idx,
    });
    let v_new = b2.push(Inst::IntBin {
        ty: IntTy::I64,
        op: BinOp::Or,
        a: v_old2,
        b: v_bit,
    });
    let v_prev = b2.push(Inst::AtomicCmpxchg {
        ty: IntTy::I64,
        order: Ordering::AcqRel,
        addr: v_mask,
        expected: v_old2,
        replacement: v_new,
        offset: 0,
    });
    let v_ok = b2.push(Inst::IntCmp {
        ty: IntTy::I64,
        op: CmpOp::Eq,
        a: v_prev,
        b: v_old2,
    });
    next_val = b2.next;
    let t2 = func.br_if(v_ok, 3, &[v_idx, v_bit], 1, &[]);
    func.push_block(1, &[ValType::I64], &b2.insts, t2);

    // block 3 (v_idx3: i64, v_bit3: i64): run target on claimed slot, then release bit.
    let v_idx3 = next_val;
    let v_bit3 = next_val + 1;
    next_val += 2;
    let mut b3 = Body::new(next_val);
    let v_off = b3.push(Inst::IntBin {
        ty: IntTy::I64,
        op: BinOp::Shl,
        a: v_idx3,
        b: v_sh,
    });
    let v_sp = b3.push(Inst::IntBin {
        ty: IntTy::I64,
        op: BinOp::Add,
        a: v_base,
        b: v_off,
    });
    let mut args = vec![v_sp];
    for (k, (&want, &have)) in storage.params.iter().zip(&sig.params).enumerate() {
        args.push(b3.convert(k as u32, have, want));
    }
    let call = func.call(target, &args);
    let first = b3.push_multi(call, sig.results.len() as u32);
    let v_clr = b3.push(Inst::IntBin {
        ty: IntTy::I64,
        op: BinOp::Xor,
        a: v_bit3,
        b: v_neg1,
    });
    let _released = b3.push(Inst::AtomicRmw {
        ty: IntTy::I64,
        op: AtomicRmwOp::And,
        order: Ordering::Release,
        addr: v_mask,
        value: v_clr,
        offset: 0,
    });
    let mut results = Vec::with_capacity(sig.results.len());
    for (k, (&have, &want)) in storage.results.iter().zip(&sig.results).enumerate() {
        results.push(b3.convert(first + k as u32, have, want));
    }
    let t3 = func.ret(&results);
    func.push_block(2, &[ValType::I64, ValType::I64], &b3.insts, t3);

    // block 4: fail-closed trap if all 64 slots are ever occupied.
    func.push_block(1, &[], &[], Terminator::Unreachable);
    func
}

/// A one-block body under construction: its instructions and the next value one defines.
struct Body {
    insts: Vec<Inst>,
    next: u32,
}

impl Body {
    fn new(next: u32) -> Self {
        Body {
            insts: Vec::new(),
            next,
        }
    }

    fn push(&mut self, inst: Inst) -> u32 {
        self.insts.push(inst);
        let v = self.next;
        self.next += 1;
        v
    }

    fn push_multi(&mut self, inst: Inst, results: u32) -> u32 {
        self.insts.push(inst);
        let first = self.next;
        self.next += results;
        first
    }

    /// Value `v` of type `have` as a value of type `want` ([`conversion`]).
    fn convert(&mut self, v: u32, have: ValType, want: ValType) -> u32 {
        match conversion(have, want) {
            Some(op) => self.push(Inst::Convert { op, a: v }),
            None => v,
        }
    }
}

/// The conversion from a value of type `have` to one of type `want`, where one is a `cap` slot and
/// the other its `i64` source storage; `None` when the two hold a handle alike. A handle is an
/// `i32`, and an `i64` holding one is its sign extension.
pub(crate) fn conversion(have: ValType, want: ValType) -> Option<temen_ir::ConvOp> {
    match (have, want) {
        (ValType::Cap | ValType::I32, ValType::I64) => Some(temen_ir::ConvOp::ExtendI32S),
        (ValType::I64, ValType::Cap | ValType::I32) => Some(temen_ir::ConvOp::WrapI64),
        _ => None,
    }
}

/// Check that a source function's signature is the op's, a `cap` slot being an `i32`.
pub(crate) fn check_sig(
    what: &str,
    params: &[Parameter],
    ret: &Type,
    types: &Types,
    want: &FuncType,
) -> Result<FuncType, Error> {
    let mut ps = Vec::new();
    for p in params {
        ps.extend(param_vtypes(p.ty.as_ref())?);
    }
    let rs = result_types(ret, types)?;
    let fits = |have: &[ValType], want: &[ValType]| {
        have.len() == want.len()
            && have.iter().zip(want).all(|(&h, &w)| {
                h == w || (w == ValType::Cap && matches!(h, ValType::I32 | ValType::I64))
            })
    };
    if !fits(&ps, &want.params) || !fits(&rs, &want.results) {
        return unsup(format!(
            "`{what}` is declared ({ps:?}) -> ({rs:?}) but its interface says ({:?}) -> ({:?}); a \
             `cap` is an `int` / `i32`",
            want.params, want.results
        ));
    }
    Ok(FuncType {
        params: ps,
        results: rs,
    })
}

/// A signature's source form when nothing declares it: each `cap` an `i32`.
fn narrow(ts: &[ValType]) -> Vec<ValType> {
    ts.iter()
        .map(|&t| if t == ValType::Cap { ValType::I32 } else { t })
        .collect()
}

fn is_ident(s: &str) -> bool {
    !s.is_empty()
        && !s.contains("__")
        && s.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
        && !s.starts_with(|c: char| c.is_ascii_digit())
}

pub(crate) struct ParsedDescriptor {
    pub optional: bool,
    pub name: String,
    pub ops: Vec<(String, FuncType)>,
}

/// Parse `[optional] name { op: (t, …) -> (t, …); … }`: whether optional, the interface's name,
/// and its ops in order.
pub(crate) fn parse_descriptor(text: &str) -> Result<ParsedDescriptor, String> {
    let (head, rest) = text
        .split_once('{')
        .ok_or("expected `name { op: type; … }`")?;
    let head = head.trim();
    let (optional, name) = match head.strip_prefix("optional") {
        Some(after) if after.starts_with(char::is_whitespace) => (true, after.trim()),
        _ => (false, head),
    };
    let body = rest
        .trim_end()
        .strip_suffix('}')
        .ok_or("expected `}` closing the op list")?;
    if name.is_empty() || name.contains(|c: char| c.is_whitespace() || "{};:".contains(c)) {
        return Err(format!("`{name}` is not an interface name"));
    }
    let mut ops: Vec<(String, FuncType)> = Vec::new();
    for item in body.split(';').map(str::trim).filter(|s| !s.is_empty()) {
        let (op, ty) = item
            .split_once(':')
            .ok_or(format!("`{item}`: expected `op: type`"))?;
        let op = op.trim();
        if !is_ident(op) {
            return Err(format!("`{op}` is not an op name"));
        }
        if ops.iter().any(|(n, _)| n == op) {
            return Err(format!("op `{op}` is declared twice"));
        }
        let sig = temen_text::parse_func_type(ty).map_err(|e| format!("op `{op}`: {}", e.0))?;
        if let Some(t) = sig.params.iter().chain(&sig.results).find(|t| {
            !matches!(
                t,
                ValType::I32 | ValType::I64 | ValType::F32 | ValType::F64 | ValType::Cap
            )
        }) {
            return Err(format!("op `{op}`: a `{t:?}` slot (i32 i64 f32 f64 cap)"));
        }
        ops.push((op.to_string(), sig));
    }
    if ops.is_empty() {
        return Err("an interface has at least one op".into());
    }
    Ok(ParsedDescriptor {
        optional,
        name: name.to_string(),
        ops,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_descriptor_parses_its_name_and_its_ops_in_order() {
        let ParsedDescriptor {
            optional,
            name,
            ops,
        } = parse_descriptor(
            " exec.host { run: (i64, i64) -> (i64); pass: (cap)->(cap) ;ping: () -> () } ",
        )
        .unwrap();
        assert!(!optional);
        assert_eq!(name, "exec.host");
        let names: Vec<&str> = ops.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, ["run", "pass", "ping"]);
        assert_eq!(ops[1].1.params, [ValType::Cap]);
        assert_eq!(ops[1].1.results, [ValType::Cap]);
        assert!(ops[2].1.results.is_empty());

        let opt = parse_descriptor("optional fs { close: (i64) -> (i64) }").unwrap();
        assert!(opt.optional);
        assert_eq!(opt.name, "fs");
    }

    #[test]
    fn a_malformed_descriptor_is_refused() {
        for bad in [
            "",
            "x { }",
            "{ run: () -> () }",
            "x { run }",
            "x { run: (i8) -> () }",
            "x { run: () -> i64 }",
            "x { run: (v128) -> () }",
            "x { a: () -> (); a: () -> () }",
            "x { y__z: () -> () }",
            "x { run: () -> () junk }",
            "a b { run: () -> () }",
        ] {
            assert!(parse_descriptor(bad).is_err(), "{bad:?}");
        }
    }
}
