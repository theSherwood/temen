//! WGSL shader hardening pass (`#2330` B.2 & C, `#2839`, `INVARIANTS.md` #2, #3 & #14).
//!
//! Runs once per `Command::CreateShaderModule` before handing WGSL to `wgpu`:
//!
//! 1. **Bounded loop fuel (`#2330` B.2):** Every function / entry point containing a loop gets a
//!    local `_temen_fuel: u32 = max_loop_iters` checked and decremented at every loop header, so
//!    hostile or buggy infinite shader loops terminate cleanly instead of hanging the GPU or
//!    triggering a TDR device-lost. Because WGSL requires barrier-containing loops to have
//!    workgroup-uniform iteration counts, every lane hits `0u` on the identical iteration.
//! 2. **Deterministic `ReadZeroSkipWrite` OOB semantics (`#2330` C):** Every array `Load`,
//!    `Store`, and `Atomic` through an indexed pointer chain (`Access` / `AccessIndex` into
//!    `TypeInner::Array`, whether runtime-sized storage or fixed-size array) is explicitly guarded
//!    by `u32(index) < array_len`:
//!    - OOB stores and atomics are **deterministically skipped** (never overwrite the last element
//!      on Metal / non-robustness2 Vulkan / Dawn).
//!    - OOB loads **deterministically yield zero** (never return the clamped last element).
//!
//! The rewritten module is re-validated with `naga::valid::Validator` before emitting WGSL. If a
//! guest submits invalid WGSL, this pass returns `Err` and the caller falls through to `wgpu` so
//! WebGPU's own error scope reports the exact diagnostic as a value without panicking.

use std::collections::HashMap;

use naga::back::wgsl as wgsl_out;
use naga::front::wgsl as wgsl_in;
use naga::proc::TypeResolution;
use naga::valid::{Capabilities, FunctionInfo, ModuleInfo, ValidationFlags, Validator};
use naga::{
    Arena, ArraySize, BinaryOperator, Block, Expression, Function, Handle, Literal, LocalVariable,
    Module, Range, Scalar, ScalarKind, Span, Statement, Type, TypeInner,
};

/// Rewrites guest WGSL to inject loop fuel (`max_loop_iters`) and deterministic
/// `ReadZeroSkipWrite` array bounds checks, returning validated WGSL source.
pub fn harden_wgsl(src: &str, max_loop_iters: u32) -> Result<String, String> {
    let mut module = wgsl_in::parse_str(src).map_err(|e| e.emit_to_string(src))?;
    let info = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .map_err(|e| format!("{e:?}"))?;

    let u32_ty = ensure_u32_type(&mut module);

    let fn_handles: Vec<Handle<Function>> = module.functions.iter().map(|(h, _)| h).collect();
    for fh in fn_handles {
        let mut func = std::mem::take(&mut module.functions[fh]);
        let func_info = &info[fh];
        harden_function(&mut module, &mut func, func_info, u32_ty, max_loop_iters);
        module.functions[fh] = func;
    }

    for ep_idx in 0..module.entry_points.len() {
        let mut func = std::mem::take(&mut module.entry_points[ep_idx].function);
        let func_info = info.get_entry_point(ep_idx);
        harden_function(&mut module, &mut func, func_info, u32_ty, max_loop_iters);
        module.entry_points[ep_idx].function = func;
    }

    // Re-validate before emitting so any structural bug fails loudly here rather than reaching the
    // GPU driver.
    let new_info: ModuleInfo = Validator::new(ValidationFlags::all(), Capabilities::all())
        .validate(&module)
        .map_err(|e| format!("hardened WGSL validation failed: {e:?}"))?;
    wgsl_out::write_string(&module, &new_info, wgsl_out::WriterFlags::empty())
        .map_err(|e| format!("hardened WGSL emit failed: {e}"))
}

fn ensure_u32_type(module: &mut Module) -> Handle<Type> {
    for (h, ty) in module.types.iter() {
        if ty.inner == TypeInner::Scalar(Scalar::U32) {
            return h;
        }
    }
    module.types.insert(
        Type {
            name: None,
            inner: TypeInner::Scalar(Scalar::U32),
        },
        Span::UNDEFINED,
    )
}

fn ensure_type_handle(module: &mut Module, res: &TypeResolution) -> Handle<Type> {
    match res {
        TypeResolution::Handle(h) => *h,
        TypeResolution::Value(inner) => {
            for (h, ty) in module.types.iter() {
                if ty.inner == *inner {
                    return h;
                }
            }
            module.types.insert(
                Type {
                    name: None,
                    inner: inner.clone(),
                },
                Span::UNDEFINED,
            )
        }
    }
}

fn block_has_loop(block: &Block) -> bool {
    for stmt in block.iter() {
        match stmt {
            Statement::Loop { .. } => return true,
            Statement::Block(b) if block_has_loop(b) => return true,
            Statement::If { accept, reject, .. }
                if block_has_loop(accept) || block_has_loop(reject) =>
            {
                return true;
            }
            Statement::Switch { cases, .. } if cases.iter().any(|c| block_has_loop(&c.body)) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

/// One bounds check required for a pointer chain: `(base_array_ptr, index_expr_or_const, array_size)`.
enum IndexTerm {
    Expr(Handle<Expression>),
    Const(u32),
}

struct ArrayCheck {
    base: Handle<Expression>,
    index: IndexTerm,
    size: ArraySize,
}

/// Pre-allocated scratch local `(lv_ptr_handle, elem_type_handle)` for a guarded Load or Atomic
/// result. Allocated at the front of `func.expressions` so every in-place replacement of an original
/// expression handle `orig_h` strictly satisfies `lv_ptr.index() < orig_h.index()` (naga's
/// no-forward-dependency arena invariant).
struct GuardSlot {
    lv_ptr: Handle<Expression>,
    elem_ty: Handle<Type>,
}

fn scan_guarded_exprs(
    module: &mut Module,
    func: &Function,
    func_info: &FunctionInfo,
    block: &Block,
    out: &mut Vec<(Handle<Expression>, Handle<Type>)>,
) {
    for stmt in block.iter() {
        match stmt {
            Statement::Emit(range) => {
                for expr_h in range.clone() {
                    if let Expression::Load { pointer } = func.expressions[expr_h] {
                        if !collect_array_checks_orig(module, func, func_info, pointer).is_empty() {
                            let elem_ty = ensure_type_handle(module, &func_info[expr_h].ty);
                            out.push((expr_h, elem_ty));
                        }
                    }
                }
            }
            Statement::Atomic {
                pointer,
                result: Some(res_expr),
                ..
            } => {
                if !collect_array_checks_orig(module, func, func_info, *pointer).is_empty() {
                    let elem_ty = ensure_type_handle(module, &func_info[*res_expr].ty);
                    out.push((*res_expr, elem_ty));
                }
            }
            Statement::Block(b) => scan_guarded_exprs(module, func, func_info, b, out),
            Statement::If { accept, reject, .. } => {
                scan_guarded_exprs(module, func, func_info, accept, out);
                scan_guarded_exprs(module, func, func_info, reject, out);
            }
            Statement::Switch { cases, .. } => {
                for c in cases {
                    scan_guarded_exprs(module, func, func_info, &c.body, out);
                }
            }
            Statement::Loop {
                body, continuing, ..
            } => {
                scan_guarded_exprs(module, func, func_info, body, out);
                scan_guarded_exprs(module, func, func_info, continuing, out);
            }
            _ => {}
        }
    }
}

fn harden_function(
    module: &mut Module,
    func: &mut Function,
    func_info: &FunctionInfo,
    u32_ty: Handle<Type>,
    max_loop_iters: u32,
) {
    // 1. Identify every Load / AtomicResult expression that requires a guarded scratch local.
    let mut guarded_orig: Vec<(Handle<Expression>, Handle<Type>)> = Vec::new();
    scan_guarded_exprs(module, func, func_info, &func.body, &mut guarded_orig);

    // 2. Rebuild `func.expressions` placing all scratch `Expression::LocalVariable` handles first
    //    so their indices are strictly smaller than every shifted original expression handle.
    let mut new_arena = Arena::new();
    let mut pre_slots: Vec<(Handle<Expression>, GuardSlot)> =
        Vec::with_capacity(guarded_orig.len());
    for (orig_h, elem_ty) in guarded_orig {
        let lv = func.local_variables.append(
            LocalVariable {
                name: None,
                ty: elem_ty,
                init: None,
            },
            Span::UNDEFINED,
        );
        let lv_ptr = new_arena.append(Expression::LocalVariable(lv), Span::UNDEFINED);
        pre_slots.push((orig_h, GuardSlot { lv_ptr, elem_ty }));
    }

    let orig_offset = new_arena.len();
    let old_arena = std::mem::take(&mut func.expressions);
    let mut old_to_new: Vec<Handle<Expression>> = Vec::with_capacity(old_arena.len());
    let mut new_to_old: Vec<Handle<Expression>> = Vec::with_capacity(old_arena.len());
    for (old_h, expr) in old_arena.iter() {
        let mapped = remap_expr(expr.clone(), &old_to_new);
        let new_h = new_arena.append(mapped, Span::UNDEFINED);
        debug_assert_eq!(old_to_new.len(), old_h.index());
        old_to_new.push(new_h);
        new_to_old.push(old_h);
    }
    func.expressions = new_arena;

    // Remap local variable initializers, named expressions, and body handles.
    for (_, lv) in func.local_variables.iter_mut() {
        if let Some(ref mut init) = lv.init {
            *init = old_to_new[init.index()];
        }
    }
    let old_named = std::mem::take(&mut func.named_expressions);
    for (h, name) in old_named {
        func.named_expressions.insert(old_to_new[h.index()], name);
    }
    let mut body = std::mem::take(&mut func.body);
    remap_block(&mut body, &old_to_new);

    let mut guard_slots: HashMap<Handle<Expression>, GuardSlot> =
        HashMap::with_capacity(pre_slots.len());
    for (orig_h, slot) in pre_slots {
        guard_slots.insert(old_to_new[orig_h.index()], slot);
    }

    // 3. Optional loop fuel local variable (`_temen_fuel: u32`).
    let fuel_ptr = if max_loop_iters > 0 && block_has_loop(&body) {
        let init_val = func.expressions.append(
            Expression::Literal(Literal::U32(max_loop_iters)),
            Span::UNDEFINED,
        );
        let lv = func.local_variables.append(
            LocalVariable {
                name: Some("_temen_fuel".to_string()),
                ty: u32_ty,
                init: Some(init_val),
            },
            Span::UNDEFINED,
        );
        Some(
            func.expressions
                .append(Expression::LocalVariable(lv), Span::UNDEFINED),
        )
    } else {
        None
    };

    let ctx = RewriteCtx {
        func_info,
        orig_offset,
        new_to_old: &new_to_old,
        guard_slots: &guard_slots,
        fuel_ptr,
        u32_ty,
    };
    func.body = rewrite_block(module, func, &ctx, body);
}

struct RewriteCtx<'a> {
    func_info: &'a FunctionInfo,
    orig_offset: usize,
    new_to_old: &'a [Handle<Expression>],
    guard_slots: &'a HashMap<Handle<Expression>, GuardSlot>,
    fuel_ptr: Option<Handle<Expression>>,
    u32_ty: Handle<Type>,
}

impl RewriteCtx<'_> {
    fn orig_handle(&self, h: Handle<Expression>) -> Option<Handle<Expression>> {
        let idx = h.index().checked_sub(self.orig_offset)?;
        self.new_to_old.get(idx).copied()
    }
}

fn remap_h(h: Handle<Expression>, map: &[Handle<Expression>]) -> Handle<Expression> {
    map[h.index()]
}

fn remap_range(r: Range<Expression>, map: &[Handle<Expression>]) -> Range<Expression> {
    let Some((first, last)) = r.first_and_last() else {
        return r;
    };
    Range::new_from_bounds(remap_h(first, map), remap_h(last, map))
}

fn remap_expr(expr: Expression, map: &[Handle<Expression>]) -> Expression {
    match expr {
        Expression::Compose { ty, mut components } => {
            for c in &mut components {
                *c = remap_h(*c, map);
            }
            Expression::Compose { ty, components }
        }
        Expression::Splat { size, value } => Expression::Splat {
            size,
            value: remap_h(value, map),
        },
        Expression::Swizzle {
            size,
            vector,
            pattern,
        } => Expression::Swizzle {
            size,
            vector: remap_h(vector, map),
            pattern,
        },
        Expression::Access { base, index } => Expression::Access {
            base: remap_h(base, map),
            index: remap_h(index, map),
        },
        Expression::AccessIndex { base, index } => Expression::AccessIndex {
            base: remap_h(base, map),
            index,
        },
        Expression::Load { pointer } => Expression::Load {
            pointer: remap_h(pointer, map),
        },
        Expression::ImageSample {
            image,
            sampler,
            gather,
            coordinate,
            array_index,
            offset,
            level,
            depth_ref,
        } => Expression::ImageSample {
            image: remap_h(image, map),
            sampler: remap_h(sampler, map),
            gather,
            coordinate: remap_h(coordinate, map),
            array_index: array_index.map(|h| remap_h(h, map)),
            offset: offset.map(|h| remap_h(h, map)),
            level: match level {
                naga::SampleLevel::Auto => naga::SampleLevel::Auto,
                naga::SampleLevel::Zero => naga::SampleLevel::Zero,
                naga::SampleLevel::Exact(h) => naga::SampleLevel::Exact(remap_h(h, map)),
                naga::SampleLevel::Bias(h) => naga::SampleLevel::Bias(remap_h(h, map)),
                naga::SampleLevel::Gradient { x, y } => naga::SampleLevel::Gradient {
                    x: remap_h(x, map),
                    y: remap_h(y, map),
                },
            },
            depth_ref: depth_ref.map(|h| remap_h(h, map)),
        },
        Expression::ImageLoad {
            image,
            coordinate,
            array_index,
            sample,
            level,
        } => Expression::ImageLoad {
            image: remap_h(image, map),
            coordinate: remap_h(coordinate, map),
            array_index: array_index.map(|h| remap_h(h, map)),
            sample: sample.map(|h| remap_h(h, map)),
            level: level.map(|h| remap_h(h, map)),
        },
        Expression::ImageQuery { image, query } => Expression::ImageQuery {
            image: remap_h(image, map),
            query: match query {
                naga::ImageQuery::Size { level } => naga::ImageQuery::Size {
                    level: level.map(|h| remap_h(h, map)),
                },
                other => other,
            },
        },
        Expression::Unary { op, expr } => Expression::Unary {
            op,
            expr: remap_h(expr, map),
        },
        Expression::Binary { op, left, right } => Expression::Binary {
            op,
            left: remap_h(left, map),
            right: remap_h(right, map),
        },
        Expression::Select {
            condition,
            accept,
            reject,
        } => Expression::Select {
            condition: remap_h(condition, map),
            accept: remap_h(accept, map),
            reject: remap_h(reject, map),
        },
        Expression::Derivative { axis, ctrl, expr } => Expression::Derivative {
            axis,
            ctrl,
            expr: remap_h(expr, map),
        },
        Expression::Relational { fun, argument } => Expression::Relational {
            fun,
            argument: remap_h(argument, map),
        },
        Expression::Math {
            fun,
            arg,
            arg1,
            arg2,
            arg3,
        } => Expression::Math {
            fun,
            arg: remap_h(arg, map),
            arg1: arg1.map(|h| remap_h(h, map)),
            arg2: arg2.map(|h| remap_h(h, map)),
            arg3: arg3.map(|h| remap_h(h, map)),
        },
        Expression::As {
            expr,
            kind,
            convert,
        } => Expression::As {
            expr: remap_h(expr, map),
            kind,
            convert,
        },
        Expression::ArrayLength(h) => Expression::ArrayLength(remap_h(h, map)),
        Expression::RayQueryGetIntersection { query, committed } => {
            Expression::RayQueryGetIntersection {
                query: remap_h(query, map),
                committed,
            }
        }
        other => other,
    }
}

fn remap_block(block: &mut Block, map: &[Handle<Expression>]) {
    for stmt in block.iter_mut() {
        match stmt {
            Statement::Emit(r) => *r = remap_range(r.clone(), map),
            Statement::Block(b) => remap_block(b, map),
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                *condition = remap_h(*condition, map);
                remap_block(accept, map);
                remap_block(reject, map);
            }
            Statement::Switch { selector, cases } => {
                *selector = remap_h(*selector, map);
                for c in cases {
                    remap_block(&mut c.body, map);
                }
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                remap_block(body, map);
                remap_block(continuing, map);
                if let Some(ref mut bi) = break_if {
                    *bi = remap_h(*bi, map);
                }
            }
            Statement::Return { value } => {
                if let Some(ref mut v) = value {
                    *v = remap_h(*v, map);
                }
            }
            Statement::Store { pointer, value } => {
                *pointer = remap_h(*pointer, map);
                *value = remap_h(*value, map);
            }
            Statement::ImageStore {
                image,
                coordinate,
                array_index,
                value,
            } => {
                *image = remap_h(*image, map);
                *coordinate = remap_h(*coordinate, map);
                if let Some(ref mut ai) = array_index {
                    *ai = remap_h(*ai, map);
                }
                *value = remap_h(*value, map);
            }
            Statement::Atomic {
                pointer,
                fun,
                value,
                result,
            } => {
                *pointer = remap_h(*pointer, map);
                if let naga::AtomicFunction::Exchange {
                    compare: Some(ref mut c),
                } = fun
                {
                    *c = remap_h(*c, map);
                }
                *value = remap_h(*value, map);
                if let Some(ref mut r) = result {
                    *r = remap_h(*r, map);
                }
            }
            Statement::WorkGroupUniformLoad { pointer, result } => {
                *pointer = remap_h(*pointer, map);
                *result = remap_h(*result, map);
            }
            Statement::Call {
                arguments, result, ..
            } => {
                for a in arguments {
                    *a = remap_h(*a, map);
                }
                if let Some(ref mut r) = result {
                    *r = remap_h(*r, map);
                }
            }
            Statement::RayQuery { query, fun } => {
                *query = remap_h(*query, map);
                if let naga::RayQueryFunction::Initialize {
                    acceleration_structure,
                    descriptor,
                } = fun
                {
                    *acceleration_structure = remap_h(*acceleration_structure, map);
                    *descriptor = remap_h(*descriptor, map);
                }
            }
            Statement::SubgroupBallot { result, predicate } => {
                *result = remap_h(*result, map);
                if let Some(ref mut p) = predicate {
                    *p = remap_h(*p, map);
                }
            }
            Statement::SubgroupCollectiveOperation {
                argument, result, ..
            } => {
                *argument = remap_h(*argument, map);
                *result = remap_h(*result, map);
            }
            Statement::SubgroupGather {
                mode,
                argument,
                result,
            } => {
                match mode {
                    naga::GatherMode::BroadcastFirst => {}
                    naga::GatherMode::Broadcast(h)
                    | naga::GatherMode::Shuffle(h)
                    | naga::GatherMode::ShuffleDown(h)
                    | naga::GatherMode::ShuffleUp(h)
                    | naga::GatherMode::ShuffleXor(h) => *h = remap_h(*h, map),
                }
                *argument = remap_h(*argument, map);
                *result = remap_h(*result, map);
            }
            Statement::ImageAtomic {
                image,
                coordinate,
                array_index,
                fun,
                value,
            } => {
                *image = remap_h(*image, map);
                *coordinate = remap_h(*coordinate, map);
                if let Some(ref mut ai) = array_index {
                    *ai = remap_h(*ai, map);
                }
                if let naga::AtomicFunction::Exchange {
                    compare: Some(ref mut c),
                } = fun
                {
                    *c = remap_h(*c, map);
                }
                *value = remap_h(*value, map);
            }
            Statement::Break | Statement::Continue | Statement::Kill | Statement::Barrier(_) => {}
        }
    }
}

fn collect_array_checks_orig(
    module: &Module,
    func: &Function,
    func_info: &FunctionInfo,
    mut ptr: Handle<Expression>,
) -> Vec<ArrayCheck> {
    let mut checks = Vec::new();
    loop {
        match func.expressions[ptr] {
            Expression::Access { base, index } => {
                if let Some(size) = pointer_array_size_orig(module, func_info, base) {
                    checks.push(ArrayCheck {
                        base,
                        index: IndexTerm::Expr(index),
                        size,
                    });
                }
                ptr = base;
            }
            Expression::AccessIndex { base, index } => {
                if let Some(size @ ArraySize::Dynamic) =
                    pointer_array_size_orig(module, func_info, base)
                {
                    checks.push(ArrayCheck {
                        base,
                        index: IndexTerm::Const(index),
                        size,
                    });
                }
                ptr = base;
            }
            _ => break,
        }
    }
    checks.reverse();
    checks
}

fn collect_array_checks(
    module: &Module,
    func: &Function,
    ctx: &RewriteCtx<'_>,
    mut ptr: Handle<Expression>,
) -> Vec<ArrayCheck> {
    let mut checks = Vec::new();
    loop {
        if ctx.orig_handle(ptr).is_none() {
            break;
        }
        match func.expressions[ptr] {
            Expression::Access { base, index } => {
                if let Some(orig_base) = ctx.orig_handle(base) {
                    if let Some(size) = pointer_array_size_orig(module, ctx.func_info, orig_base) {
                        checks.push(ArrayCheck {
                            base,
                            index: IndexTerm::Expr(index),
                            size,
                        });
                    }
                }
                ptr = base;
            }
            Expression::AccessIndex { base, index } => {
                if let Some(orig_base) = ctx.orig_handle(base) {
                    if let Some(size @ ArraySize::Dynamic) =
                        pointer_array_size_orig(module, ctx.func_info, orig_base)
                    {
                        checks.push(ArrayCheck {
                            base,
                            index: IndexTerm::Const(index),
                            size,
                        });
                    }
                }
                ptr = base;
            }
            _ => break,
        }
    }
    checks.reverse();
    checks
}

fn pointer_array_size_orig(
    module: &Module,
    func_info: &FunctionInfo,
    orig_expr: Handle<Expression>,
) -> Option<ArraySize> {
    match func_info[orig_expr].ty.inner_with(&module.types) {
        TypeInner::Pointer { base, .. } => match module.types[*base].inner {
            TypeInner::Array { size, .. } => Some(size),
            _ => None,
        },
        TypeInner::Array { size, .. } => Some(*size),
        _ => None,
    }
}

fn is_signed_int(module: &Module, ctx: &RewriteCtx<'_>, expr: Handle<Expression>) -> bool {
    let Some(orig) = ctx.orig_handle(expr) else {
        return false;
    };
    matches!(
        ctx.func_info[orig].ty.inner_with(&module.types),
        TypeInner::Scalar(Scalar {
            kind: ScalarKind::Sint,
            ..
        })
    )
}

/// Emits statements computing a combined boolean `in_bounds` expression for `checks`.
fn emit_bounds_condition(
    module: &Module,
    func: &mut Function,
    ctx: &RewriteCtx<'_>,
    checks: &[ArrayCheck],
    out: &mut Block,
) -> Handle<Expression> {
    let mut combined: Option<Handle<Expression>> = None;
    for chk in checks {
        let idx_u32 = match chk.index {
            IndexTerm::Const(c) => func
                .expressions
                .append(Expression::Literal(Literal::U32(c)), Span::UNDEFINED),
            IndexTerm::Expr(e) => {
                if is_signed_int(module, ctx, e) {
                    let cast = func.expressions.append(
                        Expression::As {
                            expr: e,
                            kind: ScalarKind::Uint,
                            convert: Some(4),
                        },
                        Span::UNDEFINED,
                    );
                    out.push(
                        Statement::Emit(Range::new_from_bounds(cast, cast)),
                        Span::UNDEFINED,
                    );
                    cast
                } else {
                    e
                }
            }
        };

        let len_u32 = match chk.size {
            ArraySize::Constant(n) => func
                .expressions
                .append(Expression::Literal(Literal::U32(n.get())), Span::UNDEFINED),
            ArraySize::Dynamic => {
                let len_expr = func
                    .expressions
                    .append(Expression::ArrayLength(chk.base), Span::UNDEFINED);
                out.push(
                    Statement::Emit(Range::new_from_bounds(len_expr, len_expr)),
                    Span::UNDEFINED,
                );
                len_expr
            }
            ArraySize::Pending(_) => continue,
        };

        let cmp = func.expressions.append(
            Expression::Binary {
                op: BinaryOperator::Less,
                left: idx_u32,
                right: len_u32,
            },
            Span::UNDEFINED,
        );
        out.push(
            Statement::Emit(Range::new_from_bounds(cmp, cmp)),
            Span::UNDEFINED,
        );

        combined = Some(match combined {
            None => cmp,
            Some(prev) => {
                let both = func.expressions.append(
                    Expression::Binary {
                        op: BinaryOperator::LogicalAnd,
                        left: prev,
                        right: cmp,
                    },
                    Span::UNDEFINED,
                );
                out.push(
                    Statement::Emit(Range::new_from_bounds(both, both)),
                    Span::UNDEFINED,
                );
                both
            }
        });
    }
    combined.expect("non-empty checks produce a condition")
}

fn rewrite_block(
    module: &mut Module,
    func: &mut Function,
    ctx: &RewriteCtx<'_>,
    block: Block,
) -> Block {
    let mut out = Block::new();
    for (stmt, span) in block.span_into_iter() {
        match stmt {
            Statement::Emit(range) => {
                rewrite_emit_range(module, func, ctx, range, span, &mut out);
            }
            Statement::Store { pointer, value } => {
                let checks = collect_array_checks(module, func, ctx, pointer);
                if checks.is_empty() {
                    out.push(Statement::Store { pointer, value }, span);
                } else {
                    let cond = emit_bounds_condition(module, func, ctx, &checks, &mut out);
                    let mut accept = Block::new();
                    accept.push(Statement::Store { pointer, value }, span);
                    out.push(
                        Statement::If {
                            condition: cond,
                            accept,
                            reject: Block::new(),
                        },
                        span,
                    );
                }
            }
            Statement::Atomic {
                pointer,
                fun,
                value,
                result,
            } => {
                let checks = collect_array_checks(module, func, ctx, pointer);
                if checks.is_empty() {
                    out.push(
                        Statement::Atomic {
                            pointer,
                            fun,
                            value,
                            result,
                        },
                        span,
                    );
                } else if let Some(res_expr) = result {
                    let slot = &ctx.guard_slots[&res_expr];
                    let cond = emit_bounds_condition(module, func, ctx, &checks, &mut out);
                    let zero = func
                        .expressions
                        .append(Expression::ZeroValue(slot.elem_ty), Span::UNDEFINED);
                    out.push(
                        Statement::Store {
                            pointer: slot.lv_ptr,
                            value: zero,
                        },
                        Span::UNDEFINED,
                    );

                    let orig_atomic_res = func.expressions[res_expr].clone();
                    let inner_res = func.expressions.append(orig_atomic_res, Span::UNDEFINED);
                    func.expressions[res_expr] = Expression::Load {
                        pointer: slot.lv_ptr,
                    };

                    let mut accept = Block::new();
                    accept.push(
                        Statement::Atomic {
                            pointer,
                            fun,
                            value,
                            result: Some(inner_res),
                        },
                        span,
                    );
                    accept.push(
                        Statement::Store {
                            pointer: slot.lv_ptr,
                            value: inner_res,
                        },
                        Span::UNDEFINED,
                    );
                    out.push(
                        Statement::If {
                            condition: cond,
                            accept,
                            reject: Block::new(),
                        },
                        span,
                    );
                    out.push(
                        Statement::Emit(Range::new_from_bounds(res_expr, res_expr)),
                        Span::UNDEFINED,
                    );
                } else {
                    let cond = emit_bounds_condition(module, func, ctx, &checks, &mut out);
                    let mut accept = Block::new();
                    accept.push(
                        Statement::Atomic {
                            pointer,
                            fun,
                            value,
                            result: None,
                        },
                        span,
                    );
                    out.push(
                        Statement::If {
                            condition: cond,
                            accept,
                            reject: Block::new(),
                        },
                        span,
                    );
                }
            }
            Statement::Block(b) => {
                let b = rewrite_block(module, func, ctx, b);
                out.push(Statement::Block(b), span);
            }
            Statement::If {
                condition,
                accept,
                reject,
            } => {
                let accept = rewrite_block(module, func, ctx, accept);
                let reject = rewrite_block(module, func, ctx, reject);
                out.push(
                    Statement::If {
                        condition,
                        accept,
                        reject,
                    },
                    span,
                );
            }
            Statement::Switch { selector, cases } => {
                let cases = cases
                    .into_iter()
                    .map(|mut c| {
                        c.body = rewrite_block(module, func, ctx, c.body);
                        c
                    })
                    .collect();
                out.push(Statement::Switch { selector, cases }, span);
            }
            Statement::Loop {
                body,
                continuing,
                break_if,
            } => {
                let mut new_body = Block::new();
                if let Some(fp) = ctx.fuel_ptr {
                    let _ = ctx.u32_ty;
                    let cur = func
                        .expressions
                        .append(Expression::Load { pointer: fp }, Span::UNDEFINED);
                    let zero = func
                        .expressions
                        .append(Expression::Literal(Literal::U32(0)), Span::UNDEFINED);
                    let one = func
                        .expressions
                        .append(Expression::Literal(Literal::U32(1)), Span::UNDEFINED);
                    let exhausted = func.expressions.append(
                        Expression::Binary {
                            op: BinaryOperator::Equal,
                            left: cur,
                            right: zero,
                        },
                        Span::UNDEFINED,
                    );
                    let dec = func.expressions.append(
                        Expression::Binary {
                            op: BinaryOperator::Subtract,
                            left: cur,
                            right: one,
                        },
                        Span::UNDEFINED,
                    );
                    new_body.push(
                        Statement::Emit(Range::new_from_bounds(cur, cur)),
                        Span::UNDEFINED,
                    );
                    new_body.push(
                        Statement::Emit(Range::new_from_bounds(exhausted, exhausted)),
                        Span::UNDEFINED,
                    );
                    let mut brk = Block::new();
                    brk.push(Statement::Break, Span::UNDEFINED);
                    new_body.push(
                        Statement::If {
                            condition: exhausted,
                            accept: brk,
                            reject: Block::new(),
                        },
                        Span::UNDEFINED,
                    );
                    new_body.push(
                        Statement::Emit(Range::new_from_bounds(dec, dec)),
                        Span::UNDEFINED,
                    );
                    new_body.push(
                        Statement::Store {
                            pointer: fp,
                            value: dec,
                        },
                        Span::UNDEFINED,
                    );
                }
                let rewritten_body = rewrite_block(module, func, ctx, body);
                for (s, sp) in rewritten_body.span_into_iter() {
                    new_body.push(s, sp);
                }
                let rewritten_cont = rewrite_block(module, func, ctx, continuing);
                out.push(
                    Statement::Loop {
                        body: new_body,
                        continuing: rewritten_cont,
                        break_if,
                    },
                    span,
                );
            }
            other => out.push(other, span),
        }
    }
    out
}

fn rewrite_emit_range(
    module: &mut Module,
    func: &mut Function,
    ctx: &RewriteCtx<'_>,
    range: Range<Expression>,
    span: Span,
    out: &mut Block,
) {
    let mut pending_start: Option<Handle<Expression>> = None;
    let mut pending_end: Option<Handle<Expression>> = None;

    let flush_pending = |start: &mut Option<Handle<Expression>>,
                         end: &mut Option<Handle<Expression>>,
                         out: &mut Block| {
        if let (Some(s), Some(e)) = (start.take(), end.take()) {
            out.push(Statement::Emit(Range::new_from_bounds(s, e)), span);
        }
    };

    for expr_h in range {
        let guarded_ptr = if let Expression::Load { pointer } = func.expressions[expr_h] {
            if ctx.guard_slots.contains_key(&expr_h) {
                let checks = collect_array_checks(module, func, ctx, pointer);
                if checks.is_empty() {
                    None
                } else {
                    Some((pointer, checks))
                }
            } else {
                None
            }
        } else {
            None
        };

        if let Some((pointer, checks)) = guarded_ptr {
            flush_pending(&mut pending_start, &mut pending_end, out);

            let slot = &ctx.guard_slots[&expr_h];
            let zero = func
                .expressions
                .append(Expression::ZeroValue(slot.elem_ty), Span::UNDEFINED);
            out.push(
                Statement::Store {
                    pointer: slot.lv_ptr,
                    value: zero,
                },
                Span::UNDEFINED,
            );

            let cond = emit_bounds_condition(module, func, ctx, &checks, out);

            let inner_load = func
                .expressions
                .append(Expression::Load { pointer }, Span::UNDEFINED);
            func.expressions[expr_h] = Expression::Load {
                pointer: slot.lv_ptr,
            };

            let mut accept = Block::new();
            accept.push(
                Statement::Emit(Range::new_from_bounds(inner_load, inner_load)),
                span,
            );
            accept.push(
                Statement::Store {
                    pointer: slot.lv_ptr,
                    value: inner_load,
                },
                Span::UNDEFINED,
            );
            out.push(
                Statement::If {
                    condition: cond,
                    accept,
                    reject: Block::new(),
                },
                span,
            );
            out.push(
                Statement::Emit(Range::new_from_bounds(expr_h, expr_h)),
                span,
            );
        } else {
            if pending_start.is_none() {
                pending_start = Some(expr_h);
            }
            pending_end = Some(expr_h);
        }
    }
    flush_pending(&mut pending_start, &mut pending_end, out);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_infinite_loop_and_oob_storage_accesses() {
        let src = r#"
@group(0) @binding(0) var<storage, read> src: array<u32>;
@group(0) @binding(1) var<storage, read_write> dst: array<u32>;

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {
    var acc: u32 = src[id.x + 100u];
    loop {
        acc = acc + 1u;
    }
    dst[id.x + 100u] = acc;
}
"#;
        let out = harden_wgsl(src, 1000).expect("harden WGSL");
        assert!(out.contains("_temen_fuel"), "expected fuel local:\n{out}");
        assert!(out.contains("arrayLength"), "expected bounds check:\n{out}");
    }

    #[test]
    fn invalid_wgsl_returns_err_for_wgpu_error_scope() {
        assert!(harden_wgsl("this is not valid wgsl", 1000).is_err());
    }
}
