//! The §14 spawn builtins: the on-ramp lowers each to its `call.cap INSTANTIATOR` op on the handle in
//! its first argument, as chibicc's builtin of the same name.

use temen_ir::Inst;

const LL_REC: &str = r#"
declare i64 @__vm_instantiate_rec(i32, i64)
declare i64 @__vm_join(i32, i64, ptr)

define i64 @spawn(i32 %inst, i64 %rec) {
  %st = alloca i64
  %h = call i64 @__vm_instantiate_rec(i32 %inst, i64 %rec)
  %r = call i64 @__vm_join(i32 %inst, i64 %h, ptr %st)
  ret i64 %r
}
"#;

/// `__vm_instantiate_rec` — the one spawn form — lowers to `call.cap INSTANTIATOR 0` with the
/// record pointer as its one argument, as chibicc's builtin of that name.
#[test]
fn the_record_spawn_lowers_to_instantiator_op_0() {
    let t = temen_llvm::translate_ll_str(LL_REC).expect("translate");
    temen_verify::verify_module(&t.module).expect("verify");
    let caps: Vec<(u32, u32, usize)> = t
        .module
        .funcs
        .iter()
        .flat_map(|f| f.blocks.iter().flat_map(|b| b.insts.iter()))
        .filter_map(|i| match i {
            Inst::CapCall(c) => {
                let temen_ir::CapCall {
                    type_id, op, args, ..
                } = &**c;
                Some((*type_id, *op, args.len()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(caps, vec![(6, 0, 1), (6, 1, 1)], "spawn, then join");
}

const LL_JOIN_BUDGET: &str = r#"
declare i64 @__vm_budget_split(i32, i64, i64, i64)
declare i64 @__vm_budget_read(i32, i64)
declare i64 @__vm_instantiate_rec(i32, i64)
declare i64 @__vm_join(i32, i64, ptr)

define i64 @spawn(i32 %inst, i32 %budget, ptr %rec) {
  %st = alloca i64
  %node = call i64 @__vm_budget_split(i32 %budget, i64 1000, i64 -1, i64 -1)
  %room = call i64 @__vm_budget_read(i32 %budget, i64 0)
  %at = getelementptr i8, ptr %rec, i64 12
  %n32 = trunc i64 %node to i32
  store i32 %n32, ptr %at
  %ri = ptrtoint ptr %rec to i64
  %h = call i64 @__vm_instantiate_rec(i32 %inst, i64 %ri)
  %r = call i64 @__vm_join(i32 %inst, i64 %h, ptr %st)
  %w = load i64, ptr %st
  %s = add i64 %w, %r
  %t = add i64 %s, %room
  ret i64 %t
}
"#;

/// #2053, #2066, #3263 — a spawner bounds a child's fuel and outlives its running out:
/// `__vm_budget_split` lowers to `call.cap BUDGET 0`, `__vm_budget_read` to `call.cap BUDGET 1`,
/// the record naming the split node spawns through `call.cap INSTANTIATOR 0`, and `__vm_join`
/// lowers to `call.cap INSTANTIATOR 1` answering two results, `(status, value)`.
#[test]
fn budget_split_read_and_join_lower_to_their_ops() {
    let t = temen_llvm::translate_ll_str(LL_JOIN_BUDGET).expect("translate");
    temen_verify::verify_module(&t.module).expect("verify");
    let caps: Vec<(u32, u32, usize, usize)> = t
        .module
        .funcs
        .iter()
        .flat_map(|f| f.blocks.iter().flat_map(|b| b.insts.iter()))
        .filter_map(|i| match i {
            Inst::CapCall(c) => {
                let temen_ir::CapCall {
                    type_id,
                    op,
                    args,
                    sig,
                    ..
                } = &**c;
                let temen_ir::TypeEntry::Func(f) = &t.module.types[*sig as usize] else {
                    panic!("a call.cap's sig names a function type");
                };
                Some((*type_id, *op, args.len(), f.results.len()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        caps,
        vec![
            (temen_ir::cap_id::BUDGET, 0, 3, 1),
            (temen_ir::cap_id::BUDGET, 1, 1, 1),
            (temen_ir::cap_id::INSTANTIATOR, 0, 1, 1),
            (temen_ir::cap_id::INSTANTIATOR, 1, 1, 2),
        ],
        "split, read, spawn, join (two results)"
    );
}

const LL_SUPERVISE: &str = r#"
declare i64 @__vm_poll(i32, i64)
declare i64 @__vm_detach(i32, i64)
declare i64 @__vm_kill(i32, i64)

define i64 @supervise(i32 %inst, i64 %h) {
  %p = call i64 @__vm_poll(i32 %inst, i64 %h)
  %k = call i64 @__vm_kill(i32 %inst, i64 %h)
  %d = call i64 @__vm_detach(i32 %inst, i64 %h)
  %s = add i64 %p, %k
  %t = add i64 %s, %d
  ret i64 %t
}
"#;

/// #1706 / #3263 — a spawner supervises its children: `__vm_poll`, `__vm_kill` and `__vm_detach`
/// lower to `call.cap INSTANTIATOR` ops 2, 4 and 3 with the child handle, as `__vm_join` is op 1.
#[test]
fn poll_kill_and_detach_lower_to_their_ops() {
    let t = temen_llvm::translate_ll_str(LL_SUPERVISE).expect("translate");
    temen_verify::verify_module(&t.module).expect("verify");
    let caps: Vec<(u32, u32, usize)> = t
        .module
        .funcs
        .iter()
        .flat_map(|f| f.blocks.iter().flat_map(|b| b.insts.iter()))
        .filter_map(|i| match i {
            Inst::CapCall(c) => {
                let temen_ir::CapCall {
                    type_id, op, args, ..
                } = &**c;
                Some((*type_id, *op, args.len()))
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        caps,
        vec![(6, 2, 1), (6, 4, 1), (6, 3, 1)],
        "poll, kill, detach"
    );
}

const LL_GRANT: &str = r#"
declare i64 @__vm_grant(i32, i64, i64, ptr, i64)

define i64 @hand_down(i32 %inst, i64 %child, i64 %region, ptr %name, i64 %name_len) {
  %g = call i64 @__vm_grant(i32 %inst, i64 %child, i64 %region, ptr %name, i64 %name_len)
  ret i64 %g
}
"#;

/// #2220 / #3263 / #3372 — a spawner grants a capability into its running child: `__vm_grant`
/// lowers to `call.cap INSTANTIATOR` op 6 on the `Instantiator` in its first argument, with
/// `(child, handle, name_ptr, name_len)` in order.
#[test]
fn grant_lowers_to_op_6_with_the_child_then_the_handle() {
    let t = temen_llvm::translate_ll_str(LL_GRANT).expect("translate");
    temen_verify::verify_module(&t.module).expect("verify");
    let caps: Vec<(u32, u32, u32, Vec<u32>, u32)> = t
        .module
        .funcs
        .iter()
        .flat_map(|f| {
            let n = f.blocks[0].params.len() as u32;
            f.blocks
                .iter()
                .flat_map(|b| b.insts.iter())
                .map(move |i| (n, i))
        })
        .filter_map(|(n, i)| match i {
            Inst::CapCall(c) => Some((c.type_id, c.op, c.handle, c.args.to_vec(), n)),
            _ => None,
        })
        .collect();
    let [(ty, op, inst, args, n)] = caps.as_slice() else {
        panic!("one call.cap, not {caps:?}");
    };
    assert_eq!((*ty, *op), (6, 6), "Instantiator op 6");
    assert_eq!(
        (*inst, args.as_slice()),
        (n - 5, &[n - 4, n - 3, n - 2, n - 1][..]),
        "inst, then (child, handle, name_ptr, name_len)"
    );
}

const LL_MODULE: &str = r#"
declare i64 @__vm_module_window(i32)
declare i64 @__vm_module_unbound(i32, ptr, i64, ptr, i64)

define i64 @ask(i32 %module, ptr %grants, ptr %buf) {
  %w = call i64 @__vm_module_window(i32 %module)
  %u = call i64 @__vm_module_unbound(i32 %module, ptr %grants, i64 2, ptr %buf, i64 64)
  %s = add i64 %w, %u
  ret i64 %s
}
"#;

/// #1908, #2874, #3263 — what a spawner asks of a `Code` handle: `__vm_module_window` lowers to
/// `call.cap CODE 0` with no arguments, and `__vm_module_unbound` to `call.cap CODE 1` with the
/// grant list, its length, the buffer and its size, as chibicc's builtins of those names.
#[test]
fn module_window_and_unbound_lower_to_their_ops() {
    let t = temen_llvm::translate_ll_str(LL_MODULE).expect("translate");
    temen_verify::verify_module(&t.module).expect("verify");
    let caps: Vec<(u32, u32, usize)> = t
        .module
        .funcs
        .iter()
        .flat_map(|f| f.blocks.iter().flat_map(|b| b.insts.iter()))
        .filter_map(|i| match i {
            Inst::CapCall(c) => {
                let temen_ir::CapCall {
                    type_id, op, args, ..
                } = &**c;
                Some((*type_id, *op, args.len()))
            }
            _ => None,
        })
        .collect();
    let code = temen_ir::cap_id::CODE;
    assert_eq!(
        caps,
        vec![(code, 0, 0), (code, 1, 4)],
        "window, then unbound"
    );
}
