//! #1936 / #3263 — the notification builtins, as chibicc's of those names: `__vm_post(region, off,
//! badge)` is `call.cap SHARED_REGION 5` on the region handle in its first argument, with the offset
//! and the badge, and `__vm_signal(post)` is `call.cap POST 0` on the post in its one argument.

use temen_ir::{cap_id, Inst};

/// The `(interface, op, argument count)` of every capability call in `ll`'s functions.
fn lowered(ll: &str) -> Vec<(u32, u32, usize)> {
    let t = temen_llvm::translate_ll_str(ll).expect("translate");
    temen_verify::verify_module(&t.module).expect("verify");
    t.module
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
        .collect()
}

#[test]
fn post_lowers_to_shared_region_op_5_with_its_offset_and_badge() {
    let ll = "declare i64 @__vm_post(i32, i64, i64)\n\n\
              define i64 @mint(i32 %r) {\n  %p = call i64 @__vm_post(i32 %r, i64 8, i64 4)\n  ret i64 %p\n}\n";
    assert_eq!(lowered(ll), vec![(cap_id::SHARED_REGION, 5, 2)]);
}

#[test]
fn signal_lowers_to_post_op_0_on_its_argument() {
    let ll = "declare i64 @__vm_signal(i32)\n\n\
              define i64 @ring(i32 %p) {\n  %r = call i64 @__vm_signal(i32 %p)\n  ret i64 %r\n}\n";
    assert_eq!(lowered(ll), vec![(cap_id::POST, 0, 0)]);
}

#[test]
fn post_close_lowers_to_post_op_1_on_its_argument() {
    let ll = "declare i64 @__vm_post_close(i32)\n\n\
              define i64 @drop_post(i32 %p) {\n  %r = call i64 @__vm_post_close(i32 %p)\n  ret i64 %r\n}\n";
    assert_eq!(lowered(ll), vec![(cap_id::POST, 1, 0)]);
}

#[test]
fn attest_and_attester_builtins_lower_to_expected_ops() {
    let ll = "declare i32 @__vm_attest_self_exposure()\n\
              declare i32 @__vm_attest_is_trusted(i32, i64, i64)\n\
              declare i32 @__vm_attester_attest(i32, i32, i64, i64)\n\
              declare i32 @__vm_attester_narrow(i32, i64, i64)\n\n\
              define i32 @check(i32 %a, i32 %h, i64 %p, i64 %n) {\n\
                %e = call i32 @__vm_attest_self_exposure()\n\
                %t = call i32 @__vm_attest_is_trusted(i32 %h, i64 %p, i64 %n)\n\
                %nh = call i32 @__vm_attester_attest(i32 %a, i32 %h, i64 %p, i64 %n)\n\
                %na = call i32 @__vm_attester_narrow(i32 %a, i64 %p, i64 %n)\n\
                %s1 = add i32 %e, %t\n\
                %s2 = add i32 %nh, %na\n\
                %s3 = add i32 %s1, %s2\n\
                ret i32 %s3\n\
              }\n";
    assert_eq!(
        lowered(ll),
        vec![
            (
                temen_ir::CAP_ATTEST_TYPE_ID,
                temen_ir::attest_op::SELF_EXPOSURE,
                0
            ),
            (
                temen_ir::CAP_ATTEST_TYPE_ID,
                temen_ir::attest_op::IS_TRUSTED,
                3
            ),
            (cap_id::ATTESTER, 0, 3),
            (cap_id::ATTESTER, 1, 2),
        ]
    );
}
