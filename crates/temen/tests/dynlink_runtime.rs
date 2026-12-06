//! Dynamic linking, end to end: a **plugin compiled at runtime** calls into the **host program**
//! through the shared `call.dyn` table, with the callee resolved by **name** to its table slot.

mod support {
    #[path = "kernel_unit.rs"]
    pub mod kernel_unit;
}

use std::sync::Arc;
use support::kernel_unit::KernelDomain;
use temen_ir::{Resolved, DEFAULT_RESERVED_LOG2};
use temen_jit::JitOutcome;
use temen_text::parse_module;
use temen_verify::verify_module;

fn compile_host(src: &str, table_log2: u8) -> KernelDomain {
    let m = parse_module(src).expect("parse host");
    verify_module(&m).expect("verify host");
    KernelDomain::new(&m, DEFAULT_RESERVED_LOG2, table_log2)
}

#[test]
fn plugin_calls_host_program_by_resolved_slot() {
    let mut dom = compile_host(
        "func (i32, i32) -> (i32) {\n\
         block 0 (v0: i32, v1: i32) {\n\
         \x20 v2 = i32.const 2\n\
         \x20 v3 = i32.mul v0 v2\n\
         \x20 v4 = i32.add v3 v1\n\
         \x20 return v4\n\
           }\n\
         }\n",
        0,
    );

    let plugin = parse_module(
        "func (i32, i32) -> (i32) {\n\
         block 0 (v0: i32, v1: i32) {\n\
         \x20 v2 = i32.const 0\n\
         \x20 v3 = call.sym \"F\" (i32, i32) -> (i32) v2 (v0, v1)\n\
         \x20 return v3\n\
           }\n\
         }\n",
    )
    .expect("parse plugin");
    assert_eq!(plugin.imports.len(), 1, "the plugin imports F by name");

    let linked =
        temen_ir::resolve_imports_with(&plugin, |n| (n == "F").then_some(Resolved::Slot(0)))
            .expect("resolve plugin import to the host's slot");
    verify_module(&linked).expect("verify the linked plugin");

    let compiled = dom.compile_unit(&linked);
    let out = dom.run_in(&compiled, 0, &[10, 3]);
    assert!(
        matches!(out, JitOutcome::Returned(ref s) if s == &[23]),
        "the plugin reached the host's F through the table: expected 23, got {out:?}"
    );
}

#[test]
fn loaded_client_links_to_a_newly_installed_service_by_name() {
    let mut dom = compile_host(
        "func (i32) -> (i32) {\nblock 0 (v0: i32) {\n  return v0\n  }\n}\n",
        4,
    );

    let service = parse_module(
        "func (i32, i32) -> (i32) {\n\
         block 0 (v0: i32, v1: i32) {\n\
         \x20 v2 = i32.mul v0 v0\n\
         \x20 v3 = i32.add v2 v1\n\
         \x20 return v3\n\
           }\n\
         }\n",
    )
    .unwrap();
    verify_module(&service).unwrap();
    let svc = dom.compile_unit(&service);
    let slot = dom
        .table
        .install(Arc::clone(&svc), 0)
        .expect("install service");

    let client = parse_module(
        "func (i32, i32) -> (i32) {\n\
         block 0 (v0: i32, v1: i32) {\n\
         \x20 v2 = i32.const 0\n\
         \x20 v3 = call.sym \"service\" (i32, i32) -> (i32) v2 (v0, v1)\n\
         \x20 return v3\n\
           }\n\
         }\n",
    )
    .unwrap();
    let linked = temen_ir::resolve_imports_with(&client, |n| {
        (n == "service").then_some(Resolved::Slot(slot))
    })
    .expect("resolve client → install slot");
    verify_module(&linked).expect("verify client");
    let cli = dom.compile_unit(&linked);
    let out = dom.run_in(&cli, 0, &[5, 2]);
    assert!(
        matches!(out, JitOutcome::Returned(ref s) if s == &[27]),
        "client reached the newly-installed service by name: expected 27, got {out:?}"
    );
}
