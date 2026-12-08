//! Host-assisted dynamic linking, end to end over a **serialized** unit (DESIGN.md §22 dynamic linking, the
//! host-assisted resolve path).

mod support {
    #[path = "kernel_unit.rs"]
    pub mod kernel_unit;
}

use support::kernel_unit::KernelDomain;
use temen_encode::{decode_module, encode_module, encode_symbol_table};
use temen_ir::{Inst, Module, Resolved, ResolvedCap, SymbolTable, DEFAULT_RESERVED_LOG2};
use temen_jit::JitOutcome;
use temen_runtime::{jit::validate_and_link_unit, JitDurableMode};
use temen_text::parse_module;
use temen_verify::verify_module;

fn link_unit(bytes: &[u8], mem_log2: Option<u8>, symtab: &[u8]) -> Result<Module, i64> {
    validate_and_link_unit(
        bytes,
        mem_log2,
        symtab,
        false,
        JitDurableMode::Disabled,
        &[],
    )
    .map(|(m, _)| m)
}

fn compile_host(src: &str) -> KernelDomain {
    let m = parse_module(src).expect("parse host");
    verify_module(&m).expect("verify host");
    KernelDomain::new(&m, DEFAULT_RESERVED_LOG2, 0)
}

fn symtab(funcs: &[(&str, Resolved)]) -> Vec<u8> {
    let mut table = SymbolTable::default();
    for &(name, r) in funcs {
        table.funcs.insert(name.to_owned(), r);
    }
    encode_symbol_table(&table)
}

const PLUGIN_SRC: &str = "func (i32, i32) -> (i32) {\n\
     block 0 (v0: i32, v1: i32) {\n\
     \x20 v2 = i32.const 0\n\
     \x20 v3 = call.sym \"F\" (i32, i32) -> (i32) v2 (v0, v1)\n\
     \x20 return v3\n\
       }\n\
     }\n";

#[test]
fn import_section_round_trips_through_the_binary_codec() {
    let plugin = parse_module(PLUGIN_SRC).expect("parse plugin");
    assert_eq!(plugin.imports.len(), 1, "the plugin imports F by name");
    let back = decode_module(&encode_module(&plugin)).expect("decode");
    assert_eq!(
        back, plugin,
        "the import section + call.import must round-trip through the binary form"
    );
    assert_eq!(back.imports[0].name, "F");
}

#[test]
fn host_assisted_resolve_links_a_serialized_plugin_by_name() {
    let mut dom = compile_host(
        "func (i32, i32) -> (i32) {\n\
         block 0 (v0: i32, v1: i32) {\n\
         \x20 v2 = i32.const 2\n\
         \x20 v3 = i32.mul v0 v2\n\
         \x20 v4 = i32.add v3 v1\n\
         \x20 return v4\n\
           }\n\
         }\n",
    );

    let blob = encode_module(&parse_module(PLUGIN_SRC).expect("parse plugin"));
    let unit_mod = link_unit(&blob, None, &symtab(&[("F", Resolved::Slot(0))]))
        .expect("host resolves the plugin's import by name");

    let compiled = dom.compile_unit(&unit_mod);
    let out = dom.run_in(&compiled, 0, &[10, 3]);
    assert!(
        matches!(out, JitOutcome::Returned(ref s) if s == &[23]),
        "the host-resolved plugin reached F through the table: expected 23, got {out:?}"
    );
}

#[test]
fn unresolved_symbol_fails_closed() {
    let blob = encode_module(&parse_module(PLUGIN_SRC).expect("parse plugin"));
    let r = link_unit(&blob, None, &symtab(&[]));
    assert_eq!(r.err(), Some(-22), "an unresolved import must fail closed");
}

#[test]
fn malformed_blob_fails_closed() {
    let table = symtab(&[("F", Resolved::Slot(0))]);
    let r = link_unit(&[0xde, 0xad, 0xbe, 0xef], None, &table);
    assert_eq!(r.err(), Some(-22), "a malformed blob must fail closed");
}

#[test]
fn symbol_table_resolves_a_capability_import_by_name() {
    let unit = "func (i32, i64, i64) -> (i64) {\n\
                block 0 (v0: i32, v1: i64, v2: i64) {\n\
                \x20 v3 = call.sym \"write\" (i64, i64) -> (i64) v0 (v1, v2)\n\
                \x20 return v3\n\
                  }\n\
                }\n";
    let blob = encode_module(&parse_module(unit).expect("parse cap-importing unit"));

    let write = Resolved::Cap(ResolvedCap { type_id: 5, op: 1 });
    let unit = link_unit(&blob, None, &symtab(&[("write", write)]))
        .expect("the capability import resolves by name and re-verifies");

    let lowered_to_cap_call = unit.funcs[0].blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(
            i,
            Inst::CapCall(c) if c.type_id == 5 && c.op == 1
        )
    });
    assert!(
        lowered_to_cap_call,
        "the named capability import must lower to `call.cap 5 1`"
    );
}
