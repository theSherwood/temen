//! A **stateful REPL** built on in-window dynamic linking — the flagship use case made concrete
//! (DESIGN.md §22). Each "prompt" defines a function that may **call earlier definitions by name**; the
//! REPL keeps a **symbol table** (`name → installed table slot`) that grows with every definition,
//! resolves each new unit's imports against it, compiles + installs the unit, and registers its name.
//! Later prompts then reach it through the shared `call.dyn` table.

mod support {
    #[path = "kernel_unit.rs"]
    pub mod kernel_unit;
}

use std::collections::HashMap;
use std::sync::Arc;

use support::kernel_unit::KernelDomain;
use temen_encode::{encode_module, encode_symbol_table};
use temen_ir::{Module, Resolved, SymbolTable, DEFAULT_RESERVED_LOG2};
use temen_jit::kernel_engine::CompiledKernelModule;
use temen_jit::JitOutcome;
use temen_run::jit_blob_validator;
use temen_text::parse_module;
use temen_verify::verify_module;

/// A live REPL: one long-lived domain with a reserved `KernelFnTable` (definitions install into its
/// padding slots) plus the growing symbol table. `name → (slot, compiled_unit)`: the slot lets
/// *other* definitions reach it by `call.dyn`; the unit lets the REPL itself `eval` it.
struct Repl {
    dom: KernelDomain,
    symbols: HashMap<String, (u32, Arc<CompiledKernelModule>)>,
}

impl Repl {
    fn new() -> Self {
        let m = parse_module("func (i32) -> (i32) {\nblock 0 (v0: i32) {\n  return v0\n  }\n}\n")
            .unwrap();
        verify_module(&m).unwrap();
        let dom = KernelDomain::new(&m, DEFAULT_RESERVED_LOG2, 4);
        Repl {
            dom,
            symbols: HashMap::new(),
        }
    }

    /// A REPL `def NAME = <unit>`: the unit's text may `call.import` any **earlier** definition by
    /// name. Resolve those names against the live symbol table (→ their table slots), re-verify,
    /// compile into the live window, install into the shared table, and register the name.
    fn define(&mut self, name: &str, src: &str) {
        let blob = encode_module(&parse_module(src).expect("parse definition"));
        let mut table = SymbolTable::default();
        for (n, &(slot, _)) in &self.symbols {
            table.funcs.insert(n.clone(), Resolved::Slot(slot));
        }
        let unit = jit_blob_validator(&blob, None, &encode_symbol_table(&table))
            .expect("resolve the definition's imports against the REPL symbol table");

        let unit_mod = Module {
            funcs: unit.funcs.to_vec(),
            types: unit.types.to_vec(),
            ..Module::default()
        };
        let compiled = self.dom.compile_unit(&unit_mod);
        let slot = self
            .dom
            .table
            .install(Arc::clone(&compiled), 0)
            .expect("install the definition into the shared table");
        self.symbols.insert(name.to_string(), (slot, compiled));
    }

    /// A REPL `eval NAME(x)`: look up the unit and call it over the live table.
    fn eval1(&mut self, name: &str, x: i32) -> i32 {
        let (_, unit) = self.symbols.get(name).expect("eval of an undefined name");
        let out = self.dom.run_in(unit, 0, &[x as i64]);
        match out {
            JitOutcome::Returned(ref s) if s.len() == 1 => s[0] as i32,
            other => panic!("definition {name} did not return one i32: {other:?}"),
        }
    }
}

#[test]
fn repl_definitions_persist_and_compose_by_name() {
    let mut repl = Repl::new();

    repl.define(
        "sq",
        "func (i32) -> (i32) {\n\
         block 0 (v0: i32) {\n\
         \x20 v1 = i32.mul v0 v0\n\
         \x20 return v1\n\
           }\n\
         }\n",
    );

    repl.define(
        "quad",
        "func (i32) -> (i32) {\n\
         block 0 (v0: i32) {\n\
         \x20 v1 = i32.const 0\n\
         \x20 v2 = call.sym \"sq\" (i32) -> (i32) v1 (v0)\n\
         \x20 v3 = i32.const 0\n\
         \x20 v4 = call.sym \"sq\" (i32) -> (i32) v3 (v2)\n\
         \x20 return v4\n\
           }\n\
         }\n",
    );

    repl.define(
        "quad_plus",
        "func (i32) -> (i32) {\n\
         block 0 (v0: i32) {\n\
         \x20 v1 = i32.const 0\n\
         \x20 v2 = call.sym \"quad\" (i32) -> (i32) v1 (v0)\n\
         \x20 v3 = i32.const 0\n\
         \x20 v4 = call.sym \"sq\" (i32) -> (i32) v3 (v0)\n\
         \x20 v5 = i32.add v2 v4\n\
         \x20 return v5\n\
           }\n\
         }\n",
    );

    assert_eq!(
        repl.symbols.len(),
        3,
        "three definitions registered by name"
    );

    assert_eq!(repl.eval1("sq", 5), 25, "sq(5)");
    assert_eq!(repl.eval1("quad", 3), 81, "quad(3) = sq(sq(3)) = 81");
    assert_eq!(
        repl.eval1("quad_plus", 2),
        20,
        "quad_plus(2) = quad(2) + sq(2) = 16 + 4"
    );
}

#[test]
#[should_panic(expected = "resolve the definition's imports")]
fn defining_against_an_unknown_name_fails_closed() {
    let mut repl = Repl::new();
    repl.define(
        "cube",
        "func (i32) -> (i32) {\n\
         block 0 (v0: i32) {\n\
         \x20 v1 = i32.const 0\n\
         \x20 v2 = call.sym \"sq\" (i32) -> (i32) v1 (v0)\n\
         \x20 v3 = i32.mul v2 v0\n\
         \x20 return v3\n\
           }\n\
         }\n",
    );
}
