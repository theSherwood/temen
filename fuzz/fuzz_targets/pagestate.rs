//! libFuzzer target for the **#810 randomized page-state table** — the paged wasm-JIT tier's per-access
//! check (`"pagestate"` byte-per-page table + `"mapped"` coverage, #750/#1081) held against the
//! interpreter oracle over a live map richer than one carved range: coverage-guided bytes pick THREE
//! page ops (`unmap` / `protect` read-only / `protect` read-write / `map` read-write) over page-aligned
//! ranges, a leaf (scalar widths 1/2/4/8, `v128`, or a bulk fill/copy/move walk), and an access at a
//! page edge — so the table carries interleaved `Unmapped`/`Rw`/`Ro` runs, holes, and re-committed
//! pages, and the access straddles every kind of state transition. The emitted check must trap
//! `MemoryFault` exactly where the interpreter's `check_prot`/`check_prot_span` does, with identical
//! window bytes, both when the leaf tiers up and when the guest runs whole as the pump's root leaf
//! (its page ops bounced, the table rebuilt after each). A crash is a page-check confinement
//! miscompile. The stable `pagestate_diff` test
//! drives the *same* `fuzz_one_pagestate` from seeds; INVARIANTS #2/#9, AGENTS.md ("fuzz the masking
//! lowering as its own unit").
//!
//! Run: `cargo +nightly fuzz run pagestate`
#![no_main]

use libfuzzer_sys::fuzz_target;

#[path = "../../crates/temen/tests/support/paged.rs"]
mod paged;
#[path = "../../crates/temen/tests/support/softmmu_confine.rs"]
mod softmmu_confine;

fuzz_target!(|data: &[u8]| {
    let Some((&first, rest)) = data.split_first() else {
        return;
    };
    if first & 1 == 0 {
        let _ = paged::fuzz_one_pagestate(rest);
    } else {
        softmmu_confine::fuzz_one_softmmu_confine(rest);
    }
});
