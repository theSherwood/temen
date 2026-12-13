//! Render the two canonical parity & compatibility manifests:
//!
//! 1. **Pure ISA Parity** (`OPS_PARITY.md` + `browser/web/assets/ops_parity.json`) — exhaustive
//!    over `temen_ir::Inst` across `temen-spec` (`OpOracle`), `temen-bytecode`, `temen-jit`, and
//!    `temen-wasm-jit` (`#3355`).
//! 2. **Unified Runtime Compatibility** (`COMPATIBILITY.md` + `browser/web/assets/compatibility.json`)
//!    — capabilities, runtime mechanics, and mode compositions across the `INVARIANTS.md` #14 axes
//!    (`#3356`).

use crate::compat::{
    capability_axes, composition_row, mechanic_axis_cell, summary_counts, Axis, BrowserRunner,
    Capability, Composition, Runner,
};
use crate::probes::Mechanic;
use crate::{catalog, Backend, Status};

// ---- 1. Pure ISA Parity (OPS_PARITY.md + ops_parity.json) ----------------------------------------

/// Render `OPS_PARITY.md` deterministically (pinned by `tests/golden.rs`).
pub fn render_markdown() -> String {
    let ops = catalog();
    let mut s = String::new();

    s.push_str("# Op × backend parity matrix\n\n");
    s.push_str(
        "**Generated — do not edit by hand.** Regenerate with `cargo run -p temen-parity` after \
         changing the manifest (`crates/temen-parity/src/`). This file is the human-readable view \
         of the exhaustive, test-checked classifier in `temen-parity`; `tests/conformance.rs` pins \
         every non-skipped row against what the backends actually compile.\n\n",
    );
    s.push_str(
        "Pure-ISA positions (DESIGN.md §3, INVARIANTS.md #9): **`temen-spec`** (`OpOracle`) \
         defines pure-IR op semantics; **`temen-bytecode`** is the canonical reference executor; \
         **`temen-jit`** (Cranelift) and **`temen-wasm-jit`** are fail-closed accelerators that \
         fold unsupported ops to `Engine::Bytecode`. Runtime capability, durability, concurrency, \
         and mode-composition compatibility live in [`COMPATIBILITY.md`](COMPATIBILITY.md).\n\n",
    );

    s.push_str("## Legend\n\n");
    s.push_str(&format!(
        "- {} **Full** — lowers and executes identically to `OpOracle` / `Bytecode` (modulo unpinned float-NaN bits / backend-local handle indices; DESIGN §3/§3a).\n",
        Status::Full.glyph()
    ));
    s.push_str(&format!(
        "- {} **Declines (parity not expected)** — folds to `Engine::Bytecode` by design (e.g. wasm-JIT leaf accelerator, or ops with no target counterpart).\n",
        Status::Declines.glyph()
    ));
    s.push_str(&format!(
        "- {} **Not yet (parity not achieved)** — a real lowering gap tracked by a cited issue.\n",
        Status::NotYet.glyph()
    ));
    s.push_str(&format!(
        "- {} **Conditional** — Full where a target/build cfg holds, Declines elsewhere (the note names the condition).\n\n",
        Status::Conditional.glyph()
    ));

    let (mut full, mut declines, mut notyet, mut cond, mut unaudited) = (0, 0, 0, 0, 0);
    for op in &ops {
        for b in [Backend::Cranelift, Backend::WasmJit] {
            match op.cells()[b as usize].status {
                Status::Full => full += 1,
                Status::Declines => declines += 1,
                Status::NotYet => notyet += 1,
                Status::Conditional => cond += 1,
                Status::Unaudited => unaudited += 1,
            }
        }
    }
    s.push_str(&format!(
        "**{} ops.** Across the two JIT columns: {} {} Full · {} {} Declines · {} {} Not-yet · {} {} Conditional.\n\n",
        ops.len(),
        full, Status::Full.glyph(),
        declines, Status::Declines.glyph(),
        notyet, Status::NotYet.glyph(),
        cond, Status::Conditional.glyph(),
    ));
    assert_eq!(
        unaudited, 0,
        "every op × backend cell must be classified (zero Unaudited)"
    );

    let mut families: Vec<&'static str> = Vec::new();
    for op in &ops {
        if !families.contains(&op.family) {
            families.push(op.family);
        }
    }

    for fam in families {
        s.push_str(&format!("## {fam}\n\n"));
        s.push_str("| op | temen-spec | temen-bytecode | temen-jit | temen-wasm-jit | notes |\n");
        s.push_str("|----|:----:|:----:|:----:|:----:|-------|\n");
        for op in ops.iter().filter(|o| o.family == fam) {
            let cells = op.cells();
            let mut notes: Vec<&str> = Vec::new();
            for c in &cells {
                if !c.note.is_empty() && !notes.contains(&c.note) {
                    notes.push(c.note);
                }
            }
            s.push_str(&format!(
                "| `{}` | {} | {} | {} | {} | {} |\n",
                op.mnemonic,
                cells[Backend::OpOracle as usize].status.glyph(),
                cells[Backend::Bytecode as usize].status.glyph(),
                cells[Backend::Cranelift as usize].status.glyph(),
                cells[Backend::WasmJit as usize].status.glyph(),
                notes.join("; "),
            ));
        }
        s.push('\n');
    }

    s
}

/// Render `browser/web/assets/ops_parity.json` (pinned by `tests/golden.rs`).
pub fn render_json() -> String {
    let ops = catalog();
    let mut s = String::new();

    s.push_str("{\n");
    s.push_str("  \"_generated\": \"do not edit by hand — `cargo run -p temen-parity`\",\n");
    s.push_str("  \"backends\": [");
    for (i, b) in Backend::ALL.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&format!("\"{}\"", b.short()));
    }
    s.push_str("],\n");
    write_statuses(&mut s);
    s.push_str("  \"ops\": [\n");
    for (i, op) in ops.iter().enumerate() {
        let cells = op.cells();
        s.push_str("    { \"op\": ");
        json_str(&mut s, &op.mnemonic);
        s.push_str(", \"family\": ");
        json_str(&mut s, op.family);
        s.push_str(", \"cells\": [");
        for (j, c) in cells.iter().enumerate() {
            if j > 0 {
                s.push_str(", ");
            }
            s.push_str(&format!("\"{}\"", c.status.id()));
        }
        s.push_str("], \"notes\": [");
        let mut notes: Vec<&str> = Vec::new();
        for c in &cells {
            if !c.note.is_empty() && !notes.contains(&c.note) {
                notes.push(c.note);
            }
        }
        for (j, n) in notes.iter().enumerate() {
            if j > 0 {
                s.push_str(", ");
            }
            json_str(&mut s, n);
        }
        s.push_str("] }");
        s.push_str(if i + 1 == ops.len() { "\n" } else { ",\n" });
    }
    s.push_str("  ]\n}\n");
    s
}

// ---- 2. Unified Runtime Compatibility (COMPATIBILITY.md + compatibility.json) --------------------

/// Render `COMPATIBILITY.md` — the single post-consolidation runtime compatibility matrix
/// replacing both `FRONTIER.md` and `RUN_MODES.md` (`#3356`, `INVARIANTS.md` #14 & #15).
pub fn render_compat_markdown() -> String {
    let mut s = String::new();
    let (full, cond, decl, notyet, unau) = summary_counts();
    let total = full + cond + decl + notyet + unau;
    let audited = total - unau;

    s.push_str("# Runtime compatibility matrix\n\n");
    s.push_str(
        "**Generated — do not edit by hand.** Regenerate with `cargo run -p temen-parity`. The \
         manifest and portable `wasm32`-clean probe definitions live in \
         `crates/temen-parity/src/compat.rs` and `crates/temen-parity/src/probes.rs`; \
         `crates/temen-parity/tests/compat_conformance.rs` pins every audited native cell \
         bidirectionally (unexpected failures break CI, and passing runs with a stale 🚧 gap \
         break CI).\n\n",
    );
    s.push_str(
        "This matrix replaces the pre-consolidation `FRONTIER.md` and `RUN_MODES.md` split with \
         one canonical view over `temen-runtime` (`INVARIANTS.md` #14, #15). Pure-ISA op lowering \
         lives in [`OPS_PARITY.md`](OPS_PARITY.md).\n\n",
    );
    s.push_str(&format!(
        "**{audited} of {total} cells audited** ({full} {} Full · {cond} {} Conditional · {decl} {} Declines · {notyet} {} Not-yet · {unau} {} Unaudited — enforced across Linux x86-64, macOS aarch64, Windows x86-64, and wasm32 Node/Chromium). Every 🚧 cell cites its open issue.\n\n",
        Status::Full.glyph(),
        Status::Conditional.glyph(),
        Status::Declines.glyph(),
        Status::NotYet.glyph(),
        Status::Unaudited.glyph(),
    ));

    // Legend.
    s.push_str("## Legend\n\n");
    s.push_str(&format!(
        "- {} **Full** — verified identical to the reference `Bytecode (Coop)` executor\n",
        Status::Full.glyph()
    ));
    s.push_str(&format!(
        "- {} **Conditional** — holds where the noted target/grant condition holds\n",
        Status::Conditional.glyph()
    ));
    s.push_str(&format!("- {} **Declines** — deliberately unsupported by design (leaf fold, cut boundary, or capability isolation)\n", Status::Declines.glyph()));
    s.push_str(&format!(
        "- {} **Not yet** — a real gap citing its open GitHub issue\n",
        Status::NotYet.glyph()
    ));
    s.push_str(&format!(
        "- {} **Unaudited** — no automated conformance runner enforces this column yet\n\n",
        Status::Unaudited.glyph()
    ));

    // Axes legend.
    s.push_str("## Axes (`INVARIANTS.md` #14)\n\n");
    for a in Axis::ALL {
        let tag = if a.conformed() {
            " *(conformance-tested)*"
        } else {
            " *(planned: `#3357`)*"
        };
        s.push_str(&format!("- **{}** — {}{tag}\n", a.short(), a.question()));
    }
    s.push('\n');

    // Section 1: Capabilities.
    s.push_str("## 1. Capabilities (exhaustive over `temen_ir::cap_id` + powerbox kinds)\n\n");
    s.push_str("| capability |");
    for a in Axis::ALL {
        s.push_str(&format!(" {} |", a.short()));
    }
    s.push('\n');
    s.push_str("|----|");
    for _ in Axis::ALL {
        s.push_str(":----:|");
    }
    s.push('\n');
    for cap in Capability::ALL {
        let cells = capability_axes(cap);
        s.push_str(&format!("| `{}` |", cap.name()));
        for c in cells {
            s.push_str(&format!(" {} |", c.status.glyph()));
        }
        s.push('\n');
    }
    s.push('\n');

    // Capability notes (non-empty, non-trivial).
    s.push_str("### Capability notes\n\n");
    for cap in Capability::ALL {
        let cells = capability_axes(cap);
        let noted: Vec<(Axis, crate::Cell)> = Axis::ALL
            .into_iter()
            .zip(cells)
            .filter(|(a, c)| {
                !c.note.is_empty() && !matches!(a, Axis::Browser | Axis::WasmJit | Axis::Targets)
            })
            .collect();
        if noted.is_empty() {
            continue;
        }
        s.push_str(&format!("**`{}`**\n", cap.name()));
        for (axis, c) in noted {
            s.push_str(&format!(
                "- *{}* {} — {}\n",
                axis.short(),
                c.status.glyph(),
                c.note
            ));
        }
        s.push('\n');
    }

    // Section 2: Runtime Mechanics.
    s.push_str("## 2. Runtime mechanics (portable probes across execution axes)\n\n");
    s.push_str("| a guest that… |");
    for a in Axis::EXEC {
        s.push_str(&format!(" {} |", a.short()));
    }
    s.push('\n');
    s.push_str("|----|");
    for _ in Axis::EXEC {
        s.push_str(":----:|");
    }
    s.push('\n');
    for m in Mechanic::ALL {
        s.push_str(&format!("| {} |", m.label()));
        for a in Axis::EXEC {
            let (st, _) = mechanic_axis_cell(m, a);
            s.push_str(&format!(" {} |", st.glyph()));
        }
        s.push('\n');
    }
    s.push('\n');

    // Mechanic notes.
    s.push_str("### Mechanic notes\n\n");
    for m in Mechanic::ALL {
        let noted: Vec<(Axis, Status, String)> = Axis::EXEC
            .into_iter()
            .filter(|a| !matches!(a, Axis::Browser | Axis::WasmJit | Axis::Targets))
            .filter_map(|a| {
                let (st, note) = mechanic_axis_cell(m, a);
                (!note.is_empty()).then_some((a, st, note))
            })
            .collect();
        if noted.is_empty() {
            continue;
        }
        s.push_str(&format!("**{}**\n", m.label()));
        for (a, st, note) in noted {
            s.push_str(&format!("- *{}* {} — {note}\n", a.short(), st.glyph()));
        }
        s.push('\n');
    }

    // Section 3: Mode Compositions.
    s.push_str("## 3. Mode compositions\n\n");
    s.push_str(
        "Explicit orthogonal mode combinations, with `passed / total` probe counts derived \
         mechanically from the same conformance runners (no hand-maintained `config_exception` \
         prose).\n\n",
    );
    s.push_str("| composition | status | probes | notes |\n");
    s.push_str("|----|:----:|:----:|-------|\n");
    for comp in Composition::ALL {
        let row = composition_row(comp);
        let counts = match row.counts {
            Some((p, t)) => format!("{p}/{t}"),
            None => "—".to_string(),
        };
        s.push_str(&format!(
            "| {} | {} | {} | {} |\n",
            row.composition.label(),
            row.status.glyph(),
            counts,
            row.note,
        ));
    }
    s.push('\n');

    // Active native & browser conformance runners.
    s.push_str("## Conformance runners\n\n");
    s.push_str("### Native (`crates/temen-parity/tests/compat_conformance.rs` · Linux / macOS / Windows)\n\n");
    for r in Runner::NATIVE_ALL {
        s.push_str(&format!("- **{}**\n", r.label()));
    }
    s.push_str(
        "\n### Browser (`browser/src/compat_runner.rs` · wasm32 Node / Chromium / wasmi)\n\n",
    );
    for br in BrowserRunner::ALL {
        s.push_str(&format!("- **{}**\n", br.label()));
    }
    s.push('\n');

    s
}

/// Render `browser/web/assets/compatibility.json` for `browser/web/parity.html` (pinned by
/// `tests/golden.rs`).
pub fn render_compat_json() -> String {
    let mut s = String::new();
    s.push_str("{\n");
    s.push_str("  \"_generated\": \"do not edit by hand — `cargo run -p temen-parity`\",\n");

    // Axes.
    s.push_str("  \"axes\": [\n");
    for (i, a) in Axis::ALL.iter().enumerate() {
        s.push_str("    { \"id\": ");
        json_str(&mut s, a.id());
        s.push_str(", \"short\": ");
        json_str(&mut s, a.short());
        s.push_str(", \"question\": ");
        json_str(&mut s, a.question());
        s.push_str(", \"conformed\": ");
        s.push_str(if a.conformed() { "true" } else { "false" });
        s.push_str(" }");
        s.push_str(if i + 1 == Axis::ALL.len() {
            "\n"
        } else {
            ",\n"
        });
    }
    s.push_str("  ],\n");

    write_statuses(&mut s);

    // Capabilities.
    s.push_str("  \"capabilities\": [\n");
    for (i, &cap) in Capability::ALL.iter().enumerate() {
        let cells = capability_axes(cap);
        s.push_str("    { \"id\": ");
        json_str(&mut s, cap.id());
        s.push_str(", \"name\": ");
        json_str(&mut s, cap.name());
        s.push_str(", \"cells\": [");
        for (j, c) in cells.iter().enumerate() {
            if j > 0 {
                s.push_str(", ");
            }
            s.push_str("{ \"status\": \"");
            s.push_str(c.status.id());
            s.push_str("\", \"note\": ");
            json_str(&mut s, c.note);
            s.push_str(" }");
        }
        s.push_str("] }");
        s.push_str(if i + 1 == Capability::ALL.len() {
            "\n"
        } else {
            ",\n"
        });
    }
    s.push_str("  ],\n");

    // Exec axes indices for Mechanics.
    s.push_str("  \"exec_axes\": [");
    for (i, a) in Axis::EXEC.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        json_str(&mut s, a.id());
    }
    s.push_str("],\n");

    // Mechanics.
    s.push_str("  \"mechanics\": [\n");
    for (i, &m) in Mechanic::ALL.iter().enumerate() {
        s.push_str("    { \"id\": ");
        json_str(&mut s, m.id());
        s.push_str(", \"label\": ");
        json_str(&mut s, m.label());
        s.push_str(", \"description\": ");
        json_str(&mut s, m.description());
        s.push_str(", \"cells\": [");
        for (j, &a) in Axis::EXEC.iter().enumerate() {
            if j > 0 {
                s.push_str(", ");
            }
            let (st, note) = mechanic_axis_cell(m, a);
            s.push_str("{ \"status\": \"");
            s.push_str(st.id());
            s.push_str("\", \"note\": ");
            json_str(&mut s, &note);
            s.push_str(" }");
        }
        s.push_str("] }");
        s.push_str(if i + 1 == Mechanic::ALL.len() {
            "\n"
        } else {
            ",\n"
        });
    }
    s.push_str("  ],\n");

    // Compositions.
    s.push_str("  \"compositions\": [\n");
    for (i, &comp) in Composition::ALL.iter().enumerate() {
        let row = composition_row(comp);
        s.push_str("    { \"id\": ");
        json_str(&mut s, row.composition.id());
        s.push_str(", \"label\": ");
        json_str(&mut s, row.composition.label());
        s.push_str(", \"status\": \"");
        s.push_str(row.status.id());
        s.push('"');
        if let Some((p, t)) = row.counts {
            s.push_str(&format!(", \"passed\": {p}, \"total\": {t}"));
        } else {
            s.push_str(", \"passed\": null, \"total\": null");
        }
        s.push_str(", \"note\": ");
        json_str(&mut s, &row.note);
        s.push_str(" }");
        s.push_str(if i + 1 == Composition::ALL.len() {
            "\n"
        } else {
            ",\n"
        });
    }
    s.push_str("  ]\n}\n");
    s
}

// ---- Shared JSON helpers -------------------------------------------------------------------------

fn write_statuses(s: &mut String) {
    s.push_str("  \"statuses\": {\n");
    let all = [
        (
            Status::Full,
            "Full",
            "Verified identical to the canonical Bytecode (Coop) reference.",
        ),
        (
            Status::Declines,
            "Declines (by design)",
            "Deliberately unsupported on this tier or boundary (leaf fold, isolation, or non-durable external state).",
        ),
        (
            Status::NotYet,
            "Not yet",
            "Known gap tracked by a cited GitHub issue.",
        ),
        (
            Status::Conditional,
            "Conditional",
            "Full where the noted target, grant, or build condition holds.",
        ),
        (
            Status::Unaudited,
            "Unaudited",
            "No automated conformance runner enforces this cell yet.",
        ),
    ];
    for (i, (st, label, desc)) in all.iter().enumerate() {
        s.push_str(&format!(
            "    \"{}\": {{ \"glyph\": \"{}\", \"label\": ",
            st.id(),
            st.glyph(),
        ));
        json_str(s, label);
        s.push_str(", \"desc\": ");
        json_str(s, desc);
        s.push_str(" }");
        s.push_str(if i + 1 == all.len() { "\n" } else { ",\n" });
    }
    s.push_str("  },\n");
}

fn json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}
