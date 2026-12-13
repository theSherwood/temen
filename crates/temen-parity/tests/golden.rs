//! **Keep the checked-in matrices fresh.** Fails if the manifest or catalog changed without
//! regenerating — run `cargo run -p temen-parity`.
//!
//! Both Markdown (`OPS_PARITY.md`, `COMPATIBILITY.md`) and JSON (`ops_parity.json`,
//! `compatibility.json`) are pinned against the generator.

use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .expect("crates/temen-parity -> repo root")
        .to_path_buf()
}

/// Compare line-ending-insensitively: Windows checkouts (`core.autocrlf`) rewrite text files to
/// CRLF while the generator emits LF.
fn check_fresh(path: PathBuf, generated: String, what: &str) {
    let checked_in = std::fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!("could not read {what} at {}: {e}", path.display());
    });
    let norm = |s: &str| s.replace("\r\n", "\n");
    assert!(
        norm(&checked_in) == norm(&generated),
        "{what} is stale — regenerate with `cargo run -p temen-parity`",
    );
}

#[test]
fn ops_parity_markdown_is_up_to_date() {
    check_fresh(
        repo_root().join("OPS_PARITY.md"),
        temen_parity::render_markdown(),
        "OPS_PARITY.md",
    );
}

#[test]
fn ops_parity_json_is_up_to_date() {
    check_fresh(
        repo_root()
            .join("browser")
            .join("web")
            .join("assets")
            .join("ops_parity.json"),
        temen_parity::render_json(),
        "browser/web/assets/ops_parity.json",
    );
}

#[test]
fn compatibility_markdown_is_up_to_date() {
    check_fresh(
        repo_root().join("COMPATIBILITY.md"),
        temen_parity::render_compat_markdown(),
        "COMPATIBILITY.md",
    );
}

#[test]
fn compatibility_json_is_up_to_date() {
    check_fresh(
        repo_root()
            .join("browser")
            .join("web")
            .join("assets")
            .join("compatibility.json"),
        temen_parity::render_compat_json(),
        "browser/web/assets/compatibility.json",
    );
}
