//! Shared fixtures for the frontier-matrix (#1413) and run-mode-matrix (#2545) conformance tests.
pub mod capability_probe;

/// Whether `note` carries a `#1234`-shaped issue reference: the check behind each matrix's
/// `every_known_gap_names_its_issue`, pinned by `frontier_conformance.rs`.
// Each test binary compiles this module, and only the two that check their gaps call it.
#[allow(dead_code)]
pub fn cites_an_issue(note: &str) -> bool {
    note.split('#')
        .skip(1)
        .any(|rest| rest.starts_with(|ch: char| ch.is_ascii_digit()))
}
