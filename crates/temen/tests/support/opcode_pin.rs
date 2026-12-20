//! The opcode pin the spec suites share (SPEC.md suite 3, the SIMD rows, slice 7). A module and a
//! baseline that differ only in one op of function 0 encode the same bytes up to that function's
//! length, which differs when the two ops differ in size (wire v17, #2596). Past it, the first byte
//! at which the two bodies differ is the op's opcode.

use temen_ir::Module;

/// The offset in `bytes`, `m` encoded by `enc`, of the first byte of function 0's body that differs
/// from the body in `base_bytes`, a module that differs from `m` only in function 0. `None` if the
/// bodies agree as far as the shorter goes.
pub fn first_divergence(
    _m: &Module,
    bytes: &[u8],
    base_bytes: &[u8],
    _enc: impl Fn(&Module) -> Vec<u8>,
) -> Option<usize> {
    // Wire v20 (#3472): `SymTable` and object-dialect `HeaderPicFacts` depend on instructions in
    // function bodies (e.g. `data.sym`, `ref.sym`, `call.sym`, `data.top`, `data.self`), so `bytes`
    // and `base_bytes` may have different header lengths. Scan each blob independently to locate
    // function 0's body start.
    let body_start = |b: &[u8]| {
        let scanned = if temen_encode::is_object_wire(b) {
            temen_encode::scan_unit(b).expect("scan object wire")
        } else {
            temen_encode::scan_module(b).expect("scan module wire")
        };
        let body = scanned.bodies[0];
        body.as_ptr() as usize - b.as_ptr() as usize
    };
    let (at, base_at) = (body_start(bytes), body_start(base_bytes));
    let i = bytes[at..]
        .iter()
        .zip(&base_bytes[base_at..])
        .position(|(a, b)| a != b)?;
    Some(at + i)
}
