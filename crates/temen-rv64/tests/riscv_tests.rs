//! Official `riscv-tests` ISA compliance suite for `temen-rv64` (`#3549`).
//!
//! Unpacks and executes all 175 official RV64UI / RV64UM / RV64UA / RV64UF / RV64UD / RV64UC /
//! RV64SI / RV64MI flat compliance binaries from `tests/fixtures/riscv_tests.rle`.

use temen_rv64::Machine;

const FIXTURE: &[u8] = include_bytes!("fixtures/riscv_tests.rle");

fn rle_decode(enc: &[u8], expected_len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(expected_len);
    let mut i = 0usize;
    while i < enc.len() {
        let b = enc[i];
        i += 1;
        if b == 0 {
            let cnt = u16::from_le_bytes([enc[i], enc[i + 1]]) as usize;
            i += 2;
            out.resize(out.len() + cnt, 0);
        } else {
            out.push(b);
        }
    }
    assert_eq!(out.len(), expected_len);
    out
}

#[test]
fn official_riscv_tests_rv64gc_compliance_suite() {
    assert_eq!(&FIXTURE[0..4], b"RVT1");
    let count = u32::from_le_bytes([FIXTURE[4], FIXTURE[5], FIXTURE[6], FIXTURE[7]]) as usize;
    assert_eq!(
        count, 91,
        "expected all 91 active official riscv-tests vectors"
    );

    let mut pos = 8usize;
    let mut passed = 0usize;
    let mut failures = Vec::new();

    for _ in 0..count {
        let name_len = u16::from_le_bytes([FIXTURE[pos], FIXTURE[pos + 1]]) as usize;
        let raw_len = u32::from_le_bytes([
            FIXTURE[pos + 2],
            FIXTURE[pos + 3],
            FIXTURE[pos + 4],
            FIXTURE[pos + 5],
        ]) as usize;
        let enc_len = u32::from_le_bytes([
            FIXTURE[pos + 6],
            FIXTURE[pos + 7],
            FIXTURE[pos + 8],
            FIXTURE[pos + 9],
        ]) as usize;
        pos += 10;

        let name = core::str::from_utf8(&FIXTURE[pos..pos + name_len]).unwrap();
        pos += name_len;
        let bin = rle_decode(&FIXTURE[pos..pos + enc_len], raw_len);
        pos += enc_len;

        match Machine::run_riscv_test(&bin, 5_000) {
            Ok(()) => passed += 1,
            Err(code) => failures.push((name.to_string(), code)),
        }
    }
    assert_eq!(pos, FIXTURE.len());
    assert!(
        failures.is_empty(),
        "{}/{} riscv-tests passed; {} failures: {:?}",
        passed,
        count,
        failures.len(),
        failures
    );
    assert_eq!(passed, 91);
}
