//! SPEC.md slice 7 — completeness closure. For every structural op row (control / host
//! / concurrency / atomics / terminators): (1) the witness module verifies under both
//! `temen-verify` and the reference verifier — except `call_import`, the un-verifiable
//! pre-resolution form; (2) it round-trips `decode∘encode = id`; (3) its opcode byte is
//! pinned against the spec's restated map by first divergence against a baseline that
//! differs only in the target op. Together with the value/memory/SIMD suites this homes
//! every one of the 86 `Inst` variants and all 7 `Terminator`s in a spec row.

#[allow(unused_imports)]
use crate::opcode_pin;

use temen::encode::{decode_module, decode_unit, encode_module, encode_unit};
use temen::verify::verify_module;
use temen_ir::{Inst, Module, Terminator};
use temen_spec::structural::struct_rows;
use temen_spec::Enc;

#[test]
fn structural_rows_verify_roundtrip_and_pin_encoding() {
    for row in struct_rows() {
        // The link forms exist only in the **object dialect** — their rows (and their
        // baselines, so the byte-pin divergence isn't the header flag) ride
        // `encode_unit`/`decode_unit`; every other row rides the runnable path.
        let object = !row.is_term
            && matches!(
                row.module.funcs[0].insts_of(&row.module.funcs[0].blocks[0])[0],
                Inst::DataSelf { .. } | Inst::DataSym { .. } | Inst::DataTop | Inst::RefSym { .. }
            );
        let enc = |m: &Module| {
            if object {
                encode_unit(m)
            } else {
                encode_module(m)
            }
        };
        let dec = |b: &[u8]| {
            if object {
                decode_unit(b)
            } else {
                decode_module(b)
            }
        };
        // (1) Typing witness: accepted by both verifiers (skip the un-verifiable
        // pre-resolution import form). Object-dialect link forms (`data.self`/`data.sym`/
        // `data.top`/`ref.sym`) must be rejected by runnable-module verifiers (`#3488`) and
        // accepted by the link-unit verifier.
        if object {
            assert!(
                verify_module(&row.module).is_err()
                    && temen_spec::verify::verify(&row.module).is_err(),
                "[{}] expected runnable verifiers to reject object-only link form",
                row.id
            );
            temen::verify::verify_link_unit_module(&row.module)
                .unwrap_or_else(|e| panic!("[{}] link-unit verifier rejected: {e:?}", row.id));
        } else if row.verifies {
            verify_module(&row.module)
                .unwrap_or_else(|e| panic!("[{}] production verifier rejected: {e:?}", row.id));
            temen_spec::verify::verify(&row.module)
                .unwrap_or_else(|e| panic!("[{}] reference verifier rejected: {e}", row.id));
        } else {
            assert!(
                verify_module(&row.module).is_err()
                    && temen_spec::verify::verify(&row.module).is_err(),
                "[{}] expected both verifiers to reject the pre-resolution form",
                row.id
            );
        }

        // (2) Round-trip identity.
        let bytes = enc(&row.module);
        let back = dec(&bytes).unwrap_or_else(|e| panic!("[{}] decode failed: {e:?}", row.id));
        assert_eq!(
            back, row.module,
            "[{}] decode∘encode changed the IR",
            row.id
        );

        // (3) Opcode pin: a baseline that differs only in the single target op (the
        // sole instruction, or the block-0 terminator) diverges from function 0's body
        // in `bytes` exactly at the op's opcode byte ([`opcode_pin`]).
        let mut base = row.module.clone();
        if row.is_term {
            base.funcs[0].blocks[0].term = if row.encoding == Enc::Byte(0x83) {
                Terminator::Unreachable // 0x8F, distinct from `return` (0x83)
            } else {
                Terminator::Return(temen_ir::ValSpan::EMPTY) // 0x83, distinct from every other terminator
            };
        } else {
            let i0 = base.funcs[0].blocks[0].insts.start as usize;
            base.funcs[0].insts[i0] = Inst::ConstI32(0); // 0x10, distinct from all
        }
        let base_bytes = enc(&base);
        let i = opcode_pin::first_divergence(&row.module, &bytes, &base_bytes, enc)
            .unwrap_or_else(|| panic!("[{}] no divergence vs baseline", row.id));
        match row.encoding {
            Enc::Byte(b) => assert_eq!(
                bytes[i], b,
                "[{}] opcode byte: spec says {b:#04x}, encoder wrote {:#04x}",
                row.id, bytes[i]
            ),
            Enc::Prefixed(p, s) => {
                assert_eq!(bytes[i], p, "[{}] escape prefix", row.id);
                assert_eq!(bytes[i + 1], s, "[{}] sub-opcode", row.id);
            }
        }
    }
}
