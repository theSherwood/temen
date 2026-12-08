//! End-to-end tests for `#3263` Attestation, Trust Delegation, Pre-seeded `IfaceInterner`,
//! Unified `CODE` cross-use, and Thaw-Forgery rejection across all engines.

use std::sync::{Arc, Mutex};

use temen_durable::transform_module_assume_confined;
use temen_ir::{cap_id, errno, Data, Module};
use temen_kernel::{
    CapOutcome, ContextExit, ContextId, DomainControl, DomainId, GuestMem, Limits, Trap, TrustSet,
};
use temen_runtime::{
    compile_bytecode, module_digest, run_module, thaw, CapHandler, CapRouter, GrantKind,
    InitialGrant, JitGrantConfig, RunConfig, RunMode, RunOutput, StdPowerbox, STD_HANDLE_STDOUT,
};
use temen_snapshot::runtime::{decode_runtime_artifact, encode_runtime_artifact};

#[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
use temen_runtime::{compile_cranelift, run_cranelift};

fn parse(src: &str) -> Module {
    let m = temen_text::parse_module(src).unwrap_or_else(|e| panic!("parse failed: {e:?}\n{src}"));
    temen_verify::verify_module(&m).unwrap_or_else(|e| panic!("verify failed: {e:?}\n{src}"));
    m
}

/// Stage constant strings/blobs into guest memory without marking their host page `PROT_READ`:
/// several tests place strings at `28672` (`0x7000`) while writing scratch buffers at
/// `16384..24576`, which share the same 16 KiB host page `[16384, 32768)` on macOS ARM64.
fn push_bytes(m: &mut Module, offset: u64, bytes: &[u8]) {
    m.data.push(Data {
        offset,
        readonly: false,
        bytes: bytes.to_vec(),
    });
}

fn read_i64(out: &RunOutput, off: u64) -> i64 {
    let mem = out.memory.as_deref().expect("domain memory");
    let b = mem.read_vec(off, 8).expect("read i64");
    i64::from_le_bytes(b.try_into().unwrap())
}

fn read_bytes(out: &RunOutput, off: u64, len: usize) -> Vec<u8> {
    let mem = out.memory.as_deref().expect("domain memory");
    mem.read_vec(off, len as u64).expect("read bytes")
}

fn run_all_engines(
    m: &Module,
    args: &[i64],
    mut mk_cfg: impl FnMut(RunMode, bool) -> RunConfig,
    mut check: impl FnMut(&str, &RunOutput),
) {
    let bc_coop = run_module(m, 0, args, mk_cfg(RunMode::Cooperative, false)).expect("bc coop");
    check("Bytecode(Coop)", &bc_coop);

    let bc_par = run_module(m, 0, args, mk_cfg(RunMode::Parallel, false)).expect("bc par");
    check("Bytecode(Par)", &bc_par);

    #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
    {
        let cl = run_cranelift(m, 0, args, mk_cfg(RunMode::Parallel, true)).expect("cranelift");
        check("Cranelift", &cl);
    }
}

/// 1. `Attester` ops (`0` attest, `1` narrow, `2` patterns, `3` covers), immutable handle minting,
///    monotonic narrowing, escalation refusal (`-EPERM`), and malformed-path rejection (`-EINVAL`).
#[test]
fn attester_ops_narrow_attest_patterns_covers_and_immutability() {
    // Strings staged at [28672..]:
    //  28672 (8):  "attester"
    //  28688 (5):  "foo.x"
    //  28704 (5):  "foo.y"
    //  28720 (3):  "foo"          (strict descendant test -> NOT covered by "foo.*")
    //  28736 (6):  "foobar"       (NOT covered by "foo.*")
    //  28752 (7):  "bar.baz"
    //  28768 (5):  "baz.x"
    //  28784 (8):  "foo..bar"     (malformed)
    //  28800 (9):  "foo.sub.*"    (valid narrowing)
    //  28816 (9):  "foo.sub.a"
    //  28832 (9):  "foo.other"
    //  28848 (1):  "*"            (escalation -> -EPERM)
    //  28864 (5):  "bar.*"        (escalation -> -EPERM)
    //  28880 (4):  "foo*"         (malformed pattern -> -EINVAL)
    let mut m = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_att = i64.const 28672
  vl_att = i64.const 8
  vatt = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_att, vl_att)

  ; patterns(buf, 0) -> required len; patterns(buf, 64) -> writes "bar.baz\nfoo.*"
  vbuf = i64.const 20480
  vz = i64.const 0
  v64 = i64.const 64
  vplen0 = call.cap 12 2 (i64, i64) -> (i64) vatt (vbuf, vz)
  vplen1 = call.cap 12 2 (i64, i64) -> (i64) vatt (vbuf, v64)

  ; covers checks
  vp_foox = i64.const 28688
  vl_5 = i64.const 5
  vp_fooy = i64.const 28704
  vp_foo = i64.const 28720
  vl_3 = i64.const 3
  vp_foobar = i64.const 28736
  vl_6 = i64.const 6
  vp_barbaz = i64.const 28752
  vl_7 = i64.const 7
  vp_bazx = i64.const 28768
  vp_bad = i64.const 28784
  vl_8 = i64.const 8

  vc_foox = call.cap 12 3 (i64, i64) -> (i64) vatt (vp_foox, vl_5)
  vc_foo = call.cap 12 3 (i64, i64) -> (i64) vatt (vp_foo, vl_3)
  vc_foobar = call.cap 12 3 (i64, i64) -> (i64) vatt (vp_foobar, vl_6)
  vc_barbaz = call.cap 12 3 (i64, i64) -> (i64) vatt (vp_barbaz, vl_7)
  vc_bazx = call.cap 12 3 (i64, i64) -> (i64) vatt (vp_bazx, vl_5)
  vc_bad = call.cap 12 3 (i64, i64) -> (i64) vatt (vp_bad, vl_8)

  ; Mint a guest pipe (untrusted)
  vfds = i64.const 16800
  vpr = call.cap 4294967295 14 (i64) -> (i32) vh0 (vfds)
  vr_end = i32.load vfds offset=0

  ; Untrusted before attest
  vt_before = call.cap 4294967294 1 (i32, i64, i64) -> (i64) vh0 (vr_end, vp_foox, vl_5)

  ; Attest(vr_end, "foo.x") -> mints NEW handle; original remains untrusted!
  vat_h = call.cap 12 0 (i32, i64, i64) -> (i32) vatt (vr_end, vp_foox, vl_5)
  vt_orig_after = call.cap 4294967294 1 (i32, i64, i64) -> (i64) vh0 (vr_end, vp_foox, vl_5)
  vt_new_foox = call.cap 4294967294 1 (i32, i64, i64) -> (i64) vh0 (vat_h, vp_foox, vl_5)
  vt_new_fooy = call.cap 4294967294 1 (i32, i64, i64) -> (i64) vh0 (vat_h, vp_fooy, vl_5)

  ; Attest outside scope ("baz.x") -> -EPERM (-1)
  vat_deny = call.cap 12 0 (i32, i64, i64) -> (i64) vatt (vr_end, vp_bazx, vl_5)

  ; Narrow("foo.sub.*") -> sub-attester
  vp_sub = i64.const 28800
  vl_9 = i64.const 9
  vsub = call.cap 12 1 (i64, i64) -> (i32) vatt (vp_sub, vl_9)
  vp_suba = i64.const 28816
  vp_other = i64.const 28832
  vc_suba = call.cap 12 3 (i64, i64) -> (i64) vsub (vp_suba, vl_9)
  vc_other = call.cap 12 3 (i64, i64) -> (i64) vsub (vp_other, vl_9)

  ; Escalations on vatt / vsub -> -EPERM; malformed pattern -> -EINVAL
  vp_star = i64.const 28848
  vl_1 = i64.const 1
  vp_barstar = i64.const 28864
  vp_badpat = i64.const 28880
  vl_4 = i64.const 4
  vn_esc1 = call.cap 12 1 (i64, i64) -> (i64) vatt (vp_star, vl_1)
  vn_esc2 = call.cap 12 1 (i64, i64) -> (i64) vsub (vp_barstar, vl_5)
  vn_bad = call.cap 12 1 (i64, i64) -> (i64) vatt (vp_badpat, vl_4)

  ; Close vat_h (Stream.close) -> attest.is_trusted on spent handle returns -EBADF (-9)
  vcls = call.cap 0 2 () -> (i64) vat_h ()
  vt_spent = call.cap 4294967294 1 (i32, i64, i64) -> (i64) vh0 (vat_h, vp_foox, vl_5)

  ; Store results at 16384
  vo = i64.const 16384
  i64.store vo vplen0 offset=0
  i64.store vo vplen1 offset=8
  i64.store vo vc_foox offset=16
  i64.store vo vc_foo offset=24
  i64.store vo vc_foobar offset=32
  i64.store vo vc_barbaz offset=40
  i64.store vo vc_bazx offset=48
  i64.store vo vc_bad offset=56
  i64.store vo vt_before offset=64
  i64.store vo vt_orig_after offset=72
  i64.store vo vt_new_foox offset=80
  i64.store vo vt_new_fooy offset=88
  i64.store vo vat_deny offset=96
  i64.store vo vc_suba offset=104
  i64.store vo vc_other offset=112
  i64.store vo vn_esc1 offset=120
  i64.store vo vn_esc2 offset=128
  i64.store vo vn_bad offset=136
  i64.store vo vt_spent offset=144
  vok = i64.const 1
  return vok
}
}
"#,
    );
    push_bytes(&mut m, 28672, b"attester");
    push_bytes(&mut m, 28688, b"foo.x");
    push_bytes(&mut m, 28704, b"foo.y");
    push_bytes(&mut m, 28720, b"foo");
    push_bytes(&mut m, 28736, b"foobar");
    push_bytes(&mut m, 28752, b"bar.baz");
    push_bytes(&mut m, 28768, b"baz.x");
    push_bytes(&mut m, 28784, b"foo..bar");
    push_bytes(&mut m, 28800, b"foo.sub.*");
    push_bytes(&mut m, 28816, b"foo.sub.a");
    push_bytes(&mut m, 28832, b"foo.other");
    push_bytes(&mut m, 28848, b"*");
    push_bytes(&mut m, 28864, b"bar.*");
    push_bytes(&mut m, 28880, b"foo*");

    let trust_set = TrustSet::parse_lines(b"foo.*\nbar.baz").expect("parse trust set");
    run_all_engines(
        &m,
        &[],
        |mode, _| RunConfig {
            mode,
            initial_grants: vec![InitialGrant {
                name: "attester".into(),
                kind: GrantKind::Attester(trust_set.clone()),
            }],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![1]), "{label}");
            let r = |off: u64| read_i64(out, 16384 + off);
            let want_pat = b"foo.*\nbar.baz";
            assert_eq!(r(0), want_pat.len() as i64, "{label}: patterns probe len");
            assert_eq!(r(8), want_pat.len() as i64, "{label}: patterns write len");
            assert_eq!(read_bytes(out, 20480, want_pat.len()), want_pat, "{label}");
            assert_eq!(r(16), 1, "{label}: covers foo.x");
            assert_eq!(
                r(24),
                0,
                "{label}: strict descendant: foo.* does NOT cover foo"
            );
            assert_eq!(
                r(32),
                0,
                "{label}: dot boundary: foo.* does NOT cover foobar"
            );
            assert_eq!(r(40), 1, "{label}: covers exact bar.baz");
            assert_eq!(r(48), 0, "{label}: does not cover baz.x");
            assert_eq!(r(56), errno::EINVAL, "{label}: malformed path -> -EINVAL");
            assert_eq!(r(64), 0, "{label}: guest pipe untrusted before attest");
            assert_eq!(
                r(72),
                0,
                "{label}: original handle stays untrusted (immutable)"
            );
            assert_eq!(
                r(80),
                1,
                "{label}: minted attested handle trusted for foo.x"
            );
            assert_eq!(r(88), 0, "{label}: attested handle NOT trusted for foo.y");
            assert_eq!(
                r(96),
                errno::EPERM,
                "{label}: attest outside scope -> -EPERM"
            );
            assert_eq!(r(104), 1, "{label}: narrowed attester covers foo.sub.a");
            assert_eq!(r(112), 0, "{label}: narrowed attester rejects foo.other");
            assert_eq!(
                r(120),
                errno::EPERM,
                "{label}: narrow to * escalates -> -EPERM"
            );
            assert_eq!(
                r(128),
                errno::EPERM,
                "{label}: narrow to bar.* escalates -> -EPERM"
            );
            assert_eq!(
                r(136),
                errno::EINVAL,
                "{label}: malformed narrow pattern -> -EINVAL"
            );
            assert_eq!(
                r(144),
                errno::EBADF,
                "{label}: is_trusted on closed handle -> -EBADF"
            );
        },
    );
}

/// 2. Host trust pass-through, name-substitution defense ("log" granted as "audit" -> 0),
///    attested guest handle delegation into a child, and `Attester` re-grant via `SpawnRec`.
#[test]
fn host_trust_passthrough_name_substitution_and_child_attester_delegation() {
    // Child reads grants: "log" (host pass-through), "audit" (name-substituted host "log"),
    // "rawpipe" (untrusted guest pipe), "svc.db" (attested guest pipe), "subatt" (narrowed
    // Attester "svc.sub.*"). Returns bitmask of checks (expect all 8 bits = 0xFF).
    let mut child = parse(
        r#"
memory 16
func (i64) -> (i64) {
block 0 (varg: i64) {
  vh0 = i32.const 0

  vp_log = i64.const 28672
  vl_3 = i64.const 3
  vh_log = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_log, vl_3)

  vp_aud = i64.const 28688
  vl_5 = i64.const 5
  vh_aud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_aud, vl_5)

  vp_raw = i64.const 28704
  vl_7 = i64.const 7
  vh_raw = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_raw, vl_7)

  vp_db = i64.const 28720
  vl_6 = i64.const 6
  vh_db = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_db, vl_6)

  vp_subatt = i64.const 28736
  vh_subatt = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_subatt, vl_6)

  vp_other = i64.const 28752
  vl_9 = i64.const 9
  vp_subx = i64.const 28768

  ; b0: host pass-through "log" is trusted for "log" (1)
  b0 = call.cap 4294967294 1 (i32, i64, i64) -> (i64) vh0 (vh_log, vp_log, vl_3)
  ; b1: name-substituted "audit" (actually host "log") is NOT trusted for "audit" (0 -> eqz == 1)
  t1 = call.cap 4294967294 1 (i32, i64, i64) -> (i64) vh0 (vh_aud, vp_aud, vl_5)
  b1_i = i64.eqz t1
  b1 = i64.extend_i32_u b1_i
  ; b2: untrusted guest pipe "rawpipe" is NOT trusted (0 -> eqz == 1)
  t2 = call.cap 4294967294 1 (i32, i64, i64) -> (i64) vh0 (vh_raw, vp_raw, vl_7)
  b2_i = i64.eqz t2
  b2 = i64.extend_i32_u b2_i
  ; b3: attested guest pipe "svc.db" IS trusted for "svc.db" (1)
  b3 = call.cap 4294967294 1 (i32, i64, i64) -> (i64) vh0 (vh_db, vp_db, vl_6)
  ; b4: attested guest pipe "svc.db" is NOT trusted for "svc.other" (0 -> eqz == 1)
  t4 = call.cap 4294967294 1 (i32, i64, i64) -> (i64) vh0 (vh_db, vp_other, vl_9)
  b4_i = i64.eqz t4
  b4 = i64.extend_i32_u b4_i
  ; b5: delegated subatt covers "svc.sub.x" (1)
  b5 = call.cap 12 3 (i64, i64) -> (i64) vh_subatt (vp_subx, vl_9)
  ; b6: delegated subatt can attest rawpipe as "svc.sub.x" (>= 0)
  vnew = call.cap 12 0 (i32, i64, i64) -> (i64) vh_subatt (vh_raw, vp_subx, vl_9)
  vz = i64.const 0
  b6_i = i64.ge_s vnew vz
  b6 = i64.extend_i32_u b6_i
  ; b7: delegated subatt refuses to attest "svc.other" (-EPERM == -1)
  vdeny = call.cap 12 0 (i32, i64, i64) -> (i64) vh_subatt (vh_raw, vp_other, vl_9)
  vm1 = i64.const -1
  b7_i = i64.eq vdeny vm1
  b7 = i64.extend_i32_u b7_i

  s1 = i64.const 1
  s2 = i64.const 2
  s3 = i64.const 3
  s4 = i64.const 4
  s5 = i64.const 5
  s6 = i64.const 6
  s7 = i64.const 7
  w1 = i64.shl b1 s1
  w2 = i64.shl b2 s2
  w3 = i64.shl b3 s3
  w4 = i64.shl b4 s4
  w5 = i64.shl b5 s5
  w6 = i64.shl b6 s6
  w7 = i64.shl b7 s7
  a0 = i64.or b0 w1
  a1 = i64.or a0 w2
  a2 = i64.or a1 w3
  a3 = i64.or a2 w4
  a4 = i64.or a3 w5
  a5 = i64.or a4 w6
  a6 = i64.or a5 w7
  return a6
}
}
"#,
    );
    push_bytes(&mut child, 28672, b"log");
    push_bytes(&mut child, 28688, b"audit");
    push_bytes(&mut child, 28704, b"rawpipe");
    push_bytes(&mut child, 28720, b"svc.db");
    push_bytes(&mut child, 28736, b"subatt");
    push_bytes(&mut child, 28752, b"svc.other");
    push_bytes(&mut child, 28768, b"svc.sub.x");

    let mut parent = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_inst = i64.const 28672
  vl_4 = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_inst, vl_4)

  vp_mod = i64.const 28688
  vl_3 = i64.const 3
  vmod = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_mod, vl_3)

  vp_bud = i64.const 28704
  vl_6 = i64.const 6
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_bud, vl_6)

  vp_log = i64.const 28720
  vlog = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_log, vl_3)

  vp_att = i64.const 28736
  vl_8 = i64.const 8
  vatt = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_att, vl_8)

  ; Mint a guest pipe, attest one copy as "svc.db", narrow attester to "svc.sub.*"
  vfds = i64.const 16800
  vpr = call.cap 4294967295 14 (i64) -> (i32) vh0 (vfds)
  vr_end = i32.load vfds offset=0

  vp_db = i64.const 28784
  vat_db = call.cap 12 0 (i32, i64, i64) -> (i32) vatt (vr_end, vp_db, vl_6)

  vp_subpat = i64.const 28816
  vl_9 = i64.const 9
  vsubatt = call.cap 12 1 (i64, i64) -> (i32) vatt (vp_subpat, vl_9)

  ; Build 5 GrantRecs at 17000 (16 bytes each: name_off:u32, name_len:u32, handle:i32, flags:u32)
  vg = i64.const 17000
  vz32 = i32.const 0

  ; [0] "log" -> vlog
  n0 = i32.const 28720
  l0 = i32.const 3
  i32.store vg n0 offset=0
  i32.store vg l0 offset=4
  i32.store vg vlog offset=8
  i32.store vg vz32 offset=12

  ; [1] "audit" -> vlog (name substitution!)
  n1 = i32.const 28752
  l1 = i32.const 5
  i32.store vg n1 offset=16
  i32.store vg l1 offset=20
  i32.store vg vlog offset=24
  i32.store vg vz32 offset=28

  ; [2] "rawpipe" -> vr_end
  n2 = i32.const 28768
  l2 = i32.const 7
  i32.store vg n2 offset=32
  i32.store vg l2 offset=36
  i32.store vg vr_end offset=40
  i32.store vg vz32 offset=44

  ; [3] "svc.db" -> vat_db
  n3 = i32.const 28784
  l3 = i32.const 6
  i32.store vg n3 offset=48
  i32.store vg l3 offset=52
  i32.store vg vat_db offset=56
  i32.store vg vz32 offset=60

  ; [4] "subatt" -> vsubatt
  n4 = i32.const 28800
  l4 = i32.const 6
  i32.store vg n4 offset=64
  i32.store vg l4 offset=68
  i32.store vg vsubatt offset=72
  i32.store vg vz32 offset=76

  ; SpawnRec at 17408
  vrec = i64.const 17408
  vm1 = i32.const -1
  vgn = i64.const 5
  i32.store vrec vz32 offset=0
  i32.store vrec vm1 offset=4
  i32.store vrec vmod offset=8
  i32.store vrec vbud offset=12
  i64.store vrec vg offset=16
  i64.store vrec vgn offset=24
  i32.store vrec vm1 offset=48

  vch = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vst, vres = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)
  return vres
}
}
"#,
    );
    push_bytes(&mut parent, 28672, b"inst");
    push_bytes(&mut parent, 28688, b"mod");
    push_bytes(&mut parent, 28704, b"budget");
    push_bytes(&mut parent, 28720, b"log");
    push_bytes(&mut parent, 28736, b"attester");
    push_bytes(&mut parent, 28752, b"audit");
    push_bytes(&mut parent, 28768, b"rawpipe");
    push_bytes(&mut parent, 28784, b"svc.db");
    push_bytes(&mut parent, 28800, b"subatt");
    push_bytes(&mut parent, 28816, b"svc.sub.*");

    let trust_set = TrustSet::parse_lines(b"svc.*").expect("parse");
    run_all_engines(
        &parent,
        &[],
        |mode, cranelift| {
            let child_eng = if cranelift {
                #[cfg(all(feature = "cranelift", not(target_family = "wasm")))]
                {
                    compile_cranelift(&child).expect("compile child cl")
                }
                #[cfg(not(all(feature = "cranelift", not(target_family = "wasm"))))]
                {
                    compile_bytecode(&child).expect("compile child bc")
                }
            } else {
                compile_bytecode(&child).expect("compile child bc")
            };
            let std_pb = StdPowerbox::new(Vec::new());
            RunConfig {
                mode,
                caps: std_pb,
                initial_grants: vec![
                    InitialGrant {
                        name: "inst".into(),
                        kind: GrantKind::Instantiator,
                    },
                    InitialGrant {
                        name: "mod".into(),
                        kind: GrantKind::Module(child_eng),
                    },
                    InitialGrant {
                        name: "budget".into(),
                        kind: GrantKind::BudgetLimits(Limits {
                            fuel: 10_000_000,
                            mem: 1 << 20,
                            tasks: 8,
                            ..Limits::default()
                        }),
                    },
                    InitialGrant {
                        name: "log".into(),
                        kind: GrantKind::Host {
                            type_id: cap_id::STREAM,
                            inner_handle: STD_HANDLE_STDOUT,
                        },
                    },
                    InitialGrant {
                        name: "attester".into(),
                        kind: GrantKind::Attester(trust_set.clone()),
                    },
                ],
                ..RunConfig::default()
            }
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Returned(vec![0xFF]),
                "{label}: all 8 child trust checks must pass"
            );
        },
    );
}

/// 3. `attest.import_trusted` tracks rebindable `import.attach` live, and forged handle to
///    `attest.is_trusted` traps `CapFault`.
#[test]
fn import_trusted_tracks_rebindable_attach_and_forged_handle_traps() {
    let mut m = parse(
        r#"
memory 16
type 0 func (i64, i64) -> (i64)
type 1 func () -> (i64)
type 2 interface { read: 0, write: 0, close: 1 }
import 0 interface "svc" 2 rebindable

func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_svc = i64.const 28672
  vl_3 = i64.const 3
  vp_oth = i64.const 28688
  vl_5 = i64.const 5
  vp_att = i64.const 28704
  vl_8 = i64.const 8

  vatt = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_att, vl_8)

  ; Initially import 0 ("svc") is bound to host-trusted "svc" -> 1
  v0_i = attest.import_trusted vh0
  ; Invalid import index (99) -> -EINVAL (-22)
  v99 = i32.const 99
  v1_i = attest.import_trusted v99

  ; Rebind import 0 to an untrusted guest pipe -> import_trusted(0) drops to 0!
  vfds = i64.const 16800
  vpr = call.cap 4294967295 14 (i64) -> (i32) vh0 (vfds)
  vr_end = i32.load vfds offset=0
  vatt1 = import.attach 0 vr_end
  v2_i = attest.import_trusted vh0

  ; Attest the guest pipe as "svc" and rebind import 0 -> import_trusted(0) becomes 1!
  vh_ok = call.cap 12 0 (i32, i64, i64) -> (i32) vatt (vr_end, vp_svc, vl_3)
  vatt2 = import.attach 0 vh_ok
  v3_i = attest.import_trusted vh0

  ; Check v1_i == -22 (-EINVAL) -> b1 = 1, then pack (v0, b1, v2, v3) -> 1*1000 + 1*100 + 0*10 + 1 = 1101
  vm22 = i32.const -22
  b1_i = i32.eq v1_i vm22
  v0 = i64.extend_i32_s v0_i
  v1 = i64.extend_i32_u b1_i
  v2 = i64.extend_i32_s v2_i
  v3 = i64.extend_i32_s v3_i
  c1000 = i64.const 1000
  c100 = i64.const 100
  c10 = i64.const 10
  t0 = i64.mul v0 c1000
  t1 = i64.mul v1 c100
  t2 = i64.mul v2 c10
  s0 = i64.add t0 t1
  s1 = i64.add s0 t2
  s2 = i64.add s1 v3
  return s2
}
}
"#,
    );
    push_bytes(&mut m, 28672, b"svc");
    push_bytes(&mut m, 28688, b"other");
    push_bytes(&mut m, 28704, b"attester");

    let trust_set = TrustSet::parse_lines(b"svc").expect("parse");
    run_all_engines(
        &m,
        &[],
        |mode, _| {
            let std_pb = StdPowerbox::new(Vec::new());
            RunConfig {
                mode,
                caps: std_pb,
                initial_grants: vec![
                    InitialGrant {
                        name: "svc".into(),
                        kind: GrantKind::Host {
                            type_id: cap_id::STREAM,
                            inner_handle: STD_HANDLE_STDOUT,
                        },
                    },
                    InitialGrant {
                        name: "attester".into(),
                        kind: GrantKind::Attester(trust_set.clone()),
                    },
                ],
                ..RunConfig::default()
            }
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![1101]), "{label}");
        },
    );

    // Forged handle passed to `attest.is_trusted` traps `CapFault`.
    let mut forged = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vbad = i32.const 999999
  vp = i64.const 28672
  vl = i64.const 3
  vr_i = attest.is_trusted vbad vp vl
  vr = i64.extend_i32_s vr_i
  return vr
}
}
"#,
    );
    push_bytes(&mut forged, 28672, b"svc");
    run_all_engines(
        &forged,
        &[],
        |mode, _| RunConfig {
            mode,
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Trapped(Trap::CapFault),
                "{label}: forged handle to attest.is_trusted must trap CapFault"
            );
        },
    );
}

struct FreezeOnCallCap {
    ctl: Mutex<Option<DomainControl>>,
    fired: std::sync::atomic::AtomicBool,
}

impl FreezeOnCallCap {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            ctl: Mutex::new(None),
            fired: std::sync::atomic::AtomicBool::new(false),
        })
    }
}

impl CapHandler for FreezeOnCallCap {
    fn call(
        &self,
        _d: DomainId,
        _c: ContextId,
        _h: i32,
        type_id: u32,
        op: u32,
        _args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        if type_id == 100 && op == 0 {
            if !self.fired.swap(true, std::sync::atomic::Ordering::SeqCst) {
                if let Some(ref ctl) = *self.ctl.lock().unwrap() {
                    ctl.trigger_freeze();
                }
            }
            CapOutcome::Ready(vec![0])
        } else {
            CapOutcome::Trap(Trap::CapFault)
        }
    }
}

/// 4. `Attester` refuses durable snapshot capture (`NonDurable`), and thawing a tampered
///    `RuntimeArtifact` with a forged `art.attestation` ALWAYS reports the restoring host's true
///    attestation (never the forged value from the untrusted snapshot bytes).
#[test]
fn attester_refuses_snapshot_and_thaw_rejects_forged_attestation() {
    let mut raw = parse(
        r#"
memory 17 shadow 32768 65536
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vp_t = i64.const 28672
  vl_4 = i64.const 4
  vth = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_t, vl_4)
  v0 = call.cap 100 0 () -> (i64) vth ()
  vatt = self.attest
  vatt64 = i64.extend_i32_u vatt
  return vatt64
}
}
"#,
    );
    push_bytes(&mut raw, 28672, b"trig");
    let inst = transform_module_assume_confined(&raw).expect("durable transform");
    temen_verify::verify_module(&inst).expect("verify durable");
    let digest = module_digest(&inst);

    // (a) Holding an Attester handle refuses snapshot capture.
    {
        let cap = FreezeOnCallCap::new();
        let cap_ctl = Arc::clone(&cap);
        let mut router = CapRouter::new();
        router.route_type(100, cap);
        let out = run_module(
            &inst,
            0,
            &[],
            RunConfig {
                mode: RunMode::Cooperative,
                caps: Arc::new(router),
                on_domain_created: Some(Arc::new(move |_, ctl| {
                    *cap_ctl.ctl.lock().unwrap() = Some(ctl);
                })),
                initial_grants: vec![
                    InitialGrant {
                        name: "trig".into(),
                        kind: GrantKind::Host {
                            type_id: 100,
                            inner_handle: 1,
                        },
                    },
                    InitialGrant {
                        name: "attester".into(),
                        kind: GrantKind::Attester(TrustSet::parse_lines(b"*").unwrap()),
                    },
                ],
                ..RunConfig::default()
            },
        )
        .expect("run");
        assert!(
            out.snapshot.is_none(),
            "live Attester handle must refuse snapshot capture"
        );
    }

    // (b) Freeze cleanly (with FreezeAuthority), tamper `art.attestation` to forged value 0x0001
    //     (tier=1, freeze_exposed=0), and verify thaw recomputes from restoring host!
    let cap = FreezeOnCallCap::new();
    let cap_ctl = Arc::clone(&cap);
    let mut router = CapRouter::new();
    router.route_type(100, cap);
    let frozen = run_module(
        &inst,
        0,
        &[],
        RunConfig {
            mode: RunMode::Cooperative,
            durable_run: Some(true),
            module_digest: Some(digest),
            caps: Arc::new(router),
            on_domain_created: Some(Arc::new(move |_, ctl| {
                *cap_ctl.ctl.lock().unwrap() = Some(ctl);
            })),
            initial_grants: vec![
                InitialGrant {
                    name: "trig".into(),
                    kind: GrantKind::Host {
                        type_id: 100,
                        inner_handle: 1,
                    },
                },
                InitialGrant {
                    name: "freeze".into(),
                    kind: GrantKind::FreezeAuthority,
                },
            ],
            ..RunConfig::default()
        },
    )
    .expect("freeze");
    let snap_bytes = frozen.snapshot.expect("clean freeze produces snapshot");

    // Tamper `art.attestation` to forged `0x0002` (claiming tier=2 Cranelift & freeze_exposed=0!).
    let mut art = decode_runtime_artifact(&snap_bytes).expect("decode artifact");
    art.attestation = 0x0002;
    let tampered_bytes = encode_runtime_artifact(&art);

    // Thaw with FreezeAuthority re-granted on Bytecode: true attestation must have tier=1
    // (Bytecode) and freeze_exposed=1 (bit 9 => 0x0201), NEVER the tampered 0x0002!
    let noop_cap = FreezeOnCallCap::new();
    noop_cap
        .fired
        .store(true, std::sync::atomic::Ordering::SeqCst);
    let mut thaw_router = CapRouter::new();
    thaw_router.route_type(100, noop_cap);
    let eng = compile_bytecode(&inst).expect("compile");
    let thawed = thaw(
        eng,
        digest,
        0,
        &tampered_bytes,
        RunConfig {
            mode: RunMode::Cooperative,
            module_digest: Some(digest),
            caps: Arc::new(thaw_router),
            initial_grants: vec![
                InitialGrant {
                    name: "trig".into(),
                    kind: GrantKind::Host {
                        type_id: 100,
                        inner_handle: 1,
                    },
                },
                InitialGrant {
                    name: "freeze".into(),
                    kind: GrantKind::FreezeAuthority,
                },
            ],
            ..RunConfig::default()
        },
    )
    .expect("thaw");
    let ContextExit::Returned(vals) = thawed.exit else {
        panic!("expected return from thaw, got {:?}", thawed.exit);
    };
    let word = vals[0];
    assert_ne!(
        word, 0x0002,
        "thaw must NEVER echo tampered art.attestation"
    );
    assert_eq!(word & 0xFF, 1, "Bytecode tier must be 1, got {word:#x}");
    assert_ne!(
        word & 0x200,
        0,
        "freeze_exposed bit (1<<9) must reflect restoring host's FreezeAuthority, got {word:#x}"
    );
}

/// 5. Pre-seeded `IfaceInterner`: structural interfaces matching canonical `Stream`, `Exit`, and
///    `Clock` receive `type_id` `0`, `1`, `2` (`cap_id::STREAM`/`EXIT`/`CLOCK`), eliminating the
///    root-vs-child `type_id` distinction.
#[test]
fn preseeded_iface_interner_returns_canonical_builtin_ids() {
    let m = parse(
        r#"
memory 16
type 0 func (i64, i64) -> (i64)
type 1 func () -> (i64)
type 2 func (i32) -> ()
type 3 interface { read: 0, write: 0, close: 1 }
type 4 interface { exit: 2 }
type 5 interface { now: 1 }
type 6 interface { custom_op: 1 }

func () -> (i64) {
block 0 () {
  t_stream = self.type_id 3
  t_exit = self.type_id 4
  t_clock = self.type_id 5
  t_custom = self.type_id 6

  vo = i64.const 16384
  s64 = i64.extend_i32_u t_stream
  e64 = i64.extend_i32_u t_exit
  c64 = i64.extend_i32_u t_clock
  u64 = i64.extend_i32_u t_custom
  i64.store vo s64 offset=0
  i64.store vo e64 offset=8
  i64.store vo c64 offset=16
  i64.store vo u64 offset=24
  vok = i64.const 1
  return vok
}
}
"#,
    );
    run_all_engines(
        &m,
        &[],
        |mode, _| RunConfig {
            mode,
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![1]), "{label}");
            assert_eq!(
                read_i64(out, 16384),
                i64::from(cap_id::STREAM),
                "{label}: Stream == 0"
            );
            assert_eq!(
                read_i64(out, 16392),
                i64::from(cap_id::EXIT),
                "{label}: Exit == 1"
            );
            assert_eq!(
                read_i64(out, 16400),
                i64::from(cap_id::CLOCK),
                "{label}: Clock == 2"
            );
            assert!(
                read_i64(out, 16408) >= i64::from(cap_id::GUEST_IMPL_BASE),
                "{label}: custom interface stays in guest space (>= 0x1000_0000)"
            );
        },
    );
}

/// 6. Unified `cap_id::CODE` (`8`): `ModuleLoader.from_bytes` handle works with both `Code.window`
///    and `Jit.invoke` (when memory matches) and fails closed on memory mismatch; `Jit.compile`
///    handle works with `Code.window` and `Instantiator.spawn`.
#[test]
fn unified_code_cross_use_and_fail_closed() {
    // Matching unit (memory 17, same as host): add(a, b) -> a + b
    let unit_ok = parse(
        r#"
memory 17
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vr = i64.add va vb
  return vr
}
}
"#,
    );
    let unit_ok_bytes = temen_encode::encode_module(&unit_ok);

    // Mismatched-memory unit (memory 16 != host memory 17): Jit.invoke must fail closed!
    let unit_bad = parse(
        r#"
memory 16
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vr = i64.add va vb
  return vr
}
}
"#,
    );
    let unit_bad_bytes = temen_encode::encode_module(&unit_bad);

    // Spawnable child unit (memory 16, single i64 arg -> i64): returns 777
    let child_unit = parse(
        r#"
memory 17
func (i64) -> (i64) {
block 0 (va: i64) {
  vr = i64.const 777
  return vr
}
}
"#,
    );
    let child_unit_bytes = temen_encode::encode_module(&child_unit);

    // Part A: ModuleLoader.from_bytes -> Code.window (== 17) AND Jit.invoke (== 42), plus
    //         Jit.compile -> Code.window (== 17) AND Instantiator.spawn (== 777).
    let ok_off = 32768u64;
    let ch_off = 40960u64;
    let mut m = parse(&format!(
        r#"
memory 17
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vp_ld = i64.const 28672
  vl_6 = i64.const 6
  vld = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_ld, vl_6)

  vp_jit = i64.const 28688
  vl_3 = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_jit, vl_3)

  vp_inst = i64.const 28704
  vl_4 = i64.const 4
  vinst = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_inst, vl_4)

  vp_bud = i64.const 28720
  vbud = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_bud, vl_6)

  ; 1) ModuleLoader.from_bytes(unit_ok) -> Code handle -> Code.window + Jit.invoke(19, 23) = 42
  vop = i64.const {ok_off}
  vol = i64.const {ok_len}
  vm_code = call.cap 7 0 (i64, i64) -> (i32) vld (vop, vol)
  vw1 = call.cap 8 0 () -> (i64) vm_code ()
  vm_c64 = i64.extend_i32_s vm_code
  v19 = i64.const 19
  v23 = i64.const 23
  vsum = call.cap 9 1 (i64, i64, i64) -> (i64) vjit (vm_c64, v19, v23)

  ; 2) Jit.compile(child_unit) -> Code handle -> Code.window (17) + Instantiator.spawn -> 777
  vcp = i64.const {ch_off}
  vcl = i64.const {ch_len}
  vj_code64 = call.cap 9 0 (i64, i64) -> (i64) vjit (vcp, vcl)
  vj_code = i32.wrap_i64 vj_code64
  vw2 = call.cap 8 0 () -> (i64) vj_code ()

  vrec = i64.const 17408
  vz32 = i32.const 0
  vm1 = i32.const -1
  i32.store vrec vz32 offset=0
  i32.store vrec vm1 offset=4
  i32.store vrec vj_code offset=8
  i32.store vrec vbud offset=12
  i32.store vrec vm1 offset=48
  vch = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vst, vchild_ret = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)

  vo = i64.const 16384
  i64.store vo vw1 offset=0
  i64.store vo vsum offset=8
  i64.store vo vw2 offset=16
  i64.store vo vchild_ret offset=24
  return vchild_ret
}}
}}
"#,
        ok_len = unit_ok_bytes.len(),
        ch_len = child_unit_bytes.len(),
    ));
    push_bytes(&mut m, 28672, b"loader");
    push_bytes(&mut m, 28688, b"jit");
    push_bytes(&mut m, 28704, b"inst");
    push_bytes(&mut m, 28720, b"budget");
    push_bytes(&mut m, ok_off, &unit_ok_bytes);
    push_bytes(&mut m, ch_off, &child_unit_bytes);

    run_all_engines(
        &m,
        &[],
        |mode, _| RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "loader".into(),
                    kind: GrantKind::ModuleLoader,
                },
                InitialGrant {
                    name: "jit".into(),
                    kind: GrantKind::Jit(JitGrantConfig::new(4)),
                },
                InitialGrant {
                    name: "inst".into(),
                    kind: GrantKind::Instantiator,
                },
                InitialGrant {
                    name: "budget".into(),
                    kind: GrantKind::BudgetLimits(Limits {
                        fuel: 10_000_000,
                        mem: 2 << 20,
                        tasks: 8,
                        ..Limits::default()
                    }),
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![777]), "{label}");
            assert_eq!(
                read_i64(out, 16384),
                17,
                "{label}: ModuleLoader Code.window == 17"
            );
            assert_eq!(
                read_i64(out, 16392),
                42,
                "{label}: Jit.invoke on ModuleLoader Code == 42"
            );
            assert_eq!(
                read_i64(out, 16400),
                17,
                "{label}: Jit.compile Code.window == 17"
            );
            assert_eq!(
                read_i64(out, 16408),
                777,
                "{label}: Instantiator.spawn on Jit Code == 777"
            );
        },
    );

    // Part B: ModuleLoader.from_bytes(memory 16) invoked via Jit on memory 17 host -> fails closed!
    let mut bad_m = parse(&format!(
        r#"
memory 17
func () -> (i64) {{
block 0 () {{
  vh0 = i32.const 0
  vp_ld = i64.const 28672
  vl_6 = i64.const 6
  vld = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_ld, vl_6)
  vp_jit = i64.const 28688
  vl_3 = i64.const 3
  vjit = call.cap 4294967295 2 (i64, i64) -> (i32) vh0 (vp_jit, vl_3)

  vbp = i64.const {ok_off}
  vbl = i64.const {bad_len}
  vm_code = call.cap 7 0 (i64, i64) -> (i32) vld (vbp, vbl)
  vm_c64 = i64.extend_i32_s vm_code
  v1 = i64.const 1
  v2 = i64.const 2
  vr = call.cap 9 1 (i64, i64, i64) -> (i64) vjit (vm_c64, v1, v2)
  return vr
}}
}}
"#,
        bad_len = unit_bad_bytes.len(),
    ));
    push_bytes(&mut bad_m, 28672, b"loader");
    push_bytes(&mut bad_m, 28688, b"jit");
    push_bytes(&mut bad_m, ok_off, &unit_bad_bytes);

    run_all_engines(
        &bad_m,
        &[],
        |mode, _| RunConfig {
            mode,
            initial_grants: vec![
                InitialGrant {
                    name: "loader".into(),
                    kind: GrantKind::ModuleLoader,
                },
                InitialGrant {
                    name: "jit".into(),
                    kind: GrantKind::Jit(JitGrantConfig::new(4)),
                },
            ],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Trapped(Trap::CapFault),
                "{label}: Jit.invoke on memory-mismatched ModuleLoader Code must trap CapFault"
            );
        },
    );
}

/// 7. `#3263` PR 2 (`HOST_PROC` retirement): a host-provided `GrantKind::HostVtable` and a
///    guest-provided `PureOffer` with the exact same interface shape intern to the **exact same**
///    structural `type_id` (`>= GUEST_IMPL_BASE + 1`), pass `self.covers`, bind via `call.import`,
///    and dispatch identically through generic `call.cap GUEST_IMPL_BASE` (`__vm_host_call`) —
///    while `call.cap GUEST_IMPL_BASE` on a built-in handle (`Stream`) and retired `call.cap 13`
///    both trap `CapFault` fail-closed.
#[test]
fn host_vtable_interns_identically_to_guest_offer_and_isolates_builtins() {
    use temen_ir::{FuncType, ValType};

    struct HostMathCap;
    impl CapHandler for HostMathCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            type_id: u32,
            op: u32,
            args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            assert_eq!(type_id, cap_id::GUEST_IMPL_BASE);
            match op {
                0 => CapOutcome::Ready(vec![args[0] + 10]),
                1 => CapOutcome::Ready(vec![args[0] * 3]),
                _ => CapOutcome::Trap(Trap::CapFault),
            }
        }
    }

    let guest_offer = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { add10: 0, mul3: 0 }
export 0 interface "math" 1 { 0, 1 }
func (i64) -> (i64) {
block 0 (x: i64) {
  v10 = i64.const 10
  vr = i64.add x v10
  return vr
}
}
func (i64) -> (i64) {
block 0 (x: i64) {
  v3 = i64.const 3
  vr = i64.mul x v3
  return vr
}
}
"#,
    );

    // Consumer imports both "host_math" (HostVtable) and "guest_math" (PureOffer) under the same
    // structural interface type 1, inspects their `self.get` type_ids, `self.covers`, `call.import`,
    // and generic `call.cap GUEST_IMPL_BASE` (`268435456`) results.
    let consumer = parse(
        r#"
memory 16
type 0 (i64) -> (i64)
type 1 interface { add10: 0, mul3: 0 }
import 0 interface "host_math" 1
import 1 interface "guest_math" 1
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vi0 = i64.const 0
  vi1 = i64.const 1
  vh_host, vt_host = call.cap 4294967295 1 (i64) -> (i32, i64) vh0 (vi0)
  vh_guest, vt_guest = call.cap 4294967295 1 (i64) -> (i32, i64) vh0 (vi1)

  vcov_host32 = self.covers vh_host 1
  vcov_guest32 = self.covers vh_guest 1
  vcov_host = i64.extend_i32_u vcov_host32
  vcov_guest = i64.extend_i32_u vcov_guest32

  v5 = i64.const 5
  vimp_h0 = call.import 0.add10 (v5)
  vimp_h1 = call.import 0.mul3 (v5)
  vimp_g0 = call.import 1.add10 (v5)
  vimp_g1 = call.import 1.mul3 (v5)

  ; Generic `__vm_host_call` dispatch (`call.cap GUEST_IMPL_BASE`) works identically on both!
  vgen_h = call.cap 268435456 0 (i64) -> (i64) vh_host (v5)
  vgen_g = call.cap 268435456 0 (i64) -> (i64) vh_guest (v5)

  vo = i64.const 16384
  i64.store vo vt_host offset=0
  i64.store vo vt_guest offset=8
  i64.store vo vcov_host offset=16
  i64.store vo vcov_guest offset=24
  i64.store vo vimp_h0 offset=32
  i64.store vo vimp_h1 offset=40
  i64.store vo vimp_g0 offset=48
  i64.store vo vimp_g1 offset=56
  i64.store vo vgen_h offset=64
  i64.store vo vgen_g offset=72
  vok = i64.const 1
  return vok
}
}
"#,
    );

    let sig = FuncType {
        params: vec![ValType::I64],
        results: vec![ValType::I64],
    };
    let vtable = Arc::new((
        vec!["add10".to_string(), "mul3".to_string()],
        vec![sig.clone(), sig],
    ));
    let offer_eng = compile_bytecode(&guest_offer).expect("compile guest_offer");

    run_all_engines(
        &consumer,
        &[],
        |mode, _| {
            let mut router = CapRouter::new();
            router.route_handle(cap_id::GUEST_IMPL_BASE, 7, Arc::new(HostMathCap));
            RunConfig {
                mode,
                caps: Arc::new(router),
                initial_grants: vec![
                    InitialGrant {
                        name: "host_math".into(),
                        kind: GrantKind::HostVtable {
                            type_id: cap_id::GUEST_IMPL_BASE,
                            inner_handle: 7,
                            vtable: Arc::clone(&vtable),
                        },
                    },
                    InitialGrant {
                        name: "guest_math".into(),
                        kind: GrantKind::PureOffer {
                            engine: offer_eng.clone(),
                            export_idx: 0,
                        },
                    },
                ],
                ..RunConfig::default()
            }
        },
        |label, out| {
            assert_eq!(out.exit, ContextExit::Returned(vec![1]), "{label}");
            let t_host = read_i64(out, 16384);
            let t_guest = read_i64(out, 16392);
            assert!(
                t_host > i64::from(cap_id::GUEST_IMPL_BASE),
                "{label}: interned HostVtable type_id must be > GUEST_IMPL_BASE, got {t_host}"
            );
            assert_eq!(
                t_host, t_guest,
                "{label}: HostVtable and guest PureOffer with identical shape must intern to the exact same type_id"
            );
            assert_eq!(read_i64(out, 16400), 1, "{label}: host_math covers iface 0");
            assert_eq!(
                read_i64(out, 16408),
                1,
                "{label}: guest_math covers iface 0"
            );
            assert_eq!(read_i64(out, 16416), 15, "{label}: host add10(5)");
            assert_eq!(read_i64(out, 16424), 15, "{label}: host mul3(5)");
            assert_eq!(read_i64(out, 16432), 15, "{label}: guest add10(5)");
            assert_eq!(read_i64(out, 16440), 15, "{label}: guest mul3(5)");
            assert_eq!(
                read_i64(out, 16448),
                15,
                "{label}: generic call.cap on HostVtable"
            );
            assert_eq!(
                read_i64(out, 16456),
                15,
                "{label}: generic call.cap on PureOffer"
            );
        },
    );

    // Fail-closed: `call.cap GUEST_IMPL_BASE` on a built-in `Stream` handle MUST trap `CapFault`.
    let builtin_probe = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vi0 = i64.const 0
  vh_stream, vt = call.cap 4294967295 1 (i64) -> (i32, i64) vh0 (vi0)
  vr = call.cap 268435456 0 (i64) -> (i64) vh_stream (vi0)
  return vr
}
}
"#,
    );
    run_all_engines(
        &builtin_probe,
        &[],
        |mode, _| RunConfig {
            mode,
            caps: StdPowerbox::new(Vec::new()),
            initial_grants: vec![InitialGrant {
                name: "stdout".into(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDOUT,
                },
            }],
            ..RunConfig::default()
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Trapped(Trap::CapFault),
                "{label}: call.cap GUEST_IMPL_BASE on built-in Stream must trap CapFault"
            );
        },
    );

    // Fail-closed: retired `call.cap 13` (former `HOST_PROC`) MUST trap `CapFault` on a
    // `HostVtable` handle.
    let retired13_probe = parse(
        r#"
memory 16
func () -> (i64) {
block 0 () {
  vh0 = i32.const 0
  vi0 = i64.const 0
  vh_host, vt = call.cap 4294967295 1 (i64) -> (i32, i64) vh0 (vi0)
  vr = call.cap 13 0 (i64) -> (i64) vh_host (vi0)
  return vr
}
}
"#,
    );
    run_all_engines(
        &retired13_probe,
        &[],
        |mode, _| {
            let mut router = CapRouter::new();
            router.route_handle(cap_id::GUEST_IMPL_BASE, 7, Arc::new(HostMathCap));
            RunConfig {
                mode,
                caps: Arc::new(router),
                initial_grants: vec![InitialGrant {
                    name: "host_math".into(),
                    kind: GrantKind::HostVtable {
                        type_id: cap_id::GUEST_IMPL_BASE,
                        inner_handle: 7,
                        vtable: Arc::clone(&vtable),
                    },
                }],
                ..RunConfig::default()
            }
        },
        |label, out| {
            assert_eq!(
                out.exit,
                ContextExit::Trapped(Trap::CapFault),
                "{label}: retired call.cap 13 must trap CapFault"
            );
        },
    );
}
