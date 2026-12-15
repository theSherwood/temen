//! End-to-end live-attach workflow (`#3344`):
//!
//! `CoopPump` production run → `trigger_freeze()` → canonical `v61` bytes →
//! `DapServer` `attach` (`artifactBase64` / `artifactPath`) → inspect / step / rewind (`seek(0)` /
//! `stepBack`) / mutate (`writeMemory`) → `temen/freezeArtifact` → resume to completion via
//! `temen_runtime::thaw` / `CoopPump`.

use std::sync::{Arc, Mutex};

use temen_dap::{DapServer, Json};
use temen_kernel::{ContextExit, DomainControl};
use temen_runtime::{
    compile_bytecode, module_digest, thaw, CoopPump, PumpStep, RunConfig, RunMode,
};

const LOOP_PROGRAM: &str = r#"
memory 16
func () -> (i64) {
block 0 () {
  p = i64.const 16384
  v_init = i64.const 100
  i64.store p v_init
  i0 = i64.const 0
  br 1 (i0)
}
block 1 (i: i64) {
  lim = i64.const 80
  c = i64.lt_s i lim
  br_if c 2 (i) 3 ()
}
block 2 (i: i64) {
  p = i64.const 16384
  cur = i64.load p
  one = i64.const 1
  next_val = i64.add cur one
  i64.store p next_val
  ni = i64.add i one
  br 1 (ni)
}
block 3 () {
  p = i64.const 16384
  res = i64.load p
  return res
}
}
"#;

fn req(seq: i64, command: &str, arguments: Json) -> Json {
    Json::obj(vec![
        ("seq", Json::i(seq)),
        ("type", Json::s("request")),
        ("command", Json::s(command)),
        ("arguments", arguments),
    ])
}

fn response(msgs: &[Json]) -> &Json {
    msgs.iter()
        .find(|m| m.get("type").and_then(|t| t.as_str()) == Some("response"))
        .expect("DAP response")
}

fn b64_encode(bytes: &[u8]) -> String {
    const T: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for c in bytes.chunks(3) {
        let n = (u32::from(c[0]) << 16)
            | (u32::from(*c.get(1).unwrap_or(&0)) << 8)
            | u32::from(*c.get(2).unwrap_or(&0));
        out.push(T[(n >> 18) as usize] as char);
        out.push(T[((n >> 12) & 0x3f) as usize] as char);
        out.push(if c.len() > 1 {
            T[((n >> 6) & 0x3f) as usize] as char
        } else {
            '='
        });
        out.push(if c.len() > 2 {
            T[(n & 0x3f) as usize] as char
        } else {
            '='
        });
    }
    out
}

fn b64_decode(s: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in s.bytes() {
        let v = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => break,
            b' ' | b'\n' | b'\r' | b'\t' => continue,
            _ => panic!("invalid base64 byte {b}"),
        };
        buf = (buf << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
        }
    }
    out
}

fn freeze_from_coop_pump(src: &str, pump_ops: u64) -> (Vec<u8>, [u8; 32]) {
    let m = temen_text::parse_module(src).expect("parse module");
    let digest = module_digest(&m);
    let eng = compile_bytecode(&m).expect("compile bytecode");
    let ctl_slot: Arc<Mutex<Option<DomainControl>>> = Arc::new(Mutex::new(None));
    let ctl_cb = Arc::clone(&ctl_slot);
    let cfg = RunConfig {
        mode: RunMode::Cooperative,
        module_digest: Some(digest),
        on_domain_created: Some(Arc::new(move |_id, ctl| {
            *ctl_cb.lock().unwrap() = Some(ctl);
        })),
        ..RunConfig::default()
    };
    let mut pump = CoopPump::new(eng, 0, &[], cfg).expect("CoopPump::new");
    let step = pump.pump_for(pump_ops);
    assert!(matches!(step, PumpStep::Paused), "expected Paused mid-loop");
    ctl_slot
        .lock()
        .unwrap()
        .as_ref()
        .expect("domain ctl")
        .trigger_freeze();
    let PumpStep::Done(out) = pump.pump() else {
        panic!("expected Done after trigger_freeze");
    };
    (out.snapshot.expect("v61 frozen snapshot"), digest)
}

#[test]
fn coop_pump_freeze_dap_attach_time_travel_mutate_and_resume() {
    // 1. Run CoopPump partway through the loop (accumulating at mem[16384] from 100 -> 180) and
    //    freeze mid-flight into canonical `v61` bytes.
    let (snap1, digest) = freeze_from_coop_pump(LOOP_PROGRAM, 30);

    // 2. Attach `DapServer` to the frozen `v61` artifact via `attach` + `artifactBase64`.
    let mut dap = DapServer::new();
    let init = dap.handle(&req(1, "initialize", Json::obj(vec![])));
    assert_eq!(
        response(&init).get("success").and_then(|v| v.as_bool()),
        Some(true)
    );
    let attach = dap.handle(&req(
        2,
        "attach",
        Json::obj(vec![
            ("programText", Json::s(LOOP_PROGRAM)),
            ("artifactBase64", Json::s(b64_encode(&snap1))),
        ]),
    ));
    assert_eq!(
        response(&attach).get("success").and_then(|v| v.as_bool()),
        Some(true),
        "attach must succeed: {attach:?}"
    );
    let cfg_done = dap.handle(&req(3, "configurationDone", Json::obj(vec![])));
    assert_eq!(
        response(&cfg_done).get("success").and_then(|v| v.as_bool()),
        Some(true)
    );

    // 3. Read current memory value at 16384 (`v_at_attach`), step forward 25 ops, verify it moved,
    //    then rewind via `seek(0)` and verify we land right back at `v_at_attach`!
    let read_cell = |dap: &mut DapServer, seq: i64| -> i64 {
        let r = dap.handle(&req(
            seq,
            "readMemory",
            Json::obj(vec![
                ("memoryReference", Json::s("16384")),
                ("count", Json::i(8)),
            ]),
        ));
        let data = response(&r)
            .get("body")
            .and_then(|b| b.get("data"))
            .and_then(|d| d.as_str())
            .expect("readMemory data");
        let bytes = b64_decode(data);
        i64::from_le_bytes(bytes.try_into().expect("8 bytes"))
    };

    let v_at_attach = read_cell(&mut dap, 4);
    assert!(
        (101..180).contains(&v_at_attach),
        "frozen mid-loop must have progressed past 100 and stopped before 180, got {v_at_attach}"
    );

    for i in 0..25 {
        let s = dap.handle(&req(
            10 + i,
            "stepIn",
            Json::obj(vec![("granularity", Json::s("instruction"))]),
        ));
        assert_eq!(
            response(&s).get("success").and_then(|v| v.as_bool()),
            Some(true)
        );
    }
    let v_after_steps = read_cell(&mut dap, 40);
    assert!(
        v_after_steps > v_at_attach,
        "stepping forward must advance counter: {v_at_attach} -> {v_after_steps}"
    );

    // Rewind back to turn 0 (the attached frozen cut) and verify exact state restoration!
    let seek0 = dap.handle(&req(41, "seek", Json::obj(vec![("t", Json::i(0))])));
    assert_eq!(
        response(&seek0).get("success").and_then(|v| v.as_bool()),
        Some(true)
    );
    assert_eq!(
        read_cell(&mut dap, 42),
        v_at_attach,
        "seek(0) must restore the exact attached frozen cut"
    );

    // 4. Mutate mem[16384] += 1000 via DAP `writeMemory`, then export a fresh `v61` artifact via
    //    `temen/freezeArtifact`!
    let mutated = v_at_attach + 1000;
    let wm = dap.handle(&req(
        43,
        "writeMemory",
        Json::obj(vec![
            ("memoryReference", Json::s("16384")),
            ("data", Json::s(b64_encode(&mutated.to_le_bytes()))),
        ]),
    ));
    assert_eq!(
        response(&wm).get("success").and_then(|v| v.as_bool()),
        Some(true)
    );
    assert_eq!(read_cell(&mut dap, 44), mutated);

    let frz = dap.handle(&req(45, "temen/freezeArtifact", Json::obj(vec![])));
    assert_eq!(
        response(&frz).get("success").and_then(|v| v.as_bool()),
        Some(true),
        "temen/freezeArtifact must succeed: {frz:?}"
    );
    let snap2_b64 = response(&frz)
        .get("body")
        .and_then(|b| b.get("data"))
        .and_then(|d| d.as_str())
        .expect("freezeArtifact data");
    let snap2 = b64_decode(snap2_b64);
    assert_eq!(
        response(&frz)
            .get("body")
            .and_then(|b| b.get("byteLength"))
            .and_then(|n| n.as_i64()),
        Some(snap2.len() as i64)
    );

    // 5. Resume the mutated `v61` artifact on the production runner (`temen_runtime::thaw`) and
    //    verify the final result equals `180 + 1000 = 1180`!
    let m = temen_text::parse_module(LOOP_PROGRAM).expect("parse");
    let eng = compile_bytecode(&m).expect("compile");
    let out = thaw(eng, digest, 0, &snap2, RunConfig::default()).expect("thaw mutated artifact");
    assert_eq!(
        out.exit,
        ContextExit::Returned(vec![1180]),
        "thawed run must reflect debugger's +1000 memory mutation"
    );
}

#[test]
fn dap_attach_artifact_path_and_fail_closed_gates() {
    let (snap, _) = freeze_from_coop_pump(LOOP_PROGRAM, 20);

    // Fail-closed: `temen/freezeArtifact` with no session.
    let mut empty = DapServer::new();
    let no_sess = empty.handle(&req(1, "temen/freezeArtifact", Json::obj(vec![])));
    assert_eq!(
        response(&no_sess).get("success").and_then(|v| v.as_bool()),
        Some(false)
    );

    // Fail-closed: `attach` without `artifactBase64` or `artifactPath`.
    let no_art = empty.handle(&req(
        2,
        "attach",
        Json::obj(vec![("programText", Json::s(LOOP_PROGRAM))]),
    ));
    assert_eq!(
        response(&no_art).get("success").and_then(|v| v.as_bool()),
        Some(false)
    );

    // Fail-closed: `attach` with corrupted artifact bytes.
    let bad_art = empty.handle(&req(
        3,
        "attach",
        Json::obj(vec![
            ("programText", Json::s(LOOP_PROGRAM)),
            ("artifactBase64", Json::s(b64_encode(b"not-a-v61-artifact"))),
        ]),
    ));
    assert_eq!(
        response(&bad_art).get("success").and_then(|v| v.as_bool()),
        Some(false)
    );

    // Fail-closed: `attach` with wrong program (`module_digest` mismatch).
    let other_prog =
        "memory 16\nfunc () -> (i64) {\nblock 0 () {\n  v = i64.const 7\n  return v\n}\n}\n";
    let wrong_mod = empty.handle(&req(
        4,
        "attach",
        Json::obj(vec![
            ("programText", Json::s(other_prog)),
            ("artifactBase64", Json::s(b64_encode(&snap))),
        ]),
    ));
    assert_eq!(
        response(&wrong_mod)
            .get("success")
            .and_then(|v| v.as_bool()),
        Some(false),
        "module_digest mismatch must fail closed on attach"
    );

    // Positive: `attach` via `artifactPath` on disk succeeds.
    let tmp_path =
        std::env::temp_dir().join(format!("temen_dap_attach_test_{}.snap", std::process::id()));
    std::fs::write(&tmp_path, &snap).expect("write temp artifact");
    let mut dap = DapServer::new();
    dap.handle(&req(1, "initialize", Json::obj(vec![])));
    let attach = dap.handle(&req(
        2,
        "attach",
        Json::obj(vec![
            ("programText", Json::s(LOOP_PROGRAM)),
            (
                "artifactPath",
                Json::s(tmp_path.to_str().expect("utf8 path")),
            ),
        ]),
    ));
    let _ = std::fs::remove_file(&tmp_path);
    assert_eq!(
        response(&attach).get("success").and_then(|v| v.as_bool()),
        Some(true),
        "attach via artifactPath must succeed: {attach:?}"
    );
}

#[test]
fn dap_domain_tree_reports_live_domain_grants_and_budgets() {
    let mut dap = DapServer::new();
    dap.handle(&req(1, "initialize", Json::obj(vec![])));
    let launch = dap.handle(&req(
        2,
        "launch",
        Json::obj(vec![
            ("programText", Json::s(LOOP_PROGRAM)),
            ("stopOnEntry", Json::Bool(true)),
            ("powerbox", Json::s("onramp")),
        ]),
    ));
    assert_eq!(
        response(&launch).get("success").and_then(|v| v.as_bool()),
        Some(true),
        "launch failed: {launch:?}"
    );
    dap.handle(&req(3, "configurationDone", Json::obj(vec![])));

    let dt = dap.handle(&req(4, "temen/domainTree", Json::obj(vec![])));
    let resp = response(&dt);
    assert_eq!(
        resp.get("success").and_then(|v| v.as_bool()),
        Some(true),
        "temen/domainTree failed: {dt:?}"
    );
    let body = resp.get("body").expect("domainTree body");
    assert_eq!(body.get("version").and_then(|v| v.as_i64()), Some(1));
    let domains = match body.get("domains") {
        Some(Json::Arr(arr)) => arr,
        other => panic!("expected domains array, got {other:?}"),
    };
    assert_eq!(domains.len(), 1);
    assert_eq!(domains[0].get("id").and_then(|v| v.as_i64()), Some(0));
    let grants = match domains[0].get("grants") {
        Some(Json::Arr(arr)) => arr,
        other => panic!("expected grants array, got {other:?}"),
    };
    assert!(
        grants
            .iter()
            .any(|g| g.get("name").and_then(|v| v.as_str()) == Some("stdout")),
        "powerbox DAP session should report stdout grant: {grants:?}"
    );
    assert_eq!(body.get("turn").and_then(|v| v.as_i64()), Some(0));

    // Step forward 5 instructions and verify turn advances in temen/domainTree, then seek(0) rewinds.
    for i in 0..5 {
        let s = dap.handle(&req(
            10 + i,
            "stepIn",
            Json::obj(vec![("granularity", Json::s("instruction"))]),
        ));
        assert_eq!(
            response(&s).get("success").and_then(|v| v.as_bool()),
            Some(true)
        );
    }
    let dt_fwd = dap.handle(&req(20, "temen/domainTree", Json::obj(vec![])));
    let fwd_turn = response(&dt_fwd)
        .get("body")
        .and_then(|b| b.get("turn"))
        .and_then(|v| v.as_i64())
        .unwrap_or(0);
    assert!(
        fwd_turn > 0,
        "expected turn > 0 after stepping, got {fwd_turn}"
    );

    let sk = dap.handle(&req(21, "seek", Json::obj(vec![("t", Json::i(0))])));
    assert_eq!(
        response(&sk).get("success").and_then(|v| v.as_bool()),
        Some(true)
    );
    let dt_back = dap.handle(&req(22, "temen/domainTree", Json::obj(vec![])));
    assert_eq!(
        response(&dt_back)
            .get("body")
            .and_then(|b| b.get("turn"))
            .and_then(|v| v.as_i64()),
        Some(0),
        "temen/domainTree turn must rewind to 0 after seek(0)"
    );
}
