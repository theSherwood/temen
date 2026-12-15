//! The DAP **array-pump** (INTERACTIVE_EMBEDDING.md, the step+reads bundle): `temen_dap_request`
//! accepts a top-level JSON *array* of requests and returns the concatenated reply array — a step
//! plus N state reads in a single FFI crossing. A single object stays the one-request pump with an
//! identical reply shape.
//!
//! One `#[test]` only: the pump's stashes (`DAP_SERVER`/`DAP_OUT`) are main-thread singletons, and
//! Rust runs a binary's tests on threads.

use temen_browser::{
    temen_dap_request, temen_dap_reset, temen_dap_response_len, temen_dap_response_ptr,
};
use temen_dap::Json;

// The dap_bytecode.rs LOOP_SUM fixture: a countdown-sum loop with a §6/W4 debug section binding
// sum.c:7 to the loop body and naming the two loop variables.
const LOOP_SUM_DBG: &str = r#"
func (i32) -> (i32) {
block 0 (v0: i32) {
  v1 = i32.const 0
  br 1(v0, v1)
}
block 1 (v2: i32, v3: i32) {
  v4 = i32.add v3 v2
  v5 = i32.const -1
  v6 = i32.add v2 v5
  br_if v6 1(v6, v4) 2(v4)
}
block 2 (v7: i32) {
  return v7
  }
}

debug.file 0 "sum.c"
debug.fname 0 "sum"
debug.loc 0 1 0 0 7 5
debug.var 0 "i" ssa 0 "int"
debug.var 0 "acc" ssa 1 "int"
"#;

fn req(seq: i64, command: &str, args: Json) -> Json {
    Json::obj(vec![
        ("seq", Json::i(seq)),
        ("type", Json::s("request")),
        ("command", Json::s(command)),
        ("arguments", args),
    ])
}

/// Feed `msg` through the cdylib pump and parse the stashed reply array.
fn pump(msg: &Json) -> Vec<Json> {
    let text = msg.to_string();
    assert_eq!(temen_dap_request(text.as_ptr(), text.len()), 0, "pump ok");
    let raw = unsafe {
        std::slice::from_raw_parts(temen_dap_response_ptr(), temen_dap_response_len()).to_vec()
    };
    let reply = temen_dap::parse(std::str::from_utf8(&raw).expect("utf8")).expect("json");
    match reply {
        Json::Arr(msgs) => msgs,
        other => panic!("reply is not an array: {other:?}"),
    }
}

fn responses(msgs: &[Json]) -> Vec<&Json> {
    msgs.iter()
        .filter(|m| m.get("type").and_then(|t| t.as_str()) == Some("response"))
        .collect()
}

#[test]
fn array_pump_batches_requests_in_one_crossing() {
    temen_dap_reset();

    // A single object stays the one-request pump: one response.
    let one = pump(&req(1, "initialize", Json::obj(vec![])));
    assert_eq!(responses(&one).len(), 1, "singleton pump: one response");

    // A batch — launch + breakpoint + configurationDone + stackTrace — in ONE FFI crossing: four
    // responses in order, plus the `stopped` event from the breakpoint hit, all in one reply array.
    let batch = Json::Arr(vec![
        req(
            2,
            "launch",
            Json::obj(vec![
                ("programText", Json::s(LOOP_SUM_DBG)),
                ("function", Json::i(0)),
                ("args", Json::Arr(vec![Json::i(3)])),
                ("engine", Json::s("bytecode")),
            ]),
        ),
        req(
            3,
            "setBreakpoints",
            Json::obj(vec![
                ("source", Json::obj(vec![("path", Json::s("sum.c"))])),
                (
                    "breakpoints",
                    Json::Arr(vec![Json::obj(vec![("line", Json::i(7))])]),
                ),
            ]),
        ),
        req(4, "configurationDone", Json::obj(vec![])),
        req(5, "stackTrace", Json::obj(vec![("threadId", Json::i(1))])),
    ]);
    let out = pump(&batch);
    let resp = responses(&out);
    assert_eq!(resp.len(), 4, "four responses from the batched crossing");
    for (r, cmd) in resp.iter().zip([
        "launch",
        "setBreakpoints",
        "configurationDone",
        "stackTrace",
    ]) {
        assert_eq!(
            r.get("command").and_then(|c| c.as_str()),
            Some(cmd),
            "responses arrive in request order"
        );
        assert_eq!(
            r.get("success"),
            Some(&Json::Bool(true)),
            "{cmd} succeeded in the batch"
        );
    }
    assert!(
        out.iter().any(|m| {
            m.get("type").and_then(|t| t.as_str()) == Some("event")
                && m.get("event").and_then(|e| e.as_str()) == Some("stopped")
        }),
        "the breakpoint's stopped event rides the same reply array"
    );
    // The batched stackTrace observed the paused frame — state reads batch with the step/run.
    let frames = resp[3]
        .get("body")
        .and_then(|b| b.get("stackFrames"))
        .and_then(|f| f.as_array())
        .expect("stackTrace body");
    assert!(!frames.is_empty(), "a paused frame in the batched read");

    // Phase 2 (#3363): Coarse Boundary Timeline ↔ Fine DAP Debugger round-trip on the real
    // stripped `bounce.temen` reactor through the browser FFI (`temen_onramp_freeze` →
    // `temen_dap_stage_module` + `temen_dap_stage_artifact` → `attach` to `tick` → IR disassembly
    // + step + stepBack → `temen_dap_freeze_artifact(1)` → `temen_onramp_thaw` → live tick +
    // framebuffer).
    let bounce_path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("web/assets/bounce.temen");
    let bounce = std::fs::read(&bounce_path).expect("read bounce.temen");

    // 1) Boot bounce reactor, run 3 frames, freeze canonical v61 artifact.
    assert_eq!(
        temen_browser::temen_onramp_open(bounce.as_ptr(), bounce.len()),
        0,
        "bounce reactor open"
    );
    let run_one_frame = || {
        assert_eq!(
            temen_browser::temen_onramp_frame_begin(0, 0),
            0,
            "frame_begin ok"
        );
        loop {
            let step = temen_browser::temen_coop_run();
            if step == 0 {
                break;
            }
            assert!(step >= 0, "coop_run step failed: {step}");
        }
        assert_eq!(
            temen_browser::temen_status(),
            temen_browser::STATUS_OK,
            "frame status ok"
        );
    };
    for _ in 0..3 {
        run_one_frame();
    }
    assert!(
        temen_browser::temen_framebuffer_len() > 0,
        "bounce produced a framebuffer"
    );
    let frozen_len = temen_browser::temen_onramp_freeze(bounce.as_ptr(), bounce.len());
    assert!(frozen_len > 0, "bounce freeze succeeded");
    let frozen_artifact = unsafe {
        std::slice::from_raw_parts(temen_browser::temen_onramp_artifact_ptr(), frozen_len).to_vec()
    };
    temen_browser::temen_onramp_close();

    // 2) Stage binary module + frozen v61 artifact into browser DAP and attach to `tick`.
    temen_dap_reset();
    assert_eq!(
        temen_browser::temen_dap_stage_module(bounce.as_ptr(), bounce.len()),
        0
    );
    assert_eq!(
        temen_browser::temen_dap_stage_artifact(frozen_artifact.as_ptr(), frozen_artifact.len()),
        0
    );
    let attach_batch = Json::Arr(vec![
        req(10, "initialize", Json::obj(vec![])),
        req(
            11,
            "attach",
            Json::obj(vec![
                ("engine", Json::s("bytecode")),
                ("powerbox", Json::s("onramp")),
                ("functionName", Json::s("tick")),
                ("reactorEntrySp", Json::Bool(true)),
                ("stopOnEntry", Json::Bool(true)),
            ]),
        ),
        req(12, "configurationDone", Json::obj(vec![])),
        req(13, "stackTrace", Json::obj(vec![("threadId", Json::i(1))])),
    ]);
    let attach_out = pump(&attach_batch);
    let attach_resp = responses(&attach_out);
    assert_eq!(attach_resp.len(), 4);
    for (r, cmd) in
        attach_resp
            .iter()
            .zip(["initialize", "attach", "configurationDone", "stackTrace"])
    {
        assert_eq!(
            r.get("success"),
            Some(&Json::Bool(true)),
            "reactor DAP {cmd} succeeded: {r}"
        );
    }

    // 3) Verify automatic on-demand IR disassembly (`sourceReference > 0`) on stripped bounce.temen.
    let rframes = attach_resp[3]
        .get("body")
        .and_then(|b| b.get("stackFrames"))
        .and_then(|f| f.as_array())
        .expect("reactor stackFrames");
    assert!(!rframes.is_empty(), "paused at tick entry");
    let sref = rframes[0]
        .get("source")
        .and_then(|s| s.get("sourceReference"))
        .and_then(|n| n.as_i64())
        .expect("virtual IR disassembly sourceReference");
    assert!(sref > 0, "stripped reactor exposes virtual IR disassembly");
    let src_out = pump(&req(
        14,
        "source",
        Json::obj(vec![("sourceReference", Json::i(sref))]),
    ));
    let disasm = responses(&src_out)[0]
        .get("body")
        .and_then(|b| b.get("content"))
        .and_then(|s| s.as_str())
        .expect("IR disassembly content");
    assert!(
        disasm.contains("func ") && disasm.contains("block "),
        "disassembly contains Temen IR text"
    );

    // 4) Step forward twice, then stepBack once (proving deterministic rewind on thawed artifact).
    let step_out = pump(&Json::Arr(vec![
        req(15, "stepIn", Json::obj(vec![])),
        req(16, "stepIn", Json::obj(vec![])),
        req(17, "stepBack", Json::obj(vec![])),
    ]));
    for r in responses(&step_out) {
        assert_eq!(r.get("success"), Some(&Json::Bool(true)), "step ok: {r}");
    }

    // 5) Export idle v61 artifact (`idle = 1` finishes the in-flight `tick()` cleanly and exposes
    //    its display framebuffer) and thaw right back into the fast OnrampSession.
    assert_eq!(
        temen_browser::temen_dap_freeze_artifact(1),
        0,
        "idle freeze from DAP succeeded"
    );
    let exported_artifact = unsafe {
        std::slice::from_raw_parts(
            temen_browser::temen_dap_response_ptr(),
            temen_browser::temen_dap_response_len(),
        )
        .to_vec()
    };
    assert!(!exported_artifact.is_empty(), "exported artifact non-empty");
    assert!(
        temen_browser::temen_framebuffer_len() > 0,
        "completing tick in DAP published a framebuffer"
    );

    // 6) Thaw back into OnrampSession and tick smoothly.
    assert_eq!(
        temen_browser::temen_onramp_thaw(
            exported_artifact.as_ptr(),
            exported_artifact.len(),
            bounce.as_ptr(),
            bounce.len(),
            std::ptr::null(),
            0,
            std::ptr::null(),
            0,
        ),
        0,
        "thaw exported DAP artifact back into OnrampSession"
    );
    run_one_frame();
    assert!(
        temen_browser::temen_framebuffer_len() > 0,
        "post-thaw reactor produced a framebuffer"
    );
    temen_browser::temen_onramp_close();
}
