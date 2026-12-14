//! Integration tests for PR 3 (`#3363`):
//! 1. Launching a stripped binary `.temen` module (`programBase64` / `stage_module`) with on-demand
//!    per-function IR disassembly (`stackTrace` `sourceReference` + `source` request), virtual IR
//!    line breakpoints, live SSA register inspection (`variables`), and reverse stepping.
//! 2. Coarse (`DomainSession::freeze_idle`) ↔ Fine (`DapServer` with `set_config_hook` +
//!    `stage_module` + `stage_artifact`) ↔ Coarse (`freeze_artifact_bytes(true)` →
//!    `DomainSession::from_artifact`) roundtrip with embedder host-cap state restoration.

use std::sync::{Arc, Mutex};

use temen_dap::{DapServer, ExtraCapState, Json};
use temen_kernel::{CapOutcome, ContextExit, DomainId, GuestMem};
use temen_runtime::{
    compile_bytecode, CapHandler, CapRouter, DomainSession, GrantKind, InitialGrant, RunConfig,
};

fn req(seq: i64, command: &str, args: Json) -> Json {
    Json::obj(vec![
        ("seq", Json::i(seq)),
        ("type", Json::s("request")),
        ("command", Json::s(command)),
        ("arguments", args),
    ])
}

fn find_resp<'a>(msgs: &'a [Json], cmd: &str) -> &'a Json {
    msgs.iter()
        .find(|m| {
            m.get("type").and_then(|v| v.as_str()) == Some("response")
                && m.get("command").and_then(|v| v.as_str()) == Some(cmd)
        })
        .expect("expected response")
}

#[test]
fn stripped_binary_module_disassembles_binds_breakpoints_and_reads_ssa_locals() {
    let mut module = temen_text::parse_module(
        r#"
export 0 func "compute" 0
func () -> (i64) {
block 0 () {
  a = i64.const 19
  b = i64.const 23
  c = i64.add a b
  return c
}
}
"#,
    )
    .expect("parse");
    module.debug_info = None; // stripped binary module
    let bin = temen_encode::encode_module(&module);

    let mut srv = DapServer::new();
    srv.stage_module(bin);
    assert!(
        find_resp(
            &srv.handle(&req(1, "initialize", Json::obj(vec![]))),
            "initialize"
        )
        .get("success")
        .and_then(|v| v.as_bool())
            == Some(true)
    );

    let launch = srv.handle(&req(
        2,
        "launch",
        Json::obj(vec![
            ("functionName", Json::s("compute")),
            ("stopOnEntry", Json::Bool(true)),
        ]),
    ));
    assert_eq!(
        find_resp(&launch, "launch")
            .get("success")
            .and_then(|v| v.as_bool()),
        Some(true)
    );

    let _ = srv.handle(&req(3, "configurationDone", Json::obj(vec![])));

    // 1. stackTrace returns exported name + virtual temen-ir://func/0 sourceReference.
    let st = srv.handle(&req(
        4,
        "stackTrace",
        Json::obj(vec![("threadId", Json::i(1))]),
    ));
    let frames = find_resp(&st, "stackTrace")
        .get("body")
        .and_then(|b| b.get("stackFrames"))
        .and_then(|f| f.as_array())
        .expect("stackFrames");
    assert_eq!(frames.len(), 1);
    let f0 = &frames[0];
    assert_eq!(f0.get("name").and_then(|v| v.as_str()), Some("#0 compute"));
    let line0 = f0.get("line").and_then(|v| v.as_i64()).unwrap_or(0);
    assert!(line0 >= 3, "expected first inst line >= 3, got {line0}");
    let src = f0.get("source").expect("virtual source");
    assert_eq!(
        src.get("path").and_then(|v| v.as_str()),
        Some("temen-ir://func/0")
    );
    let sref = src.get("sourceReference").and_then(|v| v.as_i64()).unwrap();
    assert_eq!(sref, 1);

    // 2. DAP `source` serves formatted Temen IR text for func 0.
    let src_resp = srv.handle(&req(
        5,
        "source",
        Json::obj(vec![("sourceReference", Json::i(sref))]),
    ));
    let content = find_resp(&src_resp, "source")
        .get("body")
        .and_then(|b| b.get("content"))
        .and_then(|v| v.as_str())
        .expect("source content");
    assert!(
        content.contains("i64.add"),
        "disassembly missing i64.add:\n{content}"
    );

    // 3. Set a breakpoint on the `return` line (2 lines after line0, i.e. after `i64.add`).
    let return_line = content
        .lines()
        .enumerate()
        .find(|(_, l)| l.trim_start().starts_with("return "))
        .map(|(i, _)| (i + 1) as i64)
        .expect("return line");
    let bps = srv.handle(&req(
        6,
        "setBreakpoints",
        Json::obj(vec![
            (
                "source",
                Json::obj(vec![
                    ("path", Json::s("temen-ir://func/0")),
                    ("sourceReference", Json::i(sref)),
                ]),
            ),
            (
                "breakpoints",
                Json::Arr(vec![Json::obj(vec![("line", Json::i(return_line))])]),
            ),
        ]),
    ));
    let bp0 = &find_resp(&bps, "setBreakpoints")
        .get("body")
        .and_then(|b| b.get("breakpoints"))
        .and_then(|a| a.as_array())
        .unwrap()[0];
    assert_eq!(bp0.get("verified").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(bp0.get("line").and_then(|v| v.as_i64()), Some(return_line));

    // 4. Continue hits the virtual IR breakpoint, and `variables` surfaces live SSA registers v0=19, v1=23, v2=42!
    let _ = srv.handle(&req(7, "continue", Json::obj(vec![])));
    let st2 = srv.handle(&req(
        8,
        "stackTrace",
        Json::obj(vec![("threadId", Json::i(1))]),
    ));
    let f0_2 = &find_resp(&st2, "stackTrace")
        .get("body")
        .and_then(|b| b.get("stackFrames"))
        .and_then(|f| f.as_array())
        .unwrap()[0];
    assert_eq!(f0_2.get("line").and_then(|v| v.as_i64()), Some(return_line));
    let frame_id = f0_2.get("id").and_then(|v| v.as_i64()).unwrap();

    let scopes = srv.handle(&req(
        9,
        "scopes",
        Json::obj(vec![("frameId", Json::i(frame_id))]),
    ));
    let vref = find_resp(&scopes, "scopes")
        .get("body")
        .and_then(|b| b.get("scopes"))
        .and_then(|a| a.as_array())
        .unwrap()[0]
        .get("variablesReference")
        .and_then(|v| v.as_i64())
        .unwrap();

    let vars = srv.handle(&req(
        10,
        "variables",
        Json::obj(vec![("variablesReference", Json::i(vref))]),
    ));
    let var_list = find_resp(&vars, "variables")
        .get("body")
        .and_then(|b| b.get("variables"))
        .and_then(|a| a.as_array())
        .unwrap();
    let find_var = |name: &str| {
        var_list
            .iter()
            .find(|v| v.get("name").and_then(|s| s.as_str()) == Some(name))
            .and_then(|v| v.get("value"))
            .and_then(|s| s.as_str())
    };
    assert_eq!(find_var("v0"), Some("19"));
    assert_eq!(find_var("v1"), Some("23"));
    assert_eq!(find_var("v2"), Some("42"));

    // 5. Reverse step moves back one IR op from `return` to `i64.add`.
    let _ = srv.handle(&req(11, "stepBack", Json::obj(vec![])));
    let st3 = srv.handle(&req(
        12,
        "stackTrace",
        Json::obj(vec![("threadId", Json::i(1))]),
    ));
    let line3 = find_resp(&st3, "stackTrace")
        .get("body")
        .and_then(|b| b.get("stackFrames"))
        .and_then(|f| f.as_array())
        .unwrap()[0]
        .get("line")
        .and_then(|v| v.as_i64())
        .unwrap();
    assert_eq!(line3, return_line - 1);
}

#[test]
fn coarse_domain_session_to_dap_with_custom_cap_hook_and_resume_fast() {
    // A stripped reactor-like module:
    // - func 0 (`init`): writes 10 into mem[4096].
    // - func 1 (`tick`): calls host cap "counter" (returns +1 each call), adds to mem[4096], stores & returns it.
    let mut module = temen_text::parse_module(
        r#"
memory 16
type 0 func () -> (i64)
import 0 func "counter" 0
export 0 func "init" 0
export 1 func "tick" 1

func 0 () -> (i64) {
block 0 () {
  a = i64.const 16384
  v = i64.const 10
  i64.store a v
  return v
}
}

func 1 () -> (i64) {
block 0 () {
  h = i32.const 0
  c = call.sym "counter" () -> (i64) h ()
  a = i64.const 16384
  old = i64.load a
  nxt = i64.add old c
  i64.store a nxt
  return nxt
}
}
"#,
    )
    .expect("parse");
    module.debug_info = None;
    let bin = temen_encode::encode_module(&module);

    struct CounterCap {
        state: Arc<Mutex<i64>>,
    }
    impl CapHandler for CounterCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: temen_kernel::ContextId,
            _handle: i32,
            _type_id: u32,
            _op: u32,
            _args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            let mut g = self.state.lock().unwrap();
            *g += 1;
            CapOutcome::Ready(vec![*g])
        }
        fn snapshot_host_caps(&self) -> Vec<(String, Vec<u8>)> {
            let v = *self.state.lock().unwrap();
            vec![("counter".to_string(), v.to_le_bytes().to_vec())]
        }
        fn restore_host_caps(&self, caps: &[(String, Vec<u8>)]) -> Result<(), &'static str> {
            for (name, bytes) in caps {
                if name == "counter" && bytes.len() == 8 {
                    *self.state.lock().unwrap() =
                        i64::from_le_bytes(bytes.as_slice().try_into().unwrap());
                }
            }
            Ok(())
        }
    }

    let make_cfg = |state: Arc<Mutex<i64>>| {
        let mut router = CapRouter::new();
        router.route_handle(
            temen_ir::cap_id::GUEST_IMPL_BASE,
            77,
            Arc::new(CounterCap { state }),
        );
        RunConfig {
            caps: Arc::new(router),
            initial_grants: vec![InitialGrant {
                name: "counter".to_string(),
                kind: GrantKind::Host {
                    type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                    inner_handle: 77,
                },
            }],
            ..RunConfig::default()
        }
    };

    // 1. Coarse DomainSession: init -> mem=10, tick 1 -> counter=1, mem=11, tick 2 -> counter=2, mem=13.
    let eng = compile_bytecode(&module).expect("compile");
    let state1 = Arc::new(Mutex::new(0i64));
    let mut ds = DomainSession::new(eng.clone(), make_cfg(Arc::clone(&state1))).expect("ds");
    assert_eq!(ds.call_func(0, &[]).exit, ContextExit::Returned(vec![10]));
    assert_eq!(ds.call_func(1, &[]).exit, ContextExit::Returned(vec![11]));
    assert_eq!(ds.call_func(1, &[]).exit, ContextExit::Returned(vec![13]));
    let v61_from_coarse = ds.freeze_idle().expect("freeze_idle");

    // 2. Attach in DapServer with custom RunConfigHook (exact browser reactor pattern!).
    let dap_state = Arc::new(Mutex::new(0i64));
    let hook_state = Arc::clone(&dap_state);
    let mut srv = DapServer::new();
    srv.set_config_hook(Arc::new(move |_m, cfg| {
        let mut router = CapRouter::new();
        router.with_fallback(Arc::clone(&cfg.caps));
        router.route_handle(
            temen_ir::cap_id::GUEST_IMPL_BASE,
            77,
            Arc::new(CounterCap {
                state: Arc::clone(&hook_state),
            }),
        );
        cfg.caps = Arc::new(router);
        cfg.initial_grants.push(InitialGrant {
            name: "counter".to_string(),
            kind: GrantKind::Host {
                type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                inner_handle: 77,
            },
        });
        let s_cap = Arc::clone(&hook_state);
        let s_res = Arc::clone(&hook_state);
        Ok(vec![ExtraCapState {
            capture: Box::new(move || s_cap.lock().unwrap().to_le_bytes().to_vec()),
            restore: Box::new(move |b| {
                if b.len() == 8 {
                    *s_res.lock().unwrap() = i64::from_le_bytes(b.try_into().unwrap());
                }
            }),
        }])
    }));
    srv.stage_module(bin);
    srv.stage_artifact(v61_from_coarse);
    let _ = srv.handle(&req(1, "initialize", Json::obj(vec![])));
    let attach = srv.handle(&req(
        2,
        "attach",
        Json::obj(vec![
            ("functionName", Json::s("tick")),
            ("stopOnEntry", Json::Bool(true)),
        ]),
    ));
    assert_eq!(
        find_resp(&attach, "attach")
            .get("success")
            .and_then(|v| v.as_bool()),
        Some(true)
    );
    let _ = srv.handle(&req(3, "configurationDone", Json::obj(vec![])));
    // Host cap state was restored from v61!
    assert_eq!(*dap_state.lock().unwrap(), 2);

    // Step across op 0 (`h = i32.const 0`) and op 1 (`call.sym "counter"`): counter becomes 3,
    // then stepBack rewinds op 1 -> counter returns to 2!
    let _ = srv.handle(&req(4, "stepIn", Json::obj(vec![])));
    assert_eq!(*dap_state.lock().unwrap(), 2);
    let _ = srv.handle(&req(5, "stepIn", Json::obj(vec![])));
    assert_eq!(*dap_state.lock().unwrap(), 3);
    let _ = srv.handle(&req(6, "stepBack", Json::obj(vec![])));
    assert_eq!(*dap_state.lock().unwrap(), 2);

    // Step forward across `call.sym` again (mid-tick: counter=3), then "Resume fast" via idle freeze!
    let _ = srv.handle(&req(7, "stepIn", Json::obj(vec![])));
    assert_eq!(*dap_state.lock().unwrap(), 3);
    let v61_resume = srv
        .freeze_artifact_bytes(true)
        .expect("idle freeze finishes tick");

    // 3. Thaw back into DomainSession (tick 3 finished in DAP -> mem=16, counter=3; tick 4 -> counter=4, mem=20!).
    let state2 = Arc::new(Mutex::new(0i64));
    let art = temen_snapshot::runtime::decode_runtime_artifact(&v61_resume).expect("decode");
    let mut ds2 =
        DomainSession::from_artifact(eng, &art, make_cfg(Arc::clone(&state2))).expect("thaw");
    assert_eq!(*state2.lock().unwrap(), 3);
    assert_eq!(ds2.call_func(1, &[]).exit, ContextExit::Returned(vec![20]));
    assert_eq!(*state2.lock().unwrap(), 4);
}
