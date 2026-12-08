//! #1122 route (a), #2528 — a [`temen_run::CoopSession`] tells its embedder of a host-answered call
//! ([`SessionStep::CapPark`]): a declared host capability parks its caller, the embedder answers
//! through [`temen_run::CoopSession::answer_cap`] (or [`temen_runtime::DeclaredCapHub`]), and the
//! session pumps on. On both executors (#1414 5b): the pump, and executor 2 with
//! [`RunConfig::parallel`].

use std::sync::Arc;
use temen_run::{instantiate, HostCap, Outcome, RunConfig, SessionStep, Value};
use temen_runtime::DeclaredCapHub;
use temen_text::parse_module;

/// `_start` resolves the capability named `ask` and calls its op 1 with 5: the answer is its result.
const ASKS: &str = "\
memory 16
data 16384 \"ask\"
func 0 () -> (i32) {
block 0 () {
  vp = i64.const 16384
  vl = i64.const 3
  vh = self.resolve vp vl
  vfive = i64.const 5
  vr = call.cap 268435456 1 (i64) -> (i64) vh (vfive)
  vc = i32.wrap_i64 vr
  return vc
  }
}
export 0 func \"_start\" 0
";

/// Run `f` on its own thread, for at most 30 s: a session that waits for good fails, never hangs.
fn bounded<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    rx.recv_timeout(std::time::Duration::from_secs(30))
        .expect("the session neither paused nor ended")
}

#[test]
fn a_session_tells_of_a_host_answered_call_and_pumps_on_once_it_is_answered() {
    for parallel in [false, true] {
        bounded(move || session_asks(parallel));
    }
}

fn session_asks(parallel: bool) {
    let inst = instantiate(parse_module(ASKS).expect("parse")).expect("instantiate");
    let hub = DeclaredCapHub::new();
    let config = RunConfig {
        parallel,
        ..RunConfig::default()
    };
    let mut session = inst
        .open_coop_session(
            &config,
            &[("ask", HostCap::declared_cap(Arc::clone(&hub), "ask", 1))],
        )
        .expect("open the session");
    let id = match session.pump().expect("pump") {
        SessionStep::CapPark { id } => id,
        other => panic!("parallel {parallel}: the call waits for its embedder, not {other:?}"),
    };
    let req = hub.get(id).expect("the hub recorded the parked call");
    assert_eq!(
        (req.id, req.op, req.args.as_slice()),
        (id, 1, &[5i64][..]),
        "parallel {parallel}"
    );
    assert!(
        session.answer_cap(id, req.args[0] + 100),
        "parallel {parallel}"
    );
    match session.pump().expect("pump") {
        SessionStep::Done(outcome) => assert_eq!(
            outcome,
            Outcome::Returned(vec![Value::I32(105)]),
            "parallel {parallel}"
        ),
        other => panic!("parallel {parallel}: the answered run ends, not {other:?}"),
    }
}
