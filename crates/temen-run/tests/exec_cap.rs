//! EXEC.md / `#2962` acceptance — the `exec` capability end to end on the Universal B grouped
//! interface (`run`, `read_out`, `read_err`, `status`, `close` bound by op name) paired with the
//! `<slot>.msg` `SharedRegion`: a guest maps `<slot>.msg`, runs `echo hi`, drains the captured
//! stdout, and reports `{bytes, status}` — identically across backends, and **byte-identical**
//! between `host_exec(["echo"])`, `scripted_exec`, and `domain_exec` (the guest cannot tell which
//! served it). Un-granted, resolve stays negative and the guest's fallback runs; an allowlist
//! miss is a refused op (negative return), never a trap.

use std::sync::Arc;
use temen_run::exec::{domain_exec, host_exec, scripted_exec, DomainProgram, ScriptedEntry};
use temen_run::{
    instantiate, instantiate_with_imports, Backend, HostCap, Imports, Limits, Outcome, RunConfig,
};
use temen_text::parse_module;

/// Consumer module: imports grouped interface `slot_name` (bound by op name), resolves
/// `<slot_name>.msg`, maps the 64 KiB message region at `131072`, copies `"echo\0hi"` into
/// region offset 0, calls `run(0, 7, 0)`, reads stdout into region offset 64, echoes it to `out`,
/// and exits with `status * 100 + nread` (3 iff `hi\n` + exit 0).
fn exec_consumer(slot_name: &str) -> String {
    let msg_name = format!("{slot_name}.msg");
    let msg_len = msg_name.len();
    format!(
        "\
memory 18
data 16384 \"{msg_name}\"
data 16416 \"echo\"
data 16421 \"hi\"
type 0 func (i64, i64, i64) -> (i64)
type 1 func (i64) -> (i64)
type 2 interface {{ run: 0, read_out: 0, read_err: 0, status: 1, close: 1 }}
import 0 interface \"{slot_name}\" 2
import 1 \"out\" (i64, i64) -> (i64)
import 2 \"exit\" (i32) -> ()
func 0 () -> () {{
block 0 () {{
  vmp = i64.const 16384
  vml = i64.const {msg_len}
  vmsg = self.resolve vmp vml
  vbase = i64.const 131072
  vz = i64.const 0
  vrlen = i64.const 65536
  vprot = i32.const 3
  vmr = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vmsg (vbase, vz, vrlen, vprot)
  vsrc = i64.const 16416
  val = i64.const 7
  mem.copy vbase vsrc val
  vjob = call.import 0.run (vz, val, vz)
  voff = i64.const 64
  vcap = i64.const 16
  vn = call.import 0.read_out (vjob, voff, vcap)
  vs = call.import 0.status (vjob)
  vc = call.import 0.close (vjob)
  vout = i64.add vbase voff
  vw = call.import 1 (vout, vn)
  vhund = i64.const 100
  vmul = i64.mul vs vhund
  vsum = i64.add vmul vn
  vcode = i32.wrap_i64 vsum
  call.import 2 (vcode)
  unreachable
  }}
}}
export 0 func \"_start\" 0
"
    )
}

fn registry_with(slot: &str, cap: HostCap) -> Imports {
    Imports::new()
        .provide(slot, cap)
        .provide("out", HostCap::stdout())
        .provide("exit", HostCap::exit())
}

fn echo_table() -> Vec<ScriptedEntry> {
    vec![ScriptedEntry {
        argv_prefix: vec!["echo".into(), "hi".into()],
        stdout: b"hi\n".to_vec(),
        stderr: Vec::new(),
        exit: 0,
    }]
}

/// The scripted backend: deterministic, no processes — what differential tests and browser
/// embedders grant. `echo hi` → `hi\n` + exit 0, on every backend.
#[test]
fn scripted_exec_runs_echo_identically_on_all_three_backends() {
    let m = parse_module(&exec_consumer("exec")).expect("parse");
    let inst = instantiate_with_imports(m, registry_with("exec", scripted_exec(echo_table())))
        .expect("inst");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let r = inst
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(r.stdout, b"hi\n", "{backend:?}: the captured output");
        assert_eq!(r.outcome, Outcome::Exited(3), "{backend:?}: status*100 + n");
    }
}

/// Companion region name follows `<slot>.msg` (not hardcoded `"exec.msg"`): granting under
/// `"exec.alt"` automatically mints and grants `"exec.alt.msg"`.
#[test]
fn custom_slot_name_mints_matching_slot_msg_region() {
    let m = parse_module(&exec_consumer("exec.alt")).expect("parse");
    let inst = instantiate_with_imports(m, registry_with("exec.alt", scripted_exec(echo_table())))
        .expect("inst");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let r = inst
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(
            r.stdout, b"hi\n",
            "{backend:?}: custom slot captured output"
        );
        assert_eq!(r.outcome, Outcome::Exited(3), "{backend:?}: status*100 + n");
    }
}

/// The real backend, attenuated to `["echo"]`: **byte-identical** to the scripted run — the
/// guest cannot tell a host process from a table entry. Unix-only (Windows has no `echo`
/// executable; the protocol itself is covered everywhere by the scripted test).
#[cfg(unix)]
#[test]
fn host_exec_matches_scripted_byte_for_byte() {
    let m = parse_module(&exec_consumer("exec")).expect("parse");
    let inst =
        instantiate_with_imports(m, registry_with("exec", host_exec(&["echo"]))).expect("inst");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let r = inst
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(r.stdout, b"hi\n", "{backend:?}: a real echo's output");
        assert_eq!(
            r.outcome,
            Outcome::Exited(3),
            "{backend:?}: real exit 0, 3 bytes"
        );
    }
}

/// The domain program registered under `"echo"`: a fresh temen domain that writes `hi\n` to its
/// own stdout and returns — no OS process anywhere. Its captured output becomes the job's.
const ECHO_DOMAIN: &str = "\
memory 16
data 16384 \"hi\\n\"
import 0 \"write\" (i64, i64) -> (i64)
func 0 () -> () {
block 0 () {
  vp = i64.const 16384
  vl = i64.const 3
  vw = call.import 0 (vp, vl)
  return
  }
}
export 0 func \"_start\" 0
";

fn echo_domain_registry() -> Vec<DomainProgram> {
    let m = parse_module(ECHO_DOMAIN).expect("parse echo domain");
    vec![DomainProgram {
        name: "echo".into(),
        instance: Arc::new(instantiate(m).expect("instantiate echo domain")),
        limits: Limits::default(),
    }]
}

/// The **child-domain** backend (EXEC.md's third row), against the *same consumer*: `run` spawns
/// a fresh temen domain whose captured stdout becomes the job's output — **byte-identical** to the
/// scripted table and the real `echo`, on every backend.
#[test]
fn domain_exec_matches_scripted_byte_for_byte() {
    let m = parse_module(&exec_consumer("exec")).expect("parse");
    let inst = instantiate_with_imports(
        m,
        registry_with("exec", domain_exec(echo_domain_registry())),
    )
    .expect("inst");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let r = inst
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(
            r.stdout, b"hi\n",
            "{backend:?}: the domain's captured output"
        );
        assert_eq!(
            r.outcome,
            Outcome::Exited(3),
            "{backend:?}: exit 0, 3 bytes"
        );
    }
}

/// The wire `stdin` seeds the child domain's `Stream{In}`: a cat-like domain program reads its
/// stdin and echoes it to its stdout, which the consumer drains and re-emits — `yo` in, `yo`
/// out, through two domains.
const CAT_DOMAIN: &str = "\
memory 16
import 0 \"read\" (i64, i64) -> (i64)
import 1 \"write\" (i64, i64) -> (i64)
func 0 () -> () {
block 0 () {
  vp = i64.const 16448
  vc = i64.const 32
  vn = call.import 0 (vp, vc)
  vw = call.import 1 (vp, vn)
  return
  }
}
export 0 func \"_start\" 0
";

/// Consumer for the cat test: packs `"catyo"` (argv `"cat"` len 3 immediately followed by stdin
/// `"yo"` len 2) at offset 0 of `"exec.msg"`, runs `cat`, reads output into offset 64, and emits
/// it to `out`; exits `status * 100 + n`.
const CAT_CONSUMER: &str = "\
memory 18
data 16384 \"exec.msg\"
data 16416 \"catyo\"
type 0 func (i64, i64, i64) -> (i64)
type 1 func (i64) -> (i64)
type 2 interface { run: 0, read_out: 0, status: 1 }
import 0 interface \"exec\" 2
import 1 \"out\" (i64, i64) -> (i64)
import 2 \"exit\" (i32) -> ()
func 0 () -> () {
block 0 () {
  vmp = i64.const 16384
  vml = i64.const 8
  vmsg = self.resolve vmp vml
  vbase = i64.const 131072
  vz = i64.const 0
  vrlen = i64.const 65536
  vprot = i32.const 3
  vmr = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vmsg (vbase, vz, vrlen, vprot)
  vsrc = i64.const 16416
  vtot = i64.const 5
  mem.copy vbase vsrc vtot
  val = i64.const 3
  vsl = i64.const 2
  vjob = call.import 0.run (vz, val, vsl)
  voff = i64.const 64
  vcap = i64.const 16
  vn = call.import 0.read_out (vjob, voff, vcap)
  vs = call.import 0.status (vjob)
  vout = i64.add vbase voff
  vw = call.import 1 (vout, vn)
  vhund = i64.const 100
  vmul = i64.mul vs vhund
  vsum = i64.add vmul vn
  vcode = i32.wrap_i64 vsum
  call.import 2 (vcode)
  unreachable
  }
}
export 0 func \"_start\" 0
";

#[test]
fn stdin_flows_into_the_child_domain() {
    let cat = parse_module(CAT_DOMAIN).expect("parse cat domain");
    let programs = vec![DomainProgram {
        name: "cat".into(),
        instance: Arc::new(instantiate(cat).expect("instantiate cat domain")),
        limits: Limits::default(),
    }];
    let m = parse_module(CAT_CONSUMER).expect("parse");
    let inst =
        instantiate_with_imports(m, registry_with("exec", domain_exec(programs))).expect("inst");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let r = inst
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(
            r.stdout, b"yo",
            "{backend:?}: stdin round-tripped the domain"
        );
        assert_eq!(
            r.outcome,
            Outcome::Exited(2),
            "{backend:?}: exit 0, 2 bytes"
        );
    }
}

/// A child domain that **traps** is a failed `run` — a probeable negative return, never a trap
/// in the caller and never an invented exit code (v1, per EXEC.md).
#[test]
fn a_trapping_domain_program_is_a_failed_run_not_a_trap() {
    let boom = parse_module(
        "memory 16\n\
         func 0 () -> () {\n\
         block 0 () {\n\
           unreachable\n\
           }\n\
         }\n\
         export 0 func \"_start\" 0\n",
    )
    .expect("parse boom");
    let programs = vec![DomainProgram {
        name: "boom".into(),
        instance: Arc::new(instantiate(boom).expect("instantiate boom")),
        limits: Limits::default(),
    }];
    let m = parse_module(
        "memory 18\n\
         data 16384 \"exec.msg\"\n\
         data 16416 \"boom\"\n\
         type 0 func (i64, i64, i64) -> (i64)\n\
         type 1 interface { run: 0 }\n\
         import 0 interface \"exec\" 1\n\
         import 1 \"exit\" (i32) -> ()\n\
         func 0 () -> () {\n\
         block 0 () {\n\
           vmp = i64.const 16384\n\
           vml = i64.const 8\n\
           vmsg = self.resolve vmp vml\n\
           vbase = i64.const 131072\n\
           vz = i64.const 0\n\
           vrlen = i64.const 65536\n\
           vprot = i32.const 3\n\
           vmr = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vmsg (vbase, vz, vrlen, vprot)\n\
           vsrc = i64.const 16416\n\
           val = i64.const 4\n\
           mem.copy vbase vsrc val\n\
           vjob = call.import 0.run (vz, val, vz)\n\
           vfailed = i64.lt_s vjob vz\n\
           call.import 1 (vfailed)\n\
           unreachable\n\
           }\n\
         }\n\
         export 0 func \"_start\" 0\n",
    )
    .expect("parse");
    let inst = instantiate_with_imports(
        m,
        Imports::new()
            .provide("exec", domain_exec(programs))
            .provide("exit", HostCap::exit()),
    )
    .expect("inst");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let r = inst
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(
            r.outcome,
            Outcome::Exited(1),
            "{backend:?}: the child's trap surfaced as a probeable negative"
        );
    }
}

/// Un-granted, `self.resolve("exec")` stays negative and the guest's fallback runs (EXEC.md:
/// a subprocess is pure authority; without a grant the honest behavior is an error, not
/// emulation). The guest exits 42 iff the resolve came back negative.
#[test]
fn ungranted_exec_resolves_negative_and_the_fallback_runs() {
    let m = parse_module(
        "memory 16\n\
         data 16384 \"exec\"\n\
         type 0 func (i64, i64, i64) -> (i64)\n\
         type 1 interface { run: 0 }\n\
         import 0 interface \"exec\" 1 rebindable\n\
         import 1 \"exit\" (i32) -> ()\n\
         func 0 () -> () {\n\
         block 0 () {\n\
           vp = i64.const 16384\n\
           vl = i64.const 4\n\
           vh = self.resolve vp vl\n\
           vz = i32.const 0\n\
           vneg = i32.lt_s vh vz\n\
           vft = i32.const 42\n\
           vcode = i32.mul vneg vft\n\
           call.import 1 (vcode)\n\
           unreachable\n\
           }\n\
         }\n\
         export 0 func \"_start\" 0\n",
    )
    .expect("parse");
    let inst = instantiate_with_imports(
        m,
        Imports::new()
            .provide(
                "exec",
                HostCap::template(temen_ir::cap_id::GUEST_IMPL_BASE, 0),
            )
            .provide("exit", HostCap::exit()),
    )
    .expect("inst");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let r = inst
            .run_with_caps(backend, &RunConfig::default(), &[]) // no "exec" grant
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(
            r.outcome,
            Outcome::Exited(42),
            "{backend:?}: negative resolve → the fallback path"
        );
    }
}

/// A program outside the allowlist is a **refused op** (negative return the guest can probe),
/// never a trap: `cat` against `host_exec(["echo"])` — and identically against a scripted
/// table with no `cat` entry, so the refusal shape does not reveal the backend either.
#[test]
fn a_program_outside_the_allowlist_is_refused_not_trapped() {
    let m = parse_module(
        "memory 18\n\
         data 16384 \"exec.msg\"\n\
         data 16416 \"cat\"\n\
         data 16420 \"hi\"\n\
         type 0 func (i64, i64, i64) -> (i64)\n\
         type 1 interface { run: 0 }\n\
         import 0 interface \"exec\" 1 rebindable\n\
         import 1 \"exit\" (i32) -> ()\n\
         func 0 () -> () {\n\
         block 0 () {\n\
           vep = i64.const 16384\n\
           vel = i64.const 4\n\
           vh = self.resolve vep vel\n\
           va = import.attach 0 vh\n\
           vml = i64.const 8\n\
           vmsg = self.resolve vep vml\n\
           vbase = i64.const 131072\n\
           vz = i64.const 0\n\
           vrlen = i64.const 65536\n\
           vprot = i32.const 3\n\
           vmr = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vmsg (vbase, vz, vrlen, vprot)\n\
           vsrc = i64.const 16416\n\
           val = i64.const 6\n\
           mem.copy vbase vsrc val\n\
           vjob = call.import 0.run (vz, val, vz)\n\
           vrefused = i64.lt_s vjob vz\n\
           call.import 1 (vrefused)\n\
           unreachable\n\
           }\n\
         }\n\
         export 0 func \"_start\" 0\n",
    )
    .expect("parse");
    let inst = instantiate_with_imports(
        m,
        Imports::new()
            .provide(
                "exec",
                HostCap::template(temen_ir::cap_id::GUEST_IMPL_BASE, 0),
            )
            .provide("exit", HostCap::exit()),
    )
    .expect("inst");
    for (name, cap) in [
        ("host_exec", host_exec(&["echo"])),
        ("scripted_exec", scripted_exec(echo_table())),
    ] {
        for backend in [Backend::Bytecode, Backend::Jit] {
            let r = inst
                .run_with_caps(backend, &RunConfig::default(), &[("exec", cap.clone())])
                .unwrap_or_else(|e| panic!("{name}/{backend:?}: {e}"));
            assert_eq!(
                r.outcome,
                Outcome::Exited(1),
                "{name}/{backend:?}: the miss is a probeable negative, not a trap"
            );
        }
    }
}
