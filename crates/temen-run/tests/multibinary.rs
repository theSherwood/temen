//! W4 (NIM.md §3c) mechanism proof — a multi-*binary* compiler-driver shape on temen, decoupled
//! from the real nimony toolchain. nimony's `nifmake` spawns `nifler → nimony → hexer → lengc` as
//! subprocesses, each consuming the previous phase's output file. This test proves that
//! orchestration runs on temen today over an **existing seam** — the `exec` capability's
//! `domain_exec` backend (EXEC.md, `#2962` grouped interface + `<slot>.msg`) — with **no new host
//! op**: a driver module imports `"exec"`, maps `"exec.msg"`, runs phase `p1` with a seed input,
//! drains its captured output, and feeds that output as the **input** of phase `p2`, then emits
//! `p2`'s result. Both phases and the driver are pure Temen modules; each phase runs as an isolated
//! child domain (own window, powerbox, fuel), exactly as a spawned process would.
//!
//! The composition is content- and order-sensitive so it proves data *flowed*, not just that two
//! children ran: `p1` **doubles** its input, `p2` **echoes then appends `!`**. Seed `a` →
//! `p1` → `aa` → `p2` → `aa!`.

use std::sync::Arc;
use temen_run::exec::{domain_exec, domain_exec_with_fs, DomainProgram};
use temen_run::{
    instantiate, instantiate_with_imports, Backend, HostCap, Imports, Limits, Outcome, RunConfig,
};
use temen_text::parse_module;

/// Phase `p1` — a child domain that **doubles** its stdin: read up to 32 bytes into 16448, then
/// write them back twice.
const P1_DOUBLE: &str = "\
memory 16
import 0 \"read\" (i64, i64) -> (i64)
import 1 \"write\" (i64, i64) -> (i64)
func 0 () -> () {
block 0 () {
  vp = i64.const 16448
  vc = i64.const 32
  vn = call.import 0 (vp, vc)
  vw1 = call.import 1 (vp, vn)
  vw2 = call.import 1 (vp, vn)
  return
  }
}
export 0 func \"_start\" 0
";

/// Phase `p2` — echo stdin, then append a fixed `!` from the phase's own data. `aa` → `aa!`.
const P2_ECHO_BANG: &str = "\
memory 16
data 16384 \"!\"
import 0 \"read\" (i64, i64) -> (i64)
import 1 \"write\" (i64, i64) -> (i64)
func 0 () -> () {
block 0 () {
  vp = i64.const 16448
  vc = i64.const 32
  vn = call.import 0 (vp, vc)
  vw1 = call.import 1 (vp, vn)
  vbp = i64.const 16384
  vbl = i64.const 1
  vw2 = call.import 1 (vbp, vbl)
  return
  }
}
export 0 func \"_start\" 0
";

/// The driver — the `nifmake` analog. Maps `"exec.msg"` at `131072`:
/// - packs `"p1a"` at offset 0 (argv `"p1"` len 2, stdin `"a"` len 1), runs `p1`
/// - reads `p1`'s output directly into offset 66 (immediately after `"p2"` at offset 64!)
/// - runs `p2` at offset 64 (argv `"p2"` len 2, stdin `p1`'s output at offset 66)
/// - reads `p2`'s output into offset 128, emits it and exits with its length.
const DRIVER: &str = "\
memory 18
data 16384 \"exec.msg\"
data 16416 \"p1a\"
data 16424 \"p2\"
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
  vs1 = i64.const 16416
  vl3 = i64.const 3
  mem.copy vbase vs1 vl3
  vl2 = i64.const 2
  vl1 = i64.const 1
  vjob1 = call.import 0.run (vz, vl2, vl1)
  vo64 = i64.const 64
  vd64 = i64.add vbase vo64
  vs2 = i64.const 16424
  mem.copy vd64 vs2 vl2
  vo66 = i64.const 66
  vcap = i64.const 16
  vn1 = call.import 0.read_out (vjob1, vo66, vcap)
  vjob2 = call.import 0.run (vo64, vl2, vn1)
  vo128 = i64.const 128
  vn2 = call.import 0.read_out (vjob2, vo128, vcap)
  vout = i64.add vbase vo128
  vw = call.import 1 (vout, vn2)
  vcode = i32.wrap_i64 vn2
  call.import 2 (vcode)
  unreachable
  }
}
export 0 func \"_start\" 0
";

fn registry_with(exec_cap: HostCap) -> Imports {
    Imports::new()
        .provide("exec", exec_cap)
        .provide("out", HostCap::stdout())
        .provide("exit", HostCap::exit())
}

fn phases() -> Vec<DomainProgram> {
    let p1 = parse_module(P1_DOUBLE).expect("parse p1");
    let p2 = parse_module(P2_ECHO_BANG).expect("parse p2");
    vec![
        DomainProgram {
            name: "p1".into(),
            instance: Arc::new(instantiate(p1).expect("instantiate p1")),
            limits: Limits::default(),
        },
        DomainProgram {
            name: "p2".into(),
            instance: Arc::new(instantiate(p2).expect("instantiate p2")),
            limits: Limits::default(),
        },
    ]
}

#[test]
fn driver_chains_two_phases_passing_output_to_input() {
    let m = parse_module(DRIVER).expect("parse driver");
    let inst =
        instantiate_with_imports(m, registry_with(domain_exec(phases()))).expect("instantiate");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let r = inst
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(
            r.stdout, b"aa!",
            "{backend:?}: p2 consumed p1's doubled output (a -> aa -> aa!)"
        );
        assert_eq!(
            r.outcome,
            Outcome::Exited(3),
            "{backend:?}: 1 -> 2 -> 3 bytes witnesses the phase hand-off"
        );
    }
}

// ---------------------------------------------------------------------------
// The full nifmake shape: four phases, run-and-check-exit, abort on failure.
// ---------------------------------------------------------------------------

/// A stand-in phase: echo stdin, then append `letter` (its own 1-byte data). Exit 0.
fn appender(letter: &str) -> String {
    format!(
        "\
memory 16
data 16384 \"{letter}\"
import 0 \"read\" (i64, i64) -> (i64)
import 1 \"write\" (i64, i64) -> (i64)
func 0 () -> () {{
block 0 () {{
  vp = i64.const 16448
  vc = i64.const 32
  vn = call.import 0 (vp, vc)
  vw1 = call.import 1 (vp, vn)
  vbp = i64.const 16384
  vbl = i64.const 1
  vw2 = call.import 1 (vbp, vbl)
  return
  }}
}}
export 0 func \"_start\" 0
"
    )
}

/// A phase that **fails**: its entry returns 7, so the child domain exits 7.
const P3_FAIL: &str = "\
memory 16
func 0 () -> (i64) {
block 0 () {
  vcode = i64.const 7
  return vcode
  }
}
export 0 func \"_start\" 0
";

/// Four-phase driver with abort-on-failure using grouped `"exec"` + `"exec.msg"` mapped at `131072`.
/// Region slots (64 B each):
/// - slot 0 (off 0):   `"p1"` + `"a"`
/// - slot 1 (off 64):  `"p2"` + p1's stdout at off 66
/// - slot 2 (off 128): `"p3"` + p2's stdout at off 130
/// - slot 3 (off 192): `"p4"` + p3's stdout at off 194
/// - slot 4 (off 256): p4's final stdout
const DRIVER4: &str = "\
memory 18
data 16384 \"exec.msg\"
data 16416 \"p1a\"
data 16420 \"p2\"
data 16424 \"p3\"
data 16428 \"p4\"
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
  vs0 = i64.const 16416
  vl3 = i64.const 3
  mem.copy vbase vs0 vl3
  vl2 = i64.const 2
  vl1 = i64.const 1
  vj0 = call.import 0.run (vz, vl2, vl1)
  vo64 = i64.const 64
  vd64 = i64.add vbase vo64
  vsp2 = i64.const 16420
  mem.copy vd64 vsp2 vl2
  vo66 = i64.const 66
  vc0 = i64.const 32
  vn0 = call.import 0.read_out (vj0, vo66, vc0)
  vst0 = call.import 0.status (vj0)
  vst0w = i32.wrap_i64 vst0
  br_if vst0w 5(vst0) 1(vn0)
}
block 1 (q1: i64) {
  vbase1 = i64.const 131072
  vo64_1 = i64.const 64
  vl2_1 = i64.const 2
  vj1 = call.import 0.run (vo64_1, vl2_1, q1)
  vo128 = i64.const 128
  vd128 = i64.add vbase1 vo128
  vsp3 = i64.const 16424
  mem.copy vd128 vsp3 vl2_1
  vo130 = i64.const 130
  vc1 = i64.const 32
  vn1 = call.import 0.read_out (vj1, vo130, vc1)
  vst1 = call.import 0.status (vj1)
  vst1w = i32.wrap_i64 vst1
  br_if vst1w 5(vst1) 2(vn1)
}
block 2 (q2: i64) {
  vbase2 = i64.const 131072
  vo128_2 = i64.const 128
  vl2_2 = i64.const 2
  vj2 = call.import 0.run (vo128_2, vl2_2, q2)
  vo192 = i64.const 192
  vd192 = i64.add vbase2 vo192
  vsp4 = i64.const 16428
  mem.copy vd192 vsp4 vl2_2
  vo194 = i64.const 194
  vc2 = i64.const 32
  vn2 = call.import 0.read_out (vj2, vo194, vc2)
  vst2 = call.import 0.status (vj2)
  vst2w = i32.wrap_i64 vst2
  br_if vst2w 5(vst2) 3(vn2)
}
block 3 (q3: i64) {
  vo192_3 = i64.const 192
  vl2_3 = i64.const 2
  vj3 = call.import 0.run (vo192_3, vl2_3, q3)
  vo256 = i64.const 256
  vc3 = i64.const 32
  vn3 = call.import 0.read_out (vj3, vo256, vc3)
  vst3 = call.import 0.status (vj3)
  vst3w = i32.wrap_i64 vst3
  br_if vst3w 5(vst3) 4(vn3)
}
block 4 (q4: i64) {
  vout4 = i64.const 131328
  vw4 = call.import 1 (vout4, q4)
  vz4 = i32.const 0
  call.import 2 (vz4)
  unreachable
}
block 5 (code: i64) {
  vcw = i32.wrap_i64 code
  call.import 2 (vcw)
  unreachable
}
}
export 0 func \"_start\" 0
";

/// Registry of four appender phases `p1..p4` (letters b,c,d,e).
fn phases4(fail_at_p3: bool) -> Vec<DomainProgram> {
    let mk = |name: &str, src: String| DomainProgram {
        name: name.into(),
        instance: Arc::new(
            instantiate(parse_module(&src).expect("parse phase")).expect("instantiate phase"),
        ),
        limits: Limits::default(),
    };
    let p3 = if fail_at_p3 {
        P3_FAIL.to_string()
    } else {
        appender("d")
    };
    vec![
        mk("p1", appender("b")),
        mk("p2", appender("c")),
        mk("p3", p3),
        mk("p4", appender("e")),
    ]
}

#[test]
fn four_phase_pipeline_composes_when_every_phase_succeeds() {
    let m = parse_module(DRIVER4).expect("parse driver4");
    let inst =
        instantiate_with_imports(m, registry_with(domain_exec(phases4(false)))).expect("inst");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let r = inst
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(
            r.stdout, b"abcde",
            "{backend:?}: 4-deep hand-off a -> ab -> abc -> abcd -> abcde"
        );
        assert_eq!(r.outcome, Outcome::Exited(0), "{backend:?}: all phases ok");
    }
}

#[test]
fn pipeline_aborts_with_the_failed_phase_status_and_skips_later_phases() {
    let m = parse_module(DRIVER4).expect("parse driver4");
    let inst =
        instantiate_with_imports(m, registry_with(domain_exec(phases4(true)))).expect("inst");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let r = inst
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(
            r.stdout, b"",
            "{backend:?}: aborted before the success emit — p4 never ran"
        );
        assert_eq!(
            r.outcome,
            Outcome::Exited(7),
            "{backend:?}: driver exits with the failed phase's status (p3 -> 7)"
        );
    }
}

// ---------------------------------------------------------------------------
// W4 step (iii): a *real* compiled program as an isolated exec child.
// ---------------------------------------------------------------------------

const SUM_1_TO_10_LENG: &str = "\
(stmts
 (proc :main.0. . (i +64) .
  (stmts .
   (var :s.0 . (i +64) 0)
   (var :i.0 . (i +64) 1)
   (while (lt i.0 11)
    (stmts .
     (asgn s.0 (add (i +64) s.0 i.0))
     (asgn i.0 (add (i +64) i.0 1))))
   (ret s.0))))";

const DRIVER_REAL: &str = "\
memory 18
data 16384 \"exec.msg\"
data 16416 \"compute\"
type 0 func (i64, i64, i64) -> (i64)
type 1 func (i64) -> (i64)
type 2 interface { run: 0, status: 1 }
import 0 interface \"exec\" 2
import 1 \"exit\" (i32) -> ()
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
  vname = i64.const 16416
  vnamelen = i64.const 7
  mem.copy vbase vname vnamelen
  vjob = call.import 0.run (vz, vnamelen, vz)
  vstatus = call.import 0.status (vjob)
  vcode = i32.wrap_i64 vstatus
  call.import 1 (vcode)
  unreachable
  }
}
export 0 func \"_start\" 0
";

fn compiled_compute_phase() -> DomainProgram {
    let module = temen_leng::translate(SUM_1_TO_10_LENG).expect("temen-leng compiles the program");
    temen_verify::verify_module(&module).expect("the compiled program verifies");
    DomainProgram {
        name: "compute".into(),
        instance: Arc::new(instantiate(module).expect("instantiate compute")),
        limits: Limits::default(),
    }
}

#[test]
fn driver_runs_a_real_temen_leng_compiled_program_as_an_exec_child() {
    let m = parse_module(DRIVER_REAL).expect("parse real driver");
    let inst = instantiate_with_imports(
        m,
        Imports::new()
            .provide("exec", domain_exec(vec![compiled_compute_phase()]))
            .provide("exit", HostCap::exit()),
    )
    .expect("instantiate driver");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let r = inst
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(
            r.outcome,
            Outcome::Exited(55),
            "{backend:?}: real compiled main() summed 1..10 in an isolated child; status reached the driver"
        );
    }
}

// ---------------------------------------------------------------------------
// W4, the faithful `nifmake` hand-off: phases pass an intermediate **file** through a shared memfs.
// ---------------------------------------------------------------------------

/// Phase `gen`: create `mid` (O_CREATE|O_WRITE) and write "OK" into it via Universal B `fs` + `fs.msg`.
const GEN_PHASE: &str = "\
memory 16
data 16384 \"fs.msg\"
data 16392 \"mid\"
data 16400 \"OK\"
type 0 func (i64, i64, i64) -> (i64)
type 1 func (i64) -> (i64)
type 2 interface { open: 0, write: 0, close: 1 }
import 0 interface \"fs\" 2
func 0 () -> (i64) {
block 0 () {
  vmp = i64.const 16384
  vml = i64.const 6
  vmsg = self.resolve vmp vml
  vz = i64.const 0
  vrlen = call.cap 4 2 () -> (i64) vmsg ()
  vprot = i32.const 3
  vrep = i32.const 1
  vbase = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vmsg (vz, vrlen, vprot, vrep)
  vpath = i64.const 16392
  vplen = i64.const 3
  mem.copy vbase vpath vplen
  vflags = i64.const 18
  vfd = call.import 0.open (vz, vplen, vflags)
  vbuf = i64.const 16400
  vblen = i64.const 2
  mem.copy vbase vbuf vblen
  vn = call.import 0.write (vfd, vz, vblen)
  vcl = call.import 0.close (vfd)
  return vz
  }
}
export 0 func \"_start\" 0
";

/// Phase `use`: open `mid` (O_READ), read it via `fs.msg`, echo it to stdout, exit with the count.
const USE_PHASE: &str = "\
memory 16
data 16384 \"fs.msg\"
data 16392 \"mid\"
type 0 func (i64, i64, i64) -> (i64)
type 1 func (i64) -> (i64)
type 2 interface { open: 0, read: 0, close: 1 }
import 0 interface \"fs\" 2
import 1 \"write\" (i64, i64) -> (i64)
func 0 () -> (i64) {
block 0 () {
  vmp = i64.const 16384
  vml = i64.const 6
  vmsg = self.resolve vmp vml
  vz = i64.const 0
  vrlen = call.cap 4 2 () -> (i64) vmsg ()
  vprot = i32.const 3
  vrep = i32.const 1
  vbase = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vmsg (vz, vrlen, vprot, vrep)
  vpath = i64.const 16392
  vplen = i64.const 3
  mem.copy vbase vpath vplen
  vflags = i64.const 1
  vfd = call.import 0.open (vz, vplen, vflags)
  vcap = i64.const 32
  vn = call.import 0.read (vfd, vz, vcap)
  vw = call.import 1 (vbase, vn)
  vcl = call.import 0.close (vfd)
  return vn
  }
}
export 0 func \"_start\" 0
";

/// The driver: run `gen` (writes `mid`), then `use` (reads `mid`), drain `use`'s output and emit it.
const DRIVER_FS: &str = "\
memory 18
data 16384 \"exec.msg\"
data 16416 \"gen\"
data 16420 \"use\"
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
  vgen = i64.const 16416
  v3 = i64.const 3
  mem.copy vbase vgen v3
  vjg = call.import 0.run (vz, v3, vz)
  vsg = call.import 0.status (vjg)
  vuse = i64.const 16420
  mem.copy vbase vuse v3
  vju = call.import 0.run (vz, v3, vz)
  vo64 = i64.const 64
  vcap = i64.const 32
  vnu = call.import 0.read_out (vju, vo64, vcap)
  vout = i64.add vbase vo64
  vw = call.import 1 (vout, vnu)
  vsu = call.import 0.status (vju)
  vcode = i32.wrap_i64 vsu
  call.import 2 (vcode)
  unreachable
  }
}
export 0 func \"_start\" 0
";

fn fs_phase(name: &str, src: &str) -> DomainProgram {
    DomainProgram {
        name: name.into(),
        instance: Arc::new(
            instantiate(parse_module(src).expect("parse fs phase")).expect("instantiate"),
        ),
        limits: Limits::default(),
    }
}

#[test]
fn driver_hands_off_a_file_between_phases_through_a_shared_memfs() {
    let m = parse_module(DRIVER_FS).expect("parse fs driver");
    for backend in [Backend::Bytecode, Backend::Jit] {
        // A fresh shared store per run: both phase children are granted one grant each from the same
        // handle, so `gen`'s write and `use`'s read hit the same filesystem.
        let handle = temen_run::fs::MemFsHandle::new(false);
        let child_fs = temen_run::fs::mem_fs_shared_cap(&handle);
        let phases = vec![fs_phase("gen", GEN_PHASE), fs_phase("use", USE_PHASE)];
        let inst = instantiate_with_imports(
            m.clone(),
            registry_with(domain_exec_with_fs(phases, child_fs)),
        )
        .expect("instantiate driver");
        let r = inst
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(
            r.stdout, b"OK",
            "{backend:?}: 'use' read the file 'gen' wrote to the shared memfs (file hand-off)"
        );
    }
}

/// Confinement probe: resolve `"fs"` and return whether it was granted (1) or not (0).
const PROBE_PHASE: &str = "\
memory 16
data 16384 \"fs\"
func 0 () -> (i32) {
block 0 () {
  vfp = i64.const 16384
  vfl = i64.const 2
  vfs = self.resolve vfp vfl
  vzero = i32.const 0
  vok = i32.ge_s vfs vzero
  return vok
  }
}
export 0 func \"_start\" 0
";

/// A driver that runs `probe` and exits with its status (1 = it got `fs`, 0 = it didn't).
const DRIVER_PROBE: &str = "\
memory 18
data 16384 \"exec.msg\"
data 16416 \"probe\"
type 0 func (i64, i64, i64) -> (i64)
type 1 func (i64) -> (i64)
type 2 interface { run: 0, status: 1 }
import 0 interface \"exec\" 2
import 1 \"exit\" (i32) -> ()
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
  vname = i64.const 16416
  vnamel = i64.const 5
  mem.copy vbase vname vnamel
  vj = call.import 0.run (vz, vnamel, vz)
  vs = call.import 0.status (vj)
  vcode = i32.wrap_i64 vs
  call.import 1 (vcode)
  unreachable
  }
}
export 0 func \"_start\" 0
";

#[test]
fn a_child_gets_fs_only_when_the_parent_grants_it() {
    let m = parse_module(DRIVER_PROBE).expect("parse probe driver");
    for backend in [Backend::Bytecode, Backend::Jit] {
        let handle = temen_run::fs::MemFsHandle::new(false);
        let inst_granted = instantiate_with_imports(
            m.clone(),
            Imports::new()
                .provide(
                    "exec",
                    domain_exec_with_fs(
                        vec![fs_phase("probe", PROBE_PHASE)],
                        temen_run::fs::mem_fs_shared_cap(&handle),
                    ),
                )
                .provide("exit", HostCap::exit()),
        )
        .expect("instantiate driver");
        let granted = inst_granted
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(
            granted.outcome,
            Outcome::Exited(1),
            "{backend:?}: an explicitly-granted child resolves fs"
        );

        let inst_default = instantiate_with_imports(
            m.clone(),
            Imports::new()
                .provide("exec", domain_exec(vec![fs_phase("probe", PROBE_PHASE)]))
                .provide("exit", HostCap::exit()),
        )
        .expect("instantiate driver");
        let default = inst_default
            .run(backend, &RunConfig::default())
            .unwrap_or_else(|e| panic!("{backend:?}: {e}"));
        assert_eq!(
            default.outcome,
            Outcome::Exited(0),
            "{backend:?}: a child under plain domain_exec has no fs (default confinement)"
        );
    }
}
