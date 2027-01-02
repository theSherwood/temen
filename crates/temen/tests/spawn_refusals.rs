//! #2864 — a refused spawn record (op 17) answers its cause's own code, the same on every interpreter
//! driver and the Cranelift JIT ([`SpawnRefusal`]), and charges nothing. So a spawner can say why its
//! child did not start: a program's language decides its imports, and a grant list that misses one
//! answers `-ENOENT`, not the `-EINVAL` every refusal used to share.
//!
//! #2338 — a spawn's args payload is the guest's to size, so admission checks its length before it
//! reads a byte of it, on every engine. A length past the args region refuses `-EINVAL`: 2^32 and up
//! included, which a read confined at a `u32` width used to truncate and then allocate whole,
//! aborting the host. A payload the region holds but the window does not faults as any window read
//! does. The module resolves first on every engine, so a forged module faults the same way beside a
//! bad payload.
//!
//! A refusal gives back what the spawn took: its budget's room, and the counts of the pipe ends it
//! granted, so a refused child leaves no phantom reader or writer behind.
//!
//! After an `-ENOENT`, `Module.unbound` names the import: it builds and binds the child as the spawn
//! does, then discards it, so its answer is the spawn's own. `Module.window` answers the window a
//! spawn of the module gets (#1908).
//!
//! A durable spawner's refusals are pinned beside its freezes (`durable_detached_jit.rs`), and a
//! pre-mapped region's in `crates/temen-interp/tests/detached_premap.rs`.

#[allow(unused_imports)]
use crate::rec;

use temen_ir::{handles, Module, SpawnRec, SpawnRefusal};
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, GrantKind, InitialGrant, RunConfig, RunMode,
};

fn module(src: &str) -> Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

/// The child: a 64 KiB window, which holds the args region; its entry returns its first args byte.
const CHILD: &str = "memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  va = i64.const 16512
  vb = i32.load8_u va
  vr = i64.extend_i32_u vb
  return vr
  }
}
";

/// A child whose function 0 takes an `i32`: no child entry ([`temen_ir::child_entry_ok`]).
const CHILD_NO_ENTRY: &str = "memory 16
func (i32) -> (i64) {
block 0 (v0: i32) {
  vr = i64.const 7
  return vr
  }
}
";

/// A child that imports `tick`, which no grant binds (`exit` is default-bound on children since `#2755`).
const CHILD_IMPORTS_EXIT: &str = "memory 16
import 0 \"tick\" (i32) -> ()
func (i64) -> (i64) {
block 0 (v0: i64) {
  vr = i64.const 42
  return vr
  }
}
";

/// Where the parent keeps its spawn record.
const REC: u64 = 17408;
/// Where the parent's data segment keeps a one-byte payload, `*` (42).
const PAYLOAD: u64 = 20480;
/// The args region's size: a payload one byte longer refuses.
const ROOM: u64 = 16384 - 128;
/// An address past the parent's whole reservation.
const OUTSIDE: u64 = 1 << 40;
/// The child's window, which a budget of exactly this much pays for.
const WINDOW: i64 = 1 << 16;

/// The tail of a parent whose spawn returned `vh`: a refusal (negative) returns its `-errno`, and an
/// admitted child is joined and its result returned.
const JOIN_OR_ERRNO: &str = "  vz = i32.const 0
  vneg = i32.lt_s vh vz
  br_if vneg 1(vh) 2(vh, vi)
}
block 1 (ve: i32) {
  vr = i64.extend_i32_s ve
  return vr
}
block 2 (vc: i32, vi2: i32) {
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vi2 (vc)
  return vj
  }
}
";

/// #1975 — the tail of a parent that reports what a refused spawn left in its budget: the `mem` room,
/// or `-1` if the spawn was admitted after all.
const ROOM_AFTER_REFUSAL: &str = "  vz = i32.const 0
  vneg = i32.lt_s vh vz
  br_if vneg 1(vb) 2()
}
block 1 (vb1: i32) {
  vf = i64.const 1
  vroom = call.cap 10 1 (i64) -> (i64) vb1 (vf)
  return vroom
}
block 2 () {
  vm = i64.const -1
  return vm
  }
}
";

/// A parent `(inst, module, budget) -> i64` that makes the spawn `call`, which leaves its answer in
/// `vh`, then ends in `tail`. `call` sees `vi`, `vmod` and `vb` (the `Instantiator`, the module and
/// the `Budget`) and `vp` (the record).
fn parent(call: &str, tail: &str, data: &str) -> Module {
    module(&format!(
        "memory 17
func (i32, i32, i32) -> (i64) {{
block 0 (vi: i32, vmod: i32, vb: i32) {{
  vp = i64.const {REC}
{call}
{tail}data {PAYLOAD} \"*\"
{data}"
    ))
}

/// A parent spawning by `rec`, its module the granted one (or the forged handle 999) and its budget
/// the handle in register `budget` (`vb`, or `vi` for a capability that is not a `Budget`).
fn spawning(rec: SpawnRec, forged: bool, budget: &str, tail: &str) -> Module {
    let modh = if forged { "vm999" } else { "vmod" };
    parent(
        &format!(
            "  vm999 = i32.const 999
  vma = i64.const {}
  i32.store vma {modh}
  vba = i64.const {}
  i32.store vba {budget}
  vh = call.cap 6 0 (i64) -> (i32) vi (vp)",
            REC + SpawnRec::MODULE_AT,
            REC + SpawnRec::BUDGET_AT,
        ),
        tail,
        &rec::segment(REC, &rec),
    )
}

/// A parent spawning by a record whose payload is `(ptr, len)`, naming the granted module (or the
/// forged handle 999) and the `Budget`.
fn by_record(ptr: u64, len: u64, forged: bool) -> Module {
    let rec = SpawnRec {
        args: (ptr, len),
        ..SpawnRec::default()
    };
    spawning(rec, forged, "vb", JOIN_OR_ERRNO)
}

/// A parent spawning the child its powerbox holds by a record with a one-byte payload.
fn plain(budget: &str, tail: &str) -> Module {
    by_record_then(SpawnRec::default(), budget, tail)
}

fn by_record_then(rec: SpawnRec, budget: &str, tail: &str) -> Module {
    let rec = SpawnRec {
        args: (PAYLOAD, 1),
        ..rec
    };
    spawning(rec, false, budget, tail)
}

/// What the parent's powerbox holds: the child it spawns, the `mem` of the `Budget` it pays with, and
/// its lanes (`Some((cap, lane))`: the spawner's lane cap, and the lane its budget carries).
#[derive(Clone, Copy)]
struct Powerbox {
    child: &'static str,
    mem: i64,
    lanes: Option<(i64, i64)>,
    /// A pipe, whose write and read ends follow the three handles.
    pipe: bool,
}

const PLAIN: Powerbox = Powerbox {
    child: CHILD,
    mem: 1 << 20,
    lanes: None,
    pipe: false,
};

fn run_lane(m: &Module, p: Powerbox, mode: RunMode, cranelift: bool) -> Result<i64, Trap> {
    let child_mod = module(p.child);
    let (eng, child_eng) = if cranelift {
        (
            compile_cranelift(m).expect("compile cranelift"),
            compile_cranelift(&child_mod).expect("compile child cranelift"),
        )
    } else {
        (
            compile_bytecode(m).expect("compile bytecode"),
            compile_bytecode(&child_mod).expect("compile child bytecode"),
        )
    };
    let (root_lanes, budget_lanes) = match p.lanes {
        Some((cap, lane)) => (
            if cap < 0 { u32::MAX } else { cap as u32 },
            if lane < 0 { u32::MAX } else { lane as u32 },
        ),
        None => (u32::MAX, u32::MAX),
    };
    let mut initial_grants = vec![
        InitialGrant {
            name: "inst".into(),
            kind: GrantKind::Instantiator,
        },
        InitialGrant {
            name: "child".into(),
            kind: GrantKind::Module(child_eng),
        },
        InitialGrant {
            name: "budget".into(),
            kind: GrantKind::BudgetLimits(Limits {
                mem: if p.mem < 0 { u64::MAX } else { p.mem as u64 },
                fuel: u64::MAX,
                tasks: u64::MAX,
                lanes: budget_lanes,
            }),
        },
    ];
    let mut args = vec![
        i64::from(handles::pack(0, 1)),
        i64::from(handles::pack(1, 1)),
        i64::from(handles::pack(2, 1)),
    ];
    if p.pipe {
        let w_slot = initial_grants.len() as u32;
        initial_grants.push(InitialGrant {
            name: "pw".into(),
            kind: GrantKind::PipeEnd {
                pipe_group: 1,
                is_write: true,
                cap: 0,
            },
        });
        let r_slot = initial_grants.len() as u32;
        initial_grants.push(InitialGrant {
            name: "pr".into(),
            kind: GrantKind::PipeEnd {
                pipe_group: 1,
                is_write: false,
                cap: 0,
            },
        });
        args.push(i64::from(handles::pack(w_slot, 1)));
        args.push(i64::from(handles::pack(r_slot, 1)));
    }
    let cfg = RunConfig {
        mode,
        limits: Limits {
            mem: u64::MAX,
            fuel: 50_000_000,
            tasks: u64::MAX,
            lanes: root_lanes,
        },
        initial_grants,
        ..RunConfig::default()
    };
    match run(eng, 0, &args, cfg).exit {
        ContextExit::Returned(v) => Ok(v[0]),
        ContextExit::Trapped(t) => Err(t),
        other => panic!("unexpected exit {other:?}"),
    }
}

/// `m` ends as `want` on Cooperative Bytecode, Parallel Bytecode, and Cranelift, over powerbox `p`.
fn each_engine_over(what: &str, m: &Module, p: Powerbox, want: Result<i64, Trap>) {
    let mut lanes = vec![
        ("CoopBytecode", RunMode::Cooperative, false),
        ("ParallelBytecode", RunMode::Parallel, false),
    ];
    if temen_jit::fiber_supported() {
        lanes.push(("Cranelift", RunMode::Parallel, true));
    }
    for (name, mode, cranelift) in lanes {
        let got = run_lane(m, p, mode, cranelift);
        assert_eq!(got, want, "{what} on {name}");
    }
}

fn each_engine(what: &str, m: &Module, want: Result<i64, Trap>) {
    each_engine_over(what, m, PLAIN, want);
}

const fn refused(r: SpawnRefusal) -> Result<i64, Trap> {
    Ok(r.errno())
}

const EINVAL: Result<i64, Trap> = refused(SpawnRefusal::Record);

/// The control: the child each refusal below changes one thing about starts on every engine.
#[test]
fn a_record_with_nothing_wrong_spawns() {
    each_engine("a one-byte payload", &plain("vb", JOIN_OR_ERRNO), Ok(42));
}

#[test]
fn each_refusal_answers_its_own_code_on_every_engine() {
    let window = SpawnRec {
        size_log2: 17,
        ..SpawnRec::default()
    };
    each_engine(
        "a window the module does not declare",
        &by_record_then(window, "vb", JOIN_OR_ERRNO),
        refused(SpawnRefusal::Record),
    );
    each_engine_over(
        "a module whose function 0 is no child entry",
        &plain("vb", JOIN_OR_ERRNO),
        Powerbox {
            child: CHILD_NO_ENTRY,
            ..PLAIN
        },
        refused(SpawnRefusal::Module),
    );
    each_engine(
        "a capability that is not a Budget",
        &plain("vi", JOIN_OR_ERRNO),
        refused(SpawnRefusal::Budget),
    );
    each_engine_over(
        "a budget one byte short of the window",
        &plain("vb", JOIN_OR_ERRNO),
        Powerbox {
            mem: WINDOW - 1,
            ..PLAIN
        },
        refused(SpawnRefusal::Room),
    );
    each_engine_over(
        "a budget whose lane is wider than the spawner's",
        &plain("vb", JOIN_OR_ERRNO),
        Powerbox {
            lanes: Some((1, 2)),
            ..PLAIN
        },
        refused(SpawnRefusal::Lanes),
    );
    each_engine_over(
        "an import no grant binds",
        &plain("vb", JOIN_OR_ERRNO),
        Powerbox {
            child: CHILD_IMPORTS_EXIT,
            ..PLAIN
        },
        refused(SpawnRefusal::Unbound),
    );
}

/// A record with two causes answers the first, in the order every engine checks: the entry before
/// the window, and the record before the budget.
#[test]
fn a_record_with_two_causes_answers_the_first_on_every_engine() {
    let window = SpawnRec {
        size_log2: 17,
        ..SpawnRec::default()
    };
    each_engine_over(
        "no child entry, and a window the module does not declare",
        &by_record_then(window, "vb", JOIN_OR_ERRNO),
        Powerbox {
            child: CHILD_NO_ENTRY,
            ..PLAIN
        },
        refused(SpawnRefusal::Module),
    );
    each_engine(
        "a window the module does not declare, and no Budget",
        &by_record_then(window, "vi", JOIN_OR_ERRNO),
        refused(SpawnRefusal::Record),
    );
    each_engine_over(
        "an import no grant binds, and a budget that cannot pay",
        &plain("vb", JOIN_OR_ERRNO),
        Powerbox {
            child: CHILD_IMPORTS_EXIT,
            mem: WINDOW - 1,
            ..PLAIN
        },
        refused(SpawnRefusal::Room),
    );
}

/// A refusal charges nothing. The imports bind after the budget pays for the window, so a refusal
/// there hands the window back: a budget of exactly one window still has all its room.
#[test]
fn a_refusal_after_the_budget_paid_charges_nothing_on_every_engine() {
    each_engine_over(
        "an import no grant binds",
        &plain("vb", ROOM_AFTER_REFUSAL),
        Powerbox {
            child: CHILD_IMPORTS_EXIT,
            mem: WINDOW,
            ..PLAIN
        },
        Ok(WINDOW),
    );
}

#[test]
fn a_length_past_the_args_region_refuses_before_anything_is_read() {
    each_engine(
        "args_len 2^34 + 1",
        &by_record(PAYLOAD, (1 << 34) + 1, false),
        EINVAL,
    );
    each_engine("args_len 2^63", &by_record(PAYLOAD, 1 << 63, false), EINVAL);
    each_engine(
        "args_len 2^64 - 1",
        &by_record(PAYLOAD, u64::MAX, false),
        EINVAL,
    );
    each_engine(
        "args_len one past the region",
        &by_record(PAYLOAD, ROOM + 1, false),
        EINVAL,
    );
    // Nothing is read, so a range outside the window is not reached.
    each_engine(
        "an over-long payload outside the window",
        &by_record(OUTSIDE, ROOM + 1, false),
        EINVAL,
    );
}

#[test]
fn a_payload_the_window_does_not_hold_faults_after_the_module_resolves() {
    each_engine(
        "a payload outside the window",
        &by_record(OUTSIDE, 8, false),
        Err(Trap::MemoryFault),
    );
    each_engine(
        "a forged module beside a payload outside the window",
        &by_record(OUTSIDE, 8, true),
        Err(Trap::CapFault),
    );
}

/// #2996 — in the reservation, past the parent's 128 KiB window: a page that is not there.
const TAIL: u64 = 1 << 20;

/// #2996 — on the Cranelift JIT, a spawn whose record, payload or grant list is on a page that is
/// not there faults. The host reads each one: the record and payload by `try_access`, the grant list
/// through the host's checked window view, under the Host lock that a fault taken by the hardware
/// would have leaked. JIT only: the interpreters read the spawner's window without its page
/// protections and see zeros there (#2408).
#[test]
fn a_record_payload_or_grant_list_on_an_absent_page_faults_on_the_jit() {
    let record = parent(
        &format!("  vq = i64.const {TAIL}\n  vh = call.cap 6 0 (i64) -> (i32) vi (vq)"),
        JOIN_OR_ERRNO,
        "",
    );
    let grants = spawning(
        SpawnRec {
            args: (PAYLOAD, 1),
            grants_ptr: TAIL,
            grants_n: 1,
            ..SpawnRec::default()
        },
        false,
        "vb",
        JOIN_OR_ERRNO,
    );
    for (what, m) in [
        ("a record", record),
        ("a payload", by_record(TAIL, 8, false)),
        ("a grant list", grants),
    ] {
        each_engine(
            &format!("{what} on an absent page"),
            &m,
            Err(Trap::MemoryFault),
        );
    }
}

/// The control: a payload the region holds reaches the child on every engine.
#[test]
fn a_payload_the_region_holds_reaches_the_child() {
    each_engine("a one-byte payload", &by_record(PAYLOAD, 1, false), Ok(42));
}

/// A parent spawning the child its powerbox holds by a record granting the forged handle 999 as
/// `stdout`.
fn forged_grant() -> Module {
    let (at, name_at) = (18432u64, 18560u64);
    let grant = [name_at as u32, 6, 999, 0].map(u32::to_le_bytes).concat();
    let grant: String = grant.iter().map(|b| format!("\\x{b:02x}")).collect();
    let rec = SpawnRec {
        args: (PAYLOAD, 1),
        grants_ptr: at,
        grants_n: 1,
        ..SpawnRec::default()
    };
    let data = format!(
        "{}data {name_at} \"stdout\"\ndata {at} \"{grant}\"\n",
        rec::segment(REC, &rec)
    );
    parent(
        &format!(
            "  vma = i64.const {}
  i32.store vma vmod
  vba = i64.const {}
  i32.store vba vb
  vh = call.cap 6 0 (i64) -> (i32) vi (vp)",
            REC + SpawnRec::MODULE_AT,
            REC + SpawnRec::BUDGET_AT,
        ),
        JOIN_OR_ERRNO,
        &data,
    )
}

/// The grant list is checked before any refusal, so a forged grant traps whatever else the record
/// says, on every engine. The JIT read its grants only once the budget had paid, so beside a budget
/// that cannot pay it answered the refusal where the interpreters trapped (#2864).
#[test]
fn a_forged_grant_traps_before_any_refusal_on_every_engine() {
    let m = forged_grant();
    each_engine("a forged grant", &m, Err(Trap::CapFault));
    each_engine_over(
        "a forged grant, and a budget that cannot pay",
        &m,
        Powerbox {
            mem: WINDOW - 1,
            ..PLAIN
        },
        Err(Trap::CapFault),
    );
}

/// Where a parent lays one grant record, the name it grants under, and the buffer `Module.unbound`
/// answers in.
const GRANT: u64 = 18432;
const NAME: u64 = 18560;
const BUF: u64 = 18816;

/// The text of a spawn of the child module by `REC`, its answer widened to `i64` in `vh64`.
fn spawn_call() -> String {
    format!(
        "  vma = i64.const {}
  i32.store vma vmod
  vba = i64.const {}
  i32.store vba vb
  vh = call.cap 6 0 (i64) -> (i32) vi (vp)
  vh64 = i64.extend_i32_s vh",
        REC + SpawnRec::MODULE_AT,
        REC + SpawnRec::BUDGET_AT,
    )
}

/// The text of `Module.unbound` asked of the child module over the `grants_n` records at `GRANT`,
/// answering in the `cap` bytes at `buf`, its answer in `vh64`.
fn unbound_call(grants_n: u64, buf: u64, cap: u64) -> String {
    format!(
        "  vgp = i64.const {GRANT}
  vgn = i64.const {grants_n}
  vqb = i64.const {buf}
  vqc = i64.const {cap}
  vh64 = call.cap 8 1 (i64, i64, i64, i64) -> (i64) vmod (vgp, vgn, vqb, vqc)"
    )
}

/// The record `REC` holds: the one-byte payload, and the one grant record at `GRANT`.
fn granting_one() -> String {
    rec::segment(
        REC,
        &SpawnRec {
            args: (PAYLOAD, 1),
            grants_ptr: GRANT,
            grants_n: 1,
            ..SpawnRec::default()
        },
    )
}

/// A parent `(inst, module, budget, write end, read end) -> i64` that grants its pipe's read end as
/// `in` to `call`, which answers in `vh64`. Then it closes its own read end and writes a byte, and
/// answers `vh64 * 1000` plus what the write answered: `-EPIPE` once no read end of the pipe is left
/// anywhere.
fn granting_a_pipe_reader(call: &str) -> Module {
    module(&format!(
        "memory 17
func (i32, i32, i32, i32, i32) -> (i64) {{
block 0 (vi: i32, vmod: i32, vb: i32, vwr: i32, vrd: i32) {{
  vp = i64.const {REC}
{}{call}
  vcl = call.cap 0 2 () -> (i64) vrd ()
  vone = i64.const 1
  vbuf = i64.const {PAYLOAD}
  vwrote = call.cap 0 1 (i64, i64) -> (i64) vwr (vbuf, vone)
  vk = i64.const 1000
  vt = i64.mul vh64 vk
  vr = i64.add vt vwrote
  return vr
  }}
}}
data {PAYLOAD} \"*\"
data {NAME} \"in\"
{}",
        rec::grant("g", GRANT, NAME, 2, "vrd"),
        granting_one(),
    ))
}

const EPIPE: i64 = temen_ir::errno::EPIPE;

/// A spawn refused after its grants were made gives back the pipe ends it granted, on every engine.
/// The child's copy of the read end counted as a reader, and a child that never runs has no end of
/// run to release it, so the write after the parent closed its own end went into a pipe no one
/// could ever read.
#[test]
fn a_refused_spawn_gives_back_the_pipe_ends_it_granted_on_every_engine() {
    each_engine_over(
        "a pipe's read end granted to a child with an unbound import",
        &granting_a_pipe_reader(&spawn_call()),
        Powerbox {
            child: CHILD_IMPORTS_EXIT,
            pipe: true,
            ..PLAIN
        },
        Ok(SpawnRefusal::Unbound.errno() * 1000 + EPIPE),
    );
}

/// `Module.unbound`'s child is discarded as a refused spawn's is: the read end it was granted leaves
/// no reader behind.
#[test]
fn unbound_gives_back_the_pipe_ends_it_granted_on_every_engine() {
    each_engine_over(
        "a pipe's read end granted to the child unbound builds",
        &granting_a_pipe_reader(&unbound_call(1, BUF, 64)),
        Powerbox {
            child: CHILD_IMPORTS_EXIT,
            pipe: true,
            ..PLAIN
        },
        Ok(4 * 1000 + EPIPE),
    );
}

/// A parent asking `Module.unbound` over `grants_n` records at `GRANT` (laid by `data`), answering
/// `len << 32` or'd with the first four bytes at `BUF`.
fn asking_unbound(grants_n: u64, buf: u64, cap: u64, data: &str) -> Module {
    parent(
        &format!(
            "{}
  vbb = i64.const {BUF}
  vw = i32.load vbb
  vw64 = i64.extend_i32_u vw
  v32 = i64.const 32
  vhi = i64.shl vh64 v32
  vr = i64.or vhi vw64
  return vr
  }}
}}
",
            unbound_call(grants_n, buf, cap)
        ),
        "",
        data,
    )
}

/// `len << 32` or'd with the four bytes `bytes` read as a little-endian `u32`.
fn named(len: i64, bytes: [u8; 4]) -> Result<i64, Trap> {
    Ok(len << 32 | i64::from(u32::from_le_bytes(bytes)))
}

#[test]
fn unbound_names_the_first_import_nothing_binds_on_every_engine() {
    let over = |child| Powerbox { child, ..PLAIN };
    each_engine_over(
        "a child importing tick, granted nothing",
        &asking_unbound(0, BUF, 64, ""),
        over(CHILD_IMPORTS_EXIT),
        named(4, *b"tick"),
    );
    each_engine_over(
        "a child importing nothing",
        &asking_unbound(0, BUF, 64, ""),
        over(CHILD),
        Ok(0),
    );
    each_engine_over(
        "a child importing tick, granted it empty",
        &asking_unbound(1, BUF, 64, &rec::empty_grant(GRANT, NAME, "tick")),
        over(CHILD_IMPORTS_EXIT),
        Ok(0),
    );
    each_engine_over(
        "a buffer two bytes long takes two, and the length is the name's",
        &asking_unbound(0, BUF, 2, ""),
        over(CHILD_IMPORTS_EXIT),
        named(4, [b't', b'i', 0, 0]),
    );
    each_engine_over(
        "a buffer outside the window",
        &asking_unbound(0, OUTSIDE, 64, ""),
        over(CHILD_IMPORTS_EXIT),
        Ok(temen_ir::errno::EFAULT << 32),
    );
}

/// What `Module.unbound` answers is what the spawn does with the same list: it names an import
/// exactly when the spawn refuses with `-ENOENT`.
#[test]
fn unbound_answers_as_the_spawn_does_on_every_engine() {
    let p = Powerbox {
        child: CHILD_IMPORTS_EXIT,
        ..PLAIN
    };
    let empty = rec::empty_grant(GRANT, NAME, "tick");
    for (what, n, data, unbound, spawned) in [
        (
            "granted nothing",
            0,
            "",
            named(4, *b"tick"),
            refused(SpawnRefusal::Unbound),
        ),
        ("granted tick empty", 1, &empty[..], Ok(0), Ok(42)),
    ] {
        each_engine_over(what, &asking_unbound(n, BUF, 64, data), p, unbound);
        let rec = SpawnRec {
            args: (PAYLOAD, 1),
            grants_ptr: GRANT,
            grants_n: n,
            ..SpawnRec::default()
        };
        let spawn = parent(
            &spawn_call(),
            JOIN_OR_ERRNO,
            &format!("{}{data}", rec::segment(REC, &rec)),
        );
        each_engine_over(what, &spawn, p, spawned);
    }
}

/// A grant the spawn would trap on traps `Module.unbound` too.
#[test]
fn unbound_traps_on_a_grant_the_spawn_traps_on_every_engine() {
    let grant = [NAME as u32, 6, 999, 0].map(u32::to_le_bytes).concat();
    let grant: String = grant.iter().map(|b| format!("\\x{b:02x}")).collect();
    let data = format!("data {NAME} \"stdout\"\ndata {GRANT} \"{grant}\"\n");
    each_engine_over(
        "a forged grant",
        &asking_unbound(1, BUF, 64, &data),
        Powerbox {
            child: CHILD_IMPORTS_EXIT,
            ..PLAIN
        },
        Err(Trap::CapFault),
    );
}

/// A child with no declared memory, which no spawn admits.
const CHILD_NO_MEMORY: &str = "func (i64) -> (i64) {
block 0 (v0: i64) {
  return v0
  }
}
";

/// A parent answering what op `op` of its child module answers, called with no arguments.
fn asking_module(op: u32) -> Module {
    parent(
        &format!("  vr = call.cap 8 {op} () -> (i64) vmod ()\n  return vr\n  }}\n}}\n"),
        "",
        "",
    )
}

/// #1908 — `Module.window` answers the window a spawn of the module gets: its declared memory.
#[test]
fn window_answers_the_declared_window_on_every_engine() {
    each_engine("a module declaring 2^16 bytes", &asking_module(0), Ok(16));
    each_engine_over(
        "a module declaring no memory",
        &asking_module(0),
        Powerbox {
            child: CHILD_NO_MEMORY,
            ..PLAIN
        },
        Ok(temen_ir::errno::EINVAL),
    );
}

/// `Code` has two ops, 0 (`window`) and 1 (`unbound`); any other is a `CapFault`, as an op an
/// interface lacks is.
#[test]
fn a_module_op_past_its_two_is_a_cap_fault_on_every_engine() {
    each_engine("Code op 2", &asking_module(2), Err(Trap::CapFault));
}

/// A child importing `exec`, an interface of one op, `run: (i64, i64) -> (i64)`.
const CHILD_IMPORTS_EXEC: &str = "memory 16
type 0 func (i64, i64) -> (i64)
type 1 interface { run: 0 }
import 0 interface \"exec\" 1
func (i64) -> (i64) {
block 0 (v0: i64) {
  vr = i64.const 42
  return vr
  }
}
";

/// A parent that serves `exec` with its own code (impl-export 0, its func 1) and asks
/// `Module.unbound` of the child over one record granting `exec` the `handle` it is given: a #744
/// live self-serve grant, `GRANT_SERVE_LIVE_TAG` over an impl-export.
fn asking_over_a_live_grant(handle: i32) -> Module {
    module(&format!(
        "memory 17
type 0 func (i64, i64) -> (i64)
type 1 interface {{ run: 0 }}
export 0 interface \"exec\" 1 {{ run: 1 }}
func 0 (i32, i32, i32) -> (i64) {{
block 0 (vi: i32, vmod: i32, vb: i32) {{
  vgh = i32.const {handle}
{}{}
  return vh64
  }}
}}
func 1 (i64, i64) -> (i64) {{
block 0 (va: i64, vb: i64) {{
  s = i64.add va vb
  return s
  }}
}}
data {NAME} \"exec\"
",
        rec::grant("g", GRANT, NAME, 4, "vgh"),
        unbound_call(1, BUF, 64),
    ))
}

/// A live self-serve grant is admitted as the spawn admits it, on every engine. The child's
/// `exec` binds to the parent's impl-export by its shape, so nothing is unbound. The JIT builds
/// such a child only from a powerbox in a cell, which a root that only asked this, and never
/// spawned, did not run in.
#[test]
fn unbound_admits_a_live_self_serve_grant_as_the_spawn_does_on_every_engine() {
    let tag = temen_ir::GRANT_SERVE_LIVE_TAG as i32;
    let p = Powerbox {
        child: CHILD_IMPORTS_EXEC,
        ..PLAIN
    };
    each_engine_over(
        "exec granted the parent's own impl-export",
        &asking_over_a_live_grant(tag),
        p,
        Ok(0),
    );
    each_engine_over(
        "exec granted an impl-export the parent does not have",
        &asking_over_a_live_grant(tag | 5),
        p,
        Err(Trap::CapFault),
    );
}
