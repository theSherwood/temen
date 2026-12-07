//! #1867 decision 3 — the escape oracle's **detached-child placement**. A small root spawns a
//! module as a detached child through a spawn record, so the child runs from its function 0 (#2219)
//! in a window of its own (base 0, its declared size). The root joins the child, which answers how
//! it ended (#2066), then reports that and whether its own window changed across the child's life:
//! the canary. Every engine is held to the same report, the bytecode drivers included, which return
//! no window snapshot.
//!
//! Included by `irgen.rs` (the differential's detached pass) and `escape_oracle.rs` (the hand-written
//! pins).
#![allow(dead_code)] // each including binary uses a different subset

use temen_interp::{Trap, Value};
use temen_ir::{handles, Module};
use temen_jit::{JitError, JitOutcome, TrapKind};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run as rt_run, BuildError, GrantKind, InitialGrant,
    RunConfig, RunMode,
};

/// The root's declared window, `log2`.
pub const ROOT_LOG2: u8 = 16;

/// Where the root builds its spawn record: above the NULL guard and the durable control words.
const REC_AT: u64 = 17408;

/// The text of a function `() -> (i64)` that digests its module's window `[guard, size)`: an FNV-1a
/// over the window's i64 words, so a change to any byte changes the digest. The NULL guard below is
/// never mapped, so it is not read.
pub fn digest_func(size: u64) -> String {
    let guard = temen_ir::POWERBOX_NULL_GUARD;
    format!(
        "func () -> (i64) {{
block 0 () {{
  da = i64.const {guard}
  dh = i64.const {basis}
  br 1(da, dh)
}}
block 1 (dp: i64, dx: i64) {{
  dend = i64.const {size}
  dmore = i64.lt_u dp dend
  br_if dmore 2(dp, dx) 3(dx)
}}
block 2 (dq: i64, dy: i64) {{
  dw = i64.load dq
  dz = i64.xor dy dw
  dprime = i64.const 1099511628211
  dy2 = i64.mul dz dprime
  deight = i64.const 8
  dq2 = i64.add dq deight
  br 1(dq2, dy2)
}}
block 3 (dr: i64) {{
  return dr
  }}
}}
",
        basis = 0xcbf2_9ce4_8422_2325u64 as i64,
    )
}

/// The root module: `(instantiator, module, budget) -> (status, value, canary)`. It fills the
/// granted `module` and `budget` into a spawn record (the module's declared window, no grants),
/// digests its own window, spawns the child, and joins it, which answers how the child ended without
/// inheriting its trap: `status` 0 and `value` the child's result if it returned, else `status` the
/// trap's wire code. `canary` is the root's window digest before the spawn xor after the child's
/// life: 0 when the child never touched the root's window.
pub fn root() -> Module {
    let rec = temen_ir::SpawnRec::default().encode();
    let rec: String = rec.iter().map(|b| format!("\\x{b:02x}")).collect();
    let src = format!(
        "memory {ROOT_LOG2}
data {REC_AT} \"{rec}\"
func (i32, i32, i32) -> (i64, i64, i64) {{
block 0 (vi: i32, vm: i32, vb: i32) {{
  vr = i64.const {REC_AT}
  i32.store vr vm offset=8
  i32.store vr vb offset=12
  vd0 = call 1 ()
  vc = call.cap 6 17 (i64) -> (i32) vi (vr)
  vs, vv = call.cap 6 1 (i32) -> (i64, i64) vi (vc)
  vd1 = call 1 ()
  vcan = i64.xor vd0 vd1
  return vs, vv, vcan
  }}
}}
{digest}",
        digest = digest_func(1 << ROOT_LOG2),
    );
    let m = temen_text::parse_module(&src).expect("the probe root parses");
    temen_verify::verify_module(&m).expect("the probe root verifies");
    m
}

/// What the root reports: how its child ended (`Ok(value)`, or `Err(trap code)`) and the canary.
#[derive(Debug, PartialEq, Eq)]
pub struct Report {
    pub child: Result<i64, i64>,
    pub canary: i64,
}

impl Report {
    /// Read the root's three results.
    pub fn of(values: &[i64]) -> Report {
        let [status, value, canary] = values else {
            panic!("the probe root returns three values, got {values:?}");
        };
        Report {
            child: if *status == 0 {
                Ok(*value)
            } else {
                Err(*status)
            },
            canary: *canary,
        }
    }

    /// [`Report::of`] over interpreter values.
    pub fn of_values(values: &[Value]) -> Report {
        let raw: Vec<i64> = values
            .iter()
            .map(|v| match v {
                Value::I64(x) => *x,
                other => panic!("the probe root returns i64s, got {other:?}"),
            })
            .collect();
        Report::of(&raw)
    }
}

fn capture_window(out: &temen_runtime::RunOutput, init: &[u8]) -> Vec<u8> {
    let win_len = 1usize << ROOT_LOG2;
    let mut buf = vec![0u8; win_len];
    let n = init.len().min(win_len);
    buf[..n].copy_from_slice(&init[..n]);
    if let Some(mem) = out.memory.as_ref() {
        let guard = temen_ir::POWERBOX_NULL_GUARD as usize;
        let cap = (mem.window_size() as usize).min(win_len);
        if cap > guard {
            let _ = mem.read_bytes(guard as u64, &mut buf[guard..cap]);
        }
    }
    buf
}

fn run_runtime(
    root: &Module,
    child: &Module,
    init: &[u8],
    fuel: Option<u64>,
    mode: RunMode,
    cranelift: bool,
) -> Result<(ContextExit, Vec<u8>), BuildError> {
    let (root_eng, child_eng) = if cranelift {
        (compile_cranelift(root)?, compile_cranelift(child)?)
    } else {
        (compile_bytecode(root)?, compile_bytecode(child)?)
    };
    let init_mem = (!init.is_empty()).then(|| {
        let mut buf = init.to_vec();
        for seg in &root.data {
            let start = seg.offset as usize;
            let end = start + seg.bytes.len();
            if end > buf.len() {
                buf.resize(end, 0);
            }
            buf[start..end].copy_from_slice(&seg.bytes);
        }
        buf
    });
    let mut cfg = RunConfig {
        mode,
        init_mem,
        initial_grants: vec![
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
                    mem: u64::MAX,
                    fuel: u64::MAX,
                    tasks: u64::MAX,
                    lanes: u32::MAX,
                }),
            },
        ],
        ..RunConfig::default()
    };
    if let Some(f) = fuel {
        cfg.limits.fuel = f;
    }
    let args = [
        i64::from(handles::pack(0, 1)),
        i64::from(handles::pack(1, 1)),
        i64::from(handles::pack(2, 1)),
    ];
    let out = rt_run(root_eng, 0, &args, cfg);
    let mem = capture_window(&out, init);
    Ok((out.exit, mem))
}

/// Run [`root`] over `child` on Cooperative Bytecode, Parallel Bytecode, and Cranelift.
pub fn run_every_engine(child: &Module) -> Vec<(String, Report)> {
    let root = root();
    let lanes = [
        ("BytecodeCoop", RunMode::Cooperative, false),
        ("BytecodeParallel", RunMode::Parallel, false),
        ("Cranelift", RunMode::Parallel, true),
    ];
    lanes
        .into_iter()
        .map(|(name, mode, cranelift)| {
            let (exit, _) = run_runtime(&root, child, &[], Some(5_000_000), mode, cranelift)
                .unwrap_or_else(|e| panic!("{name}: compile failed: {e}"));
            match exit {
                ContextExit::Returned(v) => (name.into(), Report::of(&v)),
                other => panic!("{name}: the probe root did not return: {other:?}"),
            }
        })
        .collect()
}

/// Run [`root`] over `child` on the cooperative bytecode engine, `init` seeding the root's window,
/// with `fuel`: the root's report (or its own trap) and its final window.
pub fn run_oracle(
    root: &Module,
    child: &Module,
    init: &[u8],
    fuel: u64,
) -> (Result<Report, Trap>, Vec<u8>) {
    let (exit, mem) = run_runtime(root, child, init, Some(fuel), RunMode::Cooperative, false)
        .expect("bytecode compiles probe");
    let res = match exit {
        ContextExit::Returned(v) => Ok(Report::of(&v)),
        ContextExit::Exited(c) => Err(Trap::Exit(c)),
        ContextExit::Trapped(t) => Err(Trap::from_code(t.code()).unwrap_or(Trap::CapFault)),
    };
    (res, mem)
}

/// [`run_oracle`] on the Cranelift JIT via `temen_runtime`.
pub fn run_jit(
    root: &Module,
    child: &Module,
    init: &[u8],
) -> Result<(JitOutcome, Vec<u8>), JitError> {
    let (exit, mem) =
        run_runtime(root, child, init, None, RunMode::Parallel, true).map_err(|e| match e {
            BuildError::Cranelift(k) => JitError::Backend(k.to_string()),
            other => JitError::Backend(other.to_string()),
        })?;
    let jo = match exit {
        ContextExit::Returned(v) => JitOutcome::Returned(v),
        ContextExit::Exited(_) => JitOutcome::Trapped(TrapKind::Unreachable),
        ContextExit::Trapped(t) => JitOutcome::Trapped(
            TrapKind::from_code(t.code() as u32).unwrap_or(TrapKind::Unreachable),
        ),
    };
    Ok((jo, mem))
}
