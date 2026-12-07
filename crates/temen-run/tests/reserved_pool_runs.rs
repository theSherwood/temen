//! #2305 — what the process's pool of address space ([`temen_mem::va_pool`]) cannot hold is refused
//! at its admission, on every engine alike, before any window is built: a run ends with
//! `ThreadFault` before its first instruction, its main vCPU refused, and a detached spawn answers
//! `-EINVAL`, its budget charged nothing. Once the runs that held the pool end, both go through. Its
//! own binary: the pool is the process's.

#[path = "support/detached.rs"]
mod detached;

use detached::{
    grants, module, parent_room_after_refusal, returned_i64, run_on_reserved, BackendKind,
};
use temen_ir::Value;
use temen_kernel::{maps_pool, MAPS_IN_USE, MAPS_PER_DOMAIN, MAPS_PER_VCPU};
use temen_run::{instantiate, Backend, Outcome, RunConfig};

const SEVEN: &str = r#"memory 16
func () -> (i64) {
block 0 () {
  v = i64.const 7
  return v
  }
}
"#;

/// A detached child with nothing to bind: its spawn is refused for its window or not at all.
const CHILD: &str = r#"memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v = i64.const 42
  return v
  }
}
"#;

const ENGINES: [Backend; 2] = [Backend::Bytecode, Backend::Jit];

/// The address space a window of the default reservation holds of the pool.
const WINDOW: u64 = 1 << temen_ir::DEFAULT_RESERVED_LOG2;

/// The reservation of the spawning parents' own windows, small enough to fit what the test leaves.
const PARENT_LOG2: u8 = 24;

/// `m` run on `backend`: what it returned, or why it did not.
fn run(m: &temen_ir::Module, backend: Backend) -> Result<Vec<Value>, String> {
    match instantiate(m.clone())?
        .run(backend, &RunConfig::default())?
        .outcome
    {
        Outcome::Returned(v) => Ok(v),
        Outcome::Exited(code) => Err(format!("exited {code}")),
    }
}

/// An RAII activation holding `reserved` of `va_pool` and one domain's mappings, as another run of
/// the process would: `None` when the pool has no room for it.
struct HeldActivation {
    maps: u64,
    reserved: u64,
}

impl HeldActivation {
    fn hold(reserved: u64) -> Option<Self> {
        let maps = MAPS_PER_DOMAIN + MAPS_PER_VCPU;
        if !MAPS_IN_USE.take(maps, maps_pool(), true) {
            return None;
        }
        if !temen_mem::va_pool::try_take(reserved, true) {
            MAPS_IN_USE.give(maps);
            return None;
        }
        Some(Self { maps, reserved })
    }
}

impl Drop for HeldActivation {
    fn drop(&mut self) {
        temen_mem::va_pool::give(self.reserved);
        MAPS_IN_USE.give(self.maps);
    }
}

/// The detached spawn of [`CHILD`] on `backend` by a parent whose window reserves `2^PARENT_LOG2`
/// bytes: the room left in the funding budget when the spawn is refused, else `-1`.
fn spawn_detached(backend: BackendKind) -> i64 {
    let (p, c) = (module(&parent_room_after_refusal(0, 0)), module(CHILD));
    let (g, h) = grants(backend, &c, 1 << 20);
    let args = [h[0] as i64, h[1] as i64, h[2] as i64];
    returned_i64(&run_on_reserved(
        backend,
        &p,
        g,
        &args,
        Some(PARENT_LOG2),
        |_| {},
    ))
}

#[test]
fn what_the_pool_cannot_hold_is_refused_at_its_admission_on_every_engine() {
    let pool = temen_mem::va_pool::limit();
    let slots = pool / WINDOW;
    if pool == u64::MAX
        || pool < WINDOW + (1 << PARENT_LOG2)
        || maps_pool() < 2 * slots * (MAPS_PER_DOMAIN + MAPS_PER_VCPU)
    {
        eprintln!(
            "skipped: no address-space pool, one that cannot hold a child's window beside its \
             parent's, or a pool of mappings too small to fill it"
        );
        return;
    }
    // Runs that hold the pool: a window's worth at a time until it is full, then one handed back and
    // all of it but a parent's window held again.
    let mut roots: Vec<HeldActivation> =
        std::iter::from_fn(|| HeldActivation::hold(WINDOW)).collect();
    assert_eq!(roots.len() as u64, slots, "the pool holds its windows");
    roots.pop();
    roots.push(HeldActivation::hold(WINDOW - (1 << PARENT_LOG2)).expect("the window handed back"));
    let seven = temen_text::parse_module(SEVEN).expect("parse");
    for e in ENGINES {
        let ended = run(&seven, e).expect_err("no room");
        assert!(
            ended.contains("ThreadFault"),
            "{e:?} ends a run the pool cannot hold with ThreadFault: {ended}"
        );
    }
    for backend in BackendKind::ALL {
        assert_eq!(
            spawn_detached(backend),
            1 << 20,
            "{backend:?} refuses a detached spawn the pool cannot hold, its budget charged nothing"
        );
    }
    drop(roots);
    for e in ENGINES {
        assert_eq!(run(&seven, e), Ok(vec![Value::I64(7)]), "{e:?} runs again");
    }
    for backend in BackendKind::ALL {
        assert_eq!(spawn_detached(backend), -1, "{backend:?} spawns again");
    }
}
