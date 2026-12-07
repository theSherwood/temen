//! Legacy `Host`-based driver harness (`Driver::Oracle`).
//!
//! Previously also drove the retired `temen_interp::bytecode` drivers (`Coop`, `Parallel`, `Debug`);
//! those are superseded by `temen-runtime` (`Engine::Bytecode` Cooperative / Parallel /
//! `RuntimeDebugSession`). Kept minimal for remaining `Host` tests until Stage 3c-B4b retires them.
#![allow(dead_code)] // each test binary uses a different subset

use temen_interp::{run_with_host, Host, Trap, Value};
use temen_ir::Module;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Driver {
    /// The tree-walk oracle (`run_with_host`).
    Oracle,
}

pub const ALL: [Driver; 1] = [Driver::Oracle];

/// What one run produced: the entry's result and what reached the root powerbox's streams.
#[derive(Debug, PartialEq)]
pub struct Ran {
    pub result: Result<Vec<Value>, Trap>,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

impl Ran {
    fn of(result: Result<Vec<Value>, Trap>, host: &Host) -> Ran {
        Ran {
            result,
            stdout: host.stdout_bytes(),
            stderr: host.stderr_bytes(),
        }
    }
}

/// The fuel each driver is handed.
pub const FUEL: u64 = 50_000_000;

/// Run `m`'s function 0 on `driver`.
pub fn run_on(driver: Driver, m: &Module, setup: &dyn Fn() -> (Host, Vec<Value>)) -> Option<Ran> {
    run_on_then(driver, m, setup, &|_| ()).map(|(ran, ())| ran)
}

/// [`run_on`], and what `after` reads from the root powerbox once the run is over.
pub fn run_on_then<R>(
    driver: Driver,
    m: &Module,
    setup: &dyn Fn() -> (Host, Vec<Value>),
    after: &dyn Fn(&Host) -> R,
) -> Option<(Ran, R)> {
    let (mut host, args) = setup();
    let done = |r, host: &Host| Some((Ran::of(r, host), after(host)));
    let mut fuel = FUEL;
    match driver {
        Driver::Oracle => {
            let r = run_with_host(m, 0, &args, &mut fuel, &mut host);
            done(r, &host)
        }
    }
}

/// Run `m` on every driver and assert each one gives `want` — result and streams.
pub fn agree_on_every_driver(
    what: &str,
    m: &Module,
    setup: &dyn Fn() -> (Host, Vec<Value>),
    want: &Ran,
) {
    agree_on(&ALL, what, m, setup, want);
}

/// [`agree_on_every_driver`] over `drivers` only.
pub fn agree_on(
    drivers: &[Driver],
    what: &str,
    m: &Module,
    setup: &dyn Fn() -> (Host, Vec<Value>),
    want: &Ran,
) {
    let wrong: Vec<String> = drivers
        .iter()
        .filter_map(|&d| match run_on(d, m, setup) {
            Some(got) if &got == want => None,
            Some(got) => Some(format!("  {d:?}: {got:?}")),
            None => Some(format!("  {d:?}: declined the module")),
        })
        .collect();
    assert!(
        wrong.is_empty(),
        "{what}: want {want:?} on every driver, but\n{}",
        wrong.join("\n")
    );
}
