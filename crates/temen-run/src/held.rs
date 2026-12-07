//! #2695 step 2 — a domain its embedder **holds**, on any of the four executors ([`hold`]).
//!
//! The tree-walker, the pump and executor 2 hold one through [`HeldDomain::start`]. The Cranelift JIT
//! holds one on `temen-runtime` (`Engine::Cranelift` via [`DomainSession::start_held`]): the domain's
//! main thread runs its entry, and once the entry returns cleanly the domain rests instead of ending.
//! Its threads run on. Each call — the embedder's ([`HeldDomain::call`] → [`DomainSession::call_held`])
//! or one from inside its run through a live offer — runs as an activation on the caller's thread
//! through the domain's shared `HeldGate`, and one that parks releases the gate and is its caller's
//! to carry. The domain ends when its embedder ends it or it ends itself, and only then does its
//! teardown begin.

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use temen_interp::{Executor, HeldDomain, HeldEngine, Host, Reply, RootWindow, Trap, Value};
use temen_ir::{cap_id, FuncIdx, Inst, Module, ValType};
use temen_runtime::{compile_cranelift, DomainSession, HeldCallOutcome, StdPowerbox};

/// Whether a call handing the host's dispatch entry `(type_id, op)` ([`Inst::host_dispatch`]) can
/// reach an op `pred` names over `host`'s import bindings.
fn may_reach(type_id: u32, op: u32, host: &Host, pred: impl Fn(u32, u32) -> bool) -> bool {
    match type_id {
        temen_ir::CAP_IMPORT_TYPE_ID => {
            host.import_rebindable(op & 0xFFFF)
                || host.import_target(op).is_ok_and(|(t, o, _)| pred(t, o))
        }
        temen_ir::CAP_DYN_TYPE_ID => true,
        _ => pred(type_id, op),
    }
}

/// The distinct dispatch pairs ([`Inst::host_dispatch`]) of `m`'s calls out of the window.
fn host_calls(m: &Module) -> BTreeSet<(u32, u32)> {
    m.funcs
        .iter()
        .flat_map(|f| f.blocks.iter().flat_map(|b| &b.insts))
        .filter_map(Inst::host_dispatch)
        .collect()
}

/// Whether a program making `calls` can drive the §22 `Jit` interface over `host`.
fn drives_jit(calls: &BTreeSet<(u32, u32)>, host: &Host) -> bool {
    calls
        .iter()
        .any(|&(t, o)| may_reach(t, o, host, |t, _| t == cap_id::JIT))
}

/// #3080 (review H1) — whether a unit `m` submits under `host` may make fibers.
fn units_make_fibers(m: &Module, host: &Host) -> bool {
    let calls = host_calls(m);
    (host.jit_hosts_fibers() || temen_ir::thaw::CodeFacts::of(m).uses_fibers())
        && drives_jit(&calls, host)
}

/// #2695 — whether a program making `calls` can serve its offers in a serve loop over `host`.
fn serves(calls: &BTreeSet<(u32, u32)>, host: &Host) -> bool {
    calls
        .iter()
        .any(|&(t, o)| may_reach(t, o, host, temen_ir::durable_abi::is_serve_op))
}

/// Hold `entry` of `m` with `args` over `host`, the domain's powerbox, on executor `on`, with `fuel`
/// for the domain's own work: its entry and its threads. Once the entry returns, the domain rests and
/// this answers the handle and the entry's results; if it ends first, the trap that ended it and the
/// powerbox. A durable domain cannot be held yet: it is refused with `ThreadFault`. The interpreted
/// executors hold it through [`HeldDomain::start`], which holds a module the bytecode engine declines
/// on the tree-walker; `Executor::Jit` holds it on `temen-runtime` (`Engine::Cranelift`), unless a
/// JIT run of it would fold to the interpreters (`folds_to_oracle`), which then hold it. The JIT
/// declines a module that can serve its offers in a serve loop (`svc.poll`, `svc.wait`): a thread of
/// it parked in `svc.wait` takes its calls first, which the JIT's activations do not reach yet
/// (#2895), so the tree-walker holds it (INVARIANTS #9).
///
/// #3080 — a module that makes fibers is held on the JIT too: a fiber made in one call charges the
/// call that resumes it, as on the tree-walker. Except where a fiber could call into a held domain
/// ([`fiber_may_call_in`]): the tree-walker holds those until #3164.
pub fn hold(
    on: Executor,
    m: Arc<Module>,
    entry: FuncIdx,
    args: &[Value],
    fuel: u64,
    host: Host,
) -> Result<(HeldDomain, Vec<Value>), (Trap, Box<Host>)> {
    let jit = on == Executor::Jit
        && !crate::folds_to_oracle(&m)
        && !serves(&host_calls(&m), &host)
        && !fiber_may_call_in(&m, &host);
    if jit {
        hold_jit(m, entry, args, fuel, host)
    } else {
        HeldDomain::start(on, m, entry, args, fuel, host)
    }
}

/// #3080 (review B2, G1, G2, H1) — whether a guest fiber of the domain could call through an
/// interface a guest can implement, so into a held domain, its own included.
fn fiber_may_call_in(m: &Module, host: &Host) -> bool {
    let calls = host_calls(m);
    let units = drives_jit(&calls, host);
    let fiber = m.funcs.iter().any(temen_ir::Func::uses_fibers) || units_make_fibers(m, host);
    let calls_a_guest = || {
        (calls.iter())
            .any(|&(t, o)| may_reach(t, o, host, |t, _| temen_interp::guest_implementable(t)))
    };
    fiber && (units || calls_a_guest())
}

/// [`hold`] on `temen-runtime` (`Engine::Cranelift`).
fn hold_jit(
    m: Arc<Module>,
    entry: FuncIdx,
    args: &[Value],
    fuel: u64,
    mut host: Host,
) -> Result<(HeldDomain, Vec<Value>), (Trap, Box<Host>)> {
    if host.is_durable() {
        return Err((Trap::ThreadFault, Box::new(host)));
    }
    let Some(func) = m.funcs.get(entry as usize) else {
        return Err((Trap::Malformed, Box::new(host)));
    };
    let results: Vec<ValType> = func.results.clone();
    let slots: Vec<i64> = args.iter().copied().map(crate::value_slot).collect();
    let reserved_log2 = temen_ir::default_reserved_log2();
    let window = RootWindow::fresh(&m, reserved_log2);
    if host.begin_activation(fuel, window).is_none() {
        return Err((Trap::ThreadFault, Box::new(host)));
    }

    let table_reserve_log2 = if drives_jit(&host_calls(&m), &host) {
        8
    } else {
        0
    };
    let (cfg, std_pb, _stolen_procs) = match crate::runtime_bridge::translate_host_to_runtime(
        &m,
        reserved_log2,
        table_reserve_log2,
        fuel,
        true,
        false,
        &mut host,
    ) {
        Ok(pair) => pair,
        Err(_) => {
            let _ = host.release_memory();
            host.release_pipe_ends();
            return Err((Trap::ThreadFault, Box::new(host)));
        }
    };

    // `compile_cranelift` always emits IR-anchored fuel safepoints, so even if `entry` runs with
    // `fuel = u64::MAX`, subsequent `call_held` activations can lend a finite fuel budget.
    let engine = match compile_cranelift(&m) {
        Ok(e) => e,
        Err(_) => {
            let _ = host.release_memory();
            host.release_pipe_ends();
            return Err((Trap::ThreadFault, Box::new(host)));
        }
    };

    let mut session = match DomainSession::new(engine, cfg) {
        Ok(s) => s,
        Err(t) => {
            let _ = host.release_memory();
            host.release_pipe_ends();
            return Err((map_kernel_trap(t), Box::new(host)));
        }
    };
    crate::runtime_bridge::note_cutover();
    match session.start_held(entry, &slots) {
        Ok(r) => {
            let values = results
                .iter()
                .zip(r)
                .map(|(&t, v)| crate::typed(t, v))
                .collect();
            let held = JitHeld {
                session,
                std_pb,
                host: Mutex::new(Some(host)),
            };
            Ok((HeldDomain::of(Box::new(held)), values))
        }
        Err(t) => {
            drop(session);
            let _ = host.release_memory();
            host.release_pipe_ends();
            Err((map_kernel_trap(t), Box::new(host)))
        }
    }
}

fn map_kernel_trap(t: temen_kernel::Trap) -> Trap {
    match t {
        temen_kernel::Trap::Exit(c) => Trap::Exit(c),
        other => Trap::from_code(other.code()).unwrap_or(Trap::ThreadFault),
    }
}

/// A domain held on `temen-runtime` (`Engine::Cranelift`): [`DomainSession`] owns the live
/// `DomainWorld` and shared `HeldGate` until [`HeldEngine::finish`] ends it.
struct JitHeld {
    session: DomainSession,
    std_pb: Arc<StdPowerbox>,
    host: Mutex<Option<Host>>,
}

impl HeldEngine for JitHeld {
    fn call(&self, export: u32, op: u32, args: &[i64], fuel: &mut u64) -> Reply {
        match self.session.call_held(export, op, args, fuel) {
            HeldCallOutcome::Results(v) => Reply::Results(v),
            HeldCallOutcome::Failed(e) => Reply::Failed(e),
        }
    }

    fn finish(&mut self) -> Option<(Host, Option<Trap>)> {
        let mut host = self
            .host
            .get_mut()
            .unwrap_or_else(|e| e.into_inner())
            .take()?;
        let trap = self.session.finish_held().map(map_kernel_trap);
        host.stdout.extend_from_slice(&self.std_pb.take_stdout());
        host.stderr.extend_from_slice(&self.std_pb.take_stderr());
        let no_end_post = host.release_memory();
        debug_assert!(no_end_post.is_none());
        host.release_pipe_ends();
        Some((host, trap))
    }

    fn executor(&self) -> Executor {
        Executor::Jit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a [`decline_case`] module's one function holds.
    #[derive(Clone, Copy, Default)]
    struct Holds {
        cont: bool,
        jit: bool,
        guest_call: bool,
        import: Option<temen_interp::BoundImport>,
        rebindable: bool,
        dynamic: bool,
    }

    /// A module whose function 0 holds the ops `h` names (a `cont.new` over function 1,
    /// a `call.cap` on `Jit`, one on a guest-interned id, a `call.import` through import
    /// 0, a `call.import.dyn`), over a host with import 0 bound as `h.import` says. Parsed and
    /// verified, never run: [`fiber_may_call_in`] reads only the code and the bindings.
    fn decline_case(h: Holds) -> bool {
        let mut body = String::new();
        if h.cont {
            body += "  vf = i32.const 1\n  vsp = i64.const 4096\n  vk = cont.new vf vsp\n";
        }
        if h.jit {
            body += "  vjh = i32.const 0\n  vjz = i64.const 0\n  vj = call.cap 11 3 (i64) -> (i64) vjh (vjz)\n";
        }
        if h.guest_call {
            body += "  vqh = i32.const 0\n  vq = call.cap 268435456 0 () -> (i64) vqh ()\n";
        }
        if h.import.is_some() {
            body += "  vi = call.import 0 ()\n";
        }
        if h.dynamic {
            body += "  vdh = i32.const 0\n  vd = call.import.dyn 1.kept vdh ()\n";
        }
        let src = format!(
            "memory 16\ntype 0 func () -> (i64)\ntype 1 interface {{ kept: 0 }}\nimport 0 \"k\" () -> (i64){mode}\nfunc () -> (i64) {{\nblock 0 () {{\n{body}  vr = i64.const 0\n  return vr\n  }}\n}}\nfunc (i64, i64) -> (i64) {{\nblock 0 (vsp: i64, varg: i64) {{\n  return varg\n  }}\n}}\n",
            mode = if h.rebindable { " rebindable" } else { "" },
        );
        let m = temen_text::parse_module(&src).expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let mut host = Host::new();
        host.set_import_bindings(h.import.into_iter().collect());
        fiber_may_call_in(&m, &host)
    }

    /// #3080 (review T1) — [`fiber_may_call_in`]'s truth table, read on the rule itself. `hold` asks
    /// `jit_proc::serves` first, which declines a rebindable slot and a `call.import.dyn` through the
    /// same `may_reach` arms, so a `hold` row cannot reach the fiber rule's own arms for them.
    #[test]
    fn a_fiber_may_call_in_when_a_fiber_can_exist_and_its_code_may_call_a_guest() {
        use temen_interp::BoundImport;
        use temen_ir::cap_id::{GUEST_IMPL_BASE, HOST_PROC};
        let fibers = Holds {
            cont: true,
            ..Holds::default()
        };
        let cases = [
            ("cont.*, no Jit, no guest call", fibers, false),
            (
                "Jit, no cont.*, no hosting grant",
                Holds {
                    jit: true,
                    ..Holds::default()
                },
                false,
            ),
            (
                "cont.* and a rebindable slot",
                Holds {
                    import: Some(BoundImport {
                        type_id: GUEST_IMPL_BASE,
                        op: 0,
                        handle: 0,
                        bound: false,
                        rebindable: true,
                    }),
                    rebindable: true,
                    ..fibers
                },
                true,
            ),
            (
                "cont.* and a call.import.dyn",
                Holds {
                    dynamic: true,
                    ..fibers
                },
                true,
            ),
            (
                "cont.* and an import bound to a guest id",
                Holds {
                    import: Some(BoundImport::required(GUEST_IMPL_BASE, 0, 1)),
                    ..fibers
                },
                true,
            ),
            (
                "cont.* and an import bound for good to a host capability",
                Holds {
                    import: Some(BoundImport::required(HOST_PROC, 0, 1)),
                    ..fibers
                },
                false,
            ),
        ];
        for (name, holds, declines) in cases {
            assert_eq!(decline_case(holds), declines, "{name}");
        }
    }

    /// #2990 — calling into a held domain after it ended is refused with `CAP_REVOKED` (`-EBADF`),
    /// touching nothing of the closed run.
    #[test]
    fn a_call_through_the_site_after_the_run_returned_reads_nothing_of_the_run() {
        let m = temen_text::parse_module(
            "memory 16
type 0 func () -> (i64)
type 1 interface { one: 0 }
export 0 interface \"svc\" 1 { one: 0 }
func () -> (i64) {
block 0 () {
  vr = i64.const 1
  return vr
  }
}
",
        )
        .expect("parse");
        temen_verify::verify_module(&m).expect("verify");
        let engine = compile_cranelift(&m).expect("compile");
        let cfg = temen_runtime::RunConfig {
            mode: temen_runtime::RunMode::Parallel,
            held: true,
            ..temen_runtime::RunConfig::default()
        };
        let mut session = DomainSession::new(engine, cfg).expect("session");
        assert_eq!(session.start_held(0, &[]), Ok(vec![1]));
        assert_eq!(session.finish_held(), None);
        assert!(session.is_held_closed());
        let mut fuel = u64::MAX;
        for _ in 0..8 {
            assert_eq!(
                session.call_held(0, 0, &[], &mut fuel),
                HeldCallOutcome::Failed(temen_ir::errno::EBADF),
                "a call into a dead domain is refused"
            );
        }
    }
}
