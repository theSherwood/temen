//! FORK.md §8.5 slice 2 — the fork offer bound to a **separate-module child's named `fork` import** by
//! the child-manifest binder, rather than discovered with `self.resolve`. This is the binding half a
//! compiled-C `fork()` needs: chibicc emits a `call.import "fork"` in a *separate* module (its own
//! program), and the spawn's `bind_child_manifest` must route that slot to the live fork offer.
//! The capstone (`fork_manager.rs`) proved the *substrate*; this proves the *binding*, so swapping the
//! hand-written guest for a chibicc one is a frontend change, not a runtime one.
//!
//! Two things had to be true and one was not:
//! - The guest must be a **separate module** so the manifest binder runs at all — a same-module child
//!   just inherits the parent's bindings. A compiled-C command is always its own module, so this is
//!   the realistic shape.
//! - `bind_child_manifest`'s named-offer step used to resolve only wired `offer_func`s
//!   (`Binding::Offer`). The fork offer minted by `child_offer` is a **live-callee** offer
//!   (`Binding::LiveImpl` — a call parks the caller on the server's serve loop), which `resolve_offer`
//!   does not return, so a named `fork` import could not bind to it. The binder now also matches a
//!   LiveImpl offer by signature (it is name-less at that layer) and binds the slot; `call.import` then
//!   rides the same caller-parking path `self.resolve` + `call.cap` did.
//!
//! Topology (manager root = 0, server = 1, guest = 2, twin = 3): the manager (its own module) spawns the
//! server (a same-module `svc.wait` loop whose handler runs pid-mode `clone_caller`), mints a
//! `child_offer` over its `fork` export, then spawns the **guest module** detached, re-granting BOTH the
//! fork offer (named `"fork"`, the guest's import name) and the forkable posix libc (named `"libc"`), and
//! joins. The guest calls `fork()` **through its import** (retrying on the `-EAGAIN` serve/park race —
//! the `while ((pid = fork()) < 0)` shell idiom, see ISSUES.md I68/I53), both copies `write(1, &ret, 8)`
//! through the shared libc, and it returns the fork result. Parent sees the twin's pid (3), the twin
//! sees 0; both writes land in the ONE shared libc memfs. Interp only (the serve substrate is
//! eval-loop-only).

#[path = "../../temen-runtime/tests/support/rec.rs"]
mod rec;

use temen_ir::{handles, SpawnRec};
use temen_kernel::{ContextExit, Limits};
use temen_runtime::{compile_bytecode, run, GrantKind, InitialGrant, RunConfig, RunMode};
use temen_text::parse_module;
use temen_verify::verify_module;

/// The manager program: `main(inst, libc, guestmod, budget, server)` spawns the server, mints the fork
/// offer, builds a 2-entry grant list {`"fork"` → offer, `"libc"` → libc} at window offset 16640
/// (above the #1094 NULL guard), spawns the guest module, and joins it. Server = func 1, handler = func 2.
const MANAGER: &str = r#"
memory 19
type 0 func (i64) -> (i64)
type 1 interface { op: 0 }
export 0 interface "fork" 1 { op: 2 }
data 16684 "fork"
data 16694 "libc"
func (i32, i32, i64, i32, i32) -> (i64) {
block 0 (v0: i32, vlibc: i32, vgmod: i64, vbud: i32, vsrv: i32) {
  q0m = i64.const 17544
  i32.store q0m vsrv
  q0b = i64.const 17548
  i32.store q0b vbud
  q0p = i64.const 17536
  vs = call.cap 6 0 (i64) -> (i32) v0 (q0p)
  vz0 = i64.const 0
  vforkoff = call.cap 6 5 (i32, i64) -> (i32) v0 (vs, vz0)
  va0 = i64.const 16640
  vnp0 = i32.const 16684
  i32.store va0 vnp0
  va1 = i64.const 16644
  vfour = i32.const 4
  i32.store va1 vfour
  va2 = i64.const 16648
  i32.store va2 vforkoff
  va3 = i64.const 16656
  vnp1 = i32.const 16694
  i32.store va3 vnp1
  va4 = i64.const 16660
  i32.store va4 vfour
  va5 = i64.const 16664
  i32.store va5 vlibc
  vgm = i32.wrap_i64 vgmod
  qgm = i64.const 17672
  i32.store qgm vgm
  qgb = i64.const 17676
  i32.store qgb vbud
  qgp = i64.const 17664
  vg = call.cap 6 0 (i64) -> (i32) v0 (qgp)
  vjg_st, vjg = call.cap 6 1 (i32) -> (i64, i64) v0 (vg)
  return vjg
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1()
  }
block 1 () {
  vz = i32.const 0
  vn = call.cap 4294967295 9 () -> (i64) vz ()
  br 1()
  }
}
func (i64) -> (i64) {
block 0 (vx: i64) {
  vz = i32.const 0
  vzero = i64.const 0
  vt = call.cap 4294967295 10 (i64) -> (i64) vz (vzero)
  return vt
  }
}
"#;

/// [`MANAGER`] with its spawn records, both detached and paid from the manager's budget: the server
/// at 17536 (the manager's child image of its func 1, #2219, its last argument), and the guest at
/// 17664 (entry 0 of the module the manager writes in), granted `"fork"` and `"libc"` by the list
/// at 16640.
fn manager() -> String {
    let guest = SpawnRec {
        grants_ptr: 16640,
        grants_n: 2,
        ..SpawnRec::default()
    };
    format!(
        "{MANAGER}{}{}",
        rec::segment(17536, &SpawnRec::default()),
        rec::segment(17664, &guest)
    )
}

/// The guest program (its own module, entry 0): resolve `"libc"` by name, call `fork()` **through the
/// named import** (retrying while it returns `< 0` — the `-EAGAIN` serve/park race, I68), write the
/// 8-byte result through libc fd 1, return it.
const GUEST: &str = r#"
memory 15
type 0 func (i64) -> (i64)
import 0 func "fork" 0
data 17408 "libc"
func (i64) -> (i64) {
block 0 (v0: i64) {
  vp0 = i64.const 17408
  vl4 = i64.const 4
  vlibc = self.resolve vp0 vl4
  br 1(vlibc)
  }
block 1 (vlibc: i32) {
  varg = i64.const 0
  vr = call.import 0 (varg)
  vzero = i64.const 0
  vforkfail = i64.lt_s vr vzero
  br_if vforkfail 1(vlibc) 2(vlibc, vr)
  }
block 2 (vlibc: i32, vr: i64) {
  vp16 = i64.const 17416
  i64.store vp16 vr
  vfd1 = i64.const 1
  veight = i64.const 8
  vw = call.cap 268435456 0 (i64, i64, i64) -> (i64) vlibc (vfd1, vp16, veight)
  return vr
  }
}
"#;

#[test]
fn a_childs_named_fork_import_binds_to_the_live_fork_offer_and_forks_twice() {
    let manager = parse_module(&manager()).expect("parse manager");
    verify_module(&manager).expect("verify manager");
    let guest = parse_module(GUEST).expect("parse guest");
    verify_module(&guest).expect("verify guest");
    let server = temen_ir::child_image_at(&manager, 1).expect("server image");

    for mode in [RunMode::Cooperative, RunMode::Parallel] {
        let win = 1u64 << 19;
        let posix = temen_posix::Posix::new_runtime(win / 2, win, Vec::new());
        let mut cfg = RunConfig {
            mode,
            limits: Limits {
                fuel: 40_000_000,
                ..Limits::default()
            },
            ..RunConfig::default()
        };
        posix.configure_run(&mut cfg);
        // slot 0 = "posix" (from configure_run)
        let libc_slot = 0u32;
        let inst_slot = cfg.initial_grants.len() as u32;
        cfg.initial_grants.push(InitialGrant {
            name: "inst".into(),
            kind: GrantKind::Instantiator,
        });
        let gmod_slot = cfg.initial_grants.len() as u32;
        cfg.initial_grants.push(InitialGrant {
            name: "guest".into(),
            kind: GrantKind::Module(compile_bytecode(&guest).expect("compile guest")),
        });
        let budget_slot = cfg.initial_grants.len() as u32;
        cfg.initial_grants.push(InitialGrant {
            name: "budget".into(),
            kind: GrantKind::BudgetLimits(Limits {
                mem: 64 << 20,
                ..Limits::default()
            }),
        });
        let server_slot = cfg.initial_grants.len() as u32;
        cfg.initial_grants.push(InitialGrant {
            name: "server".into(),
            kind: GrantKind::Module(compile_bytecode(&server).expect("compile server")),
        });

        let args = [
            i64::from(handles::pack(inst_slot, 1)),
            i64::from(handles::pack(libc_slot, 1)),
            i64::from(handles::pack(gmod_slot, 1)),
            i64::from(handles::pack(budget_slot, 1)),
            i64::from(handles::pack(server_slot, 1)),
        ];
        let eng = compile_bytecode(&manager).expect("compile manager");
        let r = run(eng, 0, &args, cfg).exit;
        let pid = match r {
            ContextExit::Returned(ref vs) if vs.len() == 1 && vs[0] > 0 => vs[0],
            other => panic!("{mode:?}: expected positive twin pid, got {other:?}"),
        };

        let out = posix.stdout();
        assert_eq!(
            out.len(),
            16,
            "{mode:?}: two 8-byte writes reached the shared libc stdout"
        );
        let mut vals: Vec<i64> = out
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        vals.sort();
        assert_eq!(
            vals,
            vec![0, pid],
            "{mode:?}: child wrote 0, parent wrote its pid ({pid}) — fork bound through the child module's named import"
        );
    }
}
