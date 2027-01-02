//! **#2220 — a parent grants a capability into its running child** (`Instantiator.grant`, op 19):
//! `grant(child, handle)` re-grants `handle`, resolved in the parent's powerbox, into the powerbox of
//! a detached child that is already running or parked, with the spawn grants' policy, and answers
//! the child's index of it. The parent tells the child the index itself, here through a word of a
//! region it pre-mapped into the child at the spawn; the child gains no operation. INVARIANTS #3
//! already sanctions the transfer: the granter holds both ends.
//!
//! Every case runs on the tree-walk oracle, the cooperative, parallel and debug bytecode drivers
//! ([`drivers::ALL`]) and the Cranelift JIT, and each must give the oracle's answer.
//!
//! A granted index depends on what the child minted meanwhile (a grant takes the lowest free slot of
//! the child's table), so no case pins one: each child learns its index from its parent.

use std::sync::Arc;

use temen_ir::{Module, SpawnRec};
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{
    compile_bytecode, compile_cranelift, run, Engine, GrantKind, InitialGrant, RunConfig, RunMode,
};

use crate::rec;

/// Where the first spawn record sits, and the second's: above the durable control words (rec.rs).
const REC_A: u64 = 17408;
const REC_B: u64 = 17504;
/// The mailbox region: mapped here in the parent, and pre-mapped at the same offset into each child.
/// Each child waits on its word for the index of what its parent grants it.
const MAILBOX: u64 = 65536;
/// Where the parent maps the region it grants, and where a child maps it once granted.
const GRANTED: u64 = 131072;
/// The mailbox word a child posts once it runs, which its parent waits for before it grants.
const READY: u64 = 24;
/// Where a parent keeps its `Instantiator`, child and region handles across its own wait: a block
/// sees only its own values and parameters.
const SAVED: u64 = 20480;
/// Where the name `"budget"` sits, by which a detached child resolves the budget that paid for it.
const BUDGET_NAME: u64 = 17664;
/// Where a parent names its child functions: the name of the `i`th at `NAMES + 16 * i`. Each is
/// exported under it, and [`setup_config`] grants the function's child image by it.
const NAMES: u64 = 17680;
/// Where a child keeps the grant list that hands it its own child's image.
const GRANTS: u64 = 17728;

fn module(src: &str) -> Module {
    let m = temen_text::parse_module(src).expect("parse");
    temen_verify::verify_module(&m).expect("verify");
    m
}

fn compile_for(m: &Module, jit: bool) -> Engine {
    if jit {
        compile_cranelift(m).expect("compile jit")
    } else {
        compile_bytecode(m).expect("compile bytecode")
    }
}

/// Build the parent's native `temen-runtime` config: its `Instantiator` (slot 0), `AddressSpace`
/// over its 256 KiB window (slot 1), a 2 MiB `Budget` (slot 2), and the child image of each
/// exported function under its export name. Regions use OS shared memory so the JIT can alias them.
fn setup_config(m: &Module, jit: bool, mode: RunMode) -> (RunConfig, [i64; 3]) {
    let mut grants = vec![
        InitialGrant {
            name: "inst".into(),
            kind: GrantKind::Instantiator,
        },
        InitialGrant {
            name: "aspace".into(),
            kind: GrantKind::AddressSpace {
                base: 0,
                size: 1 << 18,
            },
        },
        InitialGrant {
            name: "budget".into(),
            kind: GrantKind::BudgetLimits(Limits {
                fuel: u64::MAX,
                mem: 1 << 21,
                tasks: u64::MAX,
                lanes: u32::MAX,
            }),
        },
    ];
    for e in &m.exports {
        let image = temen_ir::child_image_at(m, e.func).expect("child image");
        grants.push(InitialGrant {
            name: e.name.clone(),
            kind: GrantKind::Module(compile_for(&image, jit)),
        });
    }
    let cfg = RunConfig {
        mode,
        initial_grants: grants,
        region_factory: Some(Arc::new(temen_run::new_runtime_shared_region)),
        ..RunConfig::default()
    };
    let h = |slot: u32| i64::from(temen_ir::handles::pack(slot, 1));
    (cfg, [h(0), h(1), h(2)])
}

type Want = Result<i64, Trap>;

fn ok(v: i64) -> Want {
    Ok(v)
}

fn trapped(t: Trap) -> Want {
    Err(t)
}

fn run_on(m: &Module, jit: bool, mode: RunMode) -> Want {
    let m = Arc::new(m.clone());
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let eng = compile_for(&m, jit);
        let (cfg, args) = setup_config(&m, jit, mode);
        let out = run(eng, 0, &args, cfg);
        let _ = tx.send(out.exit);
    });
    match rx
        .recv_timeout(std::time::Duration::from_secs(60))
        .expect("run hung")
    {
        ContextExit::Returned(v) => Ok(v[0]),
        ContextExit::Trapped(t) => Err(t),
        other => panic!("ended as {other:?}"),
    }
}

/// `m` gives `want` on cooperative bytecode, parallel bytecode, and the Cranelift JIT.
fn agree_everywhere(what: &str, m: &Module, want: &Want) {
    for (label, jit, mode) in [
        ("bytecode-coop", false, RunMode::Cooperative),
        ("bytecode-par", false, RunMode::Parallel),
        ("cranelift-jit", true, RunMode::Parallel),
    ] {
        assert_eq!(run_on(m, jit, mode), *want, "{what}: {label}");
    }
}

// ---- Text-IR pieces. Each takes a register prefix `p`, so two uses in one function do not clash.

/// Mint a 64 KiB region through `vas` into register `r`, and map it at `at` of the window.
fn mint_and_map(p: &str, r: &str, at: u64) -> String {
    format!(
        "  {p}len = i64.const 65536\n  {p}h = call.cap 3 4 (i64) -> (i64) vas ({p}len)\n\
         \x20 {r} = i32.wrap_i64 {p}h\n  {p}at = i64.const {at}\n  {p}z = i64.const 0\n\
         \x20 {p}prot = i32.const 3\n\
         \x20 {p}m = call.cap 4 0 (i64, i64, i64, i32) -> (i64) {r} ({p}at, {p}z, {p}len, {p}prot)\n"
    )
}

/// Resolve the child image a parent named `name`, its `i`th, into register `dst`.
fn image(p: &str, i: u64, name: &str, dst: &str) -> String {
    format!(
        "  {p}np = i64.const {}\n  {p}nl = i64.const {}\n  {dst} = self.resolve {p}np {p}nl\n",
        NAMES + 16 * i,
        name.len()
    )
}

/// Spawn the module in register `module` by the record at `rec_at`, paid from `vbud`, into register
/// `dst`; with `mailbox`, that region is pre-mapped into the child.
fn spawn(p: &str, rec_at: u64, module: &str, mailbox: Option<&str>, dst: &str) -> String {
    let region = mailbox.map_or(String::new(), |r| {
        format!(
            "  {p}ra = i64.const {}\n  i32.store {p}ra {r}\n",
            rec_at + SpawnRec::REGION_AT
        )
    });
    format!(
        "  {p}ma = i64.const {}\n  i32.store {p}ma {module}\n\
         \x20 {p}ba = i64.const {}\n  i32.store {p}ba vbud\n{region}  {p}rp = i64.const {rec_at}\n\
         \x20 {dst} = call.cap 6 0 (i64) -> (i32) vinst ({p}rp)\n",
        rec_at + SpawnRec::MODULE_AT,
        rec_at + SpawnRec::BUDGET_AT
    )
}

/// `grant(child, handle, name_ptr, name_len)` (op 6) into register `dst`.
fn grant(p: &str, child: &str, handle: &str, dst: &str) -> String {
    format!(
        "  {p}h = i64.extend_i32_s {handle}\n\
         \x20 {p}np = i64.const {NAMES}\n\
         \x20 {p}nl = i64.const 1\n\
         \x20 {dst} = call.cap 6 6 (i32, i64, i64, i64) -> (i32) vinst ({child}, {p}h, {p}np, {p}nl)\n"
    )
}

/// Store the `i32` register `v` at `at` and wake whoever waits on it.
fn post(p: &str, at: u64, v: &str) -> String {
    format!(
        "  {p}a = i64.const {at}\n  i32.atomic.store {p}a {v}\n  {p}c = i32.const 1\n\
         \x20 {p}n = atomic.notify {p}a {p}c\n"
    )
}

/// Store the `i32` registers `regs` at [`SAVED`] on, for [`restore`] in a later block.
fn save(regs: &[&str]) -> String {
    regs.iter()
        .enumerate()
        .map(|(i, r)| {
            let at = SAVED + 4 * i as u64;
            format!("  sv{i} = i64.const {at}\n  i32.store sv{i} {r}\n")
        })
        .collect()
}

/// Load the `i32` registers [`save`] stored, under the same names.
fn restore(regs: &[&str]) -> String {
    regs.iter()
        .enumerate()
        .map(|(i, r)| {
            let at = SAVED + 4 * i as u64;
            format!("  rs{i} = i64.const {at}\n  {r} = i32.load rs{i}\n")
        })
        .collect()
}

/// Blocks `first` to `first + 3` of a function: wait until the `i32` at `at` is nonzero, then branch
/// to block `done` with it. The function enters by `br {first}(k)`, `k` the number of 100 ms waits it
/// allows; when they run out it returns -1000, so a child its parent never wakes ends rather than
/// hangs the run.
fn await_word(p: &str, at: u64, first: u32, done: u32) -> String {
    let (wait, gave_up, sleep) = (first + 1, first + 2, first + 3);
    format!(
        "block {first} ({p}k: i64) {{
  {p}a = i64.const {at}
  {p}v = i32.atomic.load {p}a
  {p}z = i32.const 0
  {p}set = i32.ne {p}v {p}z
  br_if {p}set {done}({p}v) {wait}({p}k)
}}
block {wait} ({p}k1: i64) {{
  {p}z1 = i64.const 0
  {p}out = i64.eq {p}k1 {p}z1
  br_if {p}out {gave_up}() {sleep}({p}k1)
}}
block {gave_up} () {{
  {p}bad = i64.const -1000
  return {p}bad
}}
block {sleep} ({p}k3: i64) {{
  {p}a3 = i64.const {at}
  {p}e = i32.const 0
  {p}to = i64.const 100000000
  {p}w = i32.atomic.wait {p}a3 {p}e {p}to
  {p}one = i64.const 1
  {p}k4 = i64.sub {p}k3 {p}one
  br {first}({p}k4)
}}
"
    )
}

/// A child that posts `1` at mailbox word [`READY`], then waits on mailbox word
/// `slot` for the index of a region, maps it at [`GRANTED`] and returns the `i64` there, plus a
/// million times the map's status.
fn child_reads_granted(slot: u64) -> String {
    format!(
        "func (i64) -> (i64) {{
block 0 (v0: i64) {{
  vone = i32.const 1
{ready}  wn = i64.const 100
  br 1(wn)
}}
{wait}block 5 (vh: i32) {{
  vlen = i64.const 65536
  vat = i64.const {GRANTED}
  vz = i64.const 0
  vprot = i32.const 3
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vh (vat, vz, vlen, vprot)
  vword = i64.load vat
  vmil = i64.const 1000000
  vst = i64.mul vm vmil
  vr = i64.add vword vst
  return vr
  }}
}}
",
        ready = post("r", MAILBOX + READY, "vone"),
        wait = await_word("w", MAILBOX + slot, 1, 5),
    )
}

/// A child that returns 7.
const CHILD_RETURNS_7: &str = "func (i64) -> (i64) {
block 0 (v0: i64) {
  v7 = i64.const 7
  return v7
  }
}
";

/// A child that spins until it is killed.
const CHILD_SPINS: &str = "func (i64) -> (i64) {
block 0 (v0: i64) {
  br 1()
}
block 1 () {
  br 1()
  }
}
";

/// A parent `(i32 inst, i32 aspace, i32 budget) -> i64` whose block 0 runs `body` and returns `vr`,
/// over the records `recs` and the name a child resolves its `"budget"` by, with the child functions
/// `children` after it, each exported under its name ([`NAMES`]).
fn parent(recs: &[(u64, SpawnRec)], body: &str, children: &[(&str, &str)]) -> String {
    let recs: String = recs.iter().map(|(at, r)| rec::segment(*at, r)).collect();
    let mut names = String::new();
    let mut exports = String::new();
    let mut funcs = String::new();
    for (i, (name, func)) in children.iter().enumerate() {
        names.push_str(&format!("data {} \"{name}\"\n", NAMES + 16 * i as u64));
        exports.push_str(&format!("export {i} func \"{name}\" {}\n", i + 1));
        funcs.push_str(func);
    }
    format!(
        "memory 18
data {BUDGET_NAME} \"budget\"
{names}{recs}{exports}func (i32, i32, i32) -> (i64) {{
block 0 (vinst: i32, vas: i32, vbud: i32) {{
{body}  return vr
  }}
}}
{funcs}"
    )
}

/// The record of a child whose mailbox is pre-mapped at [`MAILBOX`].
fn mailbox_rec() -> SpawnRec {
    SpawnRec {
        child_off: MAILBOX,
        ..SpawnRec::default()
    }
}

/// #2220 — a running detached child receives a region its parent granted it: the parent writes a word
/// into the region and waits until the child has posted that it runs; then it grants the region and
/// posts the index in the mailbox the child waits on. The child maps the region and returns the word.
#[test]
fn a_running_child_maps_a_region_its_parent_granted_it() {
    let held = ["vinst", "vch", "vreg"];
    let body = format!(
        "{}{}  vword = i64.const 4242\n  vwat = i64.const {GRANTED}\n  i64.store vwat vword\n\
         {}{}{}  wn = i64.const 100\n  br 1(wn)\n}}\n{}block 5 (vready: i32) {{\n{}{}{}\
         \x20 vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)\n",
        mint_and_map("m", "vm", MAILBOX),
        mint_and_map("g", "vreg", GRANTED),
        image("i", 0, "child", "vmod"),
        spawn("s", REC_A, "vmod", Some("vm"), "vch"),
        save(&held),
        await_word("w", MAILBOX + READY, 1, 5),
        restore(&held),
        grant("q", "vch", "vreg", "vgot"),
        post("p", MAILBOX, "vgot"),
    );
    let m = module(&parent(
        &[(REC_A, mailbox_rec())],
        &body,
        &[("child", &child_reads_granted(0))],
    ));
    agree_everywhere("a grant into a running child", &m, &ok(4242));
}

/// #2220 — the grant holds one level down (INVARIANTS #14, nesting): the root spawns child C and joins
/// it; C, a detached child, does what [`a_running_child_maps_a_region_its_parent_granted_it`]'s parent
/// does, through its own starter `AddressSpace` and the `"budget"` that paid for it, granting a region
/// into its own running child G, which returns the word C wrote there. The root hands C the image of
/// G by the grant list of C's spawn, under the name the program exports it by, `"grandchild"`.
#[test]
fn a_detached_child_grants_into_its_own_running_child() {
    let held = ["vinst", "vch", "vreg"];
    let root = format!(
        "{}{}{}{}  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)\n",
        image("c", 0, "child", "vcm"),
        image("g", 1, "grandchild", "vgm"),
        rec::grant("gl", GRANTS, NAMES + 16, "grandchild".len(), "vgm"),
        spawn("s", REC_A, "vcm", None, "vch"),
    );
    let c = format!(
        "func (i64, i64) -> (i64) {{
block 0 (v0: i64, v1: i64) {{
  vinst = i32.wrap_i64 v0
  vas = i32.wrap_i64 v1
  vnp = i64.const {name}
  vnl = i64.const 6
  vbud = self.resolve vnp vnl
{}{}  vword = i64.const 4242
  vwat = i64.const {GRANTED}
  i64.store vwat vword
{}{}{}  wn = i64.const 100
  br 1(wn)
}}
{}block 5 (vready: i32) {{
{}{}{}  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)
  return vr
  }}
}}
",
        mint_and_map("m", "vm", MAILBOX),
        mint_and_map("g", "vreg", GRANTED),
        image("i", 1, "grandchild", "vgm"),
        spawn("s", REC_B, "vgm", Some("vm"), "vch"),
        save(&held),
        await_word("w", MAILBOX + READY, 1, 5),
        restore(&held),
        grant("q", "vch", "vreg", "vgot"),
        post("p", MAILBOX, "vgot"),
        name = BUDGET_NAME,
    );
    let with_grandchild = SpawnRec {
        grants_ptr: GRANTS,
        grants_n: 1,
        ..SpawnRec::default()
    };
    let m = module(&parent(
        &[(REC_A, with_grandchild), (REC_B, mailbox_rec())],
        &root,
        &[("child", &c), ("grandchild", &child_reads_granted(0))],
    ));
    agree_everywhere("a grant from a detached child into its own", &m, &ok(4242));
}

/// #2220 — a parent connects two running children by granting both one region, and they rendezvous on
/// it: child A writes 77 into the region and wakes the word it posts there; child B waits on that word
/// and returns what A wrote. The parent returns `A * 1000 + B`.
#[test]
fn two_running_children_rendezvous_on_a_region_their_parent_granted_both() {
    let body = format!(
        "{}{}{}{}{}{}{}{}{}{}  vja_st, vja = call.cap 6 1 (i32) -> (i64, i64) vinst (vca)\n\
         \x20 vjb_st, vjb = call.cap 6 1 (i32) -> (i64, i64) vinst (vcb)\n  vk = i64.const 1000\n\
         \x20 vx = i64.mul vja vk\n  vr = i64.add vx vjb\n",
        mint_and_map("m", "vm", MAILBOX),
        mint_and_map("g", "vreg", GRANTED),
        image("ia", 0, "a", "vma"),
        spawn("sa", REC_A, "vma", Some("vm"), "vca"),
        image("ib", 1, "b", "vmb"),
        spawn("sb", REC_B, "vmb", Some("vm"), "vcb"),
        grant("qa", "vca", "vreg", "vga"),
        grant("qb", "vcb", "vreg", "vgb"),
        post("pa", MAILBOX, "vga"),
        post("pb", MAILBOX + 8, "vgb"),
    );
    // A: wait for its index, map the region, write 77 behind the flag word, raise the flag.
    let a = format!(
        "func (i64) -> (i64) {{
block 0 (v0: i64) {{
  wn = i64.const 100
  br 1(wn)
}}
{wait}block 5 (vh: i32) {{
  vlen = i64.const 65536
  vat = i64.const {GRANTED}
  vz = i64.const 0
  vprot = i32.const 3
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vh (vat, vz, vlen, vprot)
  vdat = i64.const {data}
  v77 = i64.const 77
  i64.store vdat v77
  vone = i32.const 1
{flag}  vr = i64.const 1
  return vr
  }}
}}
",
        wait = await_word("w", MAILBOX, 1, 5),
        data = GRANTED + 8,
        flag = post("f", GRANTED, "vone"),
    );
    // B: wait for its index, map the region, wait for A's flag there, return what A wrote.
    let b = format!(
        "func (i64) -> (i64) {{
block 0 (v0: i64) {{
  wn = i64.const 100
  br 1(wn)
}}
{wait}block 5 (vh: i32) {{
  vlen = i64.const 65536
  vat = i64.const {GRANTED}
  vz = i64.const 0
  vprot = i32.const 3
  vm = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vh (vat, vz, vlen, vprot)
  wn2 = i64.const 100
  br 6(wn2)
}}
{flag}block 10 (vf: i32) {{
  vdat = i64.const {data}
  vr = i64.load vdat
  return vr
  }}
}}
",
        wait = await_word("w", MAILBOX + 8, 1, 5),
        flag = await_word("x", GRANTED, 6, 10),
        data = GRANTED + 8,
    );
    let m = module(&parent(
        &[(REC_A, mailbox_rec()), (REC_B, mailbox_rec())],
        &body,
        &[("a", &a), ("b", &b)],
    ));
    agree_everywhere("two children meeting on a granted region", &m, &ok(1077));
}

/// The body of a parent that spawns its child (no mailbox) by [`REC_A`], runs `before`, grants it a
/// region, then runs `after`: `grant * 1000 + vj`, which `before` or `after` defines.
fn grant_between(before: &str, after: &str) -> String {
    format!(
        "{}{}{}{before}{}{after}  vg64 = i64.extend_i32_s vgot\n  vk = i64.const 1000\n\
         \x20 vx = i64.mul vg64 vk\n  vr = i64.add vx vj\n",
        mint_and_map("g", "vreg", GRANTED),
        image("i", 0, "child", "vmod"),
        spawn("s", REC_A, "vmod", None, "vch"),
        grant("q", "vch", "vreg", "vgot"),
    )
}

/// `poll` the child `vch` until it has ended, leaving it for its `join`; what follows runs in a block
/// that keeps `vinst`, `vch` and `vreg`.
const POLL_UNTIL_IT_ENDS: &str = "  br 1(vinst, vch, vreg)
}
block 1 (vinst: i32, vch: i32, vreg: i32) {
  vp = call.cap 6 2 (i32) -> (i32) vinst (vch)
  vz = i32.const 0
  vrun = i32.eq vp vz
  br_if vrun 1(vinst, vch, vreg) 2(vinst, vch, vreg)
}
block 2 (vinst: i32, vch: i32, vreg: i32) {
";

/// #2220 — a grant to a child that has ended fails `-EINVAL`: one that returned, which `poll` saw end
/// and left for its `join` (`grant * 1000 + value`), and one that was killed, which its `join` reaped
/// (`grant * 1000 + status`, the join answering `THREAD_FAULT`, #2066).
#[test]
fn a_grant_to_an_ended_child_fails() {
    let returned = module(&parent(
        &[(REC_A, SpawnRec::default())],
        &grant_between(
            POLL_UNTIL_IT_ENDS,
            "  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)\n",
        ),
        &[("child", CHILD_RETURNS_7)],
    ));
    agree_everywhere(
        "a grant after the child returned",
        &returned,
        &ok(-22 * 1000 + 7),
    );
    let killed = module(&parent(
        &[(REC_A, SpawnRec::default())],
        &grant_between(
            "  vk1 = call.cap 6 4 (i32) -> (i32) vinst (vch)\n\
             \x20 vj, vj_v = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)\n",
            "",
        ),
        &[("child", CHILD_SPINS)],
    ));
    agree_everywhere(
        "a grant after the child was killed",
        &killed,
        &ok(-22 * 1000 + temen_ir::trap_code::THREAD_FAULT),
    );
}

/// #2220 — a forged handle faults as a spawn grant's does (`CapFault`), and so does a handle no spawn
/// may grant (the parent's `AddressSpace`, which names its own window's coordinates): the handle is
/// checked before the child, so the answer does not depend on how far the child has got.
#[test]
fn a_handle_no_spawn_could_grant_faults() {
    for (what, handle) in [
        ("a forged handle", "  vforged = i32.const 1193046\n"),
        (
            "the parent's AddressSpace",
            "  vforged = i32.add vas vzero\n",
        ),
    ] {
        let body = format!(
            "  vzero = i32.const 0\n{}{}{handle}{}  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)\n",
            image("i", 0, "child", "vmod"),
            spawn("s", REC_A, "vmod", None, "vch"),
            grant("q", "vch", "vforged", "vgot"),
        );
        let m = module(&parent(
            &[(REC_A, SpawnRec::default())],
            &body,
            &[("child", CHILD_RETURNS_7)],
        ));
        agree_everywhere(what, &m, &trapped(Trap::CapFault));
    }
}

/// #2220 — a grant into a child whose table is full fails `-EMFILE`: the parent grants one region
/// into a running child until it is refused, then releases the child (mailbox word 16) and joins
/// it. It returns `errno * 1_000_000_000 + grants * 1000 + join`. A fresh detached child holds four
/// of its table's 1,024 slots — its `Instantiator`, `AddressSpace`, `"budget"` and the pre-mapped
/// mailbox — so 1,020 grants land.
#[test]
fn a_grant_into_a_full_table_fails_emfile() {
    let body = format!(
        "{}{}{}{}  vn0 = i64.const 0\n  br 1(vinst, vch, vreg, vn0)\n}}
block 1 (vi: i32, vc: i32, vh: i32, vn: i64) {{
  vh64 = i64.extend_i32_s vh
  vnp = i64.const {NAMES}
  vnl = i64.const 1
  vg = call.cap 6 6 (i32, i64, i64, i64) -> (i32) vi (vc, vh64, vnp, vnl)
  vz = i32.const 0
  vneg = i32.lt_s vg vz
  br_if vneg 3(vi, vc, vg, vn) 2(vi, vc, vh, vn)
}}
block 2 (vi2: i32, vc2: i32, vh2: i32, vn2: i64) {{
  vone = i64.const 1
  vn3 = i64.add vn2 vone
  br 1(vi2, vc2, vh2, vn3)
}}
block 3 (vi3: i32, vc3: i32, vg3: i32, vn4: i64) {{
  vgo = i32.const 1
{}  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vi3 (vc3)
  vg64 = i64.extend_i32_s vg3
  vmil = i64.const 1000000000
  vx = i64.mul vg64 vmil
  vk = i64.const 1000
  vy = i64.mul vn4 vk
  vxy = i64.add vx vy
  vr = i64.add vxy vj
",
        mint_and_map("m", "vm", MAILBOX),
        mint_and_map("g", "vreg", GRANTED),
        image("i", 0, "child", "vmod"),
        spawn("s", REC_A, "vmod", Some("vm"), "vch"),
        post("p", MAILBOX + 16, "vgo"),
    );
    let child = format!(
        "func (i64) -> (i64) {{
block 0 (v0: i64) {{
  wn = i64.const 100
  br 1(wn)
}}
{wait}block 5 (vgo: i32) {{
  v7 = i64.const 7
  return v7
  }}
}}
",
        wait = await_word("w", MAILBOX + 16, 1, 5),
    );
    let m = module(&parent(
        &[(REC_A, mailbox_rec())],
        &body,
        &[("child", &child)],
    ));
    agree_everywhere(
        "grants until the child's table is full",
        &m,
        // 1024-slot child powerbox minus 5 starter slots (self, instantiator, addrspace, budget, exit).
        &ok(-24 * 1_000_000_000 + 1019 * 1000 + 7),
    );
}

/// #3372 — `Instantiator::grant(child, handle, name_ptr, name_len)` rejects an empty name
/// (`-EINVAL`), invalid UTF-8 (`-EINVAL`), and an out-of-bounds name pointer (`-EFAULT`) without
/// trapping the caller.
#[test]
fn grant_validates_name_ptr_len_and_utf8() {
    // Write 0xFF 0xFE (invalid UTF-8) at SAVED + 64, then test all three invalid cases in order.
    let bad_utf8_at = SAVED + 64;
    let body = format!(
        "{}{}{}{}\
         \x20 vba = i64.const {bad_utf8_at}\n\
         \x20 vbad = i32.const 65279\n\
         \x20 i32.store vba vbad\n\
         \x20 vh = i64.extend_i32_s vreg\n\
         \x20 vnp = i64.const {NAMES}\n\
         \x20 vzero = i64.const 0\n\
         \x20 ve1 = call.cap 6 6 (i32, i64, i64, i64) -> (i32) vinst (vch, vh, vnp, vzero)\n\
         \x20 vtwo = i64.const 2\n\
         \x20 ve2 = call.cap 6 6 (i32, i64, i64, i64) -> (i32) vinst (vch, vh, vba, vtwo)\n\
         \x20 voob = i64.const 536870912\n\
         \x20 vone = i64.const 1\n\
         \x20 ve3 = call.cap 6 6 (i32, i64, i64, i64) -> (i32) vinst (vch, vh, voob, vone)\n\
         \x20 vgo = i32.const 1\n{}\
         \x20 vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)\n\
         \x20 ve1_64 = i64.extend_i32_s ve1\n\
         \x20 ve2_64 = i64.extend_i32_s ve2\n\
         \x20 ve3_64 = i64.extend_i32_s ve3\n\
         \x20 vmul = i64.const 1000000\n\
         \x20 vk = i64.const 1000\n\
         \x20 vt1 = i64.mul ve1_64 vmul\n\
         \x20 vt2 = i64.mul ve2_64 vk\n\
         \x20 vt12 = i64.add vt1 vt2\n\
         \x20 vr = i64.add vt12 ve3_64\n",
        mint_and_map("m", "vm", MAILBOX),
        mint_and_map("g", "vreg", GRANTED),
        image("i", 0, "child", "vmod"),
        spawn("s", REC_A, "vmod", Some("vm"), "vch"),
        post("p", MAILBOX + 16, "vgo"),
    );
    let child = format!(
        "func (i64) -> (i64) {{
block 0 (v0: i64) {{
  wn = i64.const 100
  br 1(wn)
}}
{wait}block 5 (vgo: i32) {{
  v7 = i64.const 7
  return v7
  }}
}}
",
        wait = await_word("w", MAILBOX + 16, 1, 5),
    );
    let m = module(&parent(
        &[(REC_A, mailbox_rec())],
        &body,
        &[("child", &child)],
    ));
    // -EINVAL (-22) for empty name, -EINVAL (-22) for invalid UTF-8, -EFAULT (-14) for OOB ptr.
    agree_everywhere(
        "grant name validation",
        &m,
        &ok(-22 * 1_000_000 + -22 * 1000 + -14),
    );
}

/// #3372 — a dynamically granted capability is registered in the child's name map so the child can
/// locate it via `self.resolve(name)` (and receives the exact handle returned to the parent), AND
/// non-builtin `CapKind::Host` capabilities can be dynamically re-granted into a running child.
#[test]
fn grant_registers_name_for_resolve_and_allows_custom_host_cap() {
    use temen_kernel::{CapOutcome, ContextId, DomainId};
    use temen_runtime::{CapHandler, CapRouter, GuestMem};

    struct DoubleCap;
    impl CapHandler for DoubleCap {
        fn call(
            &self,
            _domain: DomainId,
            _ctx: ContextId,
            _handle: i32,
            _type_id: u32,
            op: u32,
            args: &[i64],
            _mem: Option<&dyn GuestMem>,
        ) -> CapOutcome {
            if op == 0 && args.len() == 1 {
                CapOutcome::Ready(vec![args[0].wrapping_mul(2)])
            } else {
                CapOutcome::Ready(vec![-22])
            }
        }
    }

    const CUSTOM_CAP_TYPE: u32 = 0x1000_0042;
    const CUSTOM_NAME_AT: u64 = 17800; // "dyn_dbl" (7 bytes)

    let child_src = format!(
        "func (i64) -> (i64) {{
block 0 (v0: i64) {{
  wn = i64.const 100
  br 1(wn)
}}
{wait}block 5 (vgranted_h: i32) {{
  vnp = i64.const {CUSTOM_NAME_AT}
  vnl = i64.const 7
  vresolved = self.resolve vnp vnl
  vsame = i32.eq vresolved vgranted_h
  br_if vsame 6(vresolved) 7()
}}
block 6 (vh: i32) {{
  v21 = i64.const 21
  vans = call.cap {CUSTOM_CAP_TYPE} 0 (i64) -> (i64) vh (v21)
  return vans
}}
block 7 () {{
  vbad = i64.const -999
  return vbad
}}
}}
",
        wait = await_word("w", MAILBOX + 16, 1, 5),
    );

    let body = format!(
        "{}{}{}\
         \x20 vnp = i64.const {CUSTOM_NAME_AT}\n\
         \x20 vnl = i64.const 7\n\
         \x20 vhost = self.resolve vnp vnl\n\
         \x20 vhost64 = i64.extend_i32_s vhost\n\
         \x20 vgh = call.cap 6 6 (i32, i64, i64, i64) -> (i32) vinst (vch, vhost64, vnp, vnl)\n{}\
         \x20 vj_st, vr = call.cap 6 1 (i32) -> (i64, i64) vinst (vch)\n",
        mint_and_map("m", "vm", MAILBOX),
        image("i", 0, "child", "vmod"),
        spawn("s", REC_A, "vmod", Some("vm"), "vch"),
        post("p", MAILBOX + 16, "vgh"),
    );

    // Put `"dyn_dbl"` in the module's data section so both parent and child see it at CUSTOM_NAME_AT.
    let base_src = parent(&[(REC_A, mailbox_rec())], &body, &[("child", &child_src)]);
    let full_src = base_src.replacen(
        "memory 18\n",
        &format!("memory 18\ndata {CUSTOM_NAME_AT} \"dyn_dbl\"\n"),
        1,
    );
    let m = module(&full_src);

    for (label, jit, mode) in [
        ("bytecode-coop", false, RunMode::Cooperative),
        ("bytecode-par", false, RunMode::Parallel),
        ("cranelift-jit", true, RunMode::Parallel),
    ] {
        let eng = compile_for(&m, jit);
        let (mut cfg, args) = setup_config(&m, jit, mode);
        let mut router = CapRouter::new();
        router.route_handle(CUSTOM_CAP_TYPE, 1, Arc::new(DoubleCap));
        cfg.caps = Arc::new(router);
        cfg.initial_grants.push(InitialGrant {
            name: "dyn_dbl".into(),
            kind: GrantKind::Host {
                type_id: CUSTOM_CAP_TYPE,
                inner_handle: 1,
            },
        });
        let out = run(eng, 0, &args, cfg);
        assert_eq!(out.exit, ContextExit::Returned(vec![42]), "{label}");
    }
}
