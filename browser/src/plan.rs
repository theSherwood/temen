//! **A run as data** (#1720, decision C of #1717): the nodes a generated root guest spawns, each as a
//! detached §14 child in its own window, and the capabilities each is granted **by name** — plus the
//! one generator that turns that plan into the root's Temen IR.
//!
//! The root is ordinary guest code. Every spawn and grant it makes goes through an op-17 spawn record
//! and a grant record, so it is verified and confined like any other guest, and the generator that writes it is
//! not trusted: a wrong plan produces a root the verifier or the spawn refuses, never authority the
//! host did not grant. What the root may hand out is exactly what [`Plan::root_args`] granted it.
//!
//! The plan is also the document a guest graph-runner would read (#1717, option B), so moving the
//! generation into a guest later changes where this runs, not what it reads.

use temen_ir::Module;
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{compile_bytecode, Engine, GrantKind, InitialGrant, RunConfig, RunMode};

/// The root's own window: grant records, the capability names they point at, and each node's argv
/// payload, all above the NULL guard (#1094). A plan that does not fit is refused, not truncated.
pub const ROOT_WINDOW_LOG2: u8 = 16;

const GUARD: u64 = temen_ir::POWERBOX_NULL_GUARD;
/// Each pipe's `fds` pair as the mint self-op writes it (`[read: i32][write: i32]`, 8 bytes).
const PIPE_BASE: u64 = GUARD + 512;
/// Grant records (16 bytes each: `{name_off: u32, name_len: u32, handle: u32, flags: u32}`).
const REC_BASE: u64 = GUARD + 1024;
/// One 16-byte name slot per root capability, shared by every record that grants it, then two per
/// pipe (the names its ends are granted under).
const NAME_BASE: u64 = GUARD + 2048;
/// One op-17 spawn record per node ([`temen_ir::SPAWN_REC_LEN`] bytes each).
const SPAWN_BASE: u64 = GUARD + 4096;
/// The nodes' argv payloads, back to back.
const ARGV_BASE: u64 = GUARD + 8192;
const SLOT: u64 = 16;

/// A run: the root's own capabilities, and the nodes it spawns and joins.
pub struct Plan {
    /// The capabilities the root holds, by name, in the order it takes them (after its budget).
    /// A node reaches one only if its [`Node::grants`] names it.
    pub caps: Vec<String>,
    /// Spawned in order, then joined in order; the root returns the last node's result.
    pub nodes: Vec<Node>,
    /// Stream edges between nodes.
    pub pipes: Vec<Pipe>,
}

/// Where a grant record's handle comes from in the root: one of its params, or an `i32` in its window
/// (a pipe end the mint wrote).
enum Handle {
    Param(usize),
    At(u64),
}

/// A stream edge (#1807): a pipe the root mints, whose write end node `from` is granted under
/// `from_name` and whose read end node `to` is granted under `to_name` — typically `"stdout"` to
/// `"stdin"`, so each node runs unchanged. The root closes its own copies of both ends once every node
/// is spawned, so the reader sees EOF when the writer exits. A pipe parks its reader (or a writer on a
/// full pipe), so a plan with pipes needs a scheduler that parks: the cooperative bytecode engine.
pub struct Pipe {
    pub from: usize,
    pub from_name: String,
    pub to: usize,
    pub to_name: String,
}

/// One §14 child: a module the host grants the root (func 0 is its entry), run detached (op 17) in
/// a fresh window paid from the root's budget.
pub struct Node {
    /// The node's window, `1 << window_log2` bytes.
    pub window_log2: u8,
    /// Carried as the spawn-time args payload, seeded at the child's `module_args_base()`.
    pub argv: Vec<String>,
    /// The node's §3e environment (`KEY=VALUE` entries), in the same payload after `argv`.
    pub env: Vec<Vec<u8>>,
    /// The root capabilities this node is granted, by name: its whole powerbox.
    pub grants: Vec<String>,
}

impl Plan {
    /// One node granted every root capability, in order: the nim phase driver's shape.
    pub fn single(window_log2: u8, argv: &[&str], caps: &[&str]) -> Plan {
        let owned = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        Plan {
            caps: owned(caps),
            nodes: vec![Node {
                window_log2,
                argv: owned(argv),
                env: Vec::new(),
                grants: owned(caps),
            }],
            pipes: Vec::new(),
        }
    }

    /// The root guest's Temen IR text. Its params are `(inst, module_0 … module_{n-1}, budget, cap_0 …)`
    /// — the order [`root_args`](Self::root_args) builds. It joins every node and returns how the last
    /// one ended, `(status, value)` as its join answers it (#2066), which [`outcome`] reads back. `Err`
    /// names what does not fit or resolve.
    pub fn root_src(&self) -> Result<String, String> {
        let n = self.nodes.len();
        if n == 0 {
            return Err("a plan spawns at least one node".into());
        }
        // Name slots: each root capability's, then each pipe's two end names.
        let names: Vec<&String> = self
            .caps
            .iter()
            .chain(self.pipes.iter().flat_map(|p| [&p.from_name, &p.to_name]))
            .collect();
        if NAME_BASE + names.len() as u64 * SLOT > SPAWN_BASE {
            return Err(format!("{} capability names do not fit", names.len()));
        }
        if SPAWN_BASE + n as u64 * temen_ir::SPAWN_REC_LEN as u64 > ARGV_BASE {
            return Err(format!("{n} nodes' spawn records do not fit"));
        }
        if PIPE_BASE + self.pipes.len() as u64 * 8 > REC_BASE {
            return Err(format!("{} pipes do not fit", self.pipes.len()));
        }
        if self.pipes.iter().any(|p| p.from >= n || p.to >= n) {
            return Err("a pipe names a node the plan does not have".into());
        }
        // Plain ASCII so the name is its own data literal.
        let mut data = String::new();
        for (i, name) in names.iter().enumerate() {
            let ok = !name.is_empty()
                && name.len() as u64 <= SLOT
                && name
                    .bytes()
                    .all(|b| b.is_ascii_graphic() && b != b'"' && b != b'\\');
            if !ok {
                return Err(format!(
                    "capability name {name:?} is not a short ASCII word"
                ));
            }
            data.push_str(&format!(
                "data {} \"{name}\"\n",
                NAME_BASE + i as u64 * SLOT
            ));
        }
        // Each node's §3e args payload: `[argc: u32][envc: u32]`, then its NUL-terminated args and env.
        let mut argv_at = Vec::with_capacity(n);
        let mut off = ARGV_BASE;
        for node in &self.nodes {
            let args: Vec<&[u8]> = node.argv.iter().map(|a| a.as_bytes()).collect();
            let env: Vec<&[u8]> = node.env.iter().map(Vec::as_slice).collect();
            let blob = temen_ir::write_args_blob(&args, &env);
            let esc: String = blob.iter().map(|b| format!("\\x{b:02x}")).collect();
            data.push_str(&format!("data {off} \"{esc}\"\n"));
            argv_at.push((off, blob.len()));
            off += blob.len() as u64;
        }
        if off > 1u64 << ROOT_WINDOW_LOG2 {
            return Err("the nodes' argv does not fit the root's window".into());
        }
        // Mint every pipe first (the self-op writes its `[read][write]` handles at its fds slot). A
        // failed mint leaves the slot zeroed — the root's own Instantiator, which no grant can carry —
        // so the spawn that names it refuses: fail closed.
        let mut records = String::new();
        for p in 0..self.pipes.len() {
            records.push_str(&format!(
                "  pf{p} = i64.const {fds}\n  pz{p} = i32.const 0\n  \
                 pm{p} = call.cap 4294967295 16 (i64) -> (i32) pz{p} (pf{p})\n",
                fds = PIPE_BASE + p as u64 * 8,
            ));
        }
        // Grant records, each node's contiguous: word0 = {name_off | name_len << 32}, then the handle
        // (the root's param for a capability, or a pipe end read back from its fds slot).
        let mut first_rec = Vec::with_capacity(n);
        let mut rec_n = Vec::with_capacity(n);
        let mut r = 0u64;
        for (k, node) in self.nodes.iter().enumerate() {
            first_rec.push(REC_BASE + r * SLOT);
            // (name slot, handle): the node's root capabilities, then its pipe ends.
            let mut grants: Vec<(usize, Handle)> = Vec::new();
            for name in &node.grants {
                let Some(i) = self.caps.iter().position(|c| c == name) else {
                    return Err(format!(
                        "a node is granted {name:?}, which the root does not hold"
                    ));
                };
                grants.push((i, Handle::Param(2 + n + i)));
            }
            for (p, pipe) in self.pipes.iter().enumerate() {
                let slot = self.caps.len() + 2 * p;
                let fds = PIPE_BASE + p as u64 * 8;
                if pipe.from == k {
                    grants.push((slot, Handle::At(fds + 4)));
                }
                if pipe.to == k {
                    grants.push((slot + 1, Handle::At(fds)));
                }
            }
            let mut seen = std::collections::BTreeSet::new();
            for (slot, handle) in &grants {
                let name = names[*slot];
                if !seen.insert(name) {
                    return Err(format!("a node is granted {name:?} twice"));
                }
                let roff = REC_BASE + r * SLOT;
                let w0 = (NAME_BASE + *slot as u64 * SLOT) | ((name.len() as u64) << 32);
                let (load, hv) = match handle {
                    Handle::Param(i) => (String::new(), format!("v{i}")),
                    Handle::At(at) => (
                        format!("  la{roff} = i64.const {at}\n  hv{roff} = i32.load la{roff}\n"),
                        format!("hv{roff}"),
                    ),
                };
                records.push_str(&format!(
                    "  xr{roff} = i64.const {w0}\n  or{roff} = i64.const {roff}\n  i64.store or{roff} xr{roff}\n\
                     {load}  h{roff} = i64.extend_i32_u {hv}\n  oh{roff} = i64.const {hoff}\n  \
                     i64.store oh{roff} h{roff}\n",
                    hoff = roff + 8,
                ));
                r += 1;
            }
            rec_n.push(grants.len());
        }
        if REC_BASE + r * SLOT > NAME_BASE {
            return Err(format!("{r} grant records do not fit"));
        }
        // Spawn every node (op 17: its own window, paid from the budget), then join every node.
        let sfx = |k: usize| {
            if k == 0 {
                String::new()
            } else {
                format!("_{k}")
            }
        };
        let mut body = String::new();
        for (k, node) in self.nodes.iter().enumerate() {
            let s = sfx(k);
            let at = SPAWN_BASE + k as u64 * temen_ir::SPAWN_REC_LEN as u64;
            let rec = temen_ir::SpawnRec {
                size_log2: node.window_log2 as i64,
                grants_ptr: first_rec[k],
                grants_n: rec_n[k] as u64,
                args: (argv_at[k].0, argv_at[k].1 as u64),
                ..temen_ir::SpawnRec::default()
            };
            let (seg, stores) =
                spawn_rec_ir(at, &rec, &format!("v{}", 1 + k), &format!("v{}", 1 + n));
            data.push_str(&seg);
            body.push_str(&format!(
                "{stores}  vrp{s} = i64.const {at}\n  vh{s} = call.cap 6 17 (i64) -> (i32) v0 (vrp{s})\n"
            ));
        }
        // Every node holds its own ends now; drop the root's, so a reader sees EOF when its writer exits.
        for p in 0..self.pipes.len() {
            let fds = PIPE_BASE + p as u64 * 8;
            for (end, at) in [("r", fds), ("w", fds + 4)] {
                body.push_str(&format!(
                    "  ca{end}{p} = i64.const {at}\n  ch{end}{p} = i32.load ca{end}{p}\n  \
                     cc{end}{p} = call.cap 0 2 () -> (i64) ch{end}{p} ()\n"
                ));
            }
        }
        for k in 0..n {
            let s = sfx(k);
            body.push_str(&format!(
                "  vs{s}, vr{s} = call.cap 6 1 (i32) -> (i64, i64) v0 (vh{s})\n"
            ));
        }
        let params = 2 + n + self.caps.len();
        let sig = vec!["i32"; params].join(", ");
        let bparams = (0..params)
            .map(|i| format!("v{i}: i32"))
            .collect::<Vec<_>>()
            .join(", ");
        Ok(format!(
            "memory {ROOT_WINDOW_LOG2}\n{data}func ({sig}) -> (i64, i64) {{\nblock 0 ({bparams}) {{\n{records}{body}  \
             return vs{last}, vr{last}\n  }}\n}}\n",
            last = sfx(n - 1),
        ))
    }

    /// Append the root's own grants (`Instantiator`, one `Module` per node, and the unbounded
    /// budget) onto `cfg.initial_grants` after `cfg`'s existing grants, returning its args in the
    /// order [`root_src`](Self::root_src)'s params declare: `inst`, the modules, the budget, then
    /// `cap_handles` (already populated in `cfg.initial_grants`, one handle per [`Plan::caps`] name).
    ///
    /// The budget is unbounded on its own level: it pays for each node's window and for what the node
    /// grows past it (#1909), so a node grows as freely as it would at the root, bounded by its own
    /// memory, not by its declared size.
    pub fn root_grants_and_args(
        &self,
        cfg: &mut RunConfig,
        modules: &[Engine],
        cap_handles: &[i32],
    ) -> Vec<i64> {
        debug_assert_eq!(modules.len(), self.nodes.len());
        debug_assert_eq!(cap_handles.len(), self.caps.len());
        let mut push = |kind: GrantKind| -> i32 {
            let slot = cfg.initial_grants.len() as u32;
            cfg.initial_grants.push(InitialGrant {
                name: String::new(),
                kind,
            });
            temen_ir::handles::pack(slot, 1)
        };
        let inst = push(GrantKind::Instantiator);
        let mods: Vec<i32> = modules
            .iter()
            .map(|e| push(GrantKind::Module(e.clone())))
            .collect();
        let budget = push(GrantKind::BudgetLimits(Limits::default()));
        std::iter::once(inst)
            .chain(mods)
            .chain(std::iter::once(budget))
            .chain(cap_handles.iter().copied())
            .map(i64::from)
            .collect()
    }
}

/// An op-17 spawn record `rec` at window offset `at` of a guest being generated: the data segment that
/// holds its bytes, and the stores that fill its `module` and `budget` fields from the `i32` registers
/// `modh` and `budget` (handles are only known at run time).
pub fn spawn_rec_ir(
    at: u64,
    rec: &temen_ir::SpawnRec,
    modh: &str,
    budget: &str,
) -> (String, String) {
    let esc: String = rec.encode().iter().map(|b| format!("\\x{b:02x}")).collect();
    let stores = format!(
        "  rm{at} = i64.const {m}\n  i32.store rm{at} {modh}\n  rb{at} = i64.const {b}\n  \
         i32.store rb{at} {budget}\n",
        m = at + temen_ir::SpawnRec::MODULE_AT,
        b = at + temen_ir::SpawnRec::BUDGET_AT
    );
    (format!("data {at} \"{esc}\"\n"), stores)
}

/// How the last node ended, from what the root returns ([`Plan::root_src`]): its result if it returned,
/// else the trap it ended in — the run's outcome is the node's, as a node's join answers it (#2066).
/// A root that itself trapped ends the run with its trap.
pub fn outcome(root: ContextExit) -> ContextExit {
    match root {
        ContextExit::Returned(vals) => match vals.as_slice() {
            [0, value] => ContextExit::Returned(vec![*value]),
            [status, _] => {
                ContextExit::Trapped(Trap::from_code(*status).unwrap_or(Trap::Malformed))
            }
            _ => ContextExit::Trapped(Trap::Malformed),
        },
        other => other,
    }
}

/// Run `plan` to completion on `temen-runtime` (Cooperative mode): generate the root, grant it
/// [`Plan::root_grants_and_args`] over `cfg` (which already holds `cap_handles`), and return the
/// last node's outcome ([`outcome`]). The nodes run as the root's detached children, interleaved,
/// so a pipe's reader can wait for its writer.
pub fn run(
    plan: &Plan,
    modules: &[&Module],
    mut cfg: RunConfig,
    cap_handles: &[i32],
) -> Result<Vec<i64>, Trap> {
    let src = plan.root_src().map_err(|_| Trap::Malformed)?;
    let root = temen_text::parse_module(&src).map_err(|_| Trap::Malformed)?;
    let root_eng = compile_bytecode(&root).map_err(|_| Trap::Malformed)?;
    let mut node_engs = Vec::with_capacity(modules.len());
    for m in modules {
        node_engs.push(compile_bytecode(m).map_err(|_| Trap::Malformed)?);
    }
    let args = plan.root_grants_and_args(&mut cfg, &node_engs, cap_handles);
    cfg.mode = RunMode::Cooperative;
    let out = temen_runtime::run(root_eng, 0, &args, cfg);
    match outcome(out.exit) {
        ContextExit::Returned(vals) => Ok(vals),
        ContextExit::Exited(code) => Err(Trap::Exit(code)),
        ContextExit::Trapped(t) => Err(t),
    }
}
