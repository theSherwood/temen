//! **A run as data** (#1720, #1807, #1721, #3364, decision C of #1717): the nodes a generated root
//! guest spawns, each as a detached §14 child in its own window, the capabilities each is granted
//! **by name**, and the edges between them (`Pipe`, `SharedRegion`, `Offer`) — plus the single
//! generator that turns that plan into the root's verified Temen IR, `CoopPump`/`Parallel` runners,
//! and the canonical version-1 JSON FFI (`temen_plan_*`).
//!
//! The root is ordinary guest code. Every spawn, region, offer, budget split, and grant it makes
//! goes through verified IR ops, so the generator is not trusted: a wrong plan produces a root the
//! verifier or the runtime refuses, never authority the host did not grant. What the root may hand
//! out is exactly what [`Plan::root_grants_and_args`] granted it.
//!
//! The plan is also the document a guest graph-runner would read (#1717, option B), so moving the
//! generation into a guest later changes where this runs, not what it reads.

use std::collections::BTreeSet;
use std::sync::Arc;

use temen_ir::{cap_id, Module};
use temen_kernel::{ContextExit, Limits, Trap};
use temen_runtime::{
    compile_bytecode, CapHandler, CoopPump, Engine, GrantKind, InitialGrant, RunConfig, RunMode,
    StdPowerbox, STD_HANDLE_EXIT, STD_HANDLE_STDERR, STD_HANDLE_STDIN, STD_HANDLE_STDOUT,
};

use crate::{
    host_slice, set_last_exit_code, set_last_status, stash_err, stash_out, STATUS_DECODE_ERR,
    STATUS_EXIT, STATUS_OK, STATUS_TRAP, STATUS_UNSUPPORTED,
};

/// The single canonical JSON plan schema version (`INVARIANTS.md` #13: one live form).
pub const PLAN_DOC_VERSION: i64 = 1;

/// The root's own window: grant records, the capability names they point at, and each node's argv
/// payload, all above the NULL guard (#1094). A plan that does not fit is refused, not truncated.
pub const ROOT_WINDOW_LOG2: u8 = 16;

const GUARD: u64 = temen_ir::POWERBOX_NULL_GUARD;
/// Each pipe's `fds` pair as the mint self-op writes it (`[read: i32][write: i32]`, 8 bytes).
const PIPE_BASE: u64 = GUARD + 512;
/// Grant records (16 bytes each: `{name_off: u32, name_len: u32, handle: u32, flags: u32}`).
const REC_BASE: u64 = GUARD + 1024;
/// One 16-byte name slot per capability / edge endpoint name.
const NAME_BASE: u64 = GUARD + 2048;
/// One op-17 spawn record per node ([`temen_ir::SPAWN_REC_LEN`] bytes each).
const SPAWN_BASE: u64 = GUARD + 4096;
/// The nodes' argv payloads, back to back.
const ARGV_BASE: u64 = GUARD + 8192;
const SLOT: u64 = 16;

/// A run: the root's own capabilities, the nodes it spawns and joins, and the edges wiring them.
#[derive(Clone, Debug, Default)]
pub struct Plan {
    /// The capabilities the root holds, by name, in the order it takes them (after its budget, and
    /// after its `AddressSpace` when [`Self::regions`] is non-empty). A node reaches one only if
    /// its [`Node::grants`] names it.
    pub caps: Vec<String>,
    /// Spawned in order `0..n`, then non-service nodes joined in order; the root returns the last
    /// non-service node's result and kills+joins any `service` nodes afterward.
    pub nodes: Vec<Node>,
    /// Stream edges between nodes (`PipeEnd`).
    pub pipes: Vec<Pipe>,
    /// Bulk shared-memory edges between nodes (`SharedRegion`, #1807).
    pub regions: Vec<Region>,
    /// Capability provider / interposition edges between nodes (`Offer`, #1807).
    pub offers: Vec<Offer>,
}

/// Where a grant record's handle comes from in the root: an SSA `i32` register (root param, minted
/// region, or minted offer), or an `i32` in its window (a pipe end the mint wrote).
enum Handle {
    Reg(String),
    At(u64),
}

/// A stream edge (#1807): a pipe the root mints, whose write end node `from` is granted under
/// `from_name` and whose read end node `to` is granted under `to_name` — typically `"stdout"` to
/// `"stdin"`, so each node runs unchanged. The root closes its own copies of both ends once every
/// node is spawned, so the reader sees EOF when the writer exits.
#[derive(Clone, Debug)]
pub struct Pipe {
    pub from: usize,
    pub from_name: String,
    pub to: usize,
    pub to_name: String,
}

/// One node's endpoint on a [`Region`] bulk-memory edge (#1807).
#[derive(Clone, Debug)]
pub struct RegionGrant {
    pub node: usize,
    pub name: String,
    /// `true` grants the read-write `SharedRegion` handle; `false` attenuates it monotonically via
    /// `SharedRegion::readonly()` (`call.cap 4 6`, `#3272`) before granting.
    pub writable: bool,
}

/// A bulk shared-memory edge (#1807): the root mints a `SharedRegion` of `size_bytes` via
/// `AddressSpace::create_region`, attenuates read-only endpoints via `SharedRegion::readonly()`,
/// grants each endpoint by name, and closes its own handle(s) once every node is spawned.
#[derive(Clone, Debug)]
pub struct Region {
    pub size_bytes: u64,
    pub grants: Vec<RegionGrant>,
}

/// A capability-interposition / live-service edge (#1807): after spawning provider node `from`, the
/// root mints a live offer for `export_idx` via `Instantiator::child_offer(child, export_idx)`
/// (`call.cap 6 5`) and grants it to consumer node `to` under `to_name`. Requires `from < to`
/// (acyclic topological spawn order).
#[derive(Clone, Debug)]
pub struct Offer {
    pub from: usize,
    pub export_idx: u32,
    pub to: usize,
    pub to_name: String,
}

/// Per-node durable budget split (`Budget::split(fuel, mem, tasks)`, `call.cap 10 0`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NodeBudget {
    pub fuel: u64,
    pub mem: u64,
    pub tasks: u64,
}

/// One §14 child: a module the host grants the root (func 0 is its entry), run detached (op 17) in
/// a fresh window paid from the root's budget (or a per-node split [`NodeBudget`]).
#[derive(Clone, Debug)]
pub struct Node {
    /// The node's window, `1 << window_log2` bytes.
    pub window_log2: u8,
    /// Carried as the spawn-time args payload, seeded at the child's `module_args_base()`.
    pub argv: Vec<String>,
    /// The node's §3e environment (`KEY=VALUE` entries), in the same payload after `argv`.
    pub env: Vec<Vec<u8>>,
    /// The root capabilities this node is granted, by name: its whole root-inherited powerbox.
    pub grants: Vec<String>,
    /// Optional per-node budget split from the root's `Budget` before spawn.
    pub budget: Option<NodeBudget>,
    /// Long-running service provider (e.g. a `svc.wait` loop backing an [`Offer`] edge): joined
    /// after all non-service nodes finish, killed first (`Instantiator::kill`) so it reaps cleanly.
    pub service: bool,
}

impl Default for Node {
    fn default() -> Self {
        Self {
            window_log2: 16,
            argv: Vec::new(),
            env: Vec::new(),
            grants: Vec::new(),
            budget: None,
            service: false,
        }
    }
}

/// Inline initial files and directories mounted into the plan's shared `temen-fs` workspace
/// (`#1721`), granted to any node that requests `"fs"` or `"vm_fs"`.
#[derive(Clone, Debug, Default)]
pub struct PlanWorkspace {
    pub files: Vec<(String, Vec<u8>)>,
    pub dirs: Vec<String>,
}

/// A decoded JSON plan document pairing a [`Plan`] with each node's index into the caller's staged
/// module table and an optional initial [`PlanWorkspace`].
#[derive(Clone, Debug)]
pub struct PlanDoc {
    pub plan: Plan,
    pub node_modules: Vec<usize>,
    pub workspace: PlanWorkspace,
}

impl PlanDoc {
    /// Parse a canonical `version: 1` JSON plan document (`INVARIANTS.md` #13).
    pub fn from_json(text: &str) -> Result<Self, String> {
        let root = temen_dap::parse(text).ok_or_else(|| "plan is not valid JSON".to_string())?;
        let version = root
            .get("version")
            .and_then(|v| v.as_i64())
            .ok_or_else(|| "plan must declare integer \"version\"".to_string())?;
        if version != PLAN_DOC_VERSION {
            return Err(format!(
                "unsupported plan version {version} (expected {PLAN_DOC_VERSION})"
            ));
        }

        let mut caps = Vec::new();
        if let Some(arr) = root.get("caps") {
            let items = arr
                .as_array()
                .ok_or_else(|| "\"caps\" must be an array of strings".to_string())?;
            for item in items {
                let s = item
                    .as_str()
                    .ok_or_else(|| "every entry in \"caps\" must be a string".to_string())?;
                caps.push(s.to_string());
            }
        }

        let nodes_arr = root
            .get("nodes")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "plan must declare a \"nodes\" array".to_string())?;
        let mut nodes = Vec::with_capacity(nodes_arr.len());
        let mut node_modules = Vec::with_capacity(nodes_arr.len());
        for (idx, item) in nodes_arr.iter().enumerate() {
            let mod_idx = item
                .get("module")
                .and_then(|v| v.as_i64())
                .and_then(|v| usize::try_from(v).ok())
                .ok_or_else(|| {
                    format!("node {idx} must declare non-negative integer \"module\"")
                })?;
            let window_log2 = match item.get("window_log2") {
                Some(v) => v
                    .as_i64()
                    .and_then(|n| u8::try_from(n).ok())
                    .filter(|&n| n == 0 || (12..=30).contains(&n))
                    .ok_or_else(|| format!("node {idx} has invalid \"window_log2\""))?,
                None => 0,
            };
            let argv = parse_str_list(item.get("argv"), "argv", idx)?;
            let env = parse_str_list(item.get("env"), "env", idx)?
                .into_iter()
                .map(String::into_bytes)
                .collect();
            let grants = parse_str_list(item.get("grants"), "grants", idx)?;
            let service = match item.get("service") {
                Some(v) => v
                    .as_bool()
                    .ok_or_else(|| format!("node {idx} \"service\" must be a boolean"))?,
                None => false,
            };
            let budget = match item.get("budget") {
                Some(v) if !matches!(v, temen_dap::Json::Null) => {
                    let fuel = parse_u64_field(v, "fuel", u64::MAX, idx)?;
                    let mem = parse_u64_field(v, "mem", u64::MAX, idx)?;
                    let tasks = parse_u64_field(v, "tasks", u64::MAX, idx)?;
                    Some(NodeBudget { fuel, mem, tasks })
                }
                _ => None,
            };
            node_modules.push(mod_idx);
            nodes.push(Node {
                window_log2,
                argv,
                env,
                grants,
                budget,
                service,
            });
        }

        let mut pipes = Vec::new();
        if let Some(arr) = root.get("pipes") {
            let items = arr
                .as_array()
                .ok_or_else(|| "\"pipes\" must be an array".to_string())?;
            for (idx, item) in items.iter().enumerate() {
                let from = parse_usize_req(item, "from", "pipe", idx)?;
                let to = parse_usize_req(item, "to", "pipe", idx)?;
                let from_name = item
                    .get("from_name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("stdout")
                    .to_string();
                let to_name = item
                    .get("to_name")
                    .and_then(|v| v.as_str())
                    .unwrap_or("stdin")
                    .to_string();
                pipes.push(Pipe {
                    from,
                    from_name,
                    to,
                    to_name,
                });
            }
        }

        let mut regions = Vec::new();
        if let Some(arr) = root.get("regions") {
            let items = arr
                .as_array()
                .ok_or_else(|| "\"regions\" must be an array".to_string())?;
            for (idx, item) in items.iter().enumerate() {
                let size_bytes = item
                    .get("size_bytes")
                    .and_then(|v| v.as_i64())
                    .and_then(|v| u64::try_from(v).ok())
                    .ok_or_else(|| {
                        format!("region {idx} must declare non-negative \"size_bytes\"")
                    })?;
                let grants_arr = item
                    .get("grants")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| format!("region {idx} must declare a \"grants\" array"))?;
                let mut grants = Vec::with_capacity(grants_arr.len());
                for (gidx, g) in grants_arr.iter().enumerate() {
                    let node = parse_usize_req(g, "node", "region grant", gidx)?;
                    let name = g
                        .get("name")
                        .and_then(|v| v.as_str())
                        .ok_or_else(|| format!("region {idx} grant {gidx} missing \"name\""))?
                        .to_string();
                    let writable = g.get("writable").and_then(|v| v.as_bool()).unwrap_or(true);
                    grants.push(RegionGrant {
                        node,
                        name,
                        writable,
                    });
                }
                regions.push(Region { size_bytes, grants });
            }
        }

        let mut offers = Vec::new();
        if let Some(arr) = root.get("offers") {
            let items = arr
                .as_array()
                .ok_or_else(|| "\"offers\" must be an array".to_string())?;
            for (idx, item) in items.iter().enumerate() {
                let from = parse_usize_req(item, "from", "offer", idx)?;
                let to = parse_usize_req(item, "to", "offer", idx)?;
                let export_idx = item
                    .get("export_idx")
                    .and_then(|v| v.as_i64())
                    .and_then(|v| u32::try_from(v).ok())
                    .unwrap_or(0);
                let to_name = item
                    .get("to_name")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| format!("offer {idx} missing \"to_name\""))?
                    .to_string();
                offers.push(Offer {
                    from,
                    export_idx,
                    to,
                    to_name,
                });
            }
        }

        let mut workspace = PlanWorkspace::default();
        if let Some(ws) = root.get("workspace") {
            if !matches!(ws, temen_dap::Json::Null) {
                let temen_dap::Json::Obj(_) = ws else {
                    return Err("\"workspace\" must be an object".to_string());
                };
                if let Some(files_val) = ws.get("files") {
                    let temen_dap::Json::Obj(entries) = files_val else {
                        return Err(
                            "\"workspace.files\" must be an object mapping path to string"
                                .to_string(),
                        );
                    };
                    for (path, val) in entries {
                        let content = val.as_str().ok_or_else(|| {
                            format!("workspace file {path:?} content must be a string")
                        })?;
                        workspace
                            .files
                            .push((path.clone(), content.as_bytes().to_vec()));
                    }
                }
                if let Some(dirs_val) = ws.get("dirs") {
                    let arr = dirs_val.as_array().ok_or_else(|| {
                        "\"workspace.dirs\" must be an array of strings".to_string()
                    })?;
                    for item in arr {
                        let d = item.as_str().ok_or_else(|| {
                            "every entry in \"workspace.dirs\" must be a string".to_string()
                        })?;
                        workspace.dirs.push(d.to_string());
                    }
                }
            }
        }

        Ok(PlanDoc {
            plan: Plan {
                caps,
                nodes,
                pipes,
                regions,
                offers,
            },
            node_modules,
            workspace,
        })
    }
}

fn parse_str_list(
    field: Option<&temen_dap::Json>,
    name: &str,
    node_idx: usize,
) -> Result<Vec<String>, String> {
    let Some(v) = field else {
        return Ok(Vec::new());
    };
    let arr = v
        .as_array()
        .ok_or_else(|| format!("node {node_idx} \"{name}\" must be an array of strings"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item
            .as_str()
            .ok_or_else(|| format!("node {node_idx} \"{name}\" entries must be strings"))?;
        out.push(s.to_string());
    }
    Ok(out)
}

fn parse_u64_field(
    obj: &temen_dap::Json,
    field: &str,
    default: u64,
    node_idx: usize,
) -> Result<u64, String> {
    match obj.get(field) {
        None | Some(temen_dap::Json::Null) => Ok(default),
        Some(v) => v
            .as_i64()
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| {
                format!("node {node_idx} budget.{field} must be a non-negative integer")
            }),
    }
}

fn parse_usize_req(
    obj: &temen_dap::Json,
    field: &str,
    kind: &str,
    idx: usize,
) -> Result<usize, String> {
    obj.get(field)
        .and_then(|v| v.as_i64())
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| format!("{kind} {idx} must declare non-negative integer \"{field}\""))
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
                budget: None,
                service: false,
            }],
            pipes: Vec::new(),
            regions: Vec::new(),
            offers: Vec::new(),
        }
    }

    /// The root guest's Temen IR text. Its params are:
    /// - `(inst, module_0 … module_{n-1}, budget, cap_0 …)` when [`Self::regions`] is empty;
    /// - `(inst, module_0 … module_{n-1}, budget, addrspace, cap_0 …)` when [`Self::regions`] is
    ///   non-empty — the exact order [`Self::root_grants_and_args`] builds.
    ///
    /// It spawns every node in order `0..n`, closes its own copies of pipe/region handles, joins
    /// every non-service node in order, kills and joins any `service` nodes, and returns how the
    /// last non-service node ended `(status, value)` (#2066), which [`outcome`] reads back. `Err`
    /// names what does not fit or resolve.
    pub fn root_src(&self) -> Result<String, String> {
        let n = self.nodes.len();
        if n == 0 {
            return Err("a plan spawns at least one node".into());
        }
        let Some(last_main) = self.nodes.iter().rposition(|nd| !nd.service) else {
            return Err("a plan must have at least one non-service node".into());
        };
        if self.pipes.iter().any(|p| p.from >= n || p.to >= n) {
            return Err("a pipe names a node the plan does not have".into());
        }
        for (idx, reg) in self.regions.iter().enumerate() {
            if reg.size_bytes == 0 || !reg.size_bytes.is_multiple_of(4096) {
                return Err(format!(
                    "region {idx} size_bytes ({}) must be a positive multiple of 4096",
                    reg.size_bytes
                ));
            }
            if reg.grants.is_empty() {
                return Err(format!("region {idx} must grant at least one node"));
            }
            if reg.grants.iter().any(|g| g.node >= n) {
                return Err("a region names a node the plan does not have".into());
            }
        }
        for o in &self.offers {
            if o.from >= n || o.to >= n {
                return Err("an offer names a node the plan does not have".into());
            }
            if o.from >= o.to {
                return Err(format!(
                    "an offer requires provider ({}) < consumer ({}) in topological spawn order",
                    o.from, o.to
                ));
            }
        }

        // Name slots: root caps, pipe ends, region grant names, offer target names.
        let mut names: Vec<&String> = Vec::new();
        names.extend(self.caps.iter());
        let pipe_name_base = names.len();
        for p in &self.pipes {
            names.push(&p.from_name);
            names.push(&p.to_name);
        }
        let mut reg_grant_slots: Vec<Vec<usize>> = Vec::with_capacity(self.regions.len());
        for reg in &self.regions {
            let mut slots = Vec::with_capacity(reg.grants.len());
            for g in &reg.grants {
                slots.push(names.len());
                names.push(&g.name);
            }
            reg_grant_slots.push(slots);
        }
        let offer_name_base = names.len();
        for o in &self.offers {
            names.push(&o.to_name);
        }

        if NAME_BASE + names.len() as u64 * SLOT > SPAWN_BASE {
            return Err(format!("{} capability names do not fit", names.len()));
        }
        if SPAWN_BASE + n as u64 * temen_ir::SPAWN_REC_LEN as u64 > ARGV_BASE {
            return Err(format!("{n} nodes' spawn records do not fit"));
        }
        if PIPE_BASE + self.pipes.len() as u64 * 8 > REC_BASE {
            return Err(format!("{} pipes do not fit", self.pipes.len()));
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

        let has_regions = !self.regions.is_empty();
        let bud_param = 1 + n;
        let as_param = bud_param + 1;
        let cap_param_base = if has_regions {
            as_param + 1
        } else {
            bud_param + 1
        };

        // Pre-validate every node's grants (root caps + pipes + regions + offers) and assign record offsets.
        let mut node_grants: Vec<Vec<(usize, Handle)>> = Vec::with_capacity(n);
        let mut first_rec = Vec::with_capacity(n);
        let mut rec_n = Vec::with_capacity(n);
        let mut total_recs = 0u64;
        for (k, node) in self.nodes.iter().enumerate() {
            first_rec.push(REC_BASE + total_recs * SLOT);
            let mut grants: Vec<(usize, Handle)> = Vec::new();
            for name in &node.grants {
                let Some(i) = self.caps.iter().position(|c| c == name) else {
                    return Err(format!(
                        "a node is granted {name:?}, which the root does not hold"
                    ));
                };
                grants.push((i, Handle::Reg(format!("v{}", cap_param_base + i))));
            }
            for (p, pipe) in self.pipes.iter().enumerate() {
                let slot = pipe_name_base + 2 * p;
                let fds = PIPE_BASE + p as u64 * 8;
                if pipe.from == k {
                    grants.push((slot, Handle::At(fds + 4)));
                }
                if pipe.to == k {
                    grants.push((slot + 1, Handle::At(fds)));
                }
            }
            for (r_idx, reg) in self.regions.iter().enumerate() {
                for (g_idx, g) in reg.grants.iter().enumerate() {
                    if g.node == k {
                        let reg_var = if g.writable {
                            format!("vreg_{r_idx}")
                        } else {
                            format!("vro_{r_idx}")
                        };
                        grants.push((reg_grant_slots[r_idx][g_idx], Handle::Reg(reg_var)));
                    }
                }
            }
            for (o_idx, offer) in self.offers.iter().enumerate() {
                if offer.to == k {
                    grants.push((
                        offer_name_base + o_idx,
                        Handle::Reg(format!("voff_{o_idx}")),
                    ));
                }
            }
            let mut seen = BTreeSet::new();
            for (slot, _) in &grants {
                let name = names[*slot];
                if !seen.insert(name) {
                    return Err(format!("a node is granted {name:?} twice"));
                }
            }
            rec_n.push(grants.len());
            total_recs += grants.len() as u64;
            node_grants.push(grants);
        }
        if REC_BASE + total_recs * SLOT > NAME_BASE {
            return Err(format!("{total_recs} grant records do not fit"));
        }

        // Mint pipes and SharedRegions up front.
        let mut prelude = String::new();
        for p in 0..self.pipes.len() {
            prelude.push_str(&format!(
                "  pf{p} = i64.const {fds}\n  pz{p} = i32.const 0\n  \
                 pm{p} = call.cap 4294967295 14 (i64) -> (i32) pz{p} (pf{p})\n",
                fds = PIPE_BASE + p as u64 * 8,
            ));
        }
        let mut region_has_ro = Vec::with_capacity(self.regions.len());
        for (r_idx, reg) in self.regions.iter().enumerate() {
            prelude.push_str(&format!(
                "  rsz_{r_idx} = i64.const {sz}\n  \
                 vreg_{r_idx} = call.cap 3 4 (i64) -> (i32) v{as_param} (rsz_{r_idx})\n",
                sz = reg.size_bytes,
            ));
            let needs_ro = reg.grants.iter().any(|g| !g.writable);
            if needs_ro {
                prelude.push_str(&format!(
                    "  vro_{r_idx} = call.cap 4 6 () -> (i32) vreg_{r_idx} ()\n"
                ));
            }
            region_has_ro.push(needs_ro);
        }

        let sfx = |k: usize| {
            if k == 0 {
                String::new()
            } else {
                format!("_{k}")
            }
        };

        // Emit grant records + spawn for each node. When `offers` is empty, emit all grant records
        // before spawning (preserving historical layout); when `offers` is non-empty, emit each
        // node's grant records right before its spawn so `voff_{e}` from earlier providers is live.
        let mut records_ir = String::new();
        let mut body = String::new();
        let emit_node_grants = |out: &mut String, first: u64, grants: &[(usize, Handle)]| {
            for (idx, (slot, handle)) in grants.iter().enumerate() {
                let name = names[*slot];
                let roff = first + idx as u64 * SLOT;
                let w0 = (NAME_BASE + *slot as u64 * SLOT) | ((name.len() as u64) << 32);
                let (load, hv) = match handle {
                    Handle::Reg(r) => (String::new(), r.clone()),
                    Handle::At(at) => (
                        format!("  la{roff} = i64.const {at}\n  hv{roff} = i32.load la{roff}\n"),
                        format!("hv{roff}"),
                    ),
                };
                out.push_str(&format!(
                    "  xr{roff} = i64.const {w0}\n  or{roff} = i64.const {roff}\n  i64.store or{roff} xr{roff}\n\
                     {load}  h{roff} = i64.extend_i32_u {hv}\n  oh{roff} = i64.const {hoff}\n  \
                     i64.store oh{roff} h{roff}\n",
                    hoff = roff + 8,
                ));
            }
        };

        let inline_grants = !self.offers.is_empty();
        if !inline_grants {
            for (k, grants) in node_grants.iter().enumerate() {
                emit_node_grants(&mut records_ir, first_rec[k], grants);
            }
        }

        for (k, node) in self.nodes.iter().enumerate() {
            let s = sfx(k);
            if inline_grants {
                emit_node_grants(&mut body, first_rec[k], &node_grants[k]);
            }
            let bud_var = if let Some(b) = node.budget {
                body.push_str(&format!(
                    "  bf{s} = i64.const {fuel}\n  bm{s} = i64.const {mem}\n  bt{s} = i64.const {tasks}\n  \
                     vbud{s} = call.cap 10 0 (i64, i64, i64) -> (i32) v{bud_param} (bf{s}, bm{s}, bt{s})\n",
                    fuel = b.fuel as i64,
                    mem = b.mem as i64,
                    tasks = b.tasks as i64,
                ));
                format!("vbud{s}")
            } else {
                format!("v{bud_param}")
            };
            let at = SPAWN_BASE + k as u64 * temen_ir::SPAWN_REC_LEN as u64;
            let rec = temen_ir::SpawnRec {
                size_log2: node.window_log2 as i64,
                grants_ptr: first_rec[k],
                grants_n: rec_n[k] as u64,
                args: (argv_at[k].0, argv_at[k].1 as u64),
                ..temen_ir::SpawnRec::default()
            };
            let (seg, stores) = spawn_rec_ir(at, &rec, &format!("v{}", 1 + k), &bud_var);
            data.push_str(&seg);
            body.push_str(&format!(
                "{stores}  vrp{s} = i64.const {at}\n  vh{s} = call.cap 6 0 (i64) -> (i32) v0 (vrp{s})\n"
            ));
            // Mint any Offer edges provided by node `k` immediately so downstream nodes can receive them.
            for (o_idx, offer) in self.offers.iter().enumerate() {
                if offer.from == k {
                    body.push_str(&format!(
                        "  oe_{o_idx} = i64.const {exp}\n  \
                         voff_{o_idx} = call.cap 6 5 (i32, i64) -> (i32) v0 (vh{s}, oe_{o_idx})\n",
                        exp = offer.export_idx,
                    ));
                }
            }
        }

        // Every node holds its own pipe and region handles now; drop the root's copies.
        for p in 0..self.pipes.len() {
            let fds = PIPE_BASE + p as u64 * 8;
            for (end, at) in [("r", fds), ("w", fds + 4)] {
                body.push_str(&format!(
                    "  ca{end}{p} = i64.const {at}\n  ch{end}{p} = i32.load ca{end}{p}\n  \
                     cc{end}{p} = call.cap 0 2 () -> (i64) ch{end}{p} ()\n"
                ));
            }
        }
        for (r_idx, &has_ro) in region_has_ro.iter().enumerate() {
            body.push_str(&format!(
                "  rc_{r_idx} = call.cap 4 4 () -> (i64) vreg_{r_idx} ()\n"
            ));
            if has_ro {
                body.push_str(&format!(
                    "  rcro_{r_idx} = call.cap 4 4 () -> (i64) vro_{r_idx} ()\n"
                ));
            }
        }

        // Join every non-service node in order, then kill + join any service nodes.
        for (k, node) in self.nodes.iter().enumerate() {
            if !node.service {
                let s = sfx(k);
                body.push_str(&format!(
                    "  vs{s}, vr{s} = call.cap 6 1 (i32) -> (i64, i64) v0 (vh{s})\n"
                ));
            }
        }
        for (k, node) in self.nodes.iter().enumerate() {
            if node.service {
                let s = sfx(k);
                body.push_str(&format!(
                    "  vk{s} = call.cap 6 4 (i32) -> (i32) v0 (vh{s})\n  \
                     vs{s}, vr{s} = call.cap 6 1 (i32) -> (i64, i64) v0 (vh{s})\n"
                ));
            }
        }

        let params = cap_param_base + self.caps.len();
        let sig = vec!["i32"; params].join(", ");
        let bparams = (0..params)
            .map(|i| format!("v{i}: i32"))
            .collect::<Vec<_>>()
            .join(", ");
        Ok(format!(
            "memory {ROOT_WINDOW_LOG2}\n{data}func ({sig}) -> (i64, i64) {{\nblock 0 ({bparams}) {{\n{prelude}{records_ir}{body}  \
             return vs{last}, vr{last}\n  }}\n}}\n",
            last = sfx(last_main),
        ))
    }

    /// Append the root's own grants (`Instantiator`, one `Module` per node, the unbounded budget,
    /// and an `AddressSpace` when [`Self::regions`] is non-empty) onto `cfg.initial_grants` after
    /// `cfg`'s existing grants, returning its args in the order [`Self::root_src`]'s params declare.
    pub fn root_grants_and_args(
        &self,
        cfg: &mut RunConfig,
        modules: &[Engine],
        cap_handles: &[i32],
    ) -> Vec<i64> {
        debug_assert_eq!(modules.len(), self.nodes.len());
        debug_assert_eq!(cap_handles.len(), self.caps.len());
        let mut next_slot: u32 = cfg
            .initial_grants
            .iter()
            .map(|g| grant_slot_count(&g.kind))
            .sum();
        let mut push = |kind: GrantKind| -> i32 {
            let slot = next_slot;
            next_slot += grant_slot_count(&kind);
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
        let addrspace = (!self.regions.is_empty()).then(|| {
            push(GrantKind::AddressSpace {
                base: 0,
                size: u64::MAX,
            })
        });
        std::iter::once(inst)
            .chain(mods)
            .chain(std::iter::once(budget))
            .chain(addrspace)
            .chain(cap_handles.iter().copied())
            .map(i64::from)
            .collect()
    }
}

/// Number of root capability table slots materialized by one [`InitialGrant`].
/// `HostVtableWithMsg` materializes both `<slot>` and its companion `<slot>.msg` `SharedRegion`.
fn grant_slot_count(kind: &GrantKind) -> u32 {
    match kind {
        GrantKind::HostVtableWithMsg { .. } => 2,
        GrantKind::WithTrust { inner, .. } => grant_slot_count(inner),
        _ => 1,
    }
}

/// An op-17 spawn record `rec` at window offset `at` of a guest being generated: the data segment
/// that holds its bytes, and the stores that fill its `module` and `budget` fields from the `i32`
/// registers `modh` and `budget` (handles are only known at run time).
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

/// How the last node ended, from what the root returns ([`Plan::root_src`]): its result if it
/// returned, else the trap it ended in — the run's outcome is the node's, as a node's join answers
/// it (#2066). A root that itself trapped ends the run with its trap.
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

/// Generate, verify, and compile the root guest [`Engine`] for `plan` (shared by `run`,
/// `open_coop`, `temen_plan_run`, and `browser/src/lib.rs`).
pub fn build_root_engine(plan: &Plan) -> Result<Engine, String> {
    let src = plan.root_src()?;
    let root = temen_text::parse_module(&src).map_err(|e| format!("root IR parse: {e:?}"))?;
    temen_verify::verify_module(&root).map_err(|e| format!("root IR verify: {e:?}"))?;
    compile_bytecode(&root).map_err(|e| format!("root IR compile: {e:?}"))
}

/// Open a resumable [`CoopPump`] executing `plan` over precompiled `node_engs`.
pub fn open_coop(
    plan: &Plan,
    node_engs: &[Engine],
    mut cfg: RunConfig,
    cap_handles: &[i32],
) -> Result<CoopPump, Trap> {
    let root_eng = build_root_engine(plan).map_err(|_| Trap::Malformed)?;
    let args = plan.root_grants_and_args(&mut cfg, node_engs, cap_handles);
    cfg.mode = RunMode::Cooperative;
    CoopPump::new(root_eng, 0, &args, cfg)
}

/// Run `plan` to completion on `temen-runtime` under `mode` (`RunMode::Cooperative` or
/// `RunMode::Parallel`).
pub fn run_with_mode(
    plan: &Plan,
    modules: &[&Module],
    mut cfg: RunConfig,
    cap_handles: &[i32],
    mode: RunMode,
) -> Result<Vec<i64>, Trap> {
    let root_eng = build_root_engine(plan).map_err(|_| Trap::Malformed)?;
    let mut node_engs = Vec::with_capacity(modules.len());
    for m in modules {
        node_engs.push(compile_bytecode(m).map_err(|_| Trap::Malformed)?);
    }
    let args = plan.root_grants_and_args(&mut cfg, &node_engs, cap_handles);
    cfg.mode = mode;
    let out = temen_runtime::run(root_eng, 0, &args, cfg);
    match outcome(out.exit) {
        ContextExit::Returned(vals) => Ok(vals),
        ContextExit::Exited(code) => Err(Trap::Exit(code)),
        ContextExit::Trapped(t) => Err(t),
    }
}

/// Run `plan` to completion on `temen-runtime` (`RunMode::Cooperative`): generate the root, grant
/// it [`Plan::root_grants_and_args`] over `cfg` (which already holds `cap_handles`), and return the
/// last non-service node's outcome ([`outcome`]).
pub fn run(
    plan: &Plan,
    modules: &[&Module],
    cfg: RunConfig,
    cap_handles: &[i32],
) -> Result<Vec<i64>, Trap> {
    run_with_mode(plan, modules, cfg, cap_handles, RunMode::Cooperative)
}

// ---- Browser wasm FFI: declarative JSON plan execution (#3364, #1721, #1807) --------------------

/// Staged verified modules indexed by `node.module` in JSON plans. Single-threaded wasm global.
static mut PLAN_MODULES: Vec<Engine> = Vec::new();
/// Optional staged binary `temen-fs` workspace image (`temen_fs::encode_image`) mounted into plans
/// that request `"fs"` or `"vm_fs"` (`#1721`). Cleared by [`temen_plan_reset`].
static mut PLAN_WORKSPACE: Option<Vec<u8>> = None;

fn decode_plan_module(bytes: &[u8]) -> Result<Engine, String> {
    let m = if let Ok(m) = temen_encode::decode_module(bytes) {
        m
    } else {
        let text = core::str::from_utf8(bytes).map_err(|_| {
            "module is neither valid .temen binary nor UTF-8 Temen IR text".to_string()
        })?;
        temen_text::parse_module(text).map_err(|e| format!("parse module: {e:?}"))?
    };
    temen_verify::verify_module(&m).map_err(|e| format!("verify module: {e:?}"))?;
    compile_bytecode(&m).map_err(|e| format!("compile module: {e:?}"))
}

/// Clear all staged modules and workspace state for declarative plan execution (`temen_plan_*`).
#[no_mangle]
pub extern "C" fn temen_plan_reset() {
    // SAFETY: single-threaded browser wasm.
    unsafe {
        (*core::ptr::addr_of_mut!(PLAN_MODULES)).clear();
        *core::ptr::addr_of_mut!(PLAN_WORKSPACE) = None;
    }
}

/// Stage a binary `temen-fs` workspace image (`temen_fs::encode_image`) for [`temen_plan_run`]
/// (`#1721`). Inline `"workspace"` entries in the JSON plan overlay on top of this image. Returns
/// `0` on success, or `-1` if the image fails to decode (reason stashed in `temen_stderr_*`).
#[no_mangle]
pub extern "C" fn temen_plan_set_workspace(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() || len == 0 {
        // SAFETY: single-threaded browser wasm.
        unsafe { *core::ptr::addr_of_mut!(PLAN_WORKSPACE) = None };
        set_last_status(STATUS_OK);
        return 0;
    }
    // SAFETY: host guarantees `[ptr, len)` is a live allocation it just filled.
    let bytes = unsafe { host_slice(ptr, len) };
    if let Err(e) = temen_fs::decode_image(bytes) {
        stash_err(format!("invalid workspace image: {e:?}").into_bytes());
        set_last_status(STATUS_DECODE_ERR);
        return -1;
    }
    // SAFETY: single-threaded browser wasm.
    unsafe { *core::ptr::addr_of_mut!(PLAN_WORKSPACE) = Some(bytes.to_vec()) };
    set_last_status(STATUS_OK);
    0
}

/// Stage a binary `.temen` or UTF-8 Temen IR text module for [`temen_plan_run`]. Returns its
/// zero-based module index (`>= 0`), or `-1` on error (reason stashed in `temen_stderr_*`).
#[no_mangle]
pub extern "C" fn temen_plan_add_module(ptr: *const u8, len: usize) -> i32 {
    if ptr.is_null() || len == 0 {
        stash_err(b"empty module buffer".to_vec());
        set_last_status(STATUS_DECODE_ERR);
        return -1;
    }
    // SAFETY: host guarantees `[ptr, len)` is a live allocation it just filled.
    let bytes = unsafe { host_slice(ptr, len) };
    match decode_plan_module(bytes) {
        Ok(eng) => {
            // SAFETY: single-threaded browser wasm.
            let mods = unsafe { &mut *core::ptr::addr_of_mut!(PLAN_MODULES) };
            let idx = mods.len() as i32;
            mods.push(eng);
            set_last_status(STATUS_OK);
            idx
        }
        Err(msg) => {
            stash_err(msg.into_bytes());
            set_last_status(STATUS_DECODE_ERR);
            -1
        }
    }
}

/// Validate a canonical `version: 1` JSON plan document without running it. On success, stashes
/// the generated verified root IR text in `temen_stdout_*` and returns `0`; on error, stashes the
/// reason in `temen_stderr_*` and returns `-1`.
#[no_mangle]
pub extern "C" fn temen_plan_validate(json_ptr: *const u8, json_len: usize) -> i32 {
    if json_ptr.is_null() || json_len == 0 {
        stash_err(b"empty plan JSON".to_vec());
        set_last_status(STATUS_DECODE_ERR);
        return -1;
    }
    // SAFETY: host guarantees `[json_ptr, json_len)` is a live allocation it just filled.
    let bytes = unsafe { host_slice(json_ptr, json_len) };
    let Ok(text) = core::str::from_utf8(bytes) else {
        stash_err(b"plan JSON is not valid UTF-8".to_vec());
        set_last_status(STATUS_DECODE_ERR);
        return -1;
    };
    let doc = match PlanDoc::from_json(text) {
        Ok(d) => d,
        Err(e) => {
            stash_err(e.into_bytes());
            set_last_status(STATUS_DECODE_ERR);
            return -1;
        }
    };
    let src = match doc.plan.root_src() {
        Ok(s) => s,
        Err(e) => {
            stash_err(e.into_bytes());
            set_last_status(STATUS_UNSUPPORTED);
            return -1;
        }
    };
    let root = match temen_text::parse_module(&src) {
        Ok(m) => m,
        Err(e) => {
            stash_err(format!("root IR parse: {e:?}").into_bytes());
            set_last_status(STATUS_UNSUPPORTED);
            return -1;
        }
    };
    if let Err(e) = temen_verify::verify_module(&root) {
        stash_err(format!("root IR verify: {e:?}").into_bytes());
        set_last_status(STATUS_UNSUPPORTED);
        return -1;
    }
    stash_out(src.into_bytes());
    stash_err(Vec::new());
    set_last_status(STATUS_OK);
    0
}

/// Run a canonical `version: 1` JSON plan over modules staged with [`temen_plan_add_module`],
/// granting the requested root capabilities from `StdPowerbox` + optional shared `temen-fs`
/// workspace (`stdout`, `stdin`, `stderr`, `exit`, `memory`, `addrspace`, `fs`, `vm_fs`). Stashes
/// captured stdout/stderr into `temen_stdout_*` / `temen_stderr_*`, records [`temen_status`] /
/// [`temen_exit_code`], and returns the last non-service node's `i64` result (or `0` on failure).
#[no_mangle]
pub extern "C" fn temen_plan_run(
    json_ptr: *const u8,
    json_len: usize,
    stdin_ptr: *const u8,
    stdin_len: usize,
) -> i64 {
    set_last_exit_code(0);
    if json_ptr.is_null() || json_len == 0 {
        stash_out(Vec::new());
        stash_err(b"empty plan JSON".to_vec());
        set_last_status(STATUS_DECODE_ERR);
        return 0;
    }
    // SAFETY: host guarantees slices are live allocations it just filled.
    let json_bytes = unsafe { host_slice(json_ptr, json_len) };
    let stdin = if stdin_ptr.is_null() || stdin_len == 0 {
        Vec::new()
    } else {
        unsafe { host_slice(stdin_ptr, stdin_len) }.to_vec()
    };
    let Ok(text) = core::str::from_utf8(json_bytes) else {
        stash_out(Vec::new());
        stash_err(b"plan JSON is not valid UTF-8".to_vec());
        set_last_status(STATUS_DECODE_ERR);
        return 0;
    };
    let doc = match PlanDoc::from_json(text) {
        Ok(d) => d,
        Err(e) => {
            stash_out(Vec::new());
            stash_err(e.into_bytes());
            set_last_status(STATUS_DECODE_ERR);
            return 0;
        }
    };
    // SAFETY: single-threaded browser wasm.
    let staged = unsafe { &*core::ptr::addr_of!(PLAN_MODULES) };
    let mut node_engs = Vec::with_capacity(doc.node_modules.len());
    for (idx, &m_idx) in doc.node_modules.iter().enumerate() {
        let Some(eng) = staged.get(m_idx) else {
            stash_out(Vec::new());
            stash_err(
                format!(
                    "node {idx} references module {m_idx}, only {} staged",
                    staged.len()
                )
                .into_bytes(),
            );
            set_last_status(STATUS_DECODE_ERR);
            return 0;
        };
        node_engs.push(eng.clone());
    }

    let pb = StdPowerbox::new(stdin);
    let fs_handle = if doc.plan.caps.iter().any(|c| c == "fs") {
        // SAFETY: single-threaded browser wasm.
        let staged_ws = unsafe { &*core::ptr::addr_of!(PLAN_WORKSPACE) };
        let (mut files, mut dirs) = if let Some(img) = staged_ws.as_deref() {
            match temen_fs::decode_image(img) {
                Ok(v) => v,
                Err(e) => {
                    stash_out(Vec::new());
                    stash_err(format!("workspace decode: {e:?}").into_bytes());
                    set_last_status(STATUS_DECODE_ERR);
                    return 0;
                }
            }
        } else {
            (Vec::new(), Vec::new())
        };
        for d in &doc.workspace.dirs {
            if !dirs.contains(d) {
                dirs.push(d.clone());
            }
        }
        for (path, bytes) in &doc.workspace.files {
            if let Some((_, existing)) = files.iter_mut().find(|(p, _)| p == path) {
                *existing = bytes.clone();
            } else {
                files.push((path.clone(), bytes.clone()));
            }
        }
        Some(temen_fs::MemFsHandle::seeded(&files, &dirs))
    } else {
        None
    };
    let caps_handler: Arc<dyn CapHandler> = Arc::clone(&pb) as Arc<dyn CapHandler>;

    let mut initial_grants = Vec::with_capacity(doc.plan.caps.len());
    let mut cap_handles = Vec::with_capacity(doc.plan.caps.len());
    let mut next_slot: u32 = 0;
    for name in &doc.plan.caps {
        let grant = match name.as_str() {
            "stdout" => InitialGrant {
                name: name.clone(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDOUT,
                },
            },
            "stdin" => InitialGrant {
                name: name.clone(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDIN,
                },
            },
            "stderr" => InitialGrant {
                name: name.clone(),
                kind: GrantKind::Host {
                    type_id: cap_id::STREAM,
                    inner_handle: STD_HANDLE_STDERR,
                },
            },
            "exit" => InitialGrant {
                name: name.clone(),
                kind: GrantKind::Host {
                    type_id: cap_id::EXIT,
                    inner_handle: STD_HANDLE_EXIT,
                },
            },
            "memory" | "addrspace" => InitialGrant {
                name: name.clone(),
                kind: GrantKind::AddressSpace {
                    base: 0,
                    size: u64::MAX,
                },
            },
            "fs" => fs_handle.as_ref().expect("fs_handle").initial_grant("fs"),
            other => {
                stash_out(Vec::new());
                stash_err(format!("unknown root capability {other:?}").into_bytes());
                set_last_status(STATUS_UNSUPPORTED);
                return 0;
            }
        };
        let slot = next_slot;
        next_slot += grant_slot_count(&grant.kind);
        initial_grants.push(grant);
        cap_handles.push(temen_ir::handles::pack(slot, 1));
    }

    let mut cfg = RunConfig {
        caps: caps_handler,
        initial_grants,
        ..crate::par_driver::run_config(crate::DEFAULT_FUEL)
    };
    pb.attach_domain_control(&mut cfg);

    let root_eng = match build_root_engine(&doc.plan) {
        Ok(e) => e,
        Err(e) => {
            stash_out(Vec::new());
            stash_err(e.into_bytes());
            set_last_status(STATUS_UNSUPPORTED);
            return 0;
        }
    };
    let args = doc
        .plan
        .root_grants_and_args(&mut cfg, &node_engs, &cap_handles);
    let out = temen_runtime::run(root_eng, 0, &args, cfg);
    crate::par_driver::stash_run_report(out.domain_tree.as_deref());
    stash_out(pb.take_stdout());
    stash_err(pb.take_stderr());
    set_last_exit_code(pb.exit_code().unwrap_or(0));
    match outcome(out.exit) {
        ContextExit::Returned(vals) => {
            set_last_status(STATUS_OK);
            vals.first().copied().unwrap_or(0)
        }
        ContextExit::Exited(code) => {
            set_last_exit_code(code);
            set_last_status(STATUS_EXIT);
            i64::from(code)
        }
        ContextExit::Trapped(Trap::Exit(code)) => {
            set_last_exit_code(code);
            set_last_status(STATUS_EXIT);
            i64::from(code)
        }
        ContextExit::Trapped(t) => {
            let mut err = pb.take_stderr();
            if err.is_empty() {
                err = format!("trap: {t:?}").into_bytes();
                stash_err(err);
            }
            set_last_status(STATUS_TRAP);
            0
        }
    }
}
