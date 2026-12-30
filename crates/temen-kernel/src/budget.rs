//! Simplified 3-dimension durable [`BudgetTree`] (`mem`, `fuel`, `tasks`) plus D66 parallelism
//! `lanes` (Invariant 3; `#3187` decision 7).
//!
//! Each node is a **ceiling on its whole subtree** (cgroups `memory.max` / `pids.max` model):
//! - `split` mints a child node with ceilings clamped to its parent's and deducts nothing.
//! - `transfer` raises a descendant's ceiling (never a peer's), clamped to the holder's ceiling.
//! - Every charge walks from the paying node to the root, checking every ancestor and applying
//!   all-or-nothing; every refund walks the same path back.
//! - Parallelism `lanes` additionally enforces `Σ granted child lanes <= parent.lanes` at grant
//!   time (Invariant 3 D66 ruling).
//! - Internal process-wide host caps (`max_mappings` for `vm.max_map_count`, `max_fds` for
//!   `RLIMIT_NOFILE`) live outside the guest-visible budget tree in `temen-mem` / fd wrappers.

use crate::sync::{lock_unpoisoned, wait_unpoisoned, Arc, Condvar, Mutex};
use std::collections::{HashMap, VecDeque};

/// Opaque generational handle to a node in a [`BudgetTree`]. Node `0` (generation `0`) is always
/// the run's root grant.
///
/// Layout: low 20 bits = slot index (`0..1_048_575`), high 12 bits = slot reuse generation
/// (`0..4095`). Dense snapshot IDs (`0..K`) have `generation == 0`, preserving wire compatibility
/// with `temen-snapshot`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub struct BudgetId(pub u32);

impl BudgetId {
    pub const ROOT: BudgetId = BudgetId(0);
    const INDEX_BITS: u32 = 20;
    const INDEX_MASK: u32 = (1 << Self::INDEX_BITS) - 1;
    const GEN_MASK: u16 = 0x0FFF;

    #[inline]
    fn from_parts(index: u32, generation: u16) -> BudgetId {
        BudgetId(
            ((u32::from(generation & Self::GEN_MASK)) << Self::INDEX_BITS)
                | (index & Self::INDEX_MASK),
        )
    }

    #[inline]
    pub fn index(self) -> usize {
        (self.0 & Self::INDEX_MASK) as usize
    }

    #[inline]
    pub fn generation(self) -> u16 {
        ((self.0 >> Self::INDEX_BITS) as u16) & Self::GEN_MASK
    }
}

/// Ceilings for a budget node (all 3 guest-visible dimensions + D66 lane cap).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Limits {
    /// Maximum live bytes (guest windows + `SharedRegion`s + `CapPool` host buffers).
    pub mem: u64,
    /// Maximum total fuel units burnable by this subtree (`u64::MAX` = unlimited).
    pub fuel: u64,
    /// Maximum concurrent live `Context`s (threads/children; cgroups `pids.max`).
    pub tasks: u64,
    /// Maximum simultaneously executing Carriers (D66 parallelism ceiling).
    pub lanes: u32,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            mem: 4 * 1024 * 1024 * 1024, // 4 GiB default (#2268)
            fuel: u64::MAX,
            tasks: 1024,
            lanes: 64,
        }
    }
}

/// Durable serializable view of a single budget node (for warm snapshots / thaw ceiling lowering).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BudgetSnapshot {
    pub id: BudgetId,
    pub parent: Option<BudgetId>,
    pub limits: Limits,
    pub used_mem: u64,
    pub used_fuel: u64,
    pub used_tasks: u64,
    pub used_lanes: u32,
    pub closed: bool,
}

#[derive(Clone, Debug)]
struct Node {
    parent: Option<BudgetId>,
    limits: Limits,
    requested_lanes: u32,
    used_mem: u64,
    used_fuel: u64,
    used_tasks: u64,
    used_lanes: u32,
    closed: bool,
    /// Number of live [`BudgetRef`] strong holders pointing at this node.
    refcount: u32,
    /// True once at least one [`BudgetRef`] has owned this node (so dropping all refs reclaims
    /// it even if `Budget.close` was never called explicitly).
    had_ref: bool,
    /// Number of live direct child nodes currently attached to this node.
    live_children: u32,
}

#[derive(Clone, Debug)]
struct Slot {
    generation: u16,
    node: Option<Node>,
}

struct TreeInner {
    slots: Vec<Slot>,
    free_list: Vec<u32>,
    live_count: usize,
}

impl TreeInner {
    #[inline]
    fn get(&self, id: BudgetId) -> Option<&Node> {
        let slot = self.slots.get(id.index())?;
        if slot.generation != id.generation() {
            return None;
        }
        slot.node.as_ref()
    }

    #[inline]
    fn get_mut(&mut self, id: BudgetId) -> Option<&mut Node> {
        let slot = self.slots.get_mut(id.index())?;
        if slot.generation != id.generation() {
            return None;
        }
        slot.node.as_mut()
    }

    /// Reclaim `start` and cascade up its parent chain while each node is non-root, has zero
    /// live refs, zero live children, zero live charges (`mem`, `tasks`, `lanes`), and is either
    /// explicitly `closed` or was ref-tracked (`had_ref`).
    fn try_reclaim(&mut self, start: BudgetId) {
        let mut cur = Some(start);
        while let Some(id) = cur {
            if id == BudgetId::ROOT {
                break;
            }
            let idx = id.index();
            let Some(slot) = self.slots.get(idx) else {
                break;
            };
            if slot.generation != id.generation() {
                break;
            }
            let Some(ref n) = slot.node else {
                break;
            };
            let reclaimable = n.refcount == 0
                && n.live_children == 0
                && n.used_mem == 0
                && n.used_tasks == 0
                && n.used_lanes == 0
                && (n.closed || n.had_ref);
            if !reclaimable {
                break;
            }
            let parent = n.parent;
            self.slots[idx].node = None;
            self.slots[idx].generation =
                self.slots[idx].generation.wrapping_add(1) & BudgetId::GEN_MASK;
            self.free_list.push(idx as u32);
            self.live_count = self.live_count.saturating_sub(1);
            if let Some(pid) = parent {
                if let Some(pnode) = self.get_mut(pid) {
                    pnode.live_children = pnode.live_children.saturating_sub(1);
                }
            }
            cur = parent;
        }
    }
}

/// RAII strong reference to a node in a [`BudgetTree`] (`#2391`).
///
/// Cloning increments the node's refcount; dropping decrements it and cascades reclamation up the
/// parent chain once `refcount == 0 && live_children == 0 && used_mem == 0 && used_tasks == 0 &&
/// used_lanes == 0`.
pub struct BudgetRef {
    budgets: Arc<BudgetTree>,
    id: BudgetId,
}

impl BudgetRef {
    #[inline]
    pub fn id(&self) -> BudgetId {
        self.id
    }

    #[inline]
    pub fn budgets(&self) -> &Arc<BudgetTree> {
        &self.budgets
    }
}

impl Clone for BudgetRef {
    fn clone(&self) -> Self {
        let _ = self.budgets.retain(self.id);
        BudgetRef {
            budgets: Arc::clone(&self.budgets),
            id: self.id,
        }
    }
}

impl Drop for BudgetRef {
    fn drop(&mut self) {
        self.budgets.release(self.id);
    }
}

impl std::fmt::Debug for BudgetRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("BudgetRef").field(&self.id).finish()
    }
}

/// Thread-safe tree of budget nodes shared by a runtime instance and all its domains.
pub struct BudgetTree {
    inner: Mutex<TreeInner>,
    lane_cv: Condvar,
}

impl BudgetTree {
    /// Create a new budget tree with root node `BudgetId::ROOT` holding `root_limits`.
    pub fn new(root_limits: Limits) -> BudgetTree {
        BudgetTree {
            inner: Mutex::new(TreeInner {
                slots: vec![Slot {
                    generation: 0,
                    node: Some(Node {
                        parent: None,
                        limits: root_limits,
                        requested_lanes: root_limits.lanes,
                        used_mem: 0,
                        used_fuel: 0,
                        used_tasks: 0,
                        used_lanes: 0,
                        closed: false,
                        refcount: 0,
                        had_ref: false,
                        live_children: 0,
                    }),
                }],
                free_list: Vec::new(),
                live_count: 1,
            }),
            lane_cv: Condvar::new(),
        }
    }

    /// Number of currently live (non-reclaimed) nodes in this `BudgetTree` (`>= 1` for root).
    pub fn live_node_count(&self) -> usize {
        lock_unpoisoned(&self.inner).live_count
    }

    /// Total allocated slot backing capacity (including recycled free slots).
    pub fn slot_capacity(&self) -> usize {
        lock_unpoisoned(&self.inner).slots.len()
    }

    /// Increment the strong refcount on `id`. Returns `false` if `id` is stale or missing.
    pub fn retain(&self, id: BudgetId) -> bool {
        let mut inner = lock_unpoisoned(&self.inner);
        let Some(n) = inner.get_mut(id) else {
            return false;
        };
        n.refcount = n.refcount.saturating_add(1);
        n.had_ref = true;
        true
    }

    /// Decrement the strong refcount on `id` and cascade-reclaim if now dead and uncharged.
    pub fn release(&self, id: BudgetId) {
        let mut inner = lock_unpoisoned(&self.inner);
        if let Some(n) = inner.get_mut(id) {
            n.refcount = n.refcount.saturating_sub(1);
        }
        inner.try_reclaim(id);
    }

    /// Acquire a strong RAII [`BudgetRef`] for an existing live node `id`.
    pub fn hold(tree: &Arc<Self>, id: BudgetId) -> Option<BudgetRef> {
        if !tree.retain(id) {
            return None;
        }
        Some(BudgetRef {
            budgets: Arc::clone(tree),
            id,
        })
    }

    /// Mint a child budget node under `parent` and return an RAII [`BudgetRef`] owning the
    /// initial reference (`refcount = 1`, `#2391`).
    pub fn split_ref(tree: &Arc<Self>, parent: BudgetId, requested: Limits) -> Option<BudgetRef> {
        let id = tree.split_inner(parent, requested, true)?;
        Some(BudgetRef {
            budgets: Arc::clone(tree),
            id,
        })
    }

    /// Mint a child budget node under `parent`, clamping `requested` ceilings to `parent`'s
    /// ceilings. Deducts nothing (Invariant 3: ceilings may overcommit; actual charges & D66
    /// lane acquisitions enforce every ancestor's ceiling all-or-nothing).
    pub fn split(&self, parent: BudgetId, requested: Limits) -> Option<BudgetId> {
        self.split_inner(parent, requested, false)
    }

    fn split_inner(&self, parent: BudgetId, requested: Limits, tracked: bool) -> Option<BudgetId> {
        let mut inner = lock_unpoisoned(&self.inner);
        let p = inner.get(parent)?;
        if p.closed {
            return None;
        }
        let clamped = Limits {
            mem: requested.mem.min(p.limits.mem),
            // Keep unbounded fuel (`u64::MAX`) unbounded on direct children of `BudgetId::ROOT`:
            // `draw_fuel` always enforces `ROOT`'s fuel ceiling along the ancestry chain, while
            // `read_guest` intentionally hides `ROOT`'s fuel (`#2337` / Invariant #3).
            fuel: if parent == BudgetId::ROOT && requested.fuel == u64::MAX {
                u64::MAX
            } else {
                requested.fuel.min(p.limits.fuel)
            },
            tasks: requested.tasks.min(p.limits.tasks),
            lanes: requested.lanes.min(p.limits.lanes),
        };
        let node = Node {
            parent: Some(parent),
            limits: clamped,
            requested_lanes: requested.lanes,
            used_mem: 0,
            used_fuel: 0,
            used_tasks: 0,
            used_lanes: 0,
            closed: false,
            refcount: u32::from(tracked),
            had_ref: tracked,
            live_children: 0,
        };
        let id = if let Some(free_idx) = inner.free_list.pop() {
            let slot = &mut inner.slots[free_idx as usize];
            debug_assert!(slot.node.is_none());
            slot.node = Some(node);
            BudgetId::from_parts(free_idx, slot.generation)
        } else {
            let idx = inner.slots.len() as u32;
            if idx > BudgetId::INDEX_MASK {
                return None;
            }
            inner.slots.push(Slot {
                generation: 0,
                node: Some(node),
            });
            BudgetId::from_parts(idx, 0)
        };
        inner.live_count += 1;
        if let Some(p_mut) = inner.get_mut(parent) {
            p_mut.live_children = p_mut.live_children.saturating_add(1);
        }
        Some(id)
    }

    /// The lane ceiling originally requested for `id` (before clamping to `BudgetId::ROOT`).
    pub fn requested_lanes(&self, id: BudgetId) -> u32 {
        let inner = lock_unpoisoned(&self.inner);
        inner.get(id).map_or(0, |n| n.requested_lanes)
    }

    /// Raise `target`'s ceilings toward `new_limits` using `holder`'s authority (Invariant 3).
    ///
    /// Succeeds only when `target` is strictly a descendant of `holder` (never a peer or ancestor,
    /// which would spend `holder`'s ceiling twice), neither is closed, and each dimension is
    /// clamped to `holder`'s ceiling and never lowered below `target`'s existing ceiling.
    pub fn transfer(&self, holder: BudgetId, target: BudgetId, new_limits: Limits) -> bool {
        if holder == target {
            return false;
        }
        let mut inner = lock_unpoisoned(&self.inner);
        let Some(h) = inner.get(holder) else {
            return false;
        };
        if h.closed {
            return false;
        }
        let holder_limits = h.limits;
        let Some(t) = inner.get(target) else {
            return false;
        };
        if t.closed {
            return false;
        }
        // Verify `holder` is a strict ancestor of `target`.
        let mut cur = t.parent;
        let mut is_descendant = false;
        let bound = inner.slots.len();
        let mut steps = 0usize;
        while let Some(anc) = cur {
            if anc == holder {
                is_descendant = true;
                break;
            }
            let next = inner.get(anc).and_then(|n| n.parent);
            cur = step_ancestor(anc, next, &mut steps, bound);
        }
        if !is_descendant {
            return false;
        }
        let t_mut = inner.get_mut(target).unwrap();
        t_mut.limits.mem = t_mut.limits.mem.max(new_limits.mem.min(holder_limits.mem));
        t_mut.limits.fuel = t_mut
            .limits
            .fuel
            .max(new_limits.fuel.min(holder_limits.fuel));
        t_mut.limits.tasks = t_mut
            .limits
            .tasks
            .max(new_limits.tasks.min(holder_limits.tasks));
        t_mut.limits.lanes = t_mut
            .limits
            .lanes
            .max(new_limits.lanes.min(holder_limits.lanes));
        true
    }

    /// Add `delta` to `target`'s ceilings using `holder`'s authority (guest `Budget.transfer` op 2
    /// ABI, `#1944`), clamping each dimension to `holder`'s ceiling. `u64::MAX` / `u32::MAX`
    /// requests unbounded up to `holder`'s ceiling.
    pub fn transfer_add(&self, holder: BudgetId, target: BudgetId, delta: Limits) -> bool {
        if holder == target {
            return false;
        }
        let mut inner = lock_unpoisoned(&self.inner);
        let Some(h) = inner.get(holder) else {
            return false;
        };
        if h.closed {
            return false;
        }
        let holder_limits = h.limits;
        let Some(t) = inner.get(target) else {
            return false;
        };
        if t.closed {
            return false;
        }
        let mut cur = t.parent;
        let mut is_descendant = false;
        let bound = inner.slots.len();
        let mut steps = 0usize;
        while let Some(anc) = cur {
            if anc == holder {
                is_descendant = true;
                break;
            }
            let next = inner.get(anc).and_then(|n| n.parent);
            cur = step_ancestor(anc, next, &mut steps, bound);
        }
        if !is_descendant {
            return false;
        }
        let add_u64 = |cur: u64, d: u64, cap: u64| {
            if d == u64::MAX {
                cap
            } else {
                cur.saturating_add(d).min(cap)
            }
        };
        let add_u32 = |cur: u32, d: u32, cap: u32| {
            if d == u32::MAX {
                cap
            } else {
                cur.saturating_add(d).min(cap)
            }
        };
        let t_mut = inner.get_mut(target).unwrap();
        t_mut.limits.mem =
            t_mut
                .limits
                .mem
                .max(add_u64(t_mut.limits.mem, delta.mem, holder_limits.mem));
        t_mut.limits.fuel =
            t_mut
                .limits
                .fuel
                .max(add_u64(t_mut.limits.fuel, delta.fuel, holder_limits.fuel));
        t_mut.limits.tasks = t_mut.limits.tasks.max(add_u64(
            t_mut.limits.tasks,
            delta.tasks,
            holder_limits.tasks,
        ));
        t_mut.limits.lanes = t_mut.limits.lanes.max(add_u32(
            t_mut.limits.lanes,
            delta.lanes,
            holder_limits.lanes,
        ));
        true
    }

    /// Close a non-root budget handle (`Budget.close`). Refuses to close `BudgetId::ROOT`.
    /// Existing live charges stay charged until the owning window/task/lane ends; no new child
    /// nodes can be split from a closed node. Reclaims immediately if unreferenced & uncharged.
    pub fn close(&self, id: BudgetId) -> bool {
        if id == BudgetId::ROOT {
            return false;
        }
        let mut inner = lock_unpoisoned(&self.inner);
        let Some(n) = inner.get_mut(id) else {
            return false;
        };
        if n.closed {
            return false;
        }
        n.closed = true;
        inner.try_reclaim(id);
        true
    }

    /// Lower a node's ceilings (e.g., on durable thaw re-hosting — Invariant 3 never raises
    /// ceilings through a thaw hook).
    pub fn lower_limits(&self, id: BudgetId, cap: Limits) -> bool {
        let mut inner = lock_unpoisoned(&self.inner);
        let Some(n) = inner.get_mut(id) else {
            return false;
        };
        n.limits.mem = n.limits.mem.min(cap.mem);
        n.limits.fuel = n.limits.fuel.min(cap.fuel);
        n.limits.tasks = n.limits.tasks.min(cap.tasks);
        n.limits.lanes = n.limits.lanes.min(cap.lanes);
        true
    }

    /// Re-arm `BudgetId::ROOT`'s fuel ceiling for a fresh quiescent prompt activation
    /// (e.g. a compile-once `JitSession` prompt; `#2113`).
    pub fn reset_root_fuel(&self, fuel: u64) {
        let mut inner = lock_unpoisoned(&self.inner);
        if let Some(root) = inner.get_mut(BudgetId::ROOT) {
            root.limits.fuel = fuel;
            root.used_fuel = 0;
        }
    }

    /// Restore `BudgetId::ROOT`'s `used_fuel` counter when rewinding an in-memory checkpoint
    /// (`Moment` / `CheckpointLadder`, `#3361`).
    pub fn set_root_used_fuel(&self, used_fuel: u64) {
        let mut inner = lock_unpoisoned(&self.inner);
        if let Some(root) = inner.get_mut(BudgetId::ROOT) {
            root.used_fuel = used_fuel;
        }
    }

    /// Minimum remaining room along the ancestry chain from `id` to root (full host view,
    /// including `BudgetId::ROOT`'s fuel).
    pub fn remaining(&self, id: BudgetId) -> Option<Limits> {
        self.remaining_inner(id, true)
    }

    /// Guest-visible remaining room along the ancestry chain (`Budget.read`, Invariant 3 / `#2337`):
    /// hides `BudgetId::ROOT`'s remaining fuel because each engine draws fuel chunks on its own
    /// schedule, while bounding `mem`, `tasks`, and `lanes` by every level including root.
    pub fn read_guest(&self, id: BudgetId) -> Option<Limits> {
        self.remaining_inner(id, false)
    }

    /// Return `(limits, used)` for a single budget node (for opt-in telemetry / domain inspection,
    /// `#3407`).
    pub fn node_snapshot(&self, id: BudgetId) -> Option<(Limits, Limits)> {
        let inner = lock_unpoisoned(&self.inner);
        let n = inner.get(id)?;
        let used = Limits {
            mem: n.used_mem,
            fuel: n.used_fuel,
            tasks: n.used_tasks,
            lanes: n.used_lanes,
        };
        Some((n.limits, used))
    }

    /// O(1) snapshot of a single live budget node (without allocating a full-tree snapshot).
    pub fn node_snapshot_entry(&self, id: BudgetId) -> Option<BudgetSnapshot> {
        let inner = lock_unpoisoned(&self.inner);
        let n = inner.get(id)?;
        Some(BudgetSnapshot {
            id,
            parent: n.parent,
            limits: n.limits,
            used_mem: n.used_mem,
            used_fuel: n.used_fuel,
            used_tasks: n.used_tasks,
            used_lanes: n.used_lanes,
            closed: n.closed,
        })
    }

    fn remaining_inner(&self, id: BudgetId, include_root_fuel: bool) -> Option<Limits> {
        let inner = lock_unpoisoned(&self.inner);
        let bound = inner.slots.len();
        let mut cur = Some(id);
        let mut steps = 0usize;
        let mut room = Limits {
            mem: u64::MAX,
            fuel: u64::MAX,
            tasks: u64::MAX,
            lanes: u32::MAX,
        };
        let mut visited = false;
        while let Some(nid) = cur {
            let n = inner.get(nid)?;
            visited = true;
            room.mem = room.mem.min(n.limits.mem.saturating_sub(n.used_mem));
            if include_root_fuel || nid != BudgetId::ROOT {
                room.fuel = room.fuel.min(n.limits.fuel.saturating_sub(n.used_fuel));
            }
            room.tasks = room.tasks.min(n.limits.tasks.saturating_sub(n.used_tasks));
            room.lanes = room.lanes.min(n.limits.lanes.saturating_sub(n.used_lanes));
            cur = step_ancestor(nid, n.parent, &mut steps, bound);
        }
        visited.then_some(room)
    }

    /// All-or-nothing charge of `bytes` of `mem` up the ancestry chain from `id`.
    pub fn charge_mem(&self, id: BudgetId, bytes: u64) -> bool {
        if bytes == 0 {
            return true;
        }
        let mut inner = lock_unpoisoned(&self.inner);
        let bound = inner.slots.len();
        let mut cur = Some(id);
        let mut steps = 0usize;
        let mut visited = false;
        while let Some(nid) = cur {
            let Some(n) = inner.get(nid) else {
                return false;
            };
            visited = true;
            if n.used_mem
                .checked_add(bytes)
                .is_none_or(|t| t > n.limits.mem)
            {
                return false;
            }
            cur = step_ancestor(nid, n.parent, &mut steps, bound);
        }
        if !visited {
            return false;
        }
        let mut cur = Some(id);
        let mut steps = 0usize;
        while let Some(nid) = cur {
            let n = inner.get_mut(nid).unwrap();
            n.used_mem += bytes;
            let parent = n.parent;
            cur = step_ancestor(nid, parent, &mut steps, bound);
        }
        true
    }

    /// Refund `bytes` of `mem` up the ancestry chain from `id`, cascading reclamation if `id`
    /// now has zero live refs, children, and charges.
    pub fn refund_mem(&self, id: BudgetId, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut inner = lock_unpoisoned(&self.inner);
        let bound = inner.slots.len();
        let mut cur = Some(id);
        let mut steps = 0usize;
        while let Some(nid) = cur {
            let Some(n) = inner.get_mut(nid) else {
                break;
            };
            n.used_mem = n.used_mem.saturating_sub(bytes);
            let parent = n.parent;
            cur = step_ancestor(nid, parent, &mut steps, bound);
        }
        inner.try_reclaim(id);
    }

    /// Unconditionally charge `bytes` of `mem` up the ancestry chain from `id` (past ceilings),
    /// used when binding pre-seeded or restored capability state to its grantee.
    pub fn force_charge_mem(&self, id: BudgetId, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let mut inner = lock_unpoisoned(&self.inner);
        let bound = inner.slots.len();
        let mut cur = Some(id);
        let mut steps = 0usize;
        while let Some(nid) = cur {
            let Some(n) = inner.get_mut(nid) else {
                break;
            };
            n.used_mem = n.used_mem.saturating_add(bytes);
            let parent = n.parent;
            cur = step_ancestor(nid, parent, &mut steps, bound);
        }
    }

    /// Current `mem` usage recorded on budget node `id` (for deterministic debugger checkpoint
    /// accounting restore).
    pub fn used_mem(&self, id: BudgetId) -> u64 {
        let inner = lock_unpoisoned(&self.inner);
        inner.get(id).map_or(0, |n| n.used_mem)
    }

    /// All-or-nothing charge of `count` live tasks up the ancestry chain from `id`.
    pub fn charge_tasks(&self, id: BudgetId, count: u64) -> bool {
        if count == 0 {
            return true;
        }
        let mut inner = lock_unpoisoned(&self.inner);
        let bound = inner.slots.len();
        let mut cur = Some(id);
        let mut steps = 0usize;
        let mut visited = false;
        while let Some(nid) = cur {
            let Some(n) = inner.get(nid) else {
                return false;
            };
            visited = true;
            if n.used_tasks
                .checked_add(count)
                .is_none_or(|t| t > n.limits.tasks)
            {
                return false;
            }
            cur = step_ancestor(nid, n.parent, &mut steps, bound);
        }
        if !visited {
            return false;
        }
        let mut cur = Some(id);
        let mut steps = 0usize;
        while let Some(nid) = cur {
            let n = inner.get_mut(nid).unwrap();
            n.used_tasks += count;
            let parent = n.parent;
            cur = step_ancestor(nid, parent, &mut steps, bound);
        }
        true
    }

    /// Refund `count` tasks up the ancestry chain from `id`, cascading reclamation if dead.
    pub fn refund_tasks(&self, id: BudgetId, count: u64) {
        if count == 0 {
            return;
        }
        let mut inner = lock_unpoisoned(&self.inner);
        let bound = inner.slots.len();
        let mut cur = Some(id);
        let mut steps = 0usize;
        while let Some(nid) = cur {
            let Some(n) = inner.get_mut(nid) else {
                break;
            };
            n.used_tasks = n.used_tasks.saturating_sub(count);
            let parent = n.parent;
            cur = step_ancestor(nid, parent, &mut steps, bound);
        }
        inner.try_reclaim(id);
    }

    /// Draw up to `want` fuel units from `id` and every ancestor (Decision 30).
    /// Returns the actual granted chunk (`0` if any ancestor's fuel ceiling is exhausted).
    pub fn draw_fuel(&self, id: BudgetId, want: u64) -> u64 {
        if want == 0 {
            return 0;
        }
        let mut inner = lock_unpoisoned(&self.inner);
        let bound = inner.slots.len();
        let mut avail = want;
        let mut cur = Some(id);
        let mut steps = 0usize;
        let mut visited = false;
        while let Some(nid) = cur {
            let Some(n) = inner.get(nid) else {
                return 0;
            };
            visited = true;
            if n.limits.fuel != u64::MAX {
                avail = avail.min(n.limits.fuel.saturating_sub(n.used_fuel));
            }
            cur = step_ancestor(nid, n.parent, &mut steps, bound);
        }
        if !visited || avail == 0 {
            return 0;
        }
        let mut cur = Some(id);
        let mut steps = 0usize;
        while let Some(nid) = cur {
            let n = inner.get_mut(nid).unwrap();
            if n.limits.fuel != u64::MAX {
                n.used_fuel = n.used_fuel.saturating_add(avail);
            }
            let parent = n.parent;
            cur = step_ancestor(nid, parent, &mut steps, bound);
        }
        avail
    }

    /// Draw a fuel chunk from `id` and every ancestor using the shared [`temen_ir::fuel_draw`]
    /// half-room rule (clamped by `max_chunk`), so no single vCPU hoards all of a small budget
    /// while siblings run (`#1944`, `#3069`).
    pub fn draw_fuel_chunk(&self, id: BudgetId, max_chunk: u64) -> u64 {
        if max_chunk == 0 {
            return 0;
        }
        let mut inner = lock_unpoisoned(&self.inner);
        let bound = inner.slots.len();
        let mut min_room = u64::MAX;
        let mut cur = Some(id);
        let mut steps = 0usize;
        let mut visited = false;
        while let Some(nid) = cur {
            let Some(n) = inner.get(nid) else {
                return 0;
            };
            visited = true;
            if n.limits.fuel != u64::MAX {
                min_room = min_room.min(n.limits.fuel.saturating_sub(n.used_fuel));
            }
            cur = step_ancestor(nid, n.parent, &mut steps, bound);
        }
        if !visited || min_room == 0 {
            return 0;
        }
        let take = if min_room == u64::MAX {
            max_chunk
        } else {
            temen_ir::fuel_draw(min_room).min(max_chunk)
        };
        if take == 0 {
            return 0;
        }
        let mut cur = Some(id);
        let mut steps = 0usize;
        while let Some(nid) = cur {
            let n = inner.get_mut(nid).unwrap();
            if n.limits.fuel != u64::MAX {
                n.used_fuel = n.used_fuel.saturating_add(take);
            }
            let parent = n.parent;
            cur = step_ancestor(nid, parent, &mut steps, bound);
        }
        take
    }

    /// Atomically take exactly `amount` fuel units from `id` and every ancestor, all-or-nothing
    /// (`#3081`: pays a spawned thread's entry charge without touching the spawner's held chunk).
    pub fn take_fuel_exact(&self, id: BudgetId, amount: u64) -> bool {
        if amount == 0 {
            return true;
        }
        let mut inner = lock_unpoisoned(&self.inner);
        let bound = inner.slots.len();
        let mut cur = Some(id);
        let mut steps = 0usize;
        let mut visited = false;
        while let Some(nid) = cur {
            let Some(n) = inner.get(nid) else {
                return false;
            };
            visited = true;
            if n.limits.fuel != u64::MAX && n.limits.fuel.saturating_sub(n.used_fuel) < amount {
                return false;
            }
            cur = step_ancestor(nid, n.parent, &mut steps, bound);
        }
        if !visited {
            return false;
        }
        let mut cur = Some(id);
        let mut steps = 0usize;
        while let Some(nid) = cur {
            let n = inner.get_mut(nid).unwrap();
            if n.limits.fuel != u64::MAX {
                n.used_fuel = n.used_fuel.saturating_add(amount);
            }
            let parent = n.parent;
            cur = step_ancestor(nid, parent, &mut steps, bound);
        }
        true
    }

    /// Refund unburned fuel from a Carrier's [`crate::FuelCell`] back up the ancestry chain.
    pub fn refund_fuel(&self, id: BudgetId, unused: u64) {
        if unused == 0 {
            return;
        }
        let mut inner = lock_unpoisoned(&self.inner);
        let bound = inner.slots.len();
        let mut cur = Some(id);
        let mut steps = 0usize;
        while let Some(nid) = cur {
            let Some(n) = inner.get_mut(nid) else {
                break;
            };
            if n.limits.fuel != u64::MAX {
                n.used_fuel = n.used_fuel.saturating_sub(unused);
            }
            let parent = n.parent;
            cur = step_ancestor(nid, parent, &mut steps, bound);
        }
    }

    /// Acquire `count` D66 execution lanes along the ancestry chain from `id` to root (all or nothing).
    pub fn acquire_lanes(&self, id: BudgetId, count: u32) -> bool {
        if count == 0 {
            return true;
        }
        let mut inner = lock_unpoisoned(&self.inner);
        try_acquire_lanes_locked(&mut inner, id, count)
    }

    /// Acquire one D66 execution lane along the ancestry chain from `id` to root.
    pub fn acquire_lane(&self, id: BudgetId) -> bool {
        self.acquire_lanes(id, 1)
    }

    /// Block until one D66 execution lane is available along the ancestry chain from `id` to root,
    /// returning `false` if `is_aborted()` becomes true or the effective lane cap is `0`.
    pub fn acquire_lane_blocking(
        &self,
        id: BudgetId,
        mut is_aborted: impl FnMut() -> bool,
    ) -> bool {
        let mut inner = lock_unpoisoned(&self.inner);
        loop {
            if is_aborted() {
                return false;
            }
            if try_acquire_lanes_locked(&mut inner, id, 1) {
                return true;
            }
            if lanes_cap_locked(&inner, id) == 0 {
                return false;
            }
            inner = wait_unpoisoned(&self.lane_cv, inner);
        }
    }

    /// Wake all carriers waiting in [`Self::acquire_lane_blocking`] (e.g. when a domain ends).
    pub fn notify_lane_waiters(&self) {
        let _inner = lock_unpoisoned(&self.inner);
        self.lane_cv.notify_all();
    }

    /// Release `count` D66 execution lanes back up the ancestry chain, cascading reclamation if dead.
    pub fn release_lanes(&self, id: BudgetId, count: u32) {
        if count == 0 {
            return;
        }
        let mut inner = lock_unpoisoned(&self.inner);
        let bound = inner.slots.len();
        let mut cur = Some(id);
        let mut steps = 0usize;
        while let Some(nid) = cur {
            let Some(n) = inner.get_mut(nid) else {
                break;
            };
            n.used_lanes = n.used_lanes.saturating_sub(count);
            let parent = n.parent;
            cur = step_ancestor(nid, parent, &mut steps, bound);
        }
        inner.try_reclaim(id);
        self.lane_cv.notify_all();
    }

    /// Release one D66 execution lane back up the ancestry chain.
    pub fn release_lane(&self, id: BudgetId) {
        self.release_lanes(id, 1);
    }

    /// Effective D66 parallelism ceiling along the ancestry chain from `id` to root
    /// (`min(n.limits.lanes)` — reported to guests via `self.parallelism` op 19).
    pub fn lanes_cap(&self, id: BudgetId) -> u32 {
        let inner = lock_unpoisoned(&self.inner);
        lanes_cap_locked(&inner, id)
    }

    /// Compact all live nodes into topological order with dense `BudgetId(0..K)` (every parent
    /// strictly precedes its children, `generation == 0`) and return `(snaps, old_to_dense)`.
    pub fn snapshot_compacted(&self) -> (Vec<BudgetSnapshot>, HashMap<BudgetId, BudgetId>) {
        let inner = lock_unpoisoned(&self.inner);
        // Build parent -> live children adjacency list for deterministic BFS topological order.
        let mut children_of: HashMap<BudgetId, Vec<BudgetId>> = HashMap::new();
        for (idx, slot) in inner.slots.iter().enumerate() {
            if let Some(ref n) = slot.node {
                let id = BudgetId::from_parts(idx as u32, slot.generation);
                if let Some(p) = n.parent {
                    children_of.entry(p).or_default().push(id);
                }
            }
        }
        let mut out = Vec::with_capacity(inner.live_count);
        let mut remap = HashMap::with_capacity(inner.live_count);
        let mut q = VecDeque::new();
        if inner.get(BudgetId::ROOT).is_some() {
            q.push_back(BudgetId::ROOT);
        }
        while let Some(old_id) = q.pop_front() {
            let Some(n) = inner.get(old_id) else {
                continue;
            };
            let new_id = BudgetId(out.len() as u32);
            remap.insert(old_id, new_id);
            let new_parent = n.parent.and_then(|p| remap.get(&p).copied());
            out.push(BudgetSnapshot {
                id: new_id,
                parent: new_parent,
                limits: n.limits,
                used_mem: n.used_mem,
                used_fuel: n.used_fuel,
                used_tasks: n.used_tasks,
                used_lanes: n.used_lanes,
                closed: n.closed,
            });
            if let Some(kids) = children_of.get(&old_id) {
                for &k in kids {
                    q.push_back(k);
                }
            }
        }
        (out, remap)
    }

    /// Snapshot all live nodes compacted to dense `0..K` (for durability / inspection).
    pub fn snapshot(&self) -> Vec<BudgetSnapshot> {
        self.snapshot_compacted().0
    }

    /// Restore a [`BudgetTree`] from durable snapshots, failing closed if any untrusted node
    /// claims a ceiling above `host_root_limits` (root) or above its parent's ceiling (child),
    /// or if restored usage exceeds its ceiling (Invariant 3 `#3100`).
    pub fn restore_from_snapshots(
        snaps: &[BudgetSnapshot],
        host_root_limits: Limits,
    ) -> Result<BudgetTree, &'static str> {
        if snaps.is_empty() {
            return Ok(BudgetTree::new(host_root_limits));
        }
        if snaps.len() > BudgetId::INDEX_MASK as usize {
            return Err("budget tree exceeds maximum node capacity");
        }
        let mut nodes: Vec<Node> = Vec::with_capacity(snaps.len());
        for (idx, s) in snaps.iter().enumerate() {
            if s.id.0 as usize != idx {
                return Err("non-contiguous budget node ids");
            }
            let ceiling = if idx == 0 {
                if s.parent.is_some() {
                    return Err("root budget node must have no parent");
                }
                host_root_limits
            } else {
                let Some(p) = s.parent else {
                    return Err("non-root budget node missing parent");
                };
                if (p.0 as usize) >= idx {
                    return Err("budget node parent must precede child");
                }
                nodes[p.0 as usize].limits
            };
            if s.limits.mem > ceiling.mem {
                return Err("restored mem ceiling exceeds host/parent grant");
            }
            if s.limits.fuel > ceiling.fuel
                && !(s.parent == Some(BudgetId::ROOT) && s.limits.fuel == u64::MAX)
            {
                return Err("restored fuel ceiling exceeds host/parent grant");
            }
            if s.limits.tasks > ceiling.tasks {
                return Err("restored task ceiling exceeds host/parent grant");
            }
            if s.limits.lanes > ceiling.lanes {
                return Err("restored lane ceiling exceeds host/parent grant");
            }
            if s.used_mem > s.limits.mem {
                return Err("restored mem usage exceeds ceiling");
            }
            if s.used_tasks > s.limits.tasks {
                return Err("restored task usage exceeds ceiling");
            }
            if s.used_fuel > s.limits.fuel {
                return Err("restored fuel usage exceeds ceiling");
            }
            if let Some(p) = s.parent {
                nodes[p.0 as usize].live_children =
                    nodes[p.0 as usize].live_children.saturating_add(1);
            }
            nodes.push(Node {
                parent: s.parent,
                limits: s.limits,
                requested_lanes: s.limits.lanes,
                used_mem: s.used_mem,
                used_fuel: s.used_fuel,
                used_tasks: s.used_tasks,
                used_lanes: 0, // lanes are re-acquired live by restored Carriers
                closed: s.closed,
                refcount: 0,
                had_ref: false,
                live_children: 0,
            });
        }
        // Invariant 3 (#3149): every charge walks up to the root, so no parent's reported usage
        // may be smaller than the sum of its direct children's usage (prevents forged `used = 0`
        // hiding subtree allocations from ancestor ceilings).
        let mut child_mem = vec![0u64; nodes.len()];
        let mut child_tasks = vec![0u64; nodes.len()];
        let mut child_fuel = vec![0u64; nodes.len()];
        for idx in (0..nodes.len()).rev() {
            if nodes[idx].used_mem < child_mem[idx] {
                return Err("restored parent mem usage is below sum of child usage");
            }
            if nodes[idx].used_tasks < child_tasks[idx] {
                return Err("restored parent task usage is below sum of child usage");
            }
            if nodes[idx].used_fuel < child_fuel[idx] {
                return Err("restored parent fuel usage is below sum of child usage");
            }
            if let Some(p) = nodes[idx].parent {
                let pi = p.0 as usize;
                child_mem[pi] = child_mem[pi]
                    .checked_add(nodes[idx].used_mem)
                    .ok_or("restored subtree mem usage overflow")?;
                child_tasks[pi] = child_tasks[pi]
                    .checked_add(nodes[idx].used_tasks)
                    .ok_or("restored subtree task usage overflow")?;
                child_fuel[pi] = child_fuel[pi]
                    .checked_add(nodes[idx].used_fuel)
                    .ok_or("restored subtree fuel usage overflow")?;
            }
        }
        let live_count = nodes.len();
        let slots = nodes
            .into_iter()
            .map(|n| Slot {
                generation: 0,
                node: Some(n),
            })
            .collect();
        Ok(BudgetTree {
            inner: Mutex::new(TreeInner {
                slots,
                free_list: Vec::new(),
                live_count,
            }),
            lane_cv: Condvar::new(),
        })
    }

    /// True if `id` names a currently live node in this `BudgetTree`.
    pub fn has_node(&self, id: BudgetId) -> bool {
        let inner = lock_unpoisoned(&self.inner);
        inner.get(id).is_some()
    }

    /// Invariant 3 (`#3149` / `#3160`): reconcile the root node's usage against the actual
    /// memory (`min_mem`) and live task count (`min_tasks`) rebuilt from an untrusted snapshot.
    /// Never allows a forged `used_mem = 0` or `used_tasks = 0` to hide live cut resources or
    /// exceed the restoring host's ceiling.
    pub fn ensure_min_root_usage(&self, min_mem: u64, min_tasks: u64) -> Result<(), &'static str> {
        let mut inner = lock_unpoisoned(&self.inner);
        let Some(root) = inner.get_mut(BudgetId::ROOT) else {
            return Err("budget tree missing root node");
        };
        let eff_mem = root.used_mem.max(min_mem);
        if eff_mem > root.limits.mem {
            return Err("snapshot cut memory exceeds root mem ceiling");
        }
        let eff_tasks = root.used_tasks.max(min_tasks);
        if eff_tasks > root.limits.tasks {
            return Err("snapshot cut tasks exceed root task ceiling");
        }
        root.used_mem = eff_mem;
        root.used_tasks = eff_tasks;
        Ok(())
    }
}

/// Advance one step up the `BudgetTree` ancestry chain while guarding against self-loops and
/// bounding total steps to `slot_count` so a malformed tree can never infinite-loop (`#3315`,
/// `#2391`).
#[inline]
fn step_ancestor(
    nid: BudgetId,
    parent: Option<BudgetId>,
    steps: &mut usize,
    slot_count: usize,
) -> Option<BudgetId> {
    *steps += 1;
    debug_assert!(
        *steps <= slot_count,
        "BudgetTree ancestor walk exceeded slot_count ({slot_count})"
    );
    if *steps > slot_count {
        return None;
    }
    if let Some(p) = parent {
        debug_assert!(p != nid, "BudgetTree self-cycle on id {:?}", nid);
        if p == nid {
            return None;
        }
    }
    parent
}

fn try_acquire_lanes_locked(inner: &mut TreeInner, id: BudgetId, count: u32) -> bool {
    let bound = inner.slots.len();
    let mut cur = Some(id);
    let mut steps = 0usize;
    let mut visited = false;
    while let Some(nid) = cur {
        let Some(n) = inner.get(nid) else {
            return false;
        };
        visited = true;
        if n.used_lanes
            .checked_add(count)
            .is_none_or(|t| t > n.limits.lanes)
        {
            return false;
        }
        cur = step_ancestor(nid, n.parent, &mut steps, bound);
    }
    if !visited {
        return false;
    }
    let mut cur = Some(id);
    let mut steps = 0usize;
    while let Some(nid) = cur {
        let n = inner.get_mut(nid).unwrap();
        n.used_lanes += count;
        let parent = n.parent;
        cur = step_ancestor(nid, parent, &mut steps, bound);
    }
    true
}

fn lanes_cap_locked(inner: &TreeInner, id: BudgetId) -> u32 {
    let bound = inner.slots.len();
    let mut cur = Some(id);
    let mut steps = 0usize;
    let mut cap = u32::MAX;
    let mut visited = false;
    while let Some(nid) = cur {
        let Some(n) = inner.get(nid) else {
            return 0;
        };
        visited = true;
        cap = cap.min(n.limits.lanes);
        cur = step_ancestor(nid, n.parent, &mut steps, bound);
    }
    if visited {
        cap
    } else {
        0
    }
}

/// One bounded host-buffer allocator charging `Budget.mem` (`#3187` §7, replaces `BUDGET_CHANNEL`).
///
/// Every capability host buffer (pipes, stdout/stderr, memfs, sockets, offer queues) allocates
/// its byte charge through `CapPool`; dropping a [`CapAlloc`] automatically refunds `Budget.mem`.
/// Holds a strong [`BudgetRef`] so the paying budget node stays alive while any `CapPool` exists
/// (`#2391`).
#[derive(Clone)]
pub struct CapPool {
    budget_ref: BudgetRef,
}

impl CapPool {
    pub fn new(budgets: Arc<BudgetTree>, budget: BudgetId) -> CapPool {
        let _ = budgets.retain(budget);
        CapPool {
            budget_ref: BudgetRef {
                budgets,
                id: budget,
            },
        }
    }

    #[inline]
    pub fn budget(&self) -> BudgetId {
        self.budget_ref.id()
    }

    /// Reserve `bytes` of host-buffer memory against `self.budget`, returning an RAII [`CapAlloc`].
    pub fn try_alloc(&self, bytes: u64) -> Option<CapAlloc> {
        let budgets = self.budget_ref.budgets();
        let budget = self.budget_ref.id();
        if !budgets.charge_mem(budget, bytes) {
            return None;
        }
        Some(CapAlloc {
            budgets: Arc::clone(budgets),
            budget,
            bytes,
        })
    }
}

/// RAII host-buffer charge against `BudgetTree.mem`; refunds on [`Drop`].
pub struct CapAlloc {
    budgets: Arc<BudgetTree>,
    budget: BudgetId,
    bytes: u64,
}

impl CapAlloc {
    #[inline]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Grow this allocation by `extra` bytes (all-or-nothing against `BudgetTree.mem`).
    pub fn try_grow(&mut self, extra: u64) -> bool {
        let Some(next) = self.bytes.checked_add(extra) else {
            return false;
        };
        if !self.budgets.charge_mem(self.budget, extra) {
            return false;
        }
        self.bytes = next;
        true
    }

    /// Release `freed` bytes (clamped to `self.bytes`) back to `BudgetTree.mem`.
    pub fn shrink(&mut self, freed: u64) {
        let actual = freed.min(self.bytes);
        if actual > 0 {
            self.bytes -= actual;
            self.budgets.refund_mem(self.budget, actual);
        }
    }
}

impl Drop for CapAlloc {
    fn drop(&mut self) {
        if self.bytes > 0 {
            self.budgets.refund_mem(self.budget, self.bytes);
            self.bytes = 0;
        }
    }
}

/// Fixed host-memory charge per capability table entry (descriptor, path, mapping, job, etc.) so
/// the number of entries a guest holds is bounded alongside the bytes they store (`#2306`).
pub const TABLE_ENTRY: u64 = 128;

/// Host memory a guest causes through a capability (file bytes, pipe/socket queues, job outputs,
/// table entries), charged against `BudgetTree.mem` via an optional [`CapPool`] payer (`#2306`,
/// `#3187` §7). Growing is all-or-nothing; shrinking refunds the difference; dropping refunds all.
/// A `HostCharge` with `payer == None` tracks byte count without charging a budget (embedder state).
#[derive(Default)]
pub struct HostCharge {
    payer: Option<CapPool>,
    bytes: u64,
}

impl HostCharge {
    /// An empty charge tracking bytes against `payer` as it grows.
    pub fn new(payer: Option<CapPool>) -> HostCharge {
        HostCharge { payer, bytes: 0 }
    }

    /// Who this charge bills, if bound.
    #[inline]
    pub fn payer(&self) -> Option<&CapPool> {
        self.payer.as_ref()
    }

    /// Bytes currently charged.
    #[inline]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }

    /// Set the charged byte count to `bytes`; returns `false` (leaving the charge unchanged) when
    /// growing would exceed an ancestor's `Budget.mem` ceiling.
    #[inline]
    pub fn resize(&mut self, bytes: u64) -> bool {
        self.set(bytes, false)
    }

    /// Like [`Self::resize`], but charges past ceilings (for pre-seeded / restored state).
    #[inline]
    pub fn force(&mut self, bytes: u64) {
        let _ = self.set(bytes, true);
    }

    /// Reserve room for at least `held` bytes, doubling when possible (or charging exact `held`
    /// when doubling does not fit) to amortize budget-tree updates.
    #[inline]
    pub fn grow_to(&mut self, held: u64) -> bool {
        held <= self.bytes
            || [self.bytes.saturating_mul(2), held]
                .into_iter()
                .any(|r| r >= held && usize::try_from(r).is_ok() && self.resize(r))
    }

    /// Shrink charged capacity back down to `2 * held` once `held` falls below a quarter of room.
    #[inline]
    pub fn shrink_to(&mut self, held: u64) {
        if held < self.bytes / 4 {
            self.resize(held.saturating_mul(2));
        }
    }

    /// Charge room for `len` bytes and fallibly reserve capacity in `bytes`.
    pub fn reserve(&mut self, bytes: &mut Vec<u8>, len: u64) -> bool {
        let had = self.bytes;
        if !self.grow_to(len) {
            return false;
        }
        if bytes.capacity() < len as usize
            && bytes
                .try_reserve_exact((self.bytes as usize).saturating_sub(bytes.len()))
                .is_err()
        {
            self.resize(had);
            return false;
        }
        true
    }

    /// Bind an unbound charge to `payer` unconditionally (seeded state).
    pub fn bind(&mut self, payer: &CapPool) {
        let _ = self.bind_as(payer, true);
    }

    /// Bind an unbound charge to `payer` for restored state.
    pub fn rebind(&mut self, payer: &CapPool) -> bool {
        self.bind_as(payer, true)
    }

    /// Bind an unbound charge to `payer` strictly within every `Budget.mem` ceiling (fork copy).
    pub fn bind_within(&mut self, payer: &CapPool) -> bool {
        self.bind_as(payer, false)
    }

    fn bind_as(&mut self, payer: &CapPool, forced: bool) -> bool {
        if self.payer.is_some() {
            return true;
        }
        let bytes = std::mem::take(&mut self.bytes);
        self.payer = Some(payer.clone());
        if self.set(bytes, forced) {
            return true;
        }
        self.payer = None;
        self.bytes = bytes;
        false
    }

    #[inline]
    fn set(&mut self, bytes: u64, forced: bool) -> bool {
        if let Some(p) = self.payer.as_ref() {
            let budgets = p.budget_ref.budgets();
            let budget = p.budget_ref.id();
            if bytes < self.bytes {
                budgets.refund_mem(budget, self.bytes - bytes);
            } else if bytes > self.bytes {
                let delta = bytes - self.bytes;
                if forced {
                    budgets.force_charge_mem(budget, delta);
                } else if !budgets.charge_mem(budget, delta) {
                    return false;
                }
            }
        }
        self.bytes = bytes;
        true
    }
}

impl Drop for HostCharge {
    fn drop(&mut self) {
        self.set(0, false);
    }
}

/// Fallible, budget-charged byte buffer/queue held by host capabilities (`#2306`, `#3187` §7).
///
/// Charges `BudgetTree.mem` via [`HostCharge`] before allocating, grows by doubling (or exact fit),
/// shrinks when under a quarter full, and supports O(1)-amortized front consumption via `consume`.
#[derive(Default)]
pub struct HostBuffer {
    bytes: Vec<u8>,
    head: usize,
    room: HostCharge,
}

impl HostBuffer {
    /// An empty buffer charging `payer` as it grows.
    pub fn new(payer: Option<CapPool>) -> HostBuffer {
        HostBuffer::from_parts(Vec::new(), HostCharge::new(payer))
    }

    /// Wrap pre-existing `bytes`, charging `payer` unconditionally (seeded or restored state).
    pub fn forced(payer: Option<CapPool>, bytes: Vec<u8>) -> HostBuffer {
        let mut room = HostCharge::new(payer);
        room.force(bytes.capacity() as u64);
        HostBuffer::from_parts(bytes, room)
    }

    /// Assemble from an existing `Vec<u8>` and its [`HostCharge`].
    pub fn from_parts(bytes: Vec<u8>, room: HostCharge) -> HostBuffer {
        HostBuffer {
            bytes,
            head: 0,
            room,
        }
    }

    /// [`HostCharge::bind`].
    pub fn bind(&mut self, payer: &CapPool) {
        self.room.bind(payer);
    }

    /// [`HostCharge::rebind`].
    pub fn rebind(&mut self, payer: &CapPool) -> bool {
        self.room.rebind(payer)
    }

    /// [`HostCharge::bind_within`].
    pub fn bind_within(&mut self, payer: &CapPool) -> bool {
        self.room.bind_within(payer)
    }

    /// Replace contents with `bytes`, charged unconditionally (state restore / rewind).
    pub fn restore(&mut self, bytes: Vec<u8>) {
        self.room.force(bytes.capacity() as u64);
        self.bytes = bytes;
        self.head = 0;
    }

    /// Resize logical length to `len` (zero-filling any growth). Returns `false` unchanged on OOM.
    pub fn resize(&mut self, len: u64) -> bool {
        let Some(end) = len.checked_add(self.head as u64) else {
            return false;
        };
        if !self.room.reserve(&mut self.bytes, end) {
            return false;
        }
        self.bytes.resize(end as usize, 0);
        self.settle();
        true
    }

    /// Write `data` at offset `at`, zero-filling any gap. Returns `false` unchanged on OOM.
    pub fn write_at(&mut self, at: u64, data: &[u8]) -> bool {
        let Some(end) = at.checked_add(data.len() as u64) else {
            return false;
        };
        if end > self.len() as u64 && !self.resize(end) {
            return false;
        }
        self[at as usize..end as usize].copy_from_slice(data);
        true
    }

    /// Append `data` to the end of the buffer.
    pub fn push(&mut self, data: &[u8]) -> bool {
        self.write_at(self.len() as u64, data)
    }

    /// Drop the first `n` bytes (queue consumption).
    pub fn consume(&mut self, n: usize) {
        self.head += n.min(self.len());
        self.settle();
    }

    /// Take all live bytes, leaving this buffer empty and releasing its budget charge.
    pub fn take(&mut self) -> Vec<u8> {
        let mut bytes = std::mem::take(&mut self.bytes);
        bytes.drain(..std::mem::take(&mut self.head));
        self.room.resize(0);
        bytes
    }

    /// Clone live bytes into a new [`HostBuffer`] charged to `payer` within every ceiling.
    pub fn clone_within(&self, payer: Option<CapPool>) -> Option<HostBuffer> {
        let mut out = HostBuffer::new(payer);
        if out.push(self) {
            Some(out)
        } else {
            None
        }
    }

    fn settle(&mut self) {
        if self.head > 0 && self.head >= self.bytes.len() - self.head {
            self.bytes.drain(..self.head);
            self.head = 0;
        }
        if (self.bytes.len() as u64) < self.room.bytes() / 4 {
            self.bytes.shrink_to_fit();
            self.room.resize(self.bytes.capacity() as u64);
        }
    }
}

/// Process-wide atomic counter tracking shared OS resources (file descriptors, mappings, VA).
#[derive(Debug, Default)]
pub struct Pool(core::sync::atomic::AtomicU64);

impl Pool {
    /// A pool with zero units currently held.
    pub const fn new() -> Pool {
        Pool(core::sync::atomic::AtomicU64::new(0))
    }

    /// Take `n` units: returns `false` (taking nothing) if `check` and `used + n > size`.
    pub fn take(&self, n: u64, size: u64, check: bool) -> bool {
        n == 0
            || self.update(|used| {
                let now = used.saturating_add(n);
                (!check || now <= size).then_some(now)
            })
    }

    /// Return `n` units to the pool.
    pub fn give(&self, n: u64) {
        self.update(|used| Some(used.saturating_sub(n)));
    }

    /// Reconcile a tree's held count from `was` to `now` (e.g. snapshot restore).
    pub fn settle(&self, was: u64, now: u64) {
        self.update(|used| Some(used.saturating_add(now).saturating_sub(was)));
    }

    /// Current held count.
    pub fn used(&self) -> u64 {
        self.0.load(core::sync::atomic::Ordering::Acquire)
    }

    fn update(&self, f: impl Fn(u64) -> Option<u64>) -> bool {
        use core::sync::atomic::Ordering;
        let mut used = self.0.load(Ordering::Acquire);
        loop {
            let Some(now) = f(used) else {
                return false;
            };
            match self
                .0
                .compare_exchange_weak(used, now, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => return true,
                Err(seen) => used = seen,
            }
        }
    }
}

/// #2268 — OS mappings reserved for the host's own runtime below `vm.max_map_count`.
const MAPS_HOST_RESERVE: u64 = 8192;
/// #2268 — Linux's default `vm.max_map_count`, for a host that cannot read its own.
const MAPS_LINUX_DEFAULT: u64 = 65530;
/// #2268 — OS mappings held by one live vCPU thread (stack + guard + alt-sigstack + guard).
pub const MAPS_PER_VCPU: u64 = 4;
/// Offload pool thread count per domain.
pub const OFFLOAD_POOL_THREADS: usize = 4;
/// #2268 — OS mappings held by one domain (window runs + JIT arena + offload pool).
pub const MAPS_PER_DOMAIN: u64 =
    temen_ir::WINDOW_RUNS + 5 + OFFLOAD_POOL_THREADS as u64 * MAPS_PER_VCPU;

/// #2268 — process-wide OS mapping pool ceiling (`vm.max_map_count - MAPS_HOST_RESERVE` on
/// Linux/Android, `u64::MAX` elsewhere).
pub fn maps_pool() -> u64 {
    static POOL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *POOL.get_or_init(|| {
        if cfg!(any(target_os = "linux", target_os = "android")) {
            std::fs::read_to_string("/proc/sys/vm/max_map_count")
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
                .unwrap_or(MAPS_LINUX_DEFAULT)
                .saturating_sub(MAPS_HOST_RESERVE)
        } else {
            u64::MAX
        }
    })
}

/// #2268 — single process-wide counter of OS mappings held across all active domains.
pub static MAPS_IN_USE: Pool = Pool::new();

/// Default root fuel grant when an embedder specifies none (`#2113`).
pub const DEFAULT_FUEL: u64 = 1 << 40;
/// Default root `mem` grant when an embedder specifies none (4 GiB, `#2113` / `#2268`).
pub const DEFAULT_MEM: u64 = 4 << 30;
/// Default root `channel` grant when an embedder specifies none (4 GiB, `#2113`).
pub const DEFAULT_CHANNEL: u64 = 4 << 30;
/// Default root `spawn` / task grant when an embedder specifies none (`#2113`).
pub const DEFAULT_SPAWN: u64 = 256;

/// Default parallel worker count: host parallelism clamped to `[1, 32]` (1 on wasm).
pub fn pool_workers() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .clamp(1, 32)
}

impl core::ops::Deref for HostBuffer {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.bytes[self.head..]
    }
}

impl core::ops::DerefMut for HostBuffer {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.bytes[self.head..]
    }
}

/// RAII D66 execution lane reservation against [`BudgetTree`]; releases automatically on [`Drop`].
pub struct LaneGuard {
    budgets: Arc<BudgetTree>,
    budget: BudgetId,
}

impl LaneGuard {
    /// Acquire one D66 execution lane from `budgets` as an RAII guard.
    pub fn acquire(budgets: &Arc<BudgetTree>, id: BudgetId) -> Option<LaneGuard> {
        if !budgets.acquire_lane(id) {
            return None;
        }
        Some(LaneGuard {
            budgets: Arc::clone(budgets),
            budget: id,
        })
    }

    /// Block until one D66 execution lane is available from `budgets`, returning `None` if
    /// `is_aborted()` becomes true or the node's effective lane cap is `0`.
    pub fn acquire_blocking(
        budgets: &Arc<BudgetTree>,
        id: BudgetId,
        is_aborted: impl FnMut() -> bool,
    ) -> Option<LaneGuard> {
        if !budgets.acquire_lane_blocking(id, is_aborted) {
            return None;
        }
        Some(LaneGuard {
            budgets: Arc::clone(budgets),
            budget: id,
        })
    }

    #[inline]
    pub fn budget(&self) -> BudgetId {
        self.budget
    }
}

impl Drop for LaneGuard {
    fn drop(&mut self) {
        self.budgets.release_lane(self.budget);
    }
}

#[cfg(all(test, not(any(loom, shuttle))))]
mod tests {
    use super::*;

    #[test]
    fn ceiling_overcommit_and_all_or_nothing_charge() {
        let tree = BudgetTree::new(Limits {
            mem: 1000,
            fuel: 500,
            tasks: 4,
            lanes: 4,
        });
        // Two children each given 800 mem and 3 lanes (overcommitted relative to parent's 1000/4).
        let c1 = tree
            .split(
                BudgetId::ROOT,
                Limits {
                    mem: 800,
                    fuel: 400,
                    tasks: 3,
                    lanes: 3,
                },
            )
            .unwrap();
        let c2 = tree
            .split(
                BudgetId::ROOT,
                Limits {
                    mem: 800,
                    fuel: 400,
                    tasks: 3,
                    lanes: 3,
                },
            )
            .unwrap();

        assert!(tree.charge_mem(c1, 700));
        // c2 has 800 local room, but root only has 300 left -> all-or-nothing refusal.
        assert!(!tree.charge_mem(c2, 400));
        assert_eq!(tree.remaining(c2).unwrap().mem, 300);
        assert!(tree.charge_mem(c2, 300));
        tree.refund_mem(c1, 700);
        assert_eq!(tree.remaining(BudgetId::ROOT).unwrap().mem, 700);

        // Overcommitted lanes are enforced at acquire_lanes time (first-to-acquire wins, bounded by root).
        assert!(tree.acquire_lanes(c1, 3));
        assert!(!tree.acquire_lanes(c2, 2)); // 3 + 2 > root's 4
        assert!(tree.acquire_lanes(c2, 1));
        tree.release_lanes(c1, 3);
        assert!(tree.acquire_lanes(c2, 2)); // now 1 + 2 = 3 <= c2's 3 and <= root's 4
    }

    #[test]
    fn transfer_raises_descendant_only_and_close_blocks_further_splits() {
        let tree = BudgetTree::new(Limits {
            mem: 1000,
            fuel: 500,
            tasks: 10,
            lanes: 4,
        });
        let c1 = tree
            .split(
                BudgetId::ROOT,
                Limits {
                    mem: 200,
                    fuel: 100,
                    tasks: 2,
                    lanes: 1,
                },
            )
            .unwrap();
        let c2 = tree
            .split(
                BudgetId::ROOT,
                Limits {
                    mem: 200,
                    fuel: 100,
                    tasks: 2,
                    lanes: 1,
                },
            )
            .unwrap();
        // Peer transfer is rejected (Invariant 3).
        assert!(!tree.transfer(c1, c2, Limits::default()));
        // Ancestor transfer raises c1 clamped to root.
        assert!(tree.transfer(
            BudgetId::ROOT,
            c1,
            Limits {
                mem: 9999,
                fuel: 300,
                tasks: 5,
                lanes: 2,
            }
        ));
        assert_eq!(tree.remaining(c1).unwrap().mem, 1000);
        assert_eq!(tree.remaining(c1).unwrap().fuel, 300);
        // Close prevents future splits from c1, without closing root.
        assert!(!tree.close(BudgetId::ROOT));
        assert!(tree.close(c1));
        assert!(!tree.close(c1));
        assert!(tree.split(c1, Limits::default()).is_none());
    }

    #[test]
    fn read_guest_hides_root_fuel_and_cap_pool_refunds_on_drop() {
        let tree = Arc::new(BudgetTree::new(Limits {
            mem: 1024,
            fuel: 100,
            tasks: 4,
            lanes: 2,
        }));
        // Guest reading root sees unlimited fuel (#2337), while host sees 100.
        assert_eq!(tree.remaining(BudgetId::ROOT).unwrap().fuel, 100);
        assert_eq!(tree.read_guest(BudgetId::ROOT).unwrap().fuel, u64::MAX);

        let child = tree
            .split(
                BudgetId::ROOT,
                Limits {
                    mem: 512,
                    fuel: 60,
                    tasks: 2,
                    lanes: 1,
                },
            )
            .unwrap();
        assert_eq!(tree.read_guest(child).unwrap().fuel, 60);

        let pool = CapPool::new(Arc::clone(&tree), child);
        {
            let mut a = pool.try_alloc(300).unwrap();
            assert!(!a.try_grow(300)); // exceeds child's 512
            assert!(a.try_grow(200));
            assert_eq!(tree.remaining(child).unwrap().mem, 12);
            a.shrink(100);
            assert_eq!(tree.remaining(child).unwrap().mem, 112);
        }
        // Dropped `CapAlloc` refunds all remaining bytes.
        assert_eq!(tree.remaining(child).unwrap().mem, 512);
        assert_eq!(tree.remaining(BudgetId::ROOT).unwrap().mem, 1024);
    }

    #[test]
    fn fuel_draw_and_refund_respects_ancestors() {
        let tree = BudgetTree::new(Limits {
            mem: 1024,
            fuel: 100,
            tasks: 4,
            lanes: 2,
        });
        let child = tree
            .split(
                BudgetId::ROOT,
                Limits {
                    mem: 1024,
                    fuel: 80,
                    tasks: 2,
                    lanes: 1,
                },
            )
            .unwrap();

        assert_eq!(tree.draw_fuel(child, 60), 60);
        assert_eq!(tree.draw_fuel(child, 60), 20); // clamped by child's 80
        assert_eq!(tree.draw_fuel(child, 10), 0);
        tree.refund_fuel(child, 15);
        assert_eq!(tree.draw_fuel(child, 100), 15);
        assert_eq!(tree.remaining(BudgetId::ROOT).unwrap().fuel, 20);
    }

    #[test]
    fn lane_acquire_release_enforces_hierarchy() {
        let tree = BudgetTree::new(Limits {
            mem: 1024,
            fuel: u64::MAX,
            tasks: 10,
            lanes: 2,
        });
        let child = tree
            .split(
                BudgetId::ROOT,
                Limits {
                    mem: 1024,
                    fuel: u64::MAX,
                    tasks: 10,
                    lanes: 1,
                },
            )
            .unwrap();

        assert!(tree.acquire_lane(child));
        assert!(!tree.acquire_lane(child)); // child capped at 1
        assert!(tree.acquire_lane(BudgetId::ROOT)); // root takes 2nd lane
        assert!(!tree.acquire_lane(BudgetId::ROOT)); // root capped at 2
        tree.release_lane(child);
        assert!(tree.acquire_lane(child));
    }

    #[test]
    fn budget_tree_reclaims_and_compacts_2391() {
        let root_lim = Limits {
            mem: 1024 * 1024,
            fuel: 1_000_000,
            tasks: 64,
            lanes: 4,
        };
        let tree = Arc::new(BudgetTree::new(root_lim));
        let child_lim = Limits {
            mem: 4096,
            fuel: 100,
            tasks: 4,
            lanes: 2,
        };

        // 1. 5,000 sequential split/charge/fuel/refund/drop cycles reuse slot 1 with zero growth.
        let mut prev_id = None;
        for _ in 0..5000 {
            let bref = BudgetTree::split_ref(&tree, BudgetId::ROOT, child_lim).unwrap();
            let id = bref.id();
            assert_eq!(id.index(), 1);
            if let Some(old) = prev_id {
                assert_ne!(id, old, "reused slot must advance generation");
                assert!(!tree.has_node(old), "stale generation must be rejected");
                assert!(tree.remaining(old).is_none());
                assert!(!tree.charge_mem(old, 16));
            }
            assert!(tree.charge_mem(id, 1024));
            assert_eq!(tree.draw_fuel(id, 10), 10);
            tree.refund_mem(id, 1024);
            drop(bref);
            assert_eq!(tree.live_node_count(), 1);
            prev_id = Some(id);
        }
        assert_eq!(tree.slot_capacity(), 2);
        assert_eq!(tree.snapshot().len(), 1);
        assert_eq!(tree.snapshot()[0].used_fuel, 50_000);

        // 2. Cascade reclamation: parent closed & dropped while grandchild holds live charge;
        //    both stay alive until grandchild's charge refunds, then both cascade-reclaim.
        let p = BudgetTree::split_ref(&tree, BudgetId::ROOT, child_lim).unwrap();
        let pid = p.id();
        let g = BudgetTree::split_ref(&tree, pid, child_lim).unwrap();
        let gid = g.id();
        let pool = CapPool::new(Arc::clone(&tree), gid);
        let alloc = pool.try_alloc(512).unwrap();
        assert!(tree.close(pid));
        drop(p);
        drop(g);
        assert_eq!(tree.live_node_count(), 3, "CapPool + charge pin ancestry");
        drop(pool);
        assert_eq!(tree.live_node_count(), 3, "live charge still pins ancestry");
        drop(alloc);
        assert_eq!(
            tree.live_node_count(),
            1,
            "final refund cascades reclamation through closed parent"
        );

        // 3. Reused slot with child.index() < parent.index() still compacts topologically and
        //    restores cleanly via `restore_from_snapshots`.
        let a = BudgetTree::split_ref(&tree, BudgetId::ROOT, child_lim).unwrap(); // slot 1 or 2
        let b = BudgetTree::split_ref(&tree, BudgetId::ROOT, child_lim).unwrap();
        let bid = b.id();
        let aid_idx = a.id().index();
        drop(a); // frees aid_idx
        let c = BudgetTree::split_ref(&tree, bid, child_lim).unwrap(); // reuses aid_idx as child of b
        assert_eq!(c.id().index(), aid_idx);
        assert!(tree.charge_mem(c.id(), 256));
        let (snaps, remap) = tree.snapshot_compacted();
        assert_eq!(snaps.len(), 3);
        let new_b = remap[&bid];
        let new_c = remap[&c.id()];
        assert!(
            new_b.0 < new_c.0,
            "parent must precede child in compact snap"
        );
        let restored = BudgetTree::restore_from_snapshots(&snaps, root_lim).unwrap();
        assert_eq!(restored.live_node_count(), 3);
        assert_eq!(restored.used_mem(new_c), 256);
        assert_eq!(restored.used_mem(new_b), 256);
        assert_eq!(restored.used_mem(BudgetId::ROOT), 256);
        tree.refund_mem(c.id(), 256);
        drop(c);
        drop(b);
        assert_eq!(tree.live_node_count(), 1);
    }
}
