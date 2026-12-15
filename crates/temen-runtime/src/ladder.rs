//! Generic sorted, stride-gated, coord-0-pinned, budget-evicting checkpoint ladder
//! (`#1457`, `#1459`, `#3338`, `#3391`).
//!
//! Pure `#![forbid(unsafe_code)]`, wasm32-clean. Shared by `RuntimeDebugSession` (`Checkpoint`)
//! and `DomainSession` frame-boundary scrubbing (`SessionCheckpoint` / embedder wrappers) so all
//! time-travel rungs ride one canonical deduplicating ring (`INVARIANTS.md` #15).

/// A snapshot rung stored in a [`CheckpointLadder`] (`#1459`, `#3338`).
pub trait LadderRung {
    /// Replace any page payloads in `self` that are byte-equal to `below` with shared `Arc<[u8]>`
    /// pointers.
    fn share_with(&mut self, below: &Self);

    /// Heap payload bytes unique to `self` beyond pages pointer-shared with `below`.
    fn unique_bytes_beyond(&self, below: Option<&Self>) -> usize;
}

/// Generic sorted, stride-gated, coord-0-pinned, budget-evicting ring of page-deduped rungs
/// (`#1457`, `#1459`, `#3338`).
pub struct CheckpointLadder<T> {
    rungs: Vec<(u64, T)>,
    stride: u64,
    ring: usize,
    budget: usize,
}

impl<T: LadderRung> CheckpointLadder<T> {
    pub fn new(stride: u64, ring: usize, budget: usize) -> Self {
        Self {
            rungs: Vec::new(),
            stride: stride.max(1),
            ring,
            budget,
        }
    }

    #[inline]
    pub fn stride(&self) -> u64 {
        self.stride
    }

    #[inline]
    pub fn set_stride(&mut self, stride: u64) {
        self.stride = stride.max(1);
    }

    #[inline]
    pub fn budget(&self) -> usize {
        self.budget
    }

    /// Update the deduplicated byte budget (`0` = unbounded) and evict furthest-from-`here` rungs
    /// if currently over budget.
    pub fn set_budget(&mut self, budget: usize, here: u64) {
        self.budget = budget;
        self.evict(here);
    }

    pub fn holds(&self, coord: u64) -> bool {
        self.rungs.binary_search_by_key(&coord, |(c, _)| *c).is_ok()
    }

    pub fn is_due(&self, coord: u64) -> bool {
        coord.is_multiple_of(self.stride) && !self.holds(coord)
    }

    /// Insert `rung` at `coord` (no-op if `coord` is already present), deduplicating unchanged
    /// pages against the immediately preceding rung and evicting furthest-from-`coord` rungs
    /// (keeping index 0 pinned) until within `ring` and `budget`.
    pub fn take(&mut self, coord: u64, mut rung: T) {
        let Err(at) = self.rungs.binary_search_by_key(&coord, |(c, _)| *c) else {
            return;
        };
        if let Some(below) = at.checked_sub(1).map(|i| &self.rungs[i].1) {
            rung.share_with(below);
        }
        self.rungs.insert(at, (coord, rung));
        self.evict(coord);
    }

    pub fn nearest_at_or_before(&self, coord: u64) -> Option<(u64, &T)> {
        let n = self.rungs.partition_point(|(c, _)| *c <= coord);
        self.rungs[..n].last().map(|(c, r)| (*c, r))
    }

    /// Index of the nearest rung with `rung_coord <= coord`.
    pub fn nearest_index_at_or_before(&self, coord: u64) -> Option<usize> {
        let n = self.rungs.partition_point(|(c, _)| *c <= coord);
        n.checked_sub(1)
    }

    pub fn truncate_after(&mut self, coord: u64) {
        let n = self.rungs.partition_point(|(c, _)| *c <= coord);
        self.rungs.truncate(n);
    }

    pub fn clear(&mut self) {
        self.rungs.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.rungs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.rungs.is_empty()
    }

    #[inline]
    pub fn last(&self) -> Option<(u64, &T)> {
        self.rungs.last().map(|(c, r)| (*c, r))
    }

    #[inline]
    pub fn get(&self, idx: usize) -> Option<&T> {
        self.rungs.get(idx).map(|(_, r)| r)
    }

    #[inline]
    pub fn get_mut(&mut self, idx: usize) -> Option<&mut T> {
        self.rungs.get_mut(idx).map(|(_, r)| r)
    }

    #[inline]
    pub fn first_mut(&mut self) -> Option<&mut T> {
        self.rungs.first_mut().map(|(_, r)| r)
    }

    pub fn iter(&self) -> impl Iterator<Item = (u64, &T)> {
        self.rungs.iter().map(|(c, r)| (*c, r))
    }

    pub fn iter_mut(&mut self) -> impl Iterator<Item = (u64, &mut T)> {
        self.rungs.iter_mut().map(|(c, r)| (*c, r))
    }

    pub fn coords(&self) -> Vec<u64> {
        self.rungs.iter().map(|(c, _)| *c).collect()
    }

    pub fn held_bytes(&self) -> usize {
        let mut below = None;
        let mut held = 0;
        for (_, r) in &self.rungs {
            held += r.unique_bytes_beyond(below);
            below = Some(r);
        }
        held
    }

    fn evict(&mut self, here: u64) {
        while self.rungs.len() > 1
            && ((self.ring > 0 && self.rungs.len() > self.ring)
                || (self.budget > 0 && self.held_bytes() > self.budget))
        {
            let victim = (1..self.rungs.len())
                .max_by_key(|&i| self.rungs[i].0.abs_diff(here))
                .expect("len > 1");
            self.rungs.remove(victim);
        }
    }
}
