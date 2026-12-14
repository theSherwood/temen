//! Engine-neutral **moments, ladders, and reactor timelines** (`#1457`, `#1459`, `#3191`).
//!
//! Pure, `#![forbid(unsafe_code)]`, wasm32-clean, zero `temen-interp` dependency.
//! Captures a reactor's window image (4 KiB page-deduped `Arc<[u8]>` + sparse protection map)
//! alongside optional stream snapshots and named host-capability state blobs.

use crate::mem::BytecodeMem;
use crate::page_image::PageImage;
use crate::std_caps::StdStreamSnapshot;

/// Why a run cannot be captured as a [`Moment`] right now (`#1460`, Invariant 9c: refuse, never
/// fiction).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    HostProc,
    NoWindow,
}

/// A captured reactor **moment**: the canonical 4 KiB [`PageImage`] (zero-elided, page-deduped
/// `Arc<[u8]>` + protections + live §13 `SharedRegion` aliases), optional `StdPowerbox` stream
/// snapshot, and named host-capability state blobs.
#[derive(Clone)]
pub struct Moment {
    image: PageImage,
    streams: Option<StdStreamSnapshot>,
    host_caps: Vec<(String, Vec<u8>)>,
    used_fuel: Option<u64>,
}

impl Moment {
    /// Capture `mem`'s live mapped window image (including any §13 `SharedRegion` page aliases),
    /// optional `streams`, and named `host_caps`.
    pub fn capture_mem(
        mem: &BytecodeMem,
        streams: Option<StdStreamSnapshot>,
        host_caps: Vec<(String, Vec<u8>)>,
    ) -> Result<Moment, Refusal> {
        let image = PageImage::capture_bytecode_mem(mem, None);
        Ok(Moment {
            image,
            streams,
            host_caps,
            used_fuel: None,
        })
    }

    /// Attach the session's root `used_fuel` at the moment of capture so restoring the moment
    /// rewinds fuel accounting too (`#3361`).
    pub fn with_used_fuel(mut self, used_fuel: u64) -> Self {
        self.used_fuel = Some(used_fuel);
        self
    }

    /// Root `used_fuel` recorded on this moment, if any.
    pub fn used_fuel(&self) -> Option<u64> {
        self.used_fuel
    }

    /// Restore this moment's window bytes, page protections, and §13 `SharedRegion` aliases into `mem`.
    pub fn restore_mem(&self, mem: &BytecodeMem) -> bool {
        self.image.restore_bytecode_mem(mem)
    }

    /// Canonical [`PageImage`] backing this moment.
    pub fn page_image(&self) -> &PageImage {
        &self.image
    }

    /// Standalone heap payload bytes held by this moment's [`PageImage`].
    pub fn byte_len(&self) -> usize {
        self.image.held_bytes()
    }

    /// Mapped window byte extent `[0, mapped_bytes)` captured by this moment.
    pub fn mapped_bytes(&self) -> u64 {
        self.image.mapped_bytes()
    }

    /// Optional captured stream snapshot.
    pub fn streams(&self) -> Option<&StdStreamSnapshot> {
        self.streams.as_ref()
    }

    /// Named host-capability state blobs captured at this moment.
    pub fn host_caps(&self) -> &[(String, Vec<u8>)] {
        &self.host_caps
    }
}

/// A snapshot rung stored in a [`CheckpointLadder`] (`#1459`, `#3338`).
///
/// Implemented by both [`Moment`] (reactor timelines) and `RuntimeDebugSession`'s `Checkpoint`
/// (time-travel debugger) so both share one canonical sorted, coord-0-pinned, furthest-evicting
/// page-deduped ladder (`INVARIANTS.md` #15).
pub trait LadderRung {
    /// Replace any page payloads in `self` that are byte-equal to `below` with shared `Arc<[u8]>`
    /// pointers.
    fn share_with(&mut self, below: &Self);

    /// Heap payload bytes unique to `self` beyond pages pointer-shared with `below`.
    fn unique_bytes_beyond(&self, below: Option<&Self>) -> usize;
}

impl LadderRung for Moment {
    fn share_with(&mut self, below: &Self) {
        self.image.share_with(&below.image);
    }

    fn unique_bytes_beyond(&self, below: Option<&Self>) -> usize {
        self.image.unique_bytes_beyond(below.map(|b| &b.image))
    }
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

/// Sorted, stride-gated, tick-0-pinned ring of page-shared [`Moment`]s (`#1457`, `#1459`).
pub struct Ladder {
    inner: CheckpointLadder<Moment>,
    refused: Option<Refusal>,
}

impl Ladder {
    pub fn new(stride: u64, ring: usize, budget: usize) -> Ladder {
        Ladder {
            inner: CheckpointLadder::new(stride, ring, budget),
            refused: None,
        }
    }

    pub fn holds(&self, coord: u64) -> bool {
        self.inner.holds(coord)
    }

    pub fn is_due(&self, coord: u64) -> bool {
        self.inner.is_due(coord)
    }

    pub fn admits(&self, coord: u64) -> bool {
        self.refused.is_none() && coord > 0 && self.is_due(coord)
    }

    pub fn offer(&mut self, coord: u64, capture: Result<Moment, Refusal>) {
        match capture {
            _ if self.refused.is_some() => {}
            Ok(m) => self.take(coord, m),
            Err(r) => self.refuse(r),
        }
    }

    pub fn refuse(&mut self, why: Refusal) {
        self.inner.clear();
        self.refused = Some(why);
    }

    pub fn refusal(&self) -> Option<Refusal> {
        self.refused
    }

    pub fn take(&mut self, coord: u64, moment: Moment) {
        self.inner.take(coord, moment);
    }

    pub fn nearest_at_or_before(&self, coord: u64) -> Option<(u64, &Moment)> {
        self.inner.nearest_at_or_before(coord)
    }

    pub fn truncate_after(&mut self, coord: u64) {
        self.inner.truncate_after(coord);
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn coords(&self) -> Vec<u64> {
        self.inner.coords()
    }

    pub fn held_bytes(&self) -> usize {
        self.inner.held_bytes()
    }
}

/// One frame's worth of driver input, as it rides a [`ReactorTimeline`]'s tape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReactorInput {
    Key { keycode: i32, pressed: i32 },
    Mouse { kind: i32, payload: i32 },
}

/// A reactor a [`ReactorTimeline`] can record: take input, capture and restore a [`Moment`].
pub trait MomentReactor {
    fn push_key(&self, keycode: i32, pressed: i32);
    fn push_mouse(&self, kind: i32, payload: i32);
    fn moment(&self) -> Result<Moment, Refusal>;
    fn restore(&mut self, m: &Moment) -> bool;

    fn feed(&self, ev: ReactorInput) {
        match ev {
            ReactorInput::Key { keycode, pressed } => self.push_key(keycode, pressed),
            ReactorInput::Mouse { kind, payload } => self.push_mouse(kind, payload),
        }
    }
}

/// A [`MomentReactor`] that can also run its own tick.
pub trait SteppableReactor: MomentReactor {
    fn step(&mut self) -> i32;
}

/// A [`Ladder`] of reactor moments plus a tick-indexed input tape (`#1457`).
pub struct ReactorTimeline {
    tick: usize,
    tape: Vec<Vec<ReactorInput>>,
    pending: Vec<ReactorInput>,
    ladder: Ladder,
}

impl ReactorTimeline {
    pub fn new(stride: usize, ring: usize, budget: usize) -> ReactorTimeline {
        ReactorTimeline {
            tick: 0,
            tape: Vec::new(),
            pending: Vec::new(),
            ladder: Ladder::new(stride as u64, ring.max(1), budget),
        }
    }

    pub fn tick(&self) -> usize {
        self.tick
    }

    pub fn len(&self) -> usize {
        self.tape.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tape.is_empty()
    }

    pub fn keyframe_ticks(&self) -> Vec<usize> {
        self.ladder
            .coords()
            .into_iter()
            .map(|c| c as usize)
            .collect()
    }

    pub fn held_bytes(&self) -> usize {
        self.ladder.held_bytes()
    }

    pub fn taped_ticks(&self) -> Vec<usize> {
        self.tape
            .iter()
            .enumerate()
            .filter(|(_, evs)| !evs.is_empty())
            .map(|(t, _)| t)
            .collect()
    }

    pub fn push_key(&mut self, keycode: i32, pressed: i32) {
        self.offer(ReactorInput::Key { keycode, pressed });
    }

    pub fn push_mouse(&mut self, kind: i32, payload: i32) {
        self.offer(ReactorInput::Mouse { kind, payload });
    }

    fn offer(&mut self, ev: ReactorInput) {
        self.truncate();
        self.pending.push(ev);
    }

    pub fn truncate(&mut self) {
        if self.tick >= self.tape.len() {
            return;
        }
        self.tape.truncate(self.tick);
        self.ladder.truncate_after(self.tick as u64);
    }

    pub fn begin_tick<R: MomentReactor + ?Sized>(&mut self, r: &mut R) {
        let coord = self.tick as u64;
        if self.ladder.is_due(coord) {
            if let Ok(m) = r.moment() {
                self.ladder.take(coord, m);
            }
        }
        if self.tick == self.tape.len() {
            self.tape.push(std::mem::take(&mut self.pending));
        }
        for ev in self.tape[self.tick].clone() {
            r.feed(ev);
        }
    }

    pub fn end_tick(&mut self) {
        self.tick += 1;
    }

    pub fn frame<R: SteppableReactor + ?Sized>(&mut self, r: &mut R) -> i32 {
        self.begin_tick(r);
        let status = r.step();
        self.end_tick();
        status
    }

    pub fn seek_begin<R: MomentReactor + ?Sized>(&mut self, r: &mut R, target: usize) -> bool {
        if target > self.tape.len() {
            return false;
        }
        self.pending.clear();
        if target >= self.tick {
            return true;
        }
        let Some((at, m)) = self.ladder.nearest_at_or_before(target as u64) else {
            return false;
        };
        if !r.restore(m) {
            return false;
        }
        self.tick = at as usize;
        true
    }

    pub fn seek<R: SteppableReactor + ?Sized>(&mut self, r: &mut R, target: usize) -> bool {
        if !self.seek_begin(r, target) {
            return false;
        }
        while self.tick < target {
            self.frame(r);
        }
        true
    }
}
