//! Engine-neutral **moments, ladders, and reactor timelines** (`#1457`, `#1459`, `#3191`).
//!
//! Pure, `#![forbid(unsafe_code)]`, wasm32-clean, zero `temen-interp` dependency.
//! Captures a reactor's window image (4 KiB page-deduped `Arc<[u8]>` + sparse protection map)
//! alongside optional stream snapshots and named host-capability state blobs.

use std::sync::Arc;

use crate::mem::BytecodeMem;
use crate::std_caps::StdStreamSnapshot;

/// Unit in which a [`Ladder`] shares unchanged window pages between adjacent rungs (`#1459`).
const SHARED_PAGE: usize = temen_snapshot::PAGE;

/// Why a run cannot be captured as a [`Moment`] right now (`#1460`, Invariant 9c: refuse, never
/// fiction).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    Blocking,
    HostProc,
    JitUnit,
    Region,
    WindowLayout,
    NoWindow,
    Fiber,
    Thread,
    Durable,
    Invoke,
    ChildPowerbox,
}

/// A captured reactor **moment**: the window image (page-deduped 4 KiB slices + sparse protection
/// map), optional `StdPowerbox` stream snapshot, and named host-capability state blobs.
#[derive(Clone)]
pub struct Moment {
    /// Mapped window prefix `[0, mapped_bytes)` split into `SHARED_PAGE`-byte chunks.
    pages: Vec<Arc<[u8]>>,
    mapped_bytes: u64,
    /// Sparse protection overrides from `BytecodeMem::map_info()` (`0 = Ro, 1 = Rw, 2 = Unmapped`).
    prots: Vec<(u64, u8)>,
    streams: Option<StdStreamSnapshot>,
    host_caps: Vec<(String, Vec<u8>)>,
}

impl Moment {
    /// Capture `mem`'s live mapped window image, optional `streams`, and named `host_caps`.
    /// Refuses with [`Refusal::Region`] if any page is aliased to a §13 `SharedRegion`.
    pub fn capture_mem(
        mem: &BytecodeMem,
        streams: Option<StdStreamSnapshot>,
        host_caps: Vec<(String, Vec<u8>)>,
    ) -> Result<Moment, Refusal> {
        let (_page_size, _initial, _reserved, entries) = mem.map_info();
        if entries.iter().any(|&(_, kind)| kind == 3) {
            return Err(Refusal::Region);
        }
        let mapped_bytes = mem.mapped();
        let region = mem.region();
        let mut pages = Vec::with_capacity((mapped_bytes as usize).div_ceil(SHARED_PAGE));
        let mut off = 0u64;
        while off < mapped_bytes {
            let len = (mapped_bytes - off).min(SHARED_PAGE as u64) as usize;
            let mut buf = vec![0u8; len];
            region.read_into(off, &mut buf);
            pages.push(Arc::from(buf));
            off += len as u64;
        }
        Ok(Moment {
            pages,
            mapped_bytes,
            prots: entries,
            streams,
            host_caps,
        })
    }

    /// Restore this moment's window bytes and page protections into `mem`.
    pub fn restore_mem(&self, mem: &BytecodeMem) -> bool {
        let old_mapped = mem.mapped();
        if !mem.restore_page_map(self.mapped_bytes, &self.prots) {
            return false;
        }
        let region = mem.region();
        let mut off = 0u64;
        for chunk in &self.pages {
            region.write_from(off, chunk);
            off += chunk.len() as u64;
        }
        if old_mapped > self.mapped_bytes {
            let tail = old_mapped.min(region.len()) - self.mapped_bytes;
            if tail > 0 {
                region.zero(self.mapped_bytes, tail);
            }
        }
        true
    }

    /// Captured window image length in bytes.
    pub fn byte_len(&self) -> usize {
        self.pages.iter().map(|p| p.len()).sum()
    }

    /// Optional captured stream snapshot.
    pub fn streams(&self) -> Option<&StdStreamSnapshot> {
        self.streams.as_ref()
    }

    /// Named host-capability state blobs captured at this moment.
    pub fn host_caps(&self) -> &[(String, Vec<u8>)] {
        &self.host_caps
    }

    /// Deduplicate unchanged pages against `below` (`#1459`).
    fn share_with(mut self, below: Option<&Moment>) -> Self {
        if let Some(b) = below {
            for (i, page) in self.pages.iter_mut().enumerate() {
                if let Some(prev) = b.pages.get(i) {
                    if **prev == **page {
                        *page = Arc::clone(prev);
                    }
                }
            }
        }
        self
    }

    /// Bytes unique to `self` beyond pages pointer-shared with `below`.
    fn bytes_beyond(&self, below: Option<&Moment>) -> usize {
        self.pages
            .iter()
            .enumerate()
            .map(|(i, p)| match below.and_then(|b| b.pages.get(i)) {
                Some(prev) if Arc::ptr_eq(prev, p) => 0,
                _ => p.len(),
            })
            .sum()
    }
}

/// Sorted, stride-gated, tick-0-pinned ring of page-shared [`Moment`]s (`#1457`, `#1459`).
pub struct Ladder {
    rungs: Vec<(u64, Moment)>,
    stride: u64,
    ring: usize,
    budget: usize,
    refused: Option<Refusal>,
}

impl Ladder {
    pub fn new(stride: u64, ring: usize, budget: usize) -> Ladder {
        Ladder {
            rungs: Vec::new(),
            stride: stride.max(1),
            ring,
            budget,
            refused: None,
        }
    }

    pub fn holds(&self, coord: u64) -> bool {
        self.rungs.binary_search_by_key(&coord, |(c, _)| *c).is_ok()
    }

    pub fn is_due(&self, coord: u64) -> bool {
        coord.is_multiple_of(self.stride) && !self.holds(coord)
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
        self.rungs.clear();
        self.refused = Some(why);
    }

    pub fn refusal(&self) -> Option<Refusal> {
        self.refused
    }

    pub fn take(&mut self, coord: u64, moment: Moment) {
        let Err(at) = self.rungs.binary_search_by_key(&coord, |(c, _)| *c) else {
            return;
        };
        let below = at.checked_sub(1).map(|i| &self.rungs[i].1);
        let moment = moment.share_with(below);
        self.rungs.insert(at, (coord, moment));
        self.evict(coord);
    }

    pub fn nearest_at_or_before(&self, coord: u64) -> Option<(u64, &Moment)> {
        let n = self.rungs.partition_point(|(c, _)| *c <= coord);
        self.rungs[..n].last().map(|(c, m)| (*c, m))
    }

    pub fn truncate_after(&mut self, coord: u64) {
        let n = self.rungs.partition_point(|(c, _)| *c <= coord);
        self.rungs.truncate(n);
    }

    pub fn len(&self) -> usize {
        self.rungs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rungs.is_empty()
    }

    pub fn coords(&self) -> Vec<u64> {
        self.rungs.iter().map(|(c, _)| *c).collect()
    }

    pub fn held_bytes(&self) -> usize {
        let mut below = None;
        let mut held = 0;
        for (_, m) in &self.rungs {
            held += m.bytes_beyond(below);
            below = Some(m);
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
