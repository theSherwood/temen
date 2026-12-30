//! Wasm-JIT tier-up eligibility & per-function hotness throttling for `Engine::Bytecode`
//! (`#926`, `#2474`, `#3191`).
//!
//! Pure, `#![forbid(unsafe_code)]`, wasm32/wasm64-clean. Zero overhead when not attached to an
//! [`crate::ExecState`].

use std::sync::Arc;

/// `#2474` — when a task's calls to an eligible function tier up: from the first, until `window`
/// of them in a row average under `per_call` work, and again once `window` of them average at
/// least `per_call`. Work is the IR-anchored safepoints burned across the call (its callees
/// included) — the same safepoints on both tiers (Invariant 9). Default (`per_call == 0`) tiers up
/// every eligible call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Hotness {
    pub per_call: u64,
    pub window: u32,
}

/// What the host emitted of a program for its tasks to tier up into (`#926` slice 2).
#[derive(Clone, Default, Debug)]
pub struct ProgramEmit {
    /// Per-function eligibility (index = function index). `true` ⇒ a call may tier up while
    /// [`Self::hot`] says it is worth the crossing.
    pub eligible: Arc<[bool]>,
    /// `#750` paged tier-up: the emitted code carries a per-access page check, so an
    /// unrepresentable window surfaces with the reserved size instead of declining.
    pub page_checked: bool,
    /// `#3534` — true when the host driver runs this program's emitted frames under suspending
    /// bounces (JSPI), so `CoopPump::bounce` may park a bounce and later surface `PumpStep::Resume`.
    pub parks: bool,
    /// `#2474` — hotness rule gating crossings for eligible functions.
    pub hot: Hotness,
}

impl ProgramEmit {
    /// True if no function in this program is marked eligible for tier-up.
    #[inline]
    pub fn is_empty(&self) -> bool {
        !self.eligible.iter().any(|&b| b)
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct FnCount {
    calls: u32,
    work: u64,
    cold: bool,
}

/// Per-task tier-up state attached to an [`crate::ExecState`] when a program has an active emit.
#[derive(Clone, Debug)]
pub struct TierUpTracker {
    pub module: u32,
    pub emit: ProgramEmit,
    fns: Box<[FnCount]>,
    /// Monotonic work counter (safepoints burned in this task across both tiers).
    pub work: u64,
    /// Active interpreted calls to eligible functions that were throttled (or declined):
    /// `(frame_depth, func_idx, work_at_entry)`.
    interp_calls: Vec<(usize, u32, u64)>,
}

impl TierUpTracker {
    /// Create a fresh tracker for `module` under `emit`.
    pub fn new(module: u32, emit: ProgramEmit) -> Self {
        let fns = if emit.hot.per_call > 0 {
            vec![FnCount::default(); emit.eligible.len()].into_boxed_slice()
        } else {
            Box::new([])
        };
        Self {
            module,
            emit,
            fns,
            work: 0,
            interp_calls: Vec::new(),
        }
    }

    /// True if `func` is emitted and currently hot under `emit.hot`.
    #[inline]
    pub fn should_tierup(&self, func: u32) -> bool {
        let idx = func as usize;
        if !self.emit.eligible.get(idx).copied().unwrap_or(false) {
            return false;
        }
        if self.emit.hot.per_call == 0 {
            return true;
        }
        self.fns.get(idx).is_some_and(|c| !c.cold)
    }

    /// True if `func` is eligible (even if currently cold-throttled) and hotness sampling is on.
    #[inline]
    pub fn samples_interp(&self, func: u32) -> bool {
        self.emit.hot.per_call > 0
            && self
                .emit
                .eligible
                .get(func as usize)
                .copied()
                .unwrap_or(false)
    }

    /// Record entry into an interpreted call to eligible function `func` at `frame_depth`.
    #[inline]
    pub fn enter_interp(&mut self, frame_depth: usize, func: u32) {
        self.interp_calls.push((frame_depth, func, self.work));
    }

    /// Record return from `frame_depth` (unwinding any deeper entries, e.g. via `longjmp`).
    #[inline]
    pub fn leave_interp(&mut self, frame_depth: usize) {
        while let Some(&(depth, func, start)) = self.interp_calls.last() {
            if depth < frame_depth {
                break;
            }
            self.interp_calls.pop();
            if depth == frame_depth {
                let delta = self.work.wrapping_sub(start);
                self.record_return(func, delta);
            }
        }
    }

    /// Record an emitted call to `func` returning after burning `work` safepoints.
    #[inline]
    pub fn emitted_returned(&mut self, module: u32, func: u32, work: u64) {
        self.work = self.work.wrapping_add(work);
        if module == self.module && self.emit.hot.per_call > 0 {
            self.record_return(func, work);
        }
    }

    #[inline]
    fn record_return(&mut self, func: u32, work: u64) {
        let Some(c) = self.fns.get_mut(func as usize) else {
            return;
        };
        c.calls += 1;
        c.work = c.work.saturating_add(work);
        if c.calls >= self.emit.hot.window.max(1) {
            c.cold = c.work < self.emit.hot.per_call.saturating_mul(u64::from(c.calls));
            c.calls = 0;
            c.work = 0;
        }
    }
}
