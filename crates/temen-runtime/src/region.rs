//! Runtime §13 `SharedRegion` and intra-domain `Pipe` states (`#3191` / `#3187`).
//!
//! Pure `#![forbid(unsafe_code)]`, wasm32/wasm64-clean. Wraps `temen_mem::SharedMem` with
//! `BudgetTree` + `HostMemCaps` RAII refund-on-drop accounting (Invariant 3).

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, Weak};

use temen_kernel::{
    BudgetId, BudgetTree, HostMemCaps, MemSpaceId, SharedBacking, WaitIndex, WaitKey, WaitableId,
    WakeReason,
};
use temen_mem::{RmwOp, SharedMem};

/// Maximum guest-mintable `SharedRegion` length (256 MiB, matching `temen-interp` `#21056`).
pub const MAX_MINTED_REGION: u64 = 256 << 20;

/// Default bounded FIFO capacity for intra-domain `self.pipe` pipes (64 KiB).
pub const DEFAULT_PIPE_CAP: usize = 64 * 1024;

pub struct BudgetRefund {
    budgets: Option<(Weak<BudgetTree>, BudgetId)>,
    host_caps: Arc<HostMemCaps>,
    charged_bytes: u64,
    va_pool_bytes: u64,
}

impl BudgetRefund {
    /// Charge `bytes` of guest-visible `BudgetTree::mem`, `HostMemCaps::va`, and 1 OS mapping slot
    /// against `budgets` and `host_caps`, returning an RAII guard that refunds all three on drop.
    pub(crate) fn try_charge(
        budgets: &Arc<BudgetTree>,
        budget_id: BudgetId,
        host_caps: &Arc<HostMemCaps>,
        bytes: u64,
    ) -> Result<Self, i64> {
        use temen_ir::errno;
        if !budgets.charge_mem(budget_id, bytes) {
            return Err(errno::ENOMEM);
        }
        if !host_caps.try_charge_maps(1) {
            budgets.refund_mem(budget_id, bytes);
            return Err(errno::ENOMEM);
        }
        if !host_caps.try_charge_va(bytes) {
            host_caps.refund_maps(1);
            budgets.refund_mem(budget_id, bytes);
            return Err(errno::ENOMEM);
        }
        Ok(Self {
            budgets: Some((Arc::downgrade(budgets), budget_id)),
            host_caps: Arc::clone(host_caps),
            charged_bytes: bytes,
            va_pool_bytes: 0,
        })
    }

    /// Charge a backend Cranelift code arena (`1` OS mapping slot + `bytes` VA against
    /// `HostMemCaps` and the process-wide `temen_mem::va_pool`, outside the engine-independent
    /// guest `Budget.mem` ABI per `#3187` §7 / `#3006`), returning an RAII guard that refunds all
    /// three on drop.
    pub(crate) fn try_charge_code_arena(
        host_caps: &Arc<HostMemCaps>,
        bytes: u64,
    ) -> Result<Self, i64> {
        use temen_ir::errno;
        if !host_caps.try_charge_maps(1) {
            return Err(errno::ENOMEM);
        }
        if !host_caps.try_charge_va(bytes) {
            host_caps.refund_maps(1);
            return Err(errno::ENOMEM);
        }
        if !temen_mem::va_pool::try_take(bytes, true) {
            host_caps.refund_va(bytes);
            host_caps.refund_maps(1);
            return Err(errno::ENOMEM);
        }
        Ok(Self {
            budgets: None,
            host_caps: Arc::clone(host_caps),
            charged_bytes: bytes,
            va_pool_bytes: bytes,
        })
    }
}

impl Drop for BudgetRefund {
    fn drop(&mut self) {
        if let Some((ref weak, budget_id)) = self.budgets {
            if let Some(tree) = weak.upgrade() {
                tree.refund_mem(budget_id, self.charged_bytes);
            }
        }
        if self.va_pool_bytes > 0 {
            temen_mem::va_pool::give(self.va_pool_bytes);
        }
        self.host_caps.refund_maps(1);
        self.host_caps.refund_va(self.charged_bytes);
    }
}

enum RegionStorage {
    Owned(SharedMem),
    External(Arc<dyn SharedBacking>),
}

#[derive(Default)]
struct SealState {
    sealed: bool,
    active_write_pages: u64,
    active_posts: u64,
}

struct RegionPostLeaseInner {
    seal: Arc<Mutex<SealState>>,
}

impl Drop for RegionPostLeaseInner {
    fn drop(&mut self) {
        let mut st = self.seal.lock().unwrap_or_else(|e| e.into_inner());
        st.active_posts = st.active_posts.saturating_sub(1);
    }
}

/// RAII lease held by a live `cap_id::POST` doorbell (or armed notifier) so `SharedRegion.seal_write()`
/// cannot seal a region while any writer doorbell can still mutate it (`#3272`).
#[derive(Clone)]
pub struct RegionPostLease {
    _inner: Arc<RegionPostLeaseInner>,
}

/// Live §13 `SharedRegion` backing owned by `temen-runtime` (`Arc`-shared across mappings,
/// `RegionPost`s, detached children, and fork twins).
pub struct RuntimeSharedRegion {
    mem: RegionStorage,
    region_id: u64,
    mem_space: MemSpaceId,
    outside_writers: bool,
    seal: Arc<Mutex<SealState>>,
    _refund: Option<BudgetRefund>,
}

impl RuntimeSharedRegion {
    /// Allocate a guest-minted `SharedRegion` of `len` bytes, charging `BudgetTree::mem` +
    /// `HostMemCaps::{maps, va}` with RAII refund when the last `Arc` drops.
    pub fn try_mint_charged(
        len: u64,
        region_id: u64,
        mem_space: MemSpaceId,
        budgets: &Arc<BudgetTree>,
        budget_id: BudgetId,
        host_caps: &Arc<HostMemCaps>,
        region_factory: Option<&crate::RegionFactory>,
    ) -> Result<Arc<RuntimeSharedRegion>, i64> {
        use temen_ir::errno;
        if len == 0 || len > MAX_MINTED_REGION {
            return Err(errno::EINVAL);
        }
        let refund = BudgetRefund::try_charge(budgets, budget_id, host_caps, len)?;
        let mem = if let Some(factory) = region_factory {
            RegionStorage::External(factory(len as usize)?)
        } else {
            RegionStorage::Owned(SharedMem::try_new(len as usize).map_err(|_| errno::ENOMEM)?)
        };
        Ok(Arc::new(RuntimeSharedRegion {
            mem,
            region_id,
            mem_space,
            outside_writers: false,
            seal: Arc::new(Mutex::new(SealState::default())),
            _refund: Some(refund),
        }))
    }

    /// Allocate an embedder-supplied or thawed `SharedRegion` initialized from `bytes`.
    pub fn from_bytes(
        bytes: &[u8],
        region_id: u64,
        mem_space: MemSpaceId,
        outside_writers: bool,
    ) -> Result<Arc<RuntimeSharedRegion>, i64> {
        let mem = SharedMem::from_bytes(bytes).map_err(|_| temen_ir::errno::ENOMEM)?;
        Ok(Arc::new(RuntimeSharedRegion {
            mem: RegionStorage::Owned(mem),
            region_id,
            mem_space,
            outside_writers,
            seal: Arc::new(Mutex::new(SealState::default())),
            _refund: None,
        }))
    }

    /// Allocate a zeroed embedder-supplied `SharedRegion` of `len` bytes.
    pub fn try_new_embedder(
        len: u64,
        region_id: u64,
        mem_space: MemSpaceId,
        outside_writers: bool,
    ) -> Result<Arc<RuntimeSharedRegion>, i64> {
        if len == 0 || len > MAX_MINTED_REGION {
            return Err(temen_ir::errno::EINVAL);
        }
        let mem = SharedMem::try_new(len as usize).map_err(|_| temen_ir::errno::ENOMEM)?;
        Ok(Arc::new(RuntimeSharedRegion {
            mem: RegionStorage::Owned(mem),
            region_id,
            mem_space,
            outside_writers,
            seal: Arc::new(Mutex::new(SealState::default())),
            _refund: None,
        }))
    }

    /// Wrap an already-constructed host [`SharedMem`] (e.g. a file-backed mapping from
    /// `host_fs_mmap`'s `FS_MAP_REGION`) in a [`RuntimeSharedRegion`].
    pub fn from_shared_mem(
        mem: SharedMem,
        region_id: u64,
        mem_space: MemSpaceId,
        outside_writers: bool,
    ) -> Arc<RuntimeSharedRegion> {
        Arc::new(RuntimeSharedRegion {
            mem: RegionStorage::Owned(mem),
            region_id,
            mem_space,
            outside_writers,
            seal: Arc::new(Mutex::new(SealState::default())),
            _refund: None,
        })
    }

    /// Wrap an external [`SharedBacking`] directly with zero copying so host/guest writes alias
    /// live across the boundary (including OS fd/section handles for hardware `mmap` aliasing).
    pub fn from_backing(backing: Arc<dyn SharedBacking>) -> Arc<RuntimeSharedRegion> {
        let region_id = backing.region_id();
        let mem_space = backing.mem_space();
        let outside_writers = backing.outside_writers();
        Arc::new(RuntimeSharedRegion {
            mem: RegionStorage::External(backing),
            region_id,
            mem_space,
            outside_writers,
            seal: Arc::new(Mutex::new(SealState::default())),
            _refund: None,
        })
    }

    /// Validate that a `RegionPost` control block `(u64 bits at off, u32 seq at off + 8)` fits
    /// cleanly inside this region.
    #[inline]
    pub fn post_fits(&self, off: u64) -> bool {
        off <= u64::from(u32::MAX)
            && off.is_multiple_of(8)
            && off.checked_add(12).is_some_and(|e| e <= self.len())
    }

    /// True once `seal_write()` (`F_SEAL_WRITE`) has permanently sealed this backing against writes.
    pub fn is_write_sealed(&self) -> bool {
        self.seal.lock().unwrap_or_else(|e| e.into_inner()).sealed
    }

    /// Permanently seal this backing against future writes (`F_SEAL_WRITE` semantics, `#3272`).
    ///
    /// Returns `Ok(())` if sealed (or already sealed), or `Err(errno::EBUSY)` if external host
    /// writers exist or any live writable mapping or `RegionPost` doorbell still references it.
    pub fn try_seal_write(&self) -> Result<(), i64> {
        if self.outside_writers {
            return Err(temen_ir::errno::EBUSY);
        }
        let mut st = self.seal.lock().unwrap_or_else(|e| e.into_inner());
        if st.sealed {
            return Ok(());
        }
        if st.active_write_pages > 0 || st.active_posts > 0 {
            return Err(temen_ir::errno::EBUSY);
        }
        st.sealed = true;
        Ok(())
    }

    /// Mark a freshly thawed region as write-sealed before attaching any handles or mappings.
    pub(crate) fn seal_write_for_restore(&self) {
        self.seal.lock().unwrap_or_else(|e| e.into_inner()).sealed = true;
    }

    /// Reserve a live `RegionPost` write lease, refusing with `-EACCES` if the region is sealed.
    pub(crate) fn acquire_post_lease(&self) -> Result<RegionPostLease, i64> {
        let mut st = self.seal.lock().unwrap_or_else(|e| e.into_inner());
        if st.sealed {
            return Err(temen_ir::errno::EACCES);
        }
        st.active_posts += 1;
        Ok(RegionPostLease {
            _inner: Arc::new(RegionPostLeaseInner {
                seal: Arc::clone(&self.seal),
            }),
        })
    }
}

#[inline]
fn decode_rmw_op(op: u8) -> RmwOp {
    match op {
        0 => RmwOp::Add,
        1 => RmwOp::Sub,
        2 => RmwOp::And,
        3 => RmwOp::Or,
        4 => RmwOp::Xor,
        _ => RmwOp::Xchg,
    }
}

impl SharedBacking for RuntimeSharedRegion {
    #[inline]
    fn region_id(&self) -> u64 {
        self.region_id
    }

    #[inline]
    fn mem_space(&self) -> MemSpaceId {
        self.mem_space
    }

    #[inline]
    fn len(&self) -> u64 {
        match &self.mem {
            RegionStorage::Owned(m) => m.len(),
            RegionStorage::External(b) => b.len(),
        }
    }

    #[inline]
    fn outside_writers(&self) -> bool {
        self.outside_writers
    }

    fn retain_write_mapping_pages(&self, pages: u64) -> Result<(), i64> {
        let mut st = self.seal.lock().unwrap_or_else(|e| e.into_inner());
        if st.sealed {
            return Err(temen_ir::errno::EACCES);
        }
        st.active_write_pages += pages;
        Ok(())
    }

    fn retain_write_mapping_pages_unchecked(&self, pages: u64) {
        let mut st = self.seal.lock().unwrap_or_else(|e| e.into_inner());
        st.active_write_pages += pages;
    }

    fn release_write_mapping_pages(&self, pages: u64) {
        let mut st = self.seal.lock().unwrap_or_else(|e| e.into_inner());
        st.active_write_pages = st.active_write_pages.saturating_sub(pages);
    }

    #[inline]
    fn read_into(&self, off: u64, out: &mut [u8]) {
        match &self.mem {
            RegionStorage::Owned(m) => m.read_into(off, out),
            RegionStorage::External(b) => b.read_into(off, out),
        }
    }

    #[inline]
    fn write_from(&self, off: u64, src: &[u8]) {
        match &self.mem {
            RegionStorage::Owned(m) => m.write_from(off, src),
            RegionStorage::External(b) => b.write_from(off, src),
        }
    }

    #[inline]
    fn try_read_into(&self, off: u64, out: &mut [u8]) -> bool {
        match &self.mem {
            RegionStorage::Owned(m) => m.try_read_into(off, out),
            RegionStorage::External(b) => b.try_read_into(off, out),
        }
    }

    #[inline]
    fn try_write_from(&self, off: u64, src: &[u8]) -> bool {
        match &self.mem {
            RegionStorage::Owned(m) => m.try_write_from(off, src),
            RegionStorage::External(b) => b.try_write_from(off, src),
        }
    }

    #[inline]
    fn try_read_word(&self, off: u64, width: u32) -> Option<u64> {
        match &self.mem {
            RegionStorage::Owned(m) => m.try_read_word(off, width),
            RegionStorage::External(b) => b.try_read_word(off, width),
        }
    }

    #[inline]
    fn try_write_word(&self, off: u64, width: u32, val: u64) -> bool {
        match &self.mem {
            RegionStorage::Owned(m) => m.try_write_word(off, width, val),
            RegionStorage::External(b) => b.try_write_word(off, width, val),
        }
    }

    #[inline]
    fn try_atomic_load(&self, off: u64, width: u32) -> Option<u64> {
        match &self.mem {
            RegionStorage::Owned(m) => m.try_atomic_load(off, width),
            RegionStorage::External(b) => b.try_atomic_load(off, width),
        }
    }

    #[inline]
    fn try_atomic_store(&self, off: u64, width: u32, val: u64) -> bool {
        match &self.mem {
            RegionStorage::Owned(m) => m.try_atomic_store(off, width, val),
            RegionStorage::External(b) => b.try_atomic_store(off, width, val),
        }
    }

    #[inline]
    fn try_atomic_rmw(&self, off: u64, width: u32, op: u8, val: u64) -> Option<u64> {
        match &self.mem {
            RegionStorage::Owned(m) => m.try_atomic_rmw(off, width, decode_rmw_op(op), val),
            RegionStorage::External(b) => b.try_atomic_rmw(off, width, op, val),
        }
    }

    #[inline]
    fn try_atomic_cmpxchg(
        &self,
        off: u64,
        width: u32,
        expected: u64,
        replacement: u64,
    ) -> Option<u64> {
        match &self.mem {
            RegionStorage::Owned(m) => m.try_atomic_cmpxchg(off, width, expected, replacement),
            RegionStorage::External(b) => b.try_atomic_cmpxchg(off, width, expected, replacement),
        }
    }

    #[inline]
    fn atomic_load(&self, off: u64, width: u32) -> u64 {
        match &self.mem {
            RegionStorage::Owned(m) => m.atomic_load(off, width),
            RegionStorage::External(b) => b.atomic_load(off, width),
        }
    }

    #[inline]
    fn atomic_store(&self, off: u64, width: u32, val: u64) {
        match &self.mem {
            RegionStorage::Owned(m) => m.atomic_store(off, width, val),
            RegionStorage::External(b) => b.atomic_store(off, width, val),
        }
    }

    #[inline]
    fn atomic_rmw(&self, off: u64, width: u32, op: u8, val: u64) -> u64 {
        match &self.mem {
            RegionStorage::Owned(m) => m.atomic_rmw(off, width, decode_rmw_op(op), val),
            RegionStorage::External(b) => b.atomic_rmw(off, width, op, val),
        }
    }

    #[inline]
    fn atomic_cmpxchg(&self, off: u64, width: u32, expected: u64, replacement: u64) -> u64 {
        match &self.mem {
            RegionStorage::Owned(m) => m.atomic_cmpxchg(off, width, expected, replacement),
            RegionStorage::External(b) => b.atomic_cmpxchg(off, width, expected, replacement),
        }
    }

    #[inline]
    fn os_fd(&self) -> Option<i32> {
        match &self.mem {
            RegionStorage::Owned(m) => m.os_fd(),
            RegionStorage::External(b) => b.os_fd(),
        }
    }

    #[inline]
    fn os_section(&self) -> Option<isize> {
        match &self.mem {
            RegionStorage::Owned(m) => m.os_section(),
            RegionStorage::External(b) => b.os_section(),
        }
    }

    #[inline]
    fn ensure_page_phys_u32(&self, off: u64) -> Option<u32> {
        match &self.mem {
            RegionStorage::Owned(m) => {
                let ptr = m.ensure_page_ptr(off)?;
                u32::try_from(ptr as usize).ok()
            }
            RegionStorage::External(b) => b.ensure_page_phys_u32(off),
        }
    }

    #[inline]
    fn snapshot_bytes(&self) -> Vec<u8> {
        match &self.mem {
            RegionStorage::Owned(m) => m.snapshot_bytes(),
            RegionStorage::External(b) => {
                let mut buf = vec![0u8; b.len() as usize];
                b.read_into(0, &mut buf);
                buf
            }
        }
    }
}

// ---- Intra-domain `self.pipe` FIFO -------------------------------------------------------------

struct PipeBudgetRefund {
    budgets: Weak<BudgetTree>,
    budget_id: BudgetId,
    charged_bytes: u64,
}

impl Drop for PipeBudgetRefund {
    fn drop(&mut self) {
        if let Some(tree) = self.budgets.upgrade() {
            tree.refund_mem(self.budget_id, self.charged_bytes);
        }
    }
}

struct PipeInner {
    buf: VecDeque<u8>,
    cap: usize,
    readers: u32,
    writers: u32,
    /// Opt-in byte tap ceiling (`0` = disabled, zero allocation; `#3407`).
    tap_limit: usize,
    bytes_written: u64,
    tap: Vec<u8>,
    tap_truncated: bool,
    /// RAII `Budget.mem` lease for guest-minted `self.pipe()` FIFOs (`#3567`). Released
    /// immediately when the final reader/writer end closes (or if `PipeState` drops before any
    /// end attaches) so `RuntimeObserver` retaining an `Arc<PipeState>` does not pin budget.
    refund: Option<PipeBudgetRefund>,
}

/// Bounded in-memory byte FIFO backing `CAP_SELF` op 16 (`pipe(fds_ptr)`).
///
/// Reader and writer lifetimes are refcounted through [`PipeEndHandle`] so re-granting a pipe end
/// into a child domain or forking a domain keeps the end open until every holder closes it or exits
/// (waking parked peers only when the final reader/writer drops).
pub struct PipeState {
    pub id: u64,
    pub readable_waitable: WaitableId,
    pub writable_waitable: WaitableId,
    waits: Arc<WaitIndex>,
    inner: Mutex<PipeInner>,
}

impl PipeState {
    pub fn new(
        id: u64,
        cap: usize,
        readable_waitable: WaitableId,
        writable_waitable: WaitableId,
        waits: Arc<WaitIndex>,
    ) -> Arc<PipeState> {
        Arc::new(PipeState {
            id,
            readable_waitable,
            writable_waitable,
            waits,
            inner: Mutex::new(PipeInner {
                buf: VecDeque::new(),
                cap: cap.max(1),
                readers: 0,
                writers: 0,
                tap_limit: 0,
                bytes_written: 0,
                tap: Vec::new(),
                tap_truncated: false,
                refund: None,
            }),
        })
    }

    /// Construct a guest-minted `self.pipe()` FIFO charged to `budgets` (`Budget.mem`, `#3567`).
    /// Charges `cap.max(1)` bytes up front and refunds when both ends close (or on drop).
    pub fn try_new_charged(
        id: u64,
        cap: usize,
        readable_waitable: WaitableId,
        writable_waitable: WaitableId,
        waits: Arc<WaitIndex>,
        budgets: &Arc<BudgetTree>,
        budget_id: BudgetId,
    ) -> Result<Arc<PipeState>, i64> {
        let cap = cap.max(1);
        let charge = cap as u64;
        if !budgets.charge_mem(budget_id, charge) {
            return Err(temen_ir::errno::ENOMEM);
        }
        Ok(Arc::new(PipeState {
            id,
            readable_waitable,
            writable_waitable,
            waits,
            inner: Mutex::new(PipeInner {
                buf: VecDeque::new(),
                cap,
                readers: 0,
                writers: 0,
                tap_limit: 0,
                bytes_written: 0,
                tap: Vec::new(),
                tap_truncated: false,
                refund: Some(PipeBudgetRefund {
                    budgets: Arc::downgrade(budgets),
                    budget_id,
                    charged_bytes: charge,
                }),
            }),
        }))
    }

    /// Construct a restored pipe from a snapshot's buffered bytes; caller then attaches each
    /// restored [`PipeEndHandle`] (which increments `readers`/`writers` to the live count).
    pub fn new_for_restore(
        id: u64,
        cap: usize,
        readable_waitable: WaitableId,
        writable_waitable: WaitableId,
        waits: Arc<WaitIndex>,
        buffered: &[u8],
    ) -> Arc<PipeState> {
        Arc::new(PipeState {
            id,
            readable_waitable,
            writable_waitable,
            waits,
            inner: Mutex::new(PipeInner {
                buf: buffered.iter().copied().collect(),
                cap: cap.max(1),
                readers: 0,
                writers: 0,
                tap_limit: 0,
                bytes_written: 0,
                tap: Vec::new(),
                tap_truncated: false,
                refund: None,
            }),
        })
    }

    /// Enable bounded opt-in byte tapping on this pipe for `DomainTreeReport` (`#3407`).
    pub fn enable_tap(&self, limit: usize) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.tap_limit = limit;
    }

    /// Return `(total_bytes_written, preview_bytes, truncated)` for `DomainTreeReport` (`#3407`).
    pub fn tap_snapshot(&self) -> (u64, Vec<u8>, bool) {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        (st.bytes_written, st.tap.clone(), st.tap_truncated)
    }

    fn dup_end(&self, is_write: bool) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if is_write {
            st.writers = st.writers.saturating_add(1);
        } else {
            st.readers = st.readers.saturating_add(1);
        }
    }

    fn drop_end(&self, is_write: bool) {
        let (hit_zero, refund) = {
            let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            let hit = if is_write {
                st.writers = st.writers.saturating_sub(1);
                st.writers == 0
            } else {
                st.readers = st.readers.saturating_sub(1);
                st.readers == 0
            };
            let refund = if st.readers == 0 && st.writers == 0 {
                st.refund.take()
            } else {
                None
            };
            (hit, refund)
        };
        drop(refund);
        if hit_zero {
            let wid = if is_write {
                self.readable_waitable
            } else {
                self.writable_waitable
            };
            self.waits
                .notify_all(WaitKey::Object(wid), WakeReason::Ready);
        }
    }

    /// Try to read up to `out.len()` bytes. Returns `Some(n)` (`0` on EOF when all write ends
    /// closed), or `None` when empty with at least one write end open (caller parks on
    /// `readable_waitable`).
    pub fn try_read(&self, out: &mut [u8]) -> Option<usize> {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if out.is_empty() {
            return Some(0);
        }
        if !st.buf.is_empty() {
            let n = out.len().min(st.buf.len());
            for slot in out.iter_mut().take(n) {
                *slot = st.buf.pop_front().unwrap();
            }
            return Some(n);
        }
        if st.writers == 0 {
            Some(0)
        } else {
            None
        }
    }

    /// Try to write up to `src.len()` bytes. Returns `Ok(n)`, `Err(true)` if all read ends closed
    /// (`-EPIPE`), or `Err(false)` if full with at least one read end open (caller parks on
    /// `writable_waitable`).
    pub fn try_write(&self, src: &[u8]) -> Result<usize, bool> {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if st.readers == 0 {
            return Err(true);
        }
        if src.is_empty() {
            return Ok(0);
        }
        let room = st.cap.saturating_sub(st.buf.len());
        if room == 0 {
            return Err(false);
        }
        let n = src.len().min(room);
        st.buf.extend(&src[..n]);
        st.bytes_written = st.bytes_written.saturating_add(n as u64);
        if st.tap_limit > 0 {
            let avail = st.tap_limit.saturating_sub(st.tap.len());
            let take = n.min(avail);
            if take > 0 {
                st.tap.extend_from_slice(&src[..take]);
            }
            if take < n {
                st.tap_truncated = true;
            }
        }
        Ok(n)
    }

    pub fn still_waiting_readable(&self) -> bool {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.buf.is_empty() && st.writers > 0
    }

    pub fn still_waiting_writable(&self) -> bool {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.buf.len() >= st.cap && st.readers > 0
    }

    pub fn snapshot(&self) -> temen_snapshot::runtime::PipeSnap {
        let st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        temen_snapshot::runtime::PipeSnap {
            id: self.id,
            cap: st.cap as u32,
            buffered: st.buf.iter().copied().collect(),
            read_closed: st.readers == 0,
            write_closed: st.writers == 0,
        }
    }

    /// Replace this pipe's queued bytes in-place during a [`crate::DomainSession::restore_checkpoint`]
    /// rewind without disturbing live [`PipeEndHandle`] refcounts (`#3424`).
    pub fn restore_buffered(&self, buffered: &[u8]) {
        let mut st = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        st.buf.clear();
        st.buf.extend(buffered.iter().copied());
    }
}

/// RAII handle to one end (`read` or `write`) of a [`PipeState`]. Cloning increments the end's
/// refcount; dropping decrements it and wakes peers parked on the opposite end when the count
/// reaches zero.
pub struct PipeEndHandle {
    pipe: Arc<PipeState>,
    is_write: bool,
}

impl PipeEndHandle {
    pub fn new(pipe: Arc<PipeState>, is_write: bool) -> Self {
        pipe.dup_end(is_write);
        Self { pipe, is_write }
    }

    pub fn pipe(&self) -> &Arc<PipeState> {
        &self.pipe
    }

    pub fn is_write(&self) -> bool {
        self.is_write
    }
}

impl Clone for PipeEndHandle {
    fn clone(&self) -> Self {
        self.pipe.dup_end(self.is_write);
        Self {
            pipe: Arc::clone(&self.pipe),
            is_write: self.is_write,
        }
    }
}

impl Drop for PipeEndHandle {
    fn drop(&mut self) {
        self.pipe.drop_end(self.is_write);
    }
}
