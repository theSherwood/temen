//! **In-memory `fs` capability backend + the shared fs-cap wire protocol.**
//!
//! This crate holds the wasm-safe half of the filesystem capability (`crates/temen-run/src/fs.rs`
//! §7): the op-code/`stat`-layout/path-vetting protocol both backends speak, and the deterministic
//! **in-memory** backend (`mem_fs`) plus its shippable **data-image** format. It depends only on
//! `temen-interp` (`HostProc`/`GuestMem`), so it builds for **wasm** — the browser cdylib mounts a
//! data-image `mem_fs` with no real filesystem. `temen-run` keeps the real-filesystem `host_fs`
//! backend (which pulls in the unix-only JIT/mmap machinery) and wraps these handlers in its
//! `HostCap`; it re-exports this crate's protocol + `mem_fs*` so `temen_run::fs::*` is unchanged.
//!
//! A store is a [`MemFsHandle`]: it mints the `HostProc` handlers granted over it and declares its
//! own state ([`MemFsHandle::declare_state`], #1491), so every checkpoint, debugger rebuild and §12
//! freeze carries the files a guest wrote. `temen-run` wraps it in its `HostCap`; the browser cdylib
//! and the debug on-ramp grant it through [`grant_vm_fs`].

use std::collections::HashMap;
use std::path::{Component, Path};
use std::sync::{Arc, Mutex};
use temen_interp::{
    GuestMem, HostBuffer, HostCharge, HostProc, HostProcGrant, NodeRef, ProcHandler,
};
use temen_ir::errno::*;
use temen_kernel::{CapOutcome, ContextId, DomainId, GuestMem as KernelGuestMem};
use temen_runtime::CapHandler;

/// Internal guest-memory view shared by native `temen_kernel::GuestMem` and legacy
/// `temen_interp::GuestMem` so the fs wire protocol has one implementation (Invariant 15).
trait FsMem {
    fn read_slice(&self, ptr: u64, len: u64) -> Option<Vec<u8>>;
    fn write_slice(&mut self, ptr: u64, bytes: &[u8]) -> Option<()>;
}

struct KernelFsMem<'a>(&'a dyn KernelGuestMem);

impl FsMem for KernelFsMem<'_> {
    fn read_slice(&self, ptr: u64, len: u64) -> Option<Vec<u8>> {
        let mut buf = vec![0u8; len as usize];
        self.0.read_bytes(ptr, &mut buf).ok()?;
        Some(buf)
    }
    fn write_slice(&mut self, ptr: u64, bytes: &[u8]) -> Option<()> {
        self.0.write_bytes(ptr, bytes).ok()
    }
}

struct InterpFsMem<'a>(&'a mut dyn GuestMem);

impl FsMem for InterpFsMem<'_> {
    fn read_slice(&self, ptr: u64, len: u64) -> Option<Vec<u8>> {
        self.0.read_bytes(ptr, len)
    }
    fn write_slice(&mut self, ptr: u64, bytes: &[u8]) -> Option<()> {
        self.0.write_bytes(ptr, bytes)
    }
}

struct InterpFsMemRef<'a>(&'a dyn GuestMem);

impl FsMem for InterpFsMemRef<'_> {
    fn read_slice(&self, ptr: u64, len: u64) -> Option<Vec<u8>> {
        self.0.read_bytes(ptr, len)
    }
    fn write_slice(&mut self, _ptr: u64, _bytes: &[u8]) -> Option<()> {
        None
    }
}

pub const FS_OPEN: u32 = 0;
pub const FS_READ: u32 = 1;
pub const FS_WRITE: u32 = 2;
pub const FS_SEEK: u32 = 3;
pub const FS_CLOSE: u32 = 4;
pub const FS_REMOVE: u32 = 5;
pub const FS_RENAME: u32 = 6;
pub const FS_TRUNCATE: u32 = 7;
pub const FS_SYNC: u32 = 8;
pub const FS_MMAP: u32 = 9;
pub const FS_MSYNC: u32 = 10;
pub const FS_MUNMAP: u32 = 11;
/// `map_region(fd, file_offset, len)` — the **zero-copy** file-mmap path (§4b of `MMAP_CAPABILITY.md`).
/// Mint a file-backed `SharedRegion` over `[file_offset, file_offset+len)` of the open file `fd` and
/// return its **handle** (a `SharedRegion` cap the guest maps into its window with `SharedRegion.map`),
/// so guest loads/stores hit the real file's pages with no copy-in and no per-access host call. Present
/// ONLY on the `host_fs_mmap` variant (which is granted with region-minting authority); returns
/// `-EINVAL` on `mem_fs`/`host_fs` (no minter, or no real fd). v1 requires `file_offset == 0`.
pub const FS_MAP_REGION: u32 = 13;
/// `crash_arm(n)` — **test-only** crash injection (§4d of `MMAP_CAPABILITY.md`). Present ONLY on the
/// `*_crashy` backend variants; the default [`mem_fs`]/[`host_fs`] leave the controller absent so this
/// op is an unknown op (`-EINVAL`) on a shipping grant. Arms a simulated power loss: after `n` further
/// durability barriers (`msync`/`sync`) have completed, the *next* barrier "crashes" — from then on
/// every write to the backing store is silently dropped (the un-synced page cache is lost, as on real
/// power loss) while **reads keep working** (a dead process's file is still readable on reopen). `n < 0`
/// disarms. Lets a test sweep the crash point across every sync boundary and prove the mapped store
/// recovers to its last *committed* state at each one.
pub const FS_CRASH_ARM: u32 = 12;

/// `stat(path_ptr, path_len, statbuf_ptr, statbuf_cap)` — fill a fixed [`StatBuf`] (72 bytes,
/// little-endian) for `path` with **lstat** semantics (symlinks are not followed). `statbuf_cap`
/// must be ≥ [`STATBUF_LEN`]. Returns `0` / `-errno`.
pub const FS_STAT: u32 = 14;
/// `mkdir(path_ptr, path_len)` — create a directory. `-EEXIST` if it already exists. (The `mode`
/// argument a guest `mkdir(2)` would pass is ignored: the granted root's umask governs.)
pub const FS_MKDIR: u32 = 15;
/// `rmdir(path_ptr, path_len)` — remove an empty directory (`-ENOTEMPTY` otherwise).
pub const FS_RMDIR: u32 = 16;
/// `opendir(path_ptr, path_len)` — open a directory for iteration; returns a **dir handle** (a small
/// non-negative integer, a separate namespace from file `fd`s) or `-errno`. The directory's immediate
/// entries are snapshotted at this call, so a concurrent create/remove does not perturb the walk
/// (matches a typical libc `readdir` buffering the getdents stream).
pub const FS_OPENDIR: u32 = 17;
/// `readdir(dh, name_ptr, name_cap)` — write the next entry's name (no trailing NUL) into the guest
/// buffer and return its byte length; `0` when the directory is exhausted; `-errno` on a bad handle
/// or `-EINVAL` if `name_cap` is too small for the next name. `.` and `..` are **not** yielded (the
/// guest libc synthesizes them if it wants them), matching what Postgres's `ReadDir` filters anyway.
pub const FS_READDIR: u32 = 18;
/// `closedir(dh)` — drop a dir handle opened by [`FS_OPENDIR`].
pub const FS_CLOSEDIR: u32 = 19;
/// `replace(path_ptr, path_len, buf_ptr, len)` — make the file at `path` hold exactly the window's
/// `[buf_ptr, buf_ptr+len)`, atomically and durably, keeping the host's protection of it (#2510).
/// A reader sees the old bytes or the new, never part of either, and a crash leaves one or the
/// other. Once it returns `0`, the bytes and the name are both synced. Nothing is left pending
/// between calls.
/// - `host_fs` writes and syncs a temporary file in the target's directory, gives it the target's
///   protection, renames it over the target and syncs the directory. On Unix the protection is the
///   mode, ACLs and extended attributes, and the owner and group where the process may set them; on
///   Windows, the attributes, creation time and DACL. A missing target is created as `open` with
///   [`O_CREATE`] creates one, with the host's defaults. A symlink beneath the root is followed: its
///   target is replaced and the link kept.
/// - Refused, changing nothing: a target the process may not write in place, or read the
///   protection of (`-EACCES`); a directory (`-EISDIR`); anything else but a regular file
///   (`-EINVAL`); a file with other hard links, which replacing would part from them (`-EMLINK`);
///   and a file another `replace` is replacing at that moment (`-EBUSY`).
/// - The temporary file is [`REPLACE_TEMP`] and 16 hex digits, a hash of the target's name. On Linux
///   it has no name until it is synced (`O_TMPFILE`). A crash can leave one behind, and the next
///   `replace` of that file removes it. A consumer that mirrors a directory skips the pattern.
/// - Crash injection (`*_crashy`) counts three barriers: the temporary file's sync, the rename and
///   the directory's sync. A crash at either of the first two leaves the old bytes, at the third
///   the new.
/// - `mem_fs` swaps the file's bytes in one step. It has no host protection to keep, nor links.
pub const FS_REPLACE: u32 = 20;
/// The prefix of a [`FS_REPLACE`] temporary file's name.
pub const REPLACE_TEMP: &str = ".temen-replace-";

/// Byte length of the fixed [`StatBuf`] the [`FS_STAT`] op writes.
pub const STATBUF_LEN: usize = 72;
/// `S_IFMT` mask and the two `S_IF*` type values the guest libc needs to tell files from directories
/// (Linux ABI values, so the guest shim can copy `mode` straight into a `struct stat`).
pub const S_IFMT: u32 = 0o170000;
pub const S_IFREG: u32 = 0o100000;
pub const S_IFDIR: u32 = 0o040000;
pub const S_IFLNK: u32 = 0o120000;

pub const O_READ: i64 = 1;
pub const O_WRITE: i64 = 2;
pub const O_APPEND: i64 = 4;
pub const O_TRUNC: i64 = 8;
pub const O_CREATE: i64 = 16;

/// Build the fixed 72-byte little-endian [`StatBuf`] payload from the fields the guest libc reads.
/// Layout (offset: field): `0:mode(u32) 4:nlink(u32) 8:size(i64) 16:mtime_sec(i64) 24:mtime_nsec(i64)
/// 32:ino(u64) 40:dev(u64) 48:uid(u32) 52:gid(u32) 56:blksize(i64) 64:blocks(i64)`.
#[allow(clippy::too_many_arguments)]
pub fn stat_bytes(
    mode: u32,
    nlink: u32,
    size: i64,
    mtime_sec: i64,
    mtime_nsec: i64,
    ino: u64,
    dev: u64,
    uid: u32,
    gid: u32,
    blksize: i64,
    blocks: i64,
) -> [u8; STATBUF_LEN] {
    let mut b = [0u8; STATBUF_LEN];
    b[0..4].copy_from_slice(&mode.to_le_bytes());
    b[4..8].copy_from_slice(&nlink.to_le_bytes());
    b[8..16].copy_from_slice(&size.to_le_bytes());
    b[16..24].copy_from_slice(&mtime_sec.to_le_bytes());
    b[24..32].copy_from_slice(&mtime_nsec.to_le_bytes());
    b[32..40].copy_from_slice(&ino.to_le_bytes());
    b[40..48].copy_from_slice(&dev.to_le_bytes());
    b[48..52].copy_from_slice(&uid.to_le_bytes());
    b[52..56].copy_from_slice(&gid.to_le_bytes());
    b[56..64].copy_from_slice(&blksize.to_le_bytes());
    b[64..72].copy_from_slice(&blocks.to_le_bytes());
    b
}

fn read_path_mem(mem: Option<&dyn FsMem>, ptr: i64, len: i64) -> Result<String, i64> {
    let mem = mem.ok_or(EFAULT)?;
    if !(0..=4096).contains(&len) || ptr < 0 {
        return Err(EINVAL);
    }
    let bytes = mem.read_slice(ptr as u64, len as u64).ok_or(EFAULT)?;
    let path = String::from_utf8(bytes).map_err(|_| EINVAL)?;
    let p = Path::new(&path);
    if path.is_empty()
        || p.is_absolute()
        || p.components()
            .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
    {
        return Err(EACCES);
    }
    Ok(path)
}

/// Read a guest path (window `ptr`/`len`) as UTF-8. `-EFAULT` on an out-of-window range, `-EINVAL`
/// on non-UTF-8 or an unreasonable length, `-EACCES` on a path that could name anything outside the
/// granted root (absolute, `..`, or empty) — enforced by **both** backends so the protocol semantics
/// are backend-independent (a differential runs identically on `mem_fs` and `host_fs`).
pub fn read_path(mem: Option<&dyn GuestMem>, ptr: i64, len: i64) -> Result<String, i64> {
    let adapter = mem.map(InterpFsMemRef);
    read_path_mem(adapter.as_ref().map(|a| a as &dyn FsMem), ptr, len)
}

/// Native `temen_kernel::GuestMem` counterpart of [`read_path`].
pub fn read_path_kernel(
    mem: Option<&dyn KernelGuestMem>,
    ptr: i64,
    len: i64,
) -> Result<String, i64> {
    let adapter = mem.map(KernelFsMem);
    read_path_mem(adapter.as_ref().map(|a| a as &dyn FsMem), ptr, len)
}

/// Allocate a file descriptor, **reserving 0/1/2** (the POSIX stdin/stdout/stderr slots) so files
/// always start at 3. A guest libc that routes fds 0/1/2 to the powerbox `Stream` cap (stdout/stderr/
/// stdin) and everything else to this fs cap then never confuses a file fd with a stream fd — the two
/// namespaces are disjoint. The reserved slots stay permanently vacant (an op on fd 0/1/2 is `-EBADF`).
pub fn alloc_fd<T>(open: &mut Vec<Option<T>>) -> usize {
    const RESERVED: usize = 3;
    while open.len() < RESERVED {
        open.push(None);
    }
    match open.iter().skip(RESERVED).position(Option::is_none) {
        Some(off) => RESERVED + off,
        None => {
            open.push(None);
            open.len() - 1
        }
    }
}

/// #2306 — a file's bytes, shared by its name and every descriptor and mapping over it, charged to
/// the store's payer as the guest grows them.
type FileData = Arc<Mutex<HostBuffer>>;

/// #2306 — what one entry of a store's tables costs: each name, open descriptor, `opendir` snapshot
/// entry and mapping a guest holds ([`MemFsState::tables`]).
const ENTRY: u64 = temen_interp::TABLE_ENTRY;

/// #2306 — what `names` cost the host as a table entry each ([`ENTRY`]).
fn names_cost(names: &[String]) -> u64 {
    names.iter().map(|n| ENTRY + n.len() as u64).sum()
}

/// The length of a copy between a file and a guest buffer that is made a piece at a time, so a
/// range as large as the guest's window never costs the host more than this (#2306).
pub const COPY_CHUNK: usize = 64 << 10;

fn copy_to_guest_mem(
    mem: &mut dyn FsMem,
    buf: u64,
    len: u64,
    mut fill: impl FnMut(u64, &mut [u8]),
) -> bool {
    let mut piece = vec![0u8; len.min(COPY_CHUNK as u64) as usize];
    let mut at = 0;
    while at < len {
        let n = (len - at).min(COPY_CHUNK as u64) as usize;
        piece[..n].fill(0);
        fill(at, &mut piece[..n]);
        if mem.write_slice(buf + at, &piece[..n]).is_none() {
            return false;
        }
        at += n as u64;
    }
    true
}

/// #2306 — write `len` bytes into the guest at `buf`, a [`COPY_CHUNK`] at a time, each piece zeroed
/// and then filled by `fill(offset into the copy, piece)`: a copy as large as the guest's window
/// never costs the host more than one piece. `false` at the first piece outside the window.
pub fn copy_to_guest(
    mem: &mut dyn GuestMem,
    buf: u64,
    len: u64,
    fill: impl FnMut(u64, &mut [u8]),
) -> bool {
    copy_to_guest_mem(&mut InterpFsMem(mem), buf, len, fill)
}

/// Native `temen_kernel::GuestMem` counterpart of [`copy_to_guest`].
pub fn copy_to_guest_kernel(
    mem: &dyn KernelGuestMem,
    buf: u64,
    len: u64,
    fill: impl FnMut(u64, &mut [u8]),
) -> bool {
    copy_to_guest_mem(&mut KernelFsMem(mem), buf, len, fill)
}

/// One open file: a shared byte buffer (kept alive independently of the name table, so a `remove`
/// of an open file behaves POSIX-like — the data survives until the last close) + cursor + mode.
struct MemOpen {
    data: FileData,
    pos: usize,
    readable: bool,
    writable: bool,
    append: bool,
}

/// Test-only crash-injection controller (the §4d "crash hook"), shared by both backends. Models a
/// power loss: [`FS_CRASH_ARM`] sets `countdown` to the number of durability barriers
/// (`msync`/`sync`) that may still complete; each barrier decrements it, and the one that finds it at
/// zero *trips* — sets `crashed`, and is itself dropped (the crash happened before it reached the
/// platter). Once `crashed`, every persisting op (`msync`/`sync`/`munmap` flush/`write`/`truncate`)
/// silently drops its effect, so the backing file is frozen at the last completed barrier; reads are
/// untouched. Present only on the `*_crashy` variants — a shipping grant has no controller at all.
#[derive(Default)]
pub struct CrashCtl {
    /// Barriers that may still complete before the crash trips; `None` = disarmed (never crash).
    pub countdown: Option<u64>,
    /// Once set, all persistence is frozen.
    pub crashed: bool,
}

impl CrashCtl {
    /// Call at each durability barrier (`msync`/`sync`). Returns `true` if this barrier's write must be
    /// **dropped** — either we have already crashed, or this very barrier trips the crash.
    pub fn barrier(&mut self) -> bool {
        if self.crashed {
            return true;
        }
        match self.countdown {
            Some(0) => {
                self.crashed = true;
                true // the crash struck mid-barrier: its bytes never reach the file
            }
            Some(n) => {
                self.countdown = Some(n - 1);
                false
            }
            None => false,
        }
    }
}

/// One live `mmap`: a guest window buffer `[base, base+len)` bound to `data` at `file_off`. The
/// guest reads/writes the window bytes directly; `msync` copies a sub-range back into `data`.
struct MemMapping {
    base: u64,
    len: u64,
    data: FileData,
    file_off: u64,
}

impl MemMapping {
    /// Copy the whole mapping from the guest window back into its file, growing the file if the
    /// mapping reaches past its end: `false` when the file cannot grow to hold it (#2306). Nothing
    /// to copy without a window, or if the range can't be read.
    fn write_back(&self, mem: Option<&dyn FsMem>) -> bool {
        let Some(bytes) = mem.and_then(|m| m.read_slice(self.base, self.len)) else {
            return true;
        };
        let mut d = self.data.lock().unwrap_or_else(|e| e.into_inner());
        d.write_at(self.file_off, &bytes)
    }
}

#[derive(Default)]
struct MemFsState {
    files: HashMap<String, FileData>,
    /// Explicitly-`mkdir`'d directories (normalized keys). A path is *also* treated as a directory
    /// when it is a strict prefix of an existing file key, so `initdb`-style trees created purely by
    /// writing files still walk correctly; `dirs` records the empty ones a walk would otherwise miss.
    dirs: std::collections::BTreeSet<String>,
    open: Vec<Option<MemOpen>>,
    /// Snapshots taken by [`FS_OPENDIR`]: `opendirs[dh]` is the remaining child names to yield.
    opendirs: Vec<Option<Vec<String>>>,
    maps: Vec<MemMapping>,
    /// `Some` only on the `mem_fs_crashy` variant (test-only crash injection); `None` on `mem_fs`.
    crash: Option<CrashCtl>,
    /// #2306 — what the store's tables cost ([`Self::tables_cost`]), charged to the store's payer,
    /// who pays for its files' bytes too: the domain the store was first granted to
    /// ([`MemFsHandle::bind`]). Until then, nobody: a store an embedder holds for itself.
    tables: HostCharge,
}

/// Normalize a vetted relative path to a canonical key: drop `.`/empty segments, join with `/`.
/// The root (`.` or the effect of stripping everything) maps to `""`.
fn norm(p: &str) -> String {
    p.split('/')
        .filter(|s| !s.is_empty() && *s != ".")
        .collect::<Vec<_>>()
        .join("/")
}

impl MemFsState {
    /// Is `key` (already normalized) a directory in this flat store?
    fn is_dir(&self, key: &str) -> bool {
        key.is_empty() || self.dirs.contains(key) || {
            let prefix = format!("{key}/");
            self.files.keys().any(|k| k.starts_with(&prefix))
                || self.dirs.iter().any(|d| d.starts_with(&prefix))
        }
    }
    /// Immediate child names of directory `key` (normalized), deduplicated, sorted for determinism.
    fn children_of(&self, key: &str) -> Vec<String> {
        let prefix = if key.is_empty() {
            String::new()
        } else {
            format!("{key}/")
        };
        let mut set = std::collections::BTreeSet::new();
        let child = |full: &str| -> Option<String> {
            let rest = full.strip_prefix(&prefix)?;
            if rest.is_empty() {
                return None;
            }
            Some(rest.split('/').next().unwrap().to_string())
        };
        for k in self.files.keys() {
            if let Some(c) = child(k) {
                set.insert(c);
            }
        }
        for d in &self.dirs {
            if let Some(c) = child(d) {
                set.insert(c);
            }
        }
        set.into_iter().collect()
    }
}

impl MemFsState {
    /// Current contents as a `(files, dirs)` seed — the exact shape [`encode_image`] serializes and
    /// [`MemFsHandle::seeded`]/[`mem_fs_seeded_shared`] mount. A file's bytes are its live committed
    /// buffer (an open `fd` shares the same `Arc`, so bytes already `write`n are included); purely
    /// transient state that is not part of a filesystem *image* — open-fd cursors, `opendir` handles,
    /// live mmaps — is dropped. Entries are sorted for a byte-deterministic image (so re-snapshotting an
    /// unchanged store yields identical bytes).
    fn snapshot(&self) -> FsSeed {
        let mut files: Vec<(String, Vec<u8>)> = self
            .files
            .iter()
            .map(|(k, v)| {
                (
                    k.clone(),
                    v.lock().unwrap_or_else(|e| e.into_inner()).to_vec(),
                )
            })
            .collect();
        files.sort_by(|a, b| a.0.cmp(&b.0));
        let dirs: Vec<String> = self.dirs.iter().cloned().collect(); // BTreeSet ⇒ already sorted
        (files, dirs)
    }

    /// A durability barrier (`msync`/`sync`): `true` ⇒ drop this write (crashed or crashing now).
    fn crash_barrier(&mut self) -> bool {
        self.crash.as_mut().is_some_and(CrashCtl::barrier)
    }
    /// Whether the backing store is frozen by a tripped crash (persisting ops become no-ops).
    fn crash_frozen(&self) -> bool {
        self.crash.as_ref().is_some_and(|c| c.crashed)
    }
}

/// #2306 — what the store holds of its payer's budget.
impl MemFsState {
    /// What the store's tables cost, an [`ENTRY`] each and their names: its file and directory
    /// names, open descriptors, `opendir` snapshots and mappings. [`Self::tables`] holds it, kept
    /// current as each op changes them.
    fn tables_cost(&self) -> u64 {
        let named = |k: &String| ENTRY + k.len() as u64;
        let open = self.open.iter().flatten().count() + self.maps.len();
        self.files.keys().map(named).sum::<u64>()
            + self.dirs.iter().map(named).sum::<u64>()
            + ENTRY * open as u64
            + self
                .opendirs
                .iter()
                .flatten()
                .map(|names| ENTRY + names_cost(names))
                .sum::<u64>()
    }

    /// Charge `n` more to [`Self::tables`]: `false`, charging nothing, when the payer has no room.
    fn grow_tables(&mut self, n: u64) -> bool {
        self.tables.resize(self.tables.bytes() + n)
    }

    /// Hand `n` back from [`Self::tables`].
    fn shrink_tables(&mut self, n: u64) {
        self.tables.resize(self.tables.bytes().saturating_sub(n));
    }

    /// A new, empty file's bytes, charged to the store's payer as they grow.
    fn new_file(&self) -> FileData {
        Arc::new(Mutex::new(HostBuffer::new(self.tables.payer().cloned())))
    }

    /// Charge `payer` for everything the store holds, past any ceiling, and for what it grows by
    /// from now on, if the store has no payer yet ([`MemFsHandle::bind`]).
    fn bind(&mut self, payer: &NodeRef) {
        if self.tables.payer().is_some() {
            return;
        }
        self.tables.bind(payer);
        for data in self.buffers() {
            data.lock().unwrap_or_else(|e| e.into_inner()).bind(payer);
        }
    }

    /// #2318 — [`Self::bind`] for a store a thaw rebuilt from its artifact, past any ceiling but never
    /// past the process's pools ([`HostBuffer::rebind`]): `false` at the first part they have no room
    /// for. Its caller then drops the store, and each part hands back what it was charged.
    fn rebind(&mut self, payer: &NodeRef) -> bool {
        self.bind_each(payer, HostCharge::rebind, HostBuffer::rebind)
    }

    /// #2428 — [`Self::rebind`] within every ceiling as well ([`HostBuffer::bind_within`]): for a
    /// copy a guest's own act makes, a fork twin's.
    fn bind_within(&mut self, payer: &NodeRef) -> bool {
        self.bind_each(payer, HostCharge::bind_within, HostBuffer::bind_within)
    }

    /// Bind the store's table charge with `table` and each buffer with `data`: `false` at the first
    /// part refused.
    fn bind_each(
        &mut self,
        payer: &NodeRef,
        table: fn(&mut HostCharge, &NodeRef) -> bool,
        data: fn(&mut HostBuffer, &NodeRef) -> bool,
    ) -> bool {
        table(&mut self.tables, payer)
            && self
                .buffers()
                .all(|d| data(&mut d.lock().unwrap_or_else(|e| e.into_inner()), payer))
    }

    /// Every buffer the store holds: its files', its open descriptors' and its mappings'.
    fn buffers(&self) -> impl Iterator<Item = &FileData> {
        let opens = self.open.iter().flatten().map(|o| &o.data);
        let mapped = self.maps.iter().map(|m| &m.data);
        self.files.values().chain(opens).chain(mapped)
    }
}

/// The [`MemFsHandle::capture_state`] layout version; any other refuses to decode.
const STATE_VERSION: u8 = 1;

impl MemFsState {
    /// Serialize the whole store (#1491). Little-endian: the version byte; files (path, buffer id)
    /// sorted by path; dirs; the open table (per slot: absent, or buffer id + cursor + mode bits);
    /// the `opendir` table (per slot: absent, or the names still to yield); the live mappings
    /// (base, len, file offset, buffer id); the crash controller; then the buffers, each once. A
    /// buffer id names a shared `Arc`, so aliasing survives the round trip.
    fn encode(&self) -> Vec<u8> {
        let mut bufs: Vec<Vec<u8>> = Vec::new();
        let mut ids: HashMap<usize, u32> = HashMap::new();
        let mut id = |a: &FileData| -> u32 {
            *ids.entry(Arc::as_ptr(a) as usize).or_insert_with(|| {
                bufs.push(a.lock().unwrap_or_else(|e| e.into_inner()).to_vec());
                (bufs.len() - 1) as u32
            })
        };
        let mut out = vec![STATE_VERSION];
        let put_u32 = |o: &mut Vec<u8>, v: usize| o.extend_from_slice(&(v as u32).to_le_bytes());
        let put_u64 = |o: &mut Vec<u8>, v: u64| o.extend_from_slice(&v.to_le_bytes());
        let put_str = |o: &mut Vec<u8>, s: &str| {
            o.extend_from_slice(&(s.len() as u32).to_le_bytes());
            o.extend_from_slice(s.as_bytes());
        };

        let mut files: Vec<(&String, &FileData)> = self.files.iter().collect();
        files.sort_by(|a, b| a.0.cmp(b.0));
        put_u32(&mut out, files.len());
        for (path, data) in files {
            put_str(&mut out, path);
            put_u32(&mut out, id(data) as usize);
        }
        put_u32(&mut out, self.dirs.len());
        for d in &self.dirs {
            put_str(&mut out, d);
        }
        put_u32(&mut out, self.open.len());
        for o in &self.open {
            match o {
                None => out.push(0),
                Some(o) => {
                    out.push(1);
                    put_u32(&mut out, id(&o.data) as usize);
                    put_u64(&mut out, o.pos as u64);
                    out.push(o.readable as u8 | (o.writable as u8) << 1 | (o.append as u8) << 2);
                }
            }
        }
        put_u32(&mut out, self.opendirs.len());
        for d in &self.opendirs {
            match d {
                None => out.push(0),
                Some(names) => {
                    out.push(1);
                    put_u32(&mut out, names.len());
                    for n in names {
                        put_str(&mut out, n);
                    }
                }
            }
        }
        put_u32(&mut out, self.maps.len());
        for m in &self.maps {
            put_u64(&mut out, m.base);
            put_u64(&mut out, m.len);
            put_u64(&mut out, m.file_off);
            put_u32(&mut out, id(&m.data) as usize);
        }
        match &self.crash {
            None => out.push(0),
            Some(c) => {
                out.push(1);
                out.push(c.countdown.is_some() as u8);
                put_u64(&mut out, c.countdown.unwrap_or(0));
                out.push(c.crashed as u8);
            }
        }
        put_u32(&mut out, bufs.len());
        for b in &bufs {
            put_u64(&mut out, b.len() as u64);
            out.extend_from_slice(b);
        }
        out
    }

    /// The inverse of [`encode`](Self::encode). Fail-closed: a wrong version, a truncated field, a
    /// buffer id past the table or trailing bytes refuse the whole store rather than yield part of it.
    /// The store has no payer until it is bound to one ([`Self::bind`]).
    fn decode(bytes: &[u8]) -> Result<MemFsState, String> {
        struct Rd<'a>(&'a [u8]);
        impl<'a> Rd<'a> {
            fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
                if n > self.0.len() {
                    return Err("memfs state: truncated".into());
                }
                let (h, t) = self.0.split_at(n);
                self.0 = t;
                Ok(h)
            }
            fn u8(&mut self) -> Result<u8, String> {
                Ok(self.take(1)?[0])
            }
            fn u32(&mut self) -> Result<usize, String> {
                Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()) as usize)
            }
            fn u64(&mut self) -> Result<u64, String> {
                Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
            }
            fn len(&mut self) -> Result<usize, String> {
                usize::try_from(self.u64()?).map_err(|_| "memfs state: too large".to_string())
            }
            fn str(&mut self) -> Result<String, String> {
                let n = self.u32()?;
                String::from_utf8(self.take(n)?.to_vec())
                    .map_err(|_| "memfs state: path is not UTF-8".to_string())
            }
        }
        let mut r = Rd(bytes);
        if r.u8()? != STATE_VERSION {
            return Err("memfs state: unsupported version".into());
        }
        let mut files = Vec::new();
        for _ in 0..r.u32()? {
            files.push((r.str()?, r.u32()?));
        }
        let mut dirs = std::collections::BTreeSet::new();
        for _ in 0..r.u32()? {
            dirs.insert(r.str()?);
        }
        let mut open = Vec::new();
        for _ in 0..r.u32()? {
            open.push(match r.u8()? {
                0 => None,
                1 => Some((r.u32()?, r.len()?, r.u8()?)),
                _ => return Err("memfs state: bad open-slot tag".into()),
            });
        }
        let mut opendirs = Vec::new();
        for _ in 0..r.u32()? {
            opendirs.push(match r.u8()? {
                0 => None,
                1 => {
                    let mut names = Vec::new();
                    for _ in 0..r.u32()? {
                        names.push(r.str()?);
                    }
                    Some(names)
                }
                _ => return Err("memfs state: bad opendir-slot tag".into()),
            });
        }
        let mut maps = Vec::new();
        for _ in 0..r.u32()? {
            maps.push((r.u64()?, r.u64()?, r.u64()?, r.u32()?));
        }
        let crash = match r.u8()? {
            0 => None,
            1 => {
                let armed = r.u8()? != 0;
                let countdown = r.u64()?;
                let crashed = r.u8()? != 0;
                Some(CrashCtl {
                    countdown: armed.then_some(countdown),
                    crashed,
                })
            }
            _ => return Err("memfs state: bad crash tag".into()),
        };
        let mut bufs = Vec::new();
        for _ in 0..r.u32()? {
            let n = r.len()?;
            bufs.push(Arc::new(Mutex::new(HostBuffer::forced(
                None,
                r.take(n)?.to_vec(),
            ))));
        }
        if !r.0.is_empty() {
            return Err("memfs state: trailing bytes".into());
        }
        let buf = |i: usize| {
            bufs.get(i)
                .cloned()
                .ok_or_else(|| "memfs state: buffer id out of range".to_string())
        };
        let mut st = MemFsState {
            files: files
                .into_iter()
                .map(|(p, i)| Ok((p, buf(i)?)))
                .collect::<Result<_, String>>()?,
            dirs,
            open: open
                .into_iter()
                .map(|o| {
                    o.map(|(i, pos, mode)| {
                        Ok(MemOpen {
                            data: buf(i)?,
                            pos,
                            readable: mode & 1 != 0,
                            writable: mode & 2 != 0,
                            append: mode & 4 != 0,
                        })
                    })
                    .transpose()
                })
                .collect::<Result<_, String>>()?,
            opendirs,
            maps: maps
                .into_iter()
                .map(|(base, len, file_off, i)| {
                    Ok(MemMapping {
                        base,
                        len,
                        data: buf(i)?,
                        file_off,
                    })
                })
                .collect::<Result<_, String>>()?,
            crash,
            tables: HostCharge::default(),
        };
        st.tables.force(st.tables_cost());
        Ok(st)
    }

    fn handle(&mut self, op: u32, args: &[i64], mem: Option<&mut dyn GuestMem>) -> i64 {
        let mut adapter = mem.map(InterpFsMem);
        self.handle_mem(op, args, adapter.as_mut().map(|a| a as &mut dyn FsMem))
    }

    fn handle_kernel(&mut self, op: u32, args: &[i64], mem: Option<&dyn KernelGuestMem>) -> i64 {
        let mut adapter = mem.map(KernelFsMem);
        self.handle_mem(op, args, adapter.as_mut().map(|a| a as &mut dyn FsMem))
    }

    fn handle_mem(&mut self, op: u32, args: &[i64], mem: Option<&mut dyn FsMem>) -> i64 {
        let mut mem = mem;
        let a = |i: usize| args.get(i).copied().unwrap_or(0);
        match op {
            FS_OPEN => {
                let path = match read_path_mem(mem.as_deref(), a(0), a(1)).map(|p| norm(&p)) {
                    Ok(p) => p,
                    Err(e) => return e,
                };
                let flags = a(2);
                let existing = self.files.get(&path).cloned();
                // A **read-only** open of an explicitly-tracked directory (`mkdir`'d or seeded) — e.g.
                // Postgres `fsync`s directories at checkpoint via `open(dir, O_RDONLY)` + `fsync`.
                // Return a read-only fd over an empty buffer: `sync`/`close` succeed, reads yield EOF,
                // writes are refused (matches a real directory fd). Narrow by design: only a read-only
                // open (a write/create never resolves to a dir), and only `dirs` (not the `""` root or
                // a mere file-key prefix), so an ordinary `open(name, "w")` that happens to prefix
                // another file still creates a file.
                let write_intent = flags & (O_CREATE | O_WRITE | O_APPEND | O_TRUNC) != 0;
                let dir = existing.is_none() && !write_intent && self.dirs.contains(&path);
                let create = existing.is_none() && !dir;
                if create && flags & O_CREATE == 0 {
                    return ENOENT;
                }
                // #2306 — the descriptor is an entry of the store's tables, and so is a name it creates.
                let named = if create { ENTRY + path.len() as u64 } else { 0 };
                if !self.grow_tables(ENTRY + named) {
                    return ENOSPC;
                }
                let data = match existing {
                    Some(d) => {
                        if flags & O_TRUNC != 0 {
                            d.lock().unwrap_or_else(|e| e.into_inner()).resize(0);
                        }
                        d
                    }
                    None if dir => self.new_file(),
                    None => {
                        let d = self.new_file();
                        self.files.insert(path, d.clone());
                        d
                    }
                };
                let o = MemOpen {
                    data,
                    pos: 0,
                    readable: dir || flags & O_READ != 0,
                    writable: flags & (O_WRITE | O_APPEND) != 0,
                    append: flags & O_APPEND != 0,
                };
                let fd = alloc_fd(&mut self.open);
                self.open[fd] = Some(o);
                fd as i64
            }
            FS_READ => {
                let Some(Some(o)) = self.open.get_mut(a(0) as usize) else {
                    return EBADF;
                };
                if !o.readable {
                    return EBADF;
                }
                let (buf, len) = (a(1), a(2));
                if buf < 0 || len < 0 {
                    return EINVAL;
                }
                let data = o.data.lock().unwrap_or_else(|e| e.into_inner());
                let avail = data.len().saturating_sub(o.pos);
                let n = avail.min(len as usize);
                if n > 0 {
                    let Some(m) = mem.as_deref_mut() else {
                        return EFAULT;
                    };
                    if m.write_slice(buf as u64, &data[o.pos..o.pos + n]).is_none() {
                        return EFAULT;
                    }
                }
                drop(data);
                o.pos += n;
                n as i64
            }
            FS_WRITE => {
                if self.crash_frozen() {
                    return a(2).max(0); // power-loss: the un-synced write is silently dropped
                }
                let Some(Some(o)) = self.open.get_mut(a(0) as usize) else {
                    return EBADF;
                };
                if !o.writable {
                    return EBADF;
                }
                let (buf, len) = (a(1), a(2));
                if buf < 0 || len < 0 {
                    return EINVAL;
                }
                let bytes = match mem.as_deref() {
                    Some(m) => match m.read_slice(buf as u64, len as u64) {
                        Some(b) => b,
                        None => return EFAULT,
                    },
                    None => return EFAULT,
                };
                let mut data = o.data.lock().unwrap_or_else(|e| e.into_inner());
                if o.append {
                    o.pos = data.len();
                }
                // POSIX: writing past EOF zero-fills the gap. #2306: a file the store's payer has
                // no room to grow refuses the write, as a full disk would.
                if !data.write_at(o.pos as u64, &bytes) {
                    return ENOSPC;
                }
                drop(data);
                o.pos += bytes.len();
                bytes.len() as i64
            }
            FS_SEEK => {
                let Some(Some(o)) = self.open.get_mut(a(0) as usize) else {
                    return EBADF;
                };
                let size = o.data.lock().unwrap_or_else(|e| e.into_inner()).len() as i64;
                let base = match a(1) {
                    0 => 0,
                    1 => o.pos as i64,
                    2 => size,
                    _ => return EINVAL,
                };
                let Some(new) = base.checked_add(a(2)) else {
                    return EINVAL;
                };
                let Ok(pos) = usize::try_from(new) else {
                    return EINVAL; // before the start, or past what this host can address
                };
                o.pos = pos;
                new
            }
            FS_CLOSE => {
                let Some(slot) = self.open.get_mut(a(0) as usize) else {
                    return EBADF;
                };
                let Some(closed) = slot.take() else {
                    return EBADF;
                };
                self.shrink_tables(ENTRY);
                // Copy the file's shared mappings back as its descriptor goes, so the file holds what
                // the program wrote through them once it is done with the file — on a real system the
                // writes are in the file by the time the process exits, mapping or not. The mappings
                // stay live: a later `msync`/`munmap` copies back again.
                if !self.crash_frozen() {
                    for map in self
                        .maps
                        .iter()
                        .filter(|m| Arc::ptr_eq(&m.data, &closed.data))
                    {
                        map.write_back(mem.as_deref());
                    }
                }
                0
            }
            FS_REMOVE => {
                let path = match read_path_mem(mem.as_deref(), a(0), a(1)).map(|p| norm(&p)) {
                    Ok(p) => p,
                    Err(e) => return e,
                };
                if self.files.remove(&path).is_none() {
                    return ENOENT;
                }
                self.shrink_tables(ENTRY + path.len() as u64);
                0
            }
            FS_RENAME => {
                let from = match read_path_mem(mem.as_deref(), a(0), a(1)).map(|p| norm(&p)) {
                    Ok(p) => p,
                    Err(e) => return e,
                };
                let to = match read_path_mem(mem.as_deref(), a(2), a(3)).map(|p| norm(&p)) {
                    Ok(p) => p,
                    Err(e) => return e,
                };
                if !self.files.contains_key(&from) {
                    return ENOENT;
                }
                // #2306 — the entry is charged for its new name, all of it or none: a longer name costs
                // more, and a file the rename replaces hands back its own entry.
                let come = ENTRY + to.len() as u64;
                let replaced = from != to && self.files.contains_key(&to);
                let gone = ENTRY + from.len() as u64 + if replaced { come } else { 0 };
                if come > gone && !self.grow_tables(come - gone) {
                    return ENOSPC;
                }
                self.shrink_tables(gone.saturating_sub(come));
                let d = self.files.remove(&from).expect("checked above");
                self.files.insert(to, d);
                0
            }
            FS_TRUNCATE => {
                if self.crash_frozen() {
                    return 0; // power-loss: the resize never reaches the backing file
                }
                let Some(Some(o)) = self.open.get_mut(a(0) as usize) else {
                    return EBADF;
                };
                if !o.writable {
                    return EBADF; // POSIX ftruncate needs a writable descriptor
                }
                let len = a(1);
                if len < 0 {
                    return EINVAL;
                }
                // POSIX: shrink discards, grow zero-fills; the cursor is untouched. #2306: growth the
                // store's payer has no room for is refused.
                if !o
                    .data
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .resize(len as u64)
                {
                    return ENOSPC;
                }
                0
            }
            FS_SYNC => {
                // Memory is always "durable" here — a durability barrier for crash injection, then
                // validate the fd (nothing to flush).
                if self.crash_barrier() {
                    return 0;
                }
                let Some(Some(_)) = self.open.get(a(0) as usize) else {
                    return EBADF;
                };
                0
            }
            FS_MMAP => {
                let (fd, foff, len, buf) = (a(0), a(1), a(2), a(3));
                if foff < 0 || len < 0 || buf < 0 {
                    return EINVAL;
                }
                let Some(Some(o)) = self.open.get(fd as usize) else {
                    return EBADF;
                };
                let data = o.data.clone();
                let Some(m) = mem.as_deref_mut() else {
                    return EFAULT;
                };
                // #2306 — the mapping is an entry of the store's tables.
                if !self.grow_tables(ENTRY) {
                    return ENOSPC;
                }
                // Copy the file region into the guest buffer (zero-fill past EOF, like a file-backed
                // mmap of a hole).
                let d = data.lock().unwrap_or_else(|e| e.into_inner());
                let copied = copy_to_guest_mem(m, buf as u64, len as u64, |at, piece| {
                    let from =
                        usize::try_from(foff as u64 + at).map_or(d.len(), |f| f.min(d.len()));
                    let n = piece.len().min(d.len() - from);
                    piece[..n].copy_from_slice(&d[from..from + n]);
                });
                drop(d);
                if !copied {
                    self.shrink_tables(ENTRY);
                    return EFAULT;
                }
                self.maps.push(MemMapping {
                    base: buf as u64,
                    len: len as u64,
                    data,
                    file_off: foff as u64,
                });
                0
            }
            FS_MSYNC => {
                let (buf, len) = (a(0), a(1));
                if buf < 0 || len < 0 {
                    return EINVAL;
                }
                let Some(map) = self
                    .maps
                    .iter()
                    .find(|m| buf as u64 >= m.base && (buf as u64) < m.base + m.len)
                else {
                    return EINVAL; // no mapping contains this address
                };
                let n = (len as u64).min(map.base + map.len - buf as u64) as usize;
                let file_pos = map.file_off + (buf as u64 - map.base);
                let data = map.data.clone(); // end the borrow of `self.maps` before `crash_barrier`
                let Some(m) = mem.as_deref() else {
                    return EFAULT;
                };
                let Some(bytes) = m.read_slice(buf as u64, n as u64) else {
                    return EFAULT;
                };
                if self.crash_barrier() {
                    return 0; // power-loss: this msync's bytes never reach the file
                }
                if !data
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .write_at(file_pos, &bytes)
                {
                    return ENOSPC;
                }
                0
            }
            FS_MUNMAP => {
                let buf = a(0);
                // Flush the whole mapping, then drop it (LMDB msyncs explicitly before close, but a
                // final flush keeps `munmap` self-contained) — unless a crash has frozen the store,
                // in which case a real `munmap` on a dead process would flush nothing.
                let Some(idx) = self.maps.iter().position(|m| m.base == buf as u64) else {
                    return EINVAL;
                };
                let map = self.maps.remove(idx);
                self.shrink_tables(ENTRY);
                if !self.crash_frozen() && !map.write_back(mem.as_deref()) {
                    return ENOSPC;
                }
                0
            }
            FS_CRASH_ARM => arm_crash(self.crash.as_mut(), a(0)),
            FS_STAT => {
                let key = match read_path_mem(mem.as_deref(), a(0), a(1)).map(|p| norm(&p)) {
                    Ok(k) => k,
                    Err(e) => return e,
                };
                // A file name wins over a same-named implicit dir prefix (there can't be both).
                let (mode, size) = if let Some(d) = self.files.get(&key) {
                    let len = d.lock().unwrap_or_else(|e| e.into_inner()).len() as i64;
                    (S_IFREG | 0o644, len)
                } else if self.is_dir(&key) {
                    // Owner-only (0700), the natural mode for a hermetic in-memory store — and the mode
                    // Postgres' `checkDataDir` demands of its data directory (0700 or 0750; a
                    // world/group-readable data dir is a fatal error). Differential stat tests compare
                    // only `S_IFMT`, so the perm bits are free to model an owner-private fs.
                    (S_IFDIR | 0o700, 0)
                } else {
                    return ENOENT;
                };
                // A stable synthetic identity: mtime 0, one link, a hash-free ino of 0 (Postgres uses
                // st_ino/st_dev only for cross-file identity, which a fresh per-run store never needs).
                let buf = stat_bytes(mode, 1, size, 0, 0, 0, 0, 0, 0, 4096, (size + 511) / 512);
                if a(2) < 0 || a(3) < STATBUF_LEN as i64 {
                    return EINVAL;
                }
                let Some(m) = mem.as_deref_mut() else {
                    return EFAULT;
                };
                if m.write_slice(a(2) as u64, &buf).is_some() {
                    0
                } else {
                    EFAULT
                }
            }
            FS_MKDIR => {
                let key = match read_path_mem(mem.as_deref(), a(0), a(1)).map(|p| norm(&p)) {
                    Ok(k) => k,
                    Err(e) => return e,
                };
                if key.is_empty() || self.is_dir(&key) || self.files.contains_key(&key) {
                    return EEXIST;
                }
                if !self.grow_tables(ENTRY + key.len() as u64) {
                    return ENOSPC;
                }
                self.dirs.insert(key);
                0
            }
            FS_RMDIR => {
                let key = match read_path_mem(mem.as_deref(), a(0), a(1)).map(|p| norm(&p)) {
                    Ok(k) => k,
                    Err(e) => return e,
                };
                if self.files.contains_key(&key) {
                    return ENOTDIR;
                }
                if !self.is_dir(&key) {
                    return ENOENT;
                }
                if !self.children_of(&key).is_empty() {
                    return ENOTEMPTY;
                }
                if !self.dirs.remove(&key) {
                    return ENOENT; // an implicit (non-empty) dir has no explicit entry to remove
                }
                self.shrink_tables(ENTRY + key.len() as u64);
                0
            }
            FS_OPENDIR => {
                let key = match read_path_mem(mem.as_deref(), a(0), a(1)).map(|p| norm(&p)) {
                    Ok(k) => k,
                    Err(e) => return e,
                };
                if self.files.contains_key(&key) {
                    return ENOTDIR;
                }
                if !self.is_dir(&key) {
                    return ENOENT;
                }
                let mut kids = self.children_of(&key);
                kids.reverse(); // pop() yields them in sorted order
                                // #2306 — the snapshot is the guest's until it closes it: an entry, and one per name.
                if !self.grow_tables(ENTRY + names_cost(&kids)) {
                    return ENOSPC;
                }
                let dh = self
                    .opendirs
                    .iter()
                    .position(|s| s.is_none())
                    .unwrap_or_else(|| {
                        self.opendirs.push(None);
                        self.opendirs.len() - 1
                    });
                self.opendirs[dh] = Some(kids);
                dh as i64
            }
            FS_READDIR => {
                let Some(Some(entries)) = self.opendirs.get_mut(a(0) as usize) else {
                    return EBADF;
                };
                let Some(name) = entries.pop() else {
                    return 0; // exhausted
                };
                let (ptr, cap) = (a(1), a(2));
                if ptr < 0 || cap < name.len() as i64 {
                    entries.push(name); // leave the walk where it was
                    return EINVAL;
                }
                self.shrink_tables(names_cost(std::slice::from_ref(&name)));
                let Some(m) = mem else {
                    return EFAULT;
                };
                if m.write_slice(ptr as u64, name.as_bytes()).is_some() {
                    name.len() as i64
                } else {
                    EFAULT
                }
            }
            FS_CLOSEDIR => {
                let Some(Some(names)) = self.opendirs.get_mut(a(0) as usize).map(Option::take)
                else {
                    return EBADF;
                };
                self.shrink_tables(ENTRY + names_cost(&names));
                0
            }
            FS_REPLACE => {
                let path = match read_path_mem(mem.as_deref(), a(0), a(1)).map(|p| norm(&p)) {
                    Ok(p) => p,
                    Err(e) => return e,
                };
                let (buf, len) = (a(2), a(3));
                if buf < 0 || len < 0 {
                    return EINVAL;
                }
                let Some(bytes) = mem
                    .as_deref()
                    .and_then(|m| m.read_slice(buf as u64, len as u64))
                else {
                    return EFAULT;
                };
                if self.crash_frozen() {
                    return 0; // power-loss: nothing reaches the store
                }
                let existed = self.files.contains_key(&path);
                if !existed && self.is_dir(&path) {
                    return EISDIR;
                }
                // The barriers `host_fs` passes before its rename (its temporary file's sync, and the
                // rename itself), so a crash sweep counts alike on both: either leaves the old bytes.
                if self.crash_barrier() || self.crash_barrier() {
                    return 0;
                }
                // #2306 — a new name is an entry of the store's tables, and the bytes are charged
                // to the store's payer as they are written.
                let named = if existed {
                    0
                } else {
                    ENTRY + path.len() as u64
                };
                if !self.grow_tables(named) {
                    return ENOSPC;
                }
                let data = self.new_file();
                if !data
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .write_at(0, &bytes)
                {
                    self.shrink_tables(named);
                    return ENOSPC;
                }
                // Descriptors and mappings open on the old bytes keep them, as a host's old file
                // lives on for whoever has it open.
                self.files.insert(path, data);
                // The third, the directory's sync: the swap is done, so a crash there keeps it.
                self.crash_barrier();
                0
            }
            _ => EINVAL,
        }
    }
}

/// [`FS_CRASH_ARM`] handler shared by both backends: `n < 0` disarms, `n >= 0` arms the crash to trip
/// after `n` further durability barriers. `-EINVAL` when the backend has no controller (the default,
/// non-`crashy` grants) — so the op simply does not exist on a shipping capability.
pub fn arm_crash(ctl: Option<&mut CrashCtl>, n: i64) -> i64 {
    let Some(c) = ctl else {
        return EINVAL;
    };
    c.countdown = if n < 0 { None } else { Some(n as u64) };
    c.crashed = false;
    0
}

/// A live handle onto a store mounted by [`mem_fs_seeded_shared`], letting the caller serialize the
/// **current** filesystem back out — e.g. to persist a browser Postgres session across page reloads
/// (snapshot the data dir, stash the image, reboot from it next visit). Cloneable; every clone observes
/// the same live store. The guest that owns the mount runs single-threaded, so a snapshot taken while it
/// is suspended (parked at a stdin read, between queries) is a quiescent, crash-consistent point-in-time
/// image — exactly the state Postgres' startup recovery expects to replay.
#[derive(Clone)]
pub struct MemFsHandle(Arc<Mutex<MemFsState>>);

impl MemFsHandle {
    /// A fresh, empty store. `crashy` enables the **test-only** crash-injection op ([`FS_CRASH_ARM`]).
    pub fn new(crashy: bool) -> MemFsHandle {
        MemFsHandle(Arc::new(Mutex::new(MemFsState {
            crash: crashy.then(CrashCtl::default),
            ..MemFsState::default()
        })))
    }

    /// A store holding `files` (path → bytes) and the `dirs` that must exist even when empty.
    pub fn seeded(files: &[(String, Vec<u8>)], dirs: &[String]) -> MemFsHandle {
        let mut st = MemFsState::default();
        for (p, data) in files {
            let data = HostBuffer::forced(None, data.clone());
            st.files.insert(norm(p), Arc::new(Mutex::new(data)));
        }
        for d in dirs {
            st.dirs.insert(norm(d));
        }
        st.tables.force(st.tables_cost());
        MemFsHandle(Arc::new(Mutex::new(st)))
    }

    /// #2306 — make the domain whose node `payer` is pay for this store: for all it holds now, past
    /// any ceiling (a seed, or what a restore rebuilt, is the grantee's from its grant on), and for
    /// what its guests grow it by, refused past a ceiling with `-ENOSPC`. A store pays to the first
    /// domain it is bound to: one shared between domains (a phase pipeline's, or a §14 child's
    /// re-grant) is paid for by the domain it was granted to first. Every grant of a store binds it.
    pub fn bind(&self, payer: &NodeRef) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).bind(payer);
    }

    /// #2428 — [`Self::bind`] for a store a guest's own act copies (a fork twin's, or a spawned
    /// child's it was re-granted): what it holds is charged within every limit. `false` when there is
    /// no room. Its caller then drops the store, and each part hands back what it was charged.
    pub fn bind_within(&self, payer: &NodeRef) -> bool {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .bind_within(payer)
    }

    /// A store rebuilt from a [`capture_state`](Self::capture_state), unbound. `Err` on bytes this
    /// version cannot fully read.
    pub fn from_state(bytes: &[u8]) -> Result<MemFsHandle, String> {
        Ok(MemFsHandle(Arc::new(Mutex::new(MemFsState::decode(
            bytes,
        )?))))
    }

    /// A store a thaw rebuilds from a [`capture_state`](Self::capture_state), bound to the thawing
    /// domain `payer`: what a thaw's registrar mints for a `vm_fs`/`fs` the artifact names. `None` on
    /// bytes this version cannot fully read, or (#2318) when the process's pools have no room for what
    /// it holds, which then stays charged to no one.
    pub fn rebuild(bytes: &[u8], payer: &NodeRef) -> Option<MemFsHandle> {
        let mut st = MemFsState::decode(bytes).ok()?;
        st.rebind(payer)
            .then(|| MemFsHandle(Arc::new(Mutex::new(st))))
    }

    /// #1491 — the **whole** store as bytes: every file, directory, open descriptor (with its
    /// cursor and mode), `opendir` handle and live mapping. Files that share a buffer — an open
    /// descriptor and its path, two descriptors on one file, a removed file still held open — still
    /// share one after a round trip. There is no partial form: a store that came back with its files
    /// but not its cursors would look restored and read from the wrong offset (INVARIANTS #9c).
    pub fn capture_state(&self) -> Vec<u8> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).encode()
    }

    /// Replace this live store's contents with a [`capture_state`](Self::capture_state), in place,
    /// so every handler already granted over it sees the restored store. `Err` (and the store left
    /// as it was) on bytes this version cannot fully read.
    pub fn restore_state(&self, bytes: &[u8]) -> Result<(), String> {
        let mut restored = MemFsState::decode(bytes)?;
        let mut st = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(payer) = st.tables.payer() {
            restored.bind(payer);
        }
        *st = restored;
        Ok(())
    }

    /// A handler over this live store (the grant half: every handler minted here shares it).
    pub fn handler(&self) -> HostProc {
        let st = self.0.clone();
        Box::new(
            move |op: u32,
                  args: &[i64],
                  out: &mut [i64],
                  mem: Option<&mut dyn GuestMem>,
                  _minter: Option<&mut dyn temen_interp::RegionMinter>| {
                let r = st
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .handle(op, args, mem);
                temen_interp::put_results(out, &[r])
            },
        ) as HostProc
    }

    /// Native `temen-runtime` [`CapHandler`] over this live store (every handler minted here
    /// shares the same underlying store, using `temen_kernel::GuestMem` directly).
    pub fn cap_handler(&self) -> Arc<dyn CapHandler> {
        Arc::new(MemFsCapHandler {
            st: self.0.clone(),
            op_in_arg0: false,
        })
    }

    /// This store as the state of a capability over it (#1455's pair, #1699), so a checkpoint, a
    /// moment, a cap tape and a §12 artifact all carry it, and an in-session rewind puts it back.
    /// One definition of the store's state, read every way.
    pub fn cap_state(&self) -> temen_interp::CapState {
        let (c, r) = (self.clone(), self.clone());
        temen_interp::CapState::Captured {
            capture: Box::new(move || c.capture_state()),
            restore: Box::new(move |b| {
                // The bytes are this store's own capture, so a decode failure is a bug, not input.
                let restored = r.restore_state(b);
                debug_assert!(restored.is_ok(), "memfs state restore: {restored:?}");
            }),
        }
    }

    /// The current filesystem as a `(files, dirs)` seed (see [`MemFsState::snapshot`]).
    pub fn seed(&self) -> FsSeed {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).snapshot()
    }

    /// The current filesystem serialized straight to a shippable [`encode_image`] blob — the bytes a
    /// caller persists and later re-mounts via [`decode_image`] + [`mem_fs_seeded_shared`].
    pub fn image(&self) -> Vec<u8> {
        let (files, dirs) = self.seed();
        encode_image(&files, &dirs)
    }
}

/// A seeded store's `HostProc` **and** its [`MemFsHandle`], so the mount can be snapshotted back out
/// later (the persistent-session persistence path): one live store shared between the handler and the
/// handle through an `Arc<Mutex<..>>`, locked per op (uncontended in the single-threaded browser).
pub fn mem_fs_seeded_shared(
    files: Vec<(String, Vec<u8>)>,
    dirs: Vec<String>,
) -> (HostProc, MemFsHandle) {
    let (factory, handle) = mem_fs_shared_factory(files, dirs);
    (factory().0, handle)
}

/// Like [`mem_fs_seeded_shared`] but returns a **reusable factory** granting the *same* live store to
/// every domain it's called for, instead of a single `HostProc`. This is the **cross-domain shared
/// memfs**: unlike a fresh [`MemFsHandle::seeded`] per grant (so two domains get isolated
/// filesystems), every `HostProc` this yields closes over one shared
/// `Arc<Mutex<MemFsState>>`, so a file one domain writes another domain reads — the file hand-off a
/// multi-phase pipeline needs (NIM.md §3c, W4: phase N writes `x.nif`, phase N+1 reads it). The
/// returned [`MemFsHandle`] observes the same store (snapshot/seed it host-side). Granting this to a
/// spawned *child* (vs. a top-level domain) is a separate, security-shaped decision — what fs
/// authority a child inherits — and lives in the spawn path, not here. Each mint carries the
/// store's [`MemFsHandle::cap_state`] (#1699). The store has no payer until its embedder binds it to
/// one ([`MemFsHandle::bind`], #2306).
pub fn mem_fs_shared_factory(
    files: Vec<(String, Vec<u8>)>,
    dirs: Vec<String>,
) -> (
    impl Fn() -> (HostProc, temen_interp::CapState) + Send + Sync + 'static,
    MemFsHandle,
) {
    let handle = MemFsHandle::seeded(&files, &dirs);
    let factory = {
        let handle = handle.clone();
        move || (handle.handler(), handle.cap_state())
    };
    (factory, handle)
}

/// #1491 — grant a guest-private, read-write in-memory filesystem on the **`vm_fs`** seam: the
/// chibicc `__vm_fs` builtin's `call.sym "vm_fs"`, one flat call with the fs op in `args[0]` and its
/// arguments after. Seeded from `seed` when given (a launch's fs-image), else empty. Registers the
/// name and declares the store's state, so every rebuild, rewind and freeze carries the files the
/// guest wrote. Granted forkable ([`vm_fs_fork`]), so the guest can re-grant it to a §14 child. The
/// one definition the browser Run path and the debug on-ramp both grant.
pub fn grant_vm_fs(host: &mut temen_interp::Host, seed: Option<&FsSeed>) -> i32 {
    let fs = match seed {
        Some((files, dirs)) => MemFsHandle::seeded(files, dirs),
        None => MemFsHandle::new(false),
    };
    fs.bind(&host.own_node());
    let h = host.grant_host_proc(
        HostProcGrant::new(ProcHandler::Sync(vm_fs_handler(&fs)), fs.cap_state())
            .forkable(vm_fs_fork(&fs)),
    );
    host.register_cap_name("vm_fs", h);
    h
}

/// The files and directories in the `vm_fs` store `host` granted ([`grant_vm_fs`]), as an
/// [`encode_image`] blob: what the program has written so far, in the format a launch seeds from. An
/// empty image when `host` grants no `vm_fs`. It reads the store through the capability's own state,
/// so it needs no handle to the store and survives the store being re-granted.
pub fn vm_fs_image(host: &temen_interp::Host) -> Vec<u8> {
    host.capture_named_cap_state("vm_fs")
        .and_then(|state| MemFsHandle::from_state(&state).ok())
        .map_or_else(|| encode_image(&[], &[]), |fs| fs.image())
}

/// #1697 — [`grant_vm_fs`]'s thaw half: a [`temen_interp::NamedCapRegistrar`] that serves `vm_fs`,
/// rebuilding the store from the state the artifact carries, and refuses every other name. An
/// embedder that grants `vm_fs` gives its registrar this too (first, or as its fallback), so what it
/// grants a fresh run it can also thaw.
pub fn regrant_vm_fs(
    name: &str,
    state: &[u8],
    payer: &NodeRef,
) -> Option<temen_interp::NamedCapGrant> {
    let fs = (name == "vm_fs")
        .then(|| MemFsHandle::rebuild(state, payer))
        .flatten()?;
    Some(temen_interp::NamedCapGrant {
        grant: HostProcGrant::new(ProcHandler::Sync(vm_fs_handler(&fs)), fs.cap_state())
            .forkable(vm_fs_fork(&fs)),
        process: None,
    })
}

/// #1718 — the `vm_fs` seam's **fork factory** over `fs`: a §14 child the capability is re-granted
/// to, or a `fork()` twin, gets a handler over the **same** store — the shared-store posture
/// [`mem_fs_shared_factory`] gives a phase and the children it spawns. What [`grant_vm_fs`] grants
/// the handle with, and what a thaw's registrar hands back beside [`vm_fs_handler`], so a thawed
/// `vm_fs` is exactly as re-grantable as a fresh one.
pub fn vm_fs_fork(fs: &MemFsHandle) -> temen_interp::HostProcFork {
    let fs = fs.clone();
    Arc::new(move |_pid| {
        Some(temen_interp::ForkedProc::shared(
            ProcHandler::Sync(vm_fs_handler(&fs)),
            fs.cap_state(),
        ))
    })
}

/// The `vm_fs` seam's handler over `fs`: the fs op in `args[0]`, its arguments after. What
/// [`grant_vm_fs`] grants, and what a thaw's registrar hands back for a `vm_fs` the artifact names
/// (over [`MemFsHandle::from_state`] of the state it carries).
pub fn vm_fs_handler(fs: &MemFsHandle) -> HostProc {
    let mut inner = fs.handler();
    Box::new(
        move |_slot_op: u32,
              args: &[i64],
              out: &mut [i64],
              mem: Option<&mut dyn GuestMem>,
              minter: Option<&mut dyn temen_interp::RegionMinter>| {
            let (op, rest) = args
                .split_first()
                .map(|(o, r)| (*o as u32, r))
                .unwrap_or((0, &[][..]));
            inner(op, rest, out, mem, minter)
        },
    )
}

struct MemFsCapHandler {
    st: Arc<Mutex<MemFsState>>,
    op_in_arg0: bool,
}

impl CapHandler for MemFsCapHandler {
    fn call(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        mem: Option<&dyn KernelGuestMem>,
    ) -> CapOutcome {
        let (actual_op, actual_args) = if self.op_in_arg0 {
            args.split_first()
                .map(|(o, r)| (*o as u32, r))
                .unwrap_or((0, &[][..]))
        } else {
            (op, args)
        };
        let r = self
            .st
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .handle_kernel(actual_op, actual_args, mem);
        CapOutcome::Ready(vec![r])
    }

    fn reexec_on_replay(&self, _handle: i32, _type_id: u32, _op: u32) -> bool {
        true
    }
}

/// Native `temen-runtime` [`CapHandler`] for the `vm_fs` seam (op in `args[0]`, arguments after).
pub fn vm_fs_cap_handler(fs: &MemFsHandle) -> Arc<dyn CapHandler> {
    Arc::new(MemFsCapHandler {
        st: fs.0.clone(),
        op_in_arg0: true,
    })
}

/// A filesystem seed: `(files as (relative-path, bytes), directory relative-paths)`. The material both
/// [`mem_fs_seeded`] mounts and [`encode_image`] serializes.
pub type FsSeed = (Vec<(String, Vec<u8>)>, Vec<String>);

/// Walk a host directory into a [`FsSeed`] — every regular file's `(relative-path, bytes)` plus every
/// directory's relative path (so empty ones survive). Symlinks are followed. The raw material for both
/// [`mem_fs_from_host_dir`] and [`encode_image`] (build a shippable data image once).
pub fn read_host_dir(root: &Path) -> std::io::Result<FsSeed> {
    let mut files: Vec<(String, Vec<u8>)> = Vec::new();
    let mut dirs: Vec<String> = Vec::new();
    fn walk(
        base: &Path,
        cur: &Path,
        files: &mut Vec<(String, Vec<u8>)>,
        dirs: &mut Vec<String>,
    ) -> std::io::Result<()> {
        for entry in std::fs::read_dir(cur)? {
            let path = entry?.path();
            let rel = path
                .strip_prefix(base)
                .unwrap_or(&path)
                .to_string_lossy()
                .into_owned();
            // `is_dir`/`is_file` follow symlinks, so a symlinked file/dir is captured as its target.
            if path.is_dir() {
                dirs.push(rel);
                walk(base, &path, files, dirs)?;
            } else if path.is_file() {
                files.push((rel, std::fs::read(&path)?));
            }
        }
        Ok(())
    }
    walk(root, root, &mut files, &mut dirs)?;
    Ok((files, dirs))
}

use temen_encode::wire;

/// The fs-image payload format version — the TEMEN header's `version` for `kind = fs-image`.
const IMAGE_VERSION: u16 = 1;

/// Serialize a `(files, dirs)` seed into a **self-contained data image** — a flat, portable byte blob a
/// demo ships and mounts with [`mem_fs_from_archive`] (no host filesystem needed, e.g. in the browser).
/// Format (all little-endian): the TEMEN wire header (`kind` = fs-image, `version` = 1; `WIRE.md`);
/// `u32` dir count, then each dir `u32 len + path`; `u32`
/// file count, then each file `u32 path-len + path + u64 data-len + data`. Paths are stored verbatim
/// (normalization happens at mount time, as for any seed).
pub fn encode_image(files: &[(String, Vec<u8>)], dirs: &[String]) -> Vec<u8> {
    let mut out = Vec::new();
    wire::write_header(&mut out, wire::KIND_FS_IMAGE, IMAGE_VERSION, 0);
    out.extend_from_slice(&(dirs.len() as u32).to_le_bytes());
    for d in dirs {
        out.extend_from_slice(&(d.len() as u32).to_le_bytes());
        out.extend_from_slice(d.as_bytes());
    }
    out.extend_from_slice(&(files.len() as u32).to_le_bytes());
    for (p, data) in files {
        out.extend_from_slice(&(p.len() as u32).to_le_bytes());
        out.extend_from_slice(p.as_bytes());
        out.extend_from_slice(&(data.len() as u64).to_le_bytes());
        out.extend_from_slice(data);
    }
    out
}

/// Parse a [`encode_image`] blob back into a [`FsSeed`]. `Err` on a bad magic or a truncated/oversized
/// field (fail-closed — a corrupt image never yields a partial mount).
pub fn decode_image(bytes: &[u8]) -> Result<FsSeed, String> {
    // The unified TEMEN wire header (WIRE.md): magic, then this format's own kind/version/flags,
    // each fail-closed before a single field is read.
    let (hdr, payload) = wire::read_header(bytes).map_err(|e| match e {
        wire::HeaderError::Truncated => "image: truncated".to_string(),
        wire::HeaderError::BadMagic => "image: bad magic".to_string(),
    })?;
    if hdr.kind != wire::KIND_FS_IMAGE {
        return Err("image: not an fs-image".into());
    }
    if hdr.version != IMAGE_VERSION {
        return Err(format!("image: unsupported version {}", hdr.version));
    }
    if hdr.flags != 0 {
        return Err("image: reserved flags set".into());
    }
    let bytes = payload;
    let mut p = 0usize;
    let take = |p: &mut usize, n: usize| -> Result<&[u8], String> {
        let end = p.checked_add(n).ok_or("image: length overflow")?;
        let s = bytes.get(*p..end).ok_or("image: truncated")?;
        *p = end;
        Ok(s)
    };
    let u32at = |p: &mut usize| -> Result<usize, String> {
        Ok(u32::from_le_bytes(take(p, 4)?.try_into().unwrap()) as usize)
    };
    let u64at = |p: &mut usize| -> Result<usize, String> {
        let v = u64::from_le_bytes(take(p, 8)?.try_into().unwrap());
        usize::try_from(v).map_err(|_| "image: entry too large".to_string())
    };
    let n_dirs = u32at(&mut p)?;
    let mut dirs = Vec::with_capacity(n_dirs);
    for _ in 0..n_dirs {
        let len = u32at(&mut p)?;
        let s = std::str::from_utf8(take(&mut p, len)?).map_err(|_| "image: non-UTF-8 dir")?;
        dirs.push(s.to_string());
    }
    let n_files = u32at(&mut p)?;
    let mut files = Vec::with_capacity(n_files);
    for _ in 0..n_files {
        let len = u32at(&mut p)?;
        let s = std::str::from_utf8(take(&mut p, len)?).map_err(|_| "image: non-UTF-8 path")?;
        let dlen = u64at(&mut p)?;
        files.push((s.to_string(), take(&mut p, dlen)?.to_vec()));
    }
    Ok((files, dirs))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat `GuestMem` over a `Vec<u8>` — enough to drive the fs ops (they only read paths / read
    /// write-payloads / write read-results within `[0, len)`).
    struct VecMem(Vec<u8>);
    impl GuestMem for VecMem {
        fn read_bytes(&self, ptr: u64, len: u64) -> Option<Vec<u8>> {
            let end = (ptr as usize).checked_add(len as usize)?;
            self.0.get(ptr as usize..end).map(<[u8]>::to_vec)
        }
        fn write_bytes(&mut self, ptr: u64, data: &[u8]) -> Option<()> {
            let end = (ptr as usize).checked_add(data.len())?;
            self.0.get_mut(ptr as usize..end)?.copy_from_slice(data);
            Some(())
        }
    }

    /// #1491 — a captured store comes back **whole**: run one op sequence against the original and
    /// against a store rebuilt from its capture, and every answer, every byte read and the final
    /// capture agree. The sequence leans on what an image-only snapshot would lose: a cursor mid-file,
    /// two descriptors sharing one file, a removed file still held open, a half-read `opendir`.
    #[test]
    fn a_captured_store_restores_its_descriptors_and_their_sharing() {
        let call = |fs: &mut HostProc, op: u32, args: &[i64], mem: &mut VecMem| -> i64 {
            {
                let mut out = [0];
                fs(op, args, &mut out, Some(mem), None).expect("host fn");
                out[0]
            }
        };
        let a = MemFsHandle::seeded(&[("keep".into(), b"k".to_vec())], &["empty".into()]);
        let mut fs = a.handler();
        // Paths "a" at 0, "b" at 1 and "." at 2; payload "hello" at 16; reads land at 32.
        let mut mem = VecMem(vec![0u8; 64]);
        mem.0[..3].copy_from_slice(b"ab.");
        mem.0[16..21].copy_from_slice(b"hello");
        let rw = call(
            &mut fs,
            FS_OPEN,
            &[0, 1, O_CREATE | O_READ | O_WRITE],
            &mut mem,
        );
        assert_eq!(call(&mut fs, FS_WRITE, &[rw, 16, 5], &mut mem), 5);
        assert_eq!(call(&mut fs, FS_SEEK, &[rw, 0, 1], &mut mem), 1);
        let ro = call(&mut fs, FS_OPEN, &[0, 1, O_READ], &mut mem);
        let wb = call(&mut fs, FS_OPEN, &[1, 1, O_CREATE | O_WRITE], &mut mem);
        assert_eq!(call(&mut fs, FS_REMOVE, &[1, 1], &mut mem), 0);
        let dh = call(&mut fs, FS_OPENDIR, &[2, 1], &mut mem);
        assert!(call(&mut fs, FS_READDIR, &[dh, 40, 16], &mut mem) > 0);

        let bytes = a.capture_state();
        let b = MemFsHandle::from_state(&bytes).expect("a capture decodes");
        assert_eq!(
            b.capture_state(),
            bytes,
            "recapturing a restored store is byte-identical"
        );

        let after = |fs: &mut HostProc| {
            let mut mem = VecMem(vec![0u8; 64]);
            mem.0[16..17].copy_from_slice(b"!");
            let mut out = vec![
                call(fs, FS_READ, &[rw, 32, 8], &mut mem), // the cursor: "ello", not "hello"
                call(fs, FS_WRITE, &[rw, 16, 1], &mut mem), // at the end: "hello!"
                call(fs, FS_READ, &[ro, 48, 8], &mut mem), // the sharing: sees the "!"
                call(fs, FS_WRITE, &[wb, 16, 1], &mut mem), // the removed file is still writable
                call(fs, FS_READDIR, &[dh, 40, 16], &mut mem), // the rest of the listing
                call(fs, FS_READDIR, &[dh, 40, 16], &mut mem),
            ];
            out.extend(mem.0.iter().map(|&x| x as i64));
            out
        };
        let (mut fa, mut fb) = (a.handler(), b.handler());
        let want = after(&mut fa);
        assert_eq!(
            &want[..3],
            &[4, 1, 6],
            "cursor at 1, then append, then the sharer reads all six"
        );
        assert_eq!(
            after(&mut fb),
            want,
            "the restored store answers exactly as the original"
        );
        assert_eq!(
            b.capture_state(),
            a.capture_state(),
            "and ends in the same state"
        );
    }

    /// Closing a file's descriptor copies its shared mappings back: the file holds what the program
    /// wrote through the mapping, with no `munmap` or `msync`. The mapping stays live, so a write after
    /// the close still reaches the file at `munmap`.
    #[test]
    fn closing_a_file_copies_its_shared_mappings_back() {
        let call = |fs: &mut HostProc, op: u32, args: &[i64], mem: &mut VecMem| -> i64 {
            {
                let mut out = [0];
                fs(op, args, &mut out, Some(mem), None).expect("host fn");
                out[0]
            }
        };
        let store = MemFsHandle::seeded(&[("f".into(), b"AAAA".to_vec())], &[]);
        let mut fs = store.handler();
        // Path "f" at 0; the mapping at 16.
        let mut mem = VecMem(vec![0u8; 32]);
        mem.0[0] = b'f';
        let fd = call(&mut fs, FS_OPEN, &[0, 1, O_READ | O_WRITE], &mut mem);
        assert_eq!(call(&mut fs, FS_MMAP, &[fd, 0, 4, 16], &mut mem), 0);
        assert_eq!(&mem.0[16..20], b"AAAA", "the file is copied in");
        mem.0[16..20].copy_from_slice(b"WXYZ");
        let file = |store: &MemFsHandle| store.seed().0[0].1.clone();
        assert_eq!(file(&store), b"AAAA", "not copied back before the close");
        assert_eq!(call(&mut fs, FS_CLOSE, &[fd], &mut mem), 0);
        assert_eq!(file(&store), b"WXYZ", "copied back by the close");
        mem.0[16] = b'!';
        assert_eq!(call(&mut fs, FS_MUNMAP, &[16], &mut mem), 0);
        assert_eq!(file(&store), b"!XYZ", "and again by the munmap");
    }

    /// #2306 — a store bound to a host whose `channel` ceiling is `ceiling`, its handler, and the host.
    fn bound(ceiling: i64) -> (MemFsHandle, HostProc, temen_interp::Host) {
        let mut host = temen_interp::Host::new();
        host.set_grant(-1, ceiling, -1, -1);
        let store = MemFsHandle::new(false);
        store.bind(&host.own_node());
        (store.clone(), store.handler(), host)
    }

    /// #2306, #2335 — growth the payer has no room for is `-ENOSPC`, whichever op asks for it, and
    /// the store is left as it was: a far seek and a one-byte write used to allocate the whole gap
    /// and abort the host. What the file and its entries hold is handed back as they go.
    #[test]
    fn growth_past_the_payers_ceiling_is_refused_with_enospc() {
        let (_store, mut fs, host) = bound(1 << 20);
        let mut mem = VecMem(vec![0u8; 8192]);
        mem.0[0] = b'f';
        let mut call = |op: u32, args: &[i64]| {
            let mut out = [0];
            fs(op, args, &mut out, Some(&mut mem), None).expect("op");
            out[0]
        };
        let fd = call(FS_OPEN, &[0, 1, O_READ | O_WRITE | O_CREATE]);
        assert!(fd >= 0);
        assert_eq!(
            host.channel_used(),
            (2 * ENTRY + 1) as i64,
            "its name and descriptor"
        );
        assert_eq!(call(FS_SEEK, &[fd, 0, 1 << 40]), 1 << 40);
        assert_eq!(call(FS_WRITE, &[fd, 0, 1]), ENOSPC, "a far write");
        assert_eq!(call(FS_TRUNCATE, &[fd, 1 << 62]), ENOSPC, "a far truncate");
        assert_eq!(call(FS_TRUNCATE, &[fd, 4096]), 0, "one that fits");
        assert_eq!(
            call(FS_MMAP, &[fd, 1 << 40, 4096, 4096]),
            0,
            "a mapping past the end"
        );
        assert_eq!(
            call(FS_MSYNC, &[4096, 4096]),
            ENOSPC,
            "cannot grow the file to it"
        );
        assert_eq!(call(FS_MUNMAP, &[4096]), ENOSPC, "nor can its last flush");
        assert_eq!(
            host.channel_used(),
            (2 * ENTRY + 1 + 4096) as i64,
            "the file is as it was"
        );
        assert_eq!(call(FS_CLOSE, &[fd]), 0);
        assert_eq!(call(FS_REMOVE, &[0, 1]), 0);
        assert_eq!(host.channel_used(), 0, "and gone, it holds nothing");
    }

    /// #2306 — every name, descriptor, listing and mapping is an entry the payer pays for, so their
    /// number is bounded too, and the store keeps what it charges equal to what it holds.
    #[test]
    fn the_stores_tables_are_charged_as_they_change() {
        let (store, mut fs, host) = bound(64 * ENTRY as i64);
        let mut mem = VecMem(vec![0u8; 4096]);
        mem.0[..6].copy_from_slice(b"d/f000");
        let mut call = |op: u32, args: &[i64], mem: &mut VecMem| {
            let r = {
                let mut out = [0];
                fs(op, args, &mut out, Some(mem), None).expect("op");
                out[0]
            };
            let st = store.0.lock().unwrap();
            assert_eq!(
                st.tables.bytes(),
                st.tables_cost(),
                "charged as held after op {op}"
            );
            r
        };
        assert_eq!(call(FS_MKDIR, &[0, 1], &mut mem), 0);
        let mut made = 0;
        loop {
            mem.0[3..6].copy_from_slice(format!("{made:03}").as_bytes());
            match call(FS_OPEN, &[0, 6, O_WRITE | O_CREATE], &mut mem) {
                fd if fd >= 0 => assert_eq!(call(FS_CLOSE, &[fd], &mut mem), 0),
                e => {
                    assert_eq!(e, ENOSPC, "the store's entries run out of room");
                    break;
                }
            }
            made += 1;
        }
        assert!(made > 10, "{made} files fit");
        assert_eq!(
            call(FS_OPENDIR, &[0, 1], &mut mem),
            ENOSPC,
            "so does a listing of them"
        );
        for i in 2..made {
            mem.0[3..6].copy_from_slice(format!("{i:03}").as_bytes());
            assert_eq!(call(FS_REMOVE, &[0, 6], &mut mem), 0);
        }
        let dh = call(FS_OPENDIR, &[0, 1], &mut mem);
        assert!(dh >= 0, "until enough of them are gone: {dh}");
        assert!(call(FS_READDIR, &[dh, 100, 64], &mut mem) > 0);
        assert_eq!(call(FS_CLOSEDIR, &[dh], &mut mem), 0);
        mem.0[..14].copy_from_slice(b"d/f000d/longer");
        assert_eq!(call(FS_RENAME, &[0, 6, 6, 8], &mut mem), 0);
        mem.0[..14].copy_from_slice(b"d/longerd/f001");
        assert_eq!(
            call(FS_RENAME, &[0, 8, 8, 6], &mut mem),
            0,
            "over another file"
        );
        let used = host.channel_used();
        drop(store);
        drop(fs);
        assert!(used > 0);
        assert_eq!(
            host.channel_used(),
            0,
            "the store gone, its payer holds nothing"
        );
    }

    /// #2306 — a store is paid for by the domain it is first bound to: everything it holds then, past
    /// any ceiling, and what it grows by after. A restore in place keeps its payer.
    #[test]
    fn a_seeded_store_is_its_first_grantees_to_pay_for() {
        let store = MemFsHandle::seeded(&[("f".into(), vec![1; 1000])], &["d".into()]);
        let host = temen_interp::Host::new();
        store.bind(&host.own_node());
        let held = (1000 + 2 * ENTRY + 2) as i64;
        assert_eq!(
            host.channel_used(),
            held,
            "the seed's bytes and its two names"
        );
        let other = temen_interp::Host::new();
        store.bind(&other.own_node());
        assert_eq!((host.channel_used(), other.channel_used()), (held, 0));
        let state = store.capture_state();
        store.restore_state(&state).expect("restore");
        assert_eq!(
            host.channel_used(),
            held,
            "rebuilt, the same payer holds the same"
        );
        drop(store);
        assert_eq!(host.channel_used(), 0);
    }

    /// A capture is all or nothing: bytes this version cannot fully read refuse the whole store.
    #[test]
    fn a_damaged_capture_refuses_rather_than_restoring_part_of_a_store() {
        let bytes = MemFsHandle::seeded(&[("f".into(), b"data".to_vec())], &[]).capture_state();
        assert!(MemFsHandle::from_state(&bytes).is_ok());
        assert!(
            MemFsHandle::from_state(&bytes[..bytes.len() - 1]).is_err(),
            "truncated"
        );
        let mut extra = bytes.clone();
        extra.push(0);
        assert!(MemFsHandle::from_state(&extra).is_err(), "trailing bytes");
        let mut version = bytes.clone();
        version[0] = STATE_VERSION + 1;
        assert!(
            MemFsHandle::from_state(&version).is_err(),
            "another version"
        );
        // The file's buffer id sits after the version, the file count and the path ("f").
        let mut dangling = bytes;
        dangling[1 + 4 + 4 + 1] = 7;
        assert!(
            MemFsHandle::from_state(&dangling).is_err(),
            "a buffer id past the table"
        );

        // A live store keeps its contents when handed bad bytes.
        let live = MemFsHandle::seeded(&[("f".into(), b"data".to_vec())], &[]);
        let before = live.capture_state();
        assert!(live.restore_state(&[0xff]).is_err());
        assert_eq!(live.capture_state(), before);
    }

    /// `mem_fs_seeded_shared` snapshots the **live** store — writes and removes made through the granted
    /// `HostProc` after the mount show up in `MemFsHandle::image`, and the image round-trips through
    /// `decode_image` back to a mountable seed. This is the persistence hinge: a Postgres session's data
    /// dir, mutated by DDL/DML, must serialize back out exactly.
    #[test]
    fn shared_handle_snapshots_live_writes() {
        // Seed: one existing file + one empty dir (the shapes an initdb tree has).
        let seed_files = vec![("base/1".to_string(), b"seed".to_vec())];
        let seed_dirs = vec!["pg_wal".to_string()];
        let (mut fs, handle) = mem_fs_seeded_shared(seed_files, seed_dirs);

        // The seed is visible immediately, before any op.
        let (f0, d0) = handle.seed();
        assert_eq!(f0, vec![("base/1".to_string(), b"seed".to_vec())]);
        assert_eq!(d0, vec!["pg_wal".to_string()]);

        // Lay out guest memory: path "base/2" at 0, payload "hello" at 16.
        let mut mem = VecMem(vec![0u8; 32]);
        mem.0[..6].copy_from_slice(b"base/2");
        mem.0[16..21].copy_from_slice(b"hello");
        let call = |fs: &mut HostProc, op: u32, args: &[i64], mem: &mut VecMem| -> i64 {
            {
                let mut out = [0];
                fs(op, args, &mut out, Some(mem), None).expect("host fn");
                out[0]
            }
        };

        // Create + write a new file through the granted handler (O_CREATE|O_WRITE).
        let fd = call(&mut fs, FS_OPEN, &[0, 6, O_CREATE | O_WRITE], &mut mem);
        assert!(fd >= 3, "fd = {fd}");
        assert_eq!(call(&mut fs, FS_WRITE, &[fd, 16, 5], &mut mem), 5);
        assert_eq!(call(&mut fs, FS_CLOSE, &[fd], &mut mem), 0);

        // Remove the seeded file (path "base/1" reuses the same 6-byte slot layout).
        mem.0[..6].copy_from_slice(b"base/1");
        assert_eq!(call(&mut fs, FS_REMOVE, &[0, 6], &mut mem), 0);

        // Snapshot → the write is captured and the removal propagated.
        let image = handle.image();
        let (files, dirs) = decode_image(&image).expect("round-trips");
        assert_eq!(files, vec![("base/2".to_string(), b"hello".to_vec())]);
        assert_eq!(dirs, vec!["pg_wal".to_string()]);

        // Re-mounting the image reproduces the same live state (the persistence loop closes).
        let (_fs2, handle2) = mem_fs_seeded_shared(files, dirs);
        assert_eq!(handle2.seed(), handle.seed());

        // Snapshotting an unchanged store is byte-identical (deterministic, sorted output).
        assert_eq!(handle.image(), handle.image());
    }

    /// The cross-domain file hand-off (NIM.md §3c, W4): two **independent** grants from one
    /// `mem_fs_shared_factory` — as two pipeline phases would each receive — see each other's writes.
    /// Phase A creates and writes "x"; phase B, a separate `HostProc`, opens and reads it back. Had
    /// the grants owned isolated stores (a fresh `MemFsHandle::seeded` per grant), B's read-only open
    /// would miss and this would fail — so the read-back witnesses one shared store across the two.
    #[test]
    fn two_grants_from_the_factory_share_one_store() {
        let (factory, _handle) = mem_fs_shared_factory(vec![], vec![]);
        let mut phase_a: HostProc = factory().0;
        let mut phase_b: HostProc = factory().0;
        let call = |fs: &mut HostProc, op: u32, args: &[i64], mem: &mut VecMem| -> i64 {
            {
                let mut out = [0];
                fs(op, args, &mut out, Some(mem), None).expect("host fn");
                out[0]
            }
        };

        // Phase A: create "x" (O_CREATE|O_WRITE) and write "hi".
        let mut mem_a = VecMem(vec![0u8; 32]);
        mem_a.0[..1].copy_from_slice(b"x");
        mem_a.0[16..18].copy_from_slice(b"hi");
        let fda = call(
            &mut phase_a,
            FS_OPEN,
            &[0, 1, O_CREATE | O_WRITE],
            &mut mem_a,
        );
        assert!(fda >= 3, "phase A open: fd = {fda}");
        assert_eq!(call(&mut phase_a, FS_WRITE, &[fda, 16, 2], &mut mem_a), 2);
        assert_eq!(call(&mut phase_a, FS_CLOSE, &[fda], &mut mem_a), 0);

        // Phase B (a separate grant): open "x" **read-only** (O_READ, no O_CREATE) and read it back.
        let mut mem_b = VecMem(vec![0u8; 32]);
        mem_b.0[..1].copy_from_slice(b"x");
        let fdb = call(&mut phase_b, FS_OPEN, &[0, 1, O_READ], &mut mem_b);
        assert!(fdb >= 3, "phase B open of A's file: fd = {fdb}");
        let n = call(&mut phase_b, FS_READ, &[fdb, 16, 8], &mut mem_b);
        assert_eq!(n, 2, "phase B read the 2 bytes A wrote");
        assert_eq!(
            &mem_b.0[16..18],
            b"hi",
            "phase B sees phase A's write across the domain boundary"
        );
    }
}
