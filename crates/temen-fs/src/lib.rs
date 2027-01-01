//! **In-memory `fs` capability backend + the shared fs-cap wire protocol.**
//!
//! This crate holds the wasm-safe half of the filesystem capability (`crates/temen-run/src/fs.rs`
//! §7): the Universal B grouped interface shape ([`FS_IFACE_DESC`] / [`fs_iface_ops`]), the
//! region-backed op-code/`stat`-layout/path-vetting protocol both backends speak, and the
//! deterministic **in-memory** backend (`MemFsHandle`) plus its shippable **data-image** format.
//! It depends only on `temen-ir`/`temen-kernel`/`temen-runtime`, so it builds for **wasm** — the
//! browser cdylib mounts a data-image `mem_fs` with no real filesystem. `temen-run` keeps the
//! real-filesystem `host_fs` backend (which pulls in the native-only OS/mmap machinery) and wraps
//! these handlers in its `HostCap`; it re-exports this crate's protocol + `mem_fs*` so
//! `temen_run::fs::*` is one surface.
//!
//! ## Universal B protocol (`#3568` / `#2962`)
//!
//! `fs` is a **grouped interface** bound by op name (`open`, `read`, `write`, `seek`, `close`,
//! `remove`, `rename`, `truncate`, `sync`, `crash_arm`, `map_region`, `stat`, `mkdir`, `rmdir`,
//! `opendir`, `readdir`, `closedir`, `replace`, `readdir_stat`). Bulk payloads (paths, read/write
//! buffers, `StatBuf`, directory entries) ride a companion `SharedRegion` granted alongside the
//! interface under **`<slot>.msg`** (e.g. `"fs.msg"`, default size [`FS_MSG_REGION_SIZE`]). Every
//! op takes offsets into that message region instead of guest window pointers (`GuestMem` is never
//! touched), so a guest client speaks the exact same ABI whether `<slot>` is served by `mem_fs`,
//! `host_fs`, `host_fs_mmap`, or a guest VFS domain. Every path input is copied out of the region
//! **once** before validation so concurrent caller writes cannot cause TOCTOU bugs.
//!
//! A store is a [`MemFsHandle`]: it mints native [`CapHandler`]s over one shared store and
//! captures/restores its own full state (`capture_state` / `restore_state`, `#1491`).

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::path::{Component, Path};
use std::sync::{Arc, Mutex};
use temen_ir::errno::*;
use temen_ir::{FuncType, ValType};
use temen_kernel::{
    CapOutcome, CapPool, ContextId, DomainId, GuestMem, HostBuffer, HostCharge, SharedBacking,
    TABLE_ENTRY,
};
use temen_runtime::CapHandler;

/// Default byte length of the companion `<slot>.msg` `SharedRegion` minted for a host `fs` grant
/// (64 KiB: page-aligned across 4 KiB, 16 KiB, and 64 KiB host page sizes). Wirers may override
/// this per grant via `HostCap::with_msg_size`.
pub const FS_MSG_REGION_SIZE: u64 = 64 * 1024;

/// Copy `[off, off + len)` out of `region` **once** (`#3568` copy-once rule). Negative `off`/`len`
/// is `-EINVAL`; out-of-bounds or backing read fault is `-EFAULT`.
pub fn read_region_slice(region: &dyn SharedBacking, off: i64, len: i64) -> Result<Vec<u8>, i64> {
    if off < 0 || len < 0 {
        return Err(EINVAL);
    }
    let off_u = off as u64;
    let len_u = len as u64;
    let rlen = region.len();
    if off_u.checked_add(len_u).is_none_or(|end| end > rlen) {
        return Err(EFAULT);
    }
    if len_u == 0 {
        return Ok(Vec::new());
    }
    let len_usize = usize::try_from(len_u).map_err(|_| EFAULT)?;
    let mut buf = vec![0u8; len_usize];
    if !region.try_read_into(off_u, &mut buf) {
        return Err(EFAULT);
    }
    Ok(buf)
}

/// Copy `[off, off + dst.len())` out of `region` into `dst` **once** (`#3568` copy-once rule).
/// Negative `off` is `-EINVAL`; out-of-bounds or backing read fault is `-EFAULT`.
pub fn read_region_into(region: &dyn SharedBacking, off: i64, dst: &mut [u8]) -> Result<(), i64> {
    if off < 0 {
        return Err(EINVAL);
    }
    let off_u = off as u64;
    let len_u = dst.len() as u64;
    if off_u
        .checked_add(len_u)
        .is_none_or(|end| end > region.len())
    {
        return Err(EFAULT);
    }
    if dst.is_empty() {
        return Ok(());
    }
    if !region.try_read_into(off_u, dst) {
        return Err(EFAULT);
    }
    Ok(())
}

/// Write `bytes` into `region` starting at `off`. Negative `off` is `-EINVAL`; out-of-bounds or
/// backing write fault is `-EFAULT`.
pub fn write_region_slice(region: &dyn SharedBacking, off: i64, bytes: &[u8]) -> Result<(), i64> {
    if off < 0 {
        return Err(EINVAL);
    }
    let off_u = off as u64;
    let len_u = bytes.len() as u64;
    let rlen = region.len();
    if off_u.checked_add(len_u).is_none_or(|end| end > rlen) {
        return Err(EFAULT);
    }
    if bytes.is_empty() {
        return Ok(());
    }
    if !region.try_write_from(off_u, bytes) {
        return Err(EFAULT);
    }
    Ok(())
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
/// `crash_arm(n)` — **test-only** crash injection (§4d of `MMAP_CAPABILITY.md`). Present ONLY on the
/// `*_crashy` backend variants; the default [`mem_fs`]/[`host_fs`] leave the controller absent so this
/// op is an unknown op (`-EINVAL`) on a shipping grant. Arms a simulated power loss: after `n` further
/// durability barriers (`sync`/`replace`) have completed, the *next* barrier "crashes" — from then on
/// every write to the backing store is silently dropped (the un-synced page cache is lost, as on real
/// power loss) while **reads keep working** (a dead process's file is still readable on reopen). `n < 0`
/// disarms. Lets a test sweep the crash point across every sync boundary and prove the store recovers
/// to its last *committed* state at each one.
pub const FS_CRASH_ARM: u32 = 9;
/// `map_region(fd, file_offset, len)` — the **zero-copy** file-mmap path (§4b of `MMAP_CAPABILITY.md`).
/// Mint a file-backed `SharedRegion` over `[file_offset, file_offset+len)` of the open file `fd` and
/// return its **handle** (a `SharedRegion` cap the guest maps into its window with `SharedRegion.map`),
/// so guest loads/stores hit the real file's pages with no copy-in and no per-access host call. Present
/// ONLY on the `host_fs_mmap` variant (which is granted with region-minting authority); returns
/// `-EINVAL` on `mem_fs`/`host_fs` (no minter, or no real fd). v1 requires `file_offset == 0`.
pub const FS_MAP_REGION: u32 = 10;
/// `stat(path_off, path_len, statbuf_off, statbuf_cap)` — fill a fixed [`StatBuf`] (72 bytes,
/// little-endian) for `path` with **lstat** semantics (symlinks are not followed). `statbuf_cap`
/// must be ≥ [`STATBUF_LEN`]. Returns `0` / `-errno`.
pub const FS_STAT: u32 = 11;
/// `mkdir(path_off, path_len)` — create a directory. `-EEXIST` if it already exists. (The `mode`
/// argument a guest `mkdir(2)` would pass is ignored: the granted root's umask governs.)
pub const FS_MKDIR: u32 = 12;
/// `rmdir(path_off, path_len)` — remove an empty directory (`-ENOTEMPTY` otherwise).
pub const FS_RMDIR: u32 = 13;
/// `opendir(path_off, path_len, flags)` — open a directory for iteration; returns a **dir handle**
/// (a small non-negative integer, a separate namespace from file `fd`s) or `-errno`. The directory's
/// immediate entries are snapshotted at this call, so a concurrent create/remove does not perturb the
/// walk (matches a typical libc `readdir` buffering the getdents stream).
pub const FS_OPENDIR: u32 = 14;
/// `readdir(dh, name_off, name_cap)` — write the next entry's name (no trailing NUL) into
/// `<slot>.msg` and return its byte length; `0` when the directory is exhausted; `-errno` on a bad
/// handle or `-EINVAL` if `name_cap` is too small for the next name. `.` and `..` are **not**
/// yielded (the guest libc synthesizes them if it wants them), matching what Postgres's `ReadDir`
/// filters anyway.
pub const FS_READDIR: u32 = 15;
/// `closedir(dh)` — drop a dir handle opened by [`FS_OPENDIR`].
pub const FS_CLOSEDIR: u32 = 16;
/// `replace(path_off, path_len, data_off, data_len)` — make the file at `path` hold exactly
/// `<slot>.msg[data_off..data_off+data_len]`, atomically and durably, keeping the host's protection
/// of it (#2510). A reader sees the old bytes or the new, never part of either, and a crash leaves
/// one or the other. Once it returns `0`, the bytes and the name are both synced. Nothing is left
/// pending between calls.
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
pub const FS_REPLACE: u32 = 17;
/// `FS_OPENDIR` flag (in its 3rd argument): also snapshot each entry's 72-byte [`StatBuf`]
/// (lstat semantics) so the guest can read entries and metadata in batches with
/// [`FS_READDIR_STAT`] (#3303).
pub const OPENDIR_STAT: i64 = 1;
/// `readdir_stat(dh, buf_off, buf_cap)` — pack as many `(name, StatBuf)` records from a dir
/// handle opened with [`OPENDIR_STAT`] as fit into `<slot>.msg[buf_off..buf_off + buf_cap]`. Each
/// record is `[name_len: u32 LE][statbuf: [u8; STATBUF_LEN]][name: [u8; name_len]]`. Returns bytes
/// written, `0` when exhausted, `-EINVAL` if `dh` was opened without `OPENDIR_STAT` or if
/// `buf_cap` cannot hold the next entry (leaving the walk intact), `-EBADF` on a bad handle,
/// `-EFAULT` on an out-of-region buffer (#3303).
pub const FS_READDIR_STAT: u32 = 18;
/// The prefix of a [`FS_REPLACE`] temporary file's name.
pub const REPLACE_TEMP: &str = ".temen-replace-";

/// Interface descriptor for LLVM/C/Rust guests (`TEMEN_INTERFACE(fs, FS_IFACE_DESC)`).
pub const FS_IFACE_DESC: &str = "fs { \
    open: (i64, i64, i64) -> (i64); \
    read: (i64, i64, i64) -> (i64); \
    write: (i64, i64, i64) -> (i64); \
    seek: (i64, i64, i64) -> (i64); \
    close: (i64) -> (i64); \
    remove: (i64, i64) -> (i64); \
    rename: (i64, i64, i64, i64) -> (i64); \
    truncate: (i64, i64) -> (i64); \
    sync: (i64) -> (i64); \
    crash_arm: (i64) -> (i64); \
    map_region: (i64, i64, i64) -> (i64); \
    stat: (i64, i64, i64, i64) -> (i64); \
    mkdir: (i64, i64) -> (i64); \
    rmdir: (i64, i64) -> (i64); \
    opendir: (i64, i64, i64) -> (i64); \
    readdir: (i64, i64, i64) -> (i64); \
    closedir: (i64) -> (i64); \
    replace: (i64, i64, i64, i64) -> (i64); \
    readdir_stat: (i64, i64, i64) -> (i64) \
}";

/// Structural `(op_name, FuncType)` list for the `fs` grouped interface in canonical op-index
/// order (`FS_OPEN`..=`FS_READDIR_STAT`).
pub fn fs_iface_ops() -> Vec<(String, FuncType)> {
    let i1_1 = FuncType {
        params: vec![ValType::I64],
        results: vec![ValType::I64],
    };
    let i2_1 = FuncType {
        params: vec![ValType::I64, ValType::I64],
        results: vec![ValType::I64],
    };
    let i3_1 = FuncType {
        params: vec![ValType::I64, ValType::I64, ValType::I64],
        results: vec![ValType::I64],
    };
    let i4_1 = FuncType {
        params: vec![ValType::I64, ValType::I64, ValType::I64, ValType::I64],
        results: vec![ValType::I64],
    };
    vec![
        ("open".into(), i3_1.clone()),
        ("read".into(), i3_1.clone()),
        ("write".into(), i3_1.clone()),
        ("seek".into(), i3_1.clone()),
        ("close".into(), i1_1.clone()),
        ("remove".into(), i2_1.clone()),
        ("rename".into(), i4_1.clone()),
        ("truncate".into(), i2_1.clone()),
        ("sync".into(), i1_1.clone()),
        ("crash_arm".into(), i1_1.clone()),
        ("map_region".into(), i3_1.clone()),
        ("stat".into(), i4_1.clone()),
        ("mkdir".into(), i2_1.clone()),
        ("rmdir".into(), i2_1),
        ("opendir".into(), i3_1.clone()),
        ("readdir".into(), i3_1.clone()),
        ("closedir".into(), i1_1),
        ("replace".into(), i4_1),
        ("readdir_stat".into(), i3_1),
    ]
}

/// Pre-built `(op_names, op_types)` pair for [`temen_runtime::GrantKind::HostVtableWithMsg`].
pub fn fs_vtable() -> Arc<(Vec<String>, Vec<FuncType>)> {
    let ops = fs_iface_ops();
    let names = ops.iter().map(|(n, _)| n.clone()).collect();
    let types = ops.into_iter().map(|(_, t)| t).collect();
    Arc::new((names, types))
}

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

/// Read a guest path from `<slot>.msg[off..off+len]` as UTF-8, copying the bytes out **once**
/// before validating so concurrent caller mutations cannot cause TOCTOU escapes (`#3568`).
/// `-EFAULT` on an out-of-region range, `-EINVAL` on non-UTF-8 or an unreasonable length,
/// `-EACCES` on a path that could name anything outside the granted root (absolute, `..`, or empty)
/// — enforced by **both** backends so the protocol semantics are backend-independent (a
/// differential runs identically on `mem_fs` and `host_fs`).
pub fn read_path(region: &dyn SharedBacking, off: i64, len: i64) -> Result<String, i64> {
    if !(0..=4096).contains(&len) || off < 0 {
        return Err(EINVAL);
    }
    let bytes = read_region_slice(region, off, len)?;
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

/// #2306 — a file's bytes, shared by its name and every descriptor over it, charged to the store's
/// payer as the guest grows them.
type FileData = Arc<Mutex<HostBuffer>>;

/// #2306 — what one entry of a store's tables costs: each name, open descriptor, and `opendir`
/// snapshot entry a guest holds ([`MemFsState::tables`]).
const ENTRY: u64 = TABLE_ENTRY;

/// #2306 — what `names` cost the host as a table entry each ([`ENTRY`]).
fn names_cost(names: &[String]) -> u64 {
    names.iter().map(|n| ENTRY + n.len() as u64).sum()
}

/// Snapshot held for an open directory handle (`FS_OPENDIR`, #3303). Shared by `mem_fs` and
/// `host_fs` so budget accounting and batched packing stay identical across both backends.
pub enum OpenDir {
    /// Names only (`flags == 0`), stored in reverse sorted order so `pop()` yields ascending order.
    Names(Vec<String>),
    /// Names paired with 72-byte `StatBuf`s (`flags == OPENDIR_STAT`), stored in reverse sorted
    /// order so `pop()` yields ascending order.
    WithStat(Vec<(String, [u8; STATBUF_LEN])>),
}

impl OpenDir {
    /// Host table budget cost for the entries remaining in this snapshot (excluding the slot).
    pub fn entries_cost(&self) -> u64 {
        match self {
            OpenDir::Names(names) => names_cost(names),
            OpenDir::WithStat(entries) => entries
                .iter()
                .map(|(n, _)| ENTRY + n.len() as u64 + STATBUF_LEN as u64)
                .sum(),
        }
    }
}

/// Packs as many `(name, statbuf)` records from `entries` (popping from the back) as fit into
/// `cap` bytes of `region` at `off`, writing `[name_len: u32 LE][statbuf: 72 B][name bytes]`.
/// Caps the per-call host scratch buffer at [`COPY_CHUNK`] (#2306) and restores popped entries on
/// `EFAULT`. Returns `(bytes_written_or_neg_errno, table_bytes_freed)` (#3303).
pub fn pack_readdir_stat(
    entries: &mut Vec<(String, [u8; STATBUF_LEN])>,
    region: &dyn SharedBacking,
    off: i64,
    cap: i64,
) -> (i64, u64) {
    if off < 0 || cap < 0 {
        return (EINVAL, 0);
    }
    let Some((next_name, _)) = entries.last() else {
        return (0, 0);
    };
    let first_need = 4usize
        .saturating_add(STATBUF_LEN)
        .saturating_add(next_name.len());
    if (cap as usize) < first_need {
        return (EINVAL, 0);
    }
    let cap = (cap as usize).min(COPY_CHUNK);
    let mut out = Vec::with_capacity(cap.min(4096));
    let mut popped: Vec<(String, [u8; STATBUF_LEN])> = Vec::new();
    while let Some((name, _)) = entries.last() {
        let need = 4 + STATBUF_LEN + name.len();
        if out.len() + need > cap {
            break;
        }
        let (name, stat) = entries.pop().unwrap();
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(&stat);
        out.extend_from_slice(name.as_bytes());
        popped.push((name, stat));
    }
    if write_region_slice(region, off, &out).is_err() {
        for e in popped.into_iter().rev() {
            entries.push(e);
        }
        return (EFAULT, 0);
    }
    let freed: u64 = popped
        .iter()
        .map(|(n, _)| ENTRY + n.len() as u64 + STATBUF_LEN as u64)
        .sum();
    (out.len() as i64, freed)
}

/// The length of a copy between a file and `<slot>.msg` that is made a piece at a time, so a
/// range larger than this never costs the host more than one scratch chunk (#2306).
pub const COPY_CHUNK: usize = 64 << 10;

/// Backing storage for an open descriptor or mapping: either a mutable guest-owned overlay buffer
/// (charged to the payer and captured in [`MemFsHandle::capture_state`]) or an immutable
/// embedder-supplied base file (`#1719`, zero-copy `Arc<[u8]>`, excluded from capture bytes).
#[derive(Clone)]
enum MemFile {
    Overlay(FileData),
    Base { key: String, bytes: Arc<[u8]> },
}

impl MemFile {
    fn len(&self) -> usize {
        match self {
            MemFile::Overlay(d) => d.lock().unwrap_or_else(|e| e.into_inner()).len(),
            MemFile::Base { bytes, .. } => bytes.len(),
        }
    }

    fn with_bytes<R>(&self, f: impl FnOnce(&[u8]) -> R) -> R {
        match self {
            MemFile::Overlay(d) => {
                let guard = d.lock().unwrap_or_else(|e| e.into_inner());
                f(&guard)
            }
            MemFile::Base { bytes, .. } => f(bytes),
        }
    }

    fn as_overlay(&self) -> Option<&FileData> {
        match self {
            MemFile::Overlay(d) => Some(d),
            MemFile::Base { .. } => None,
        }
    }
}

/// One open file: a shared byte buffer (kept alive independently of the name table, so a `remove`
/// of an open file behaves POSIX-like — the data survives until the last close) + cursor + mode.
struct MemOpen {
    data: MemFile,
    pos: usize,
    readable: bool,
    writable: bool,
    append: bool,
}

/// Test-only crash-injection controller (the §4d "crash hook"), shared by both backends. Models a
/// power loss: [`FS_CRASH_ARM`] sets `countdown` to the number of durability barriers
/// (`sync`/`replace`) that may still complete; each barrier decrements it, and the one that finds
/// it at zero *trips* — sets `crashed`, and is itself dropped (the crash happened before it reached
/// the platter). Once `crashed`, every persisting op (`sync`/`write`/`truncate`/`replace`) silently
/// drops its effect, so the backing file is frozen at the last completed barrier; reads are
/// untouched. Present only on the `*_crashy` variants — a shipping grant has no controller at all.
#[derive(Default)]
pub struct CrashCtl {
    /// Barriers that may still complete before the crash trips; `None` = disarmed (never crash).
    pub countdown: Option<u64>,
    /// Once set, all persistence is frozen.
    pub crashed: bool,
}

impl CrashCtl {
    /// Call at each durability barrier (`sync`/`replace`). Returns `true` if this barrier's write
    /// must be **dropped** — either we have already crashed, or this very barrier trips the crash.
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

#[derive(Default)]
struct MemFsState {
    files: HashMap<String, FileData>,
    /// Immutable embedder-supplied base files (`#1719`), excluded from [`Self::encode`] capture
    /// bytes and re-attached by the embedder on restore.
    base_files: HashMap<String, Arc<[u8]>>,
    /// Base-file keys explicitly removed or renamed away by the guest.
    whiteouts: std::collections::BTreeSet<String>,
    /// Explicitly-`mkdir`'d directories (normalized keys). A path is *also* treated as a directory
    /// when it is a strict prefix of an existing file key, so `initdb`-style trees created purely by
    /// writing files still walk correctly; `dirs` records the empty ones a walk would otherwise miss.
    dirs: std::collections::BTreeSet<String>,
    open: Vec<Option<MemOpen>>,
    /// Snapshots taken by [`FS_OPENDIR`]: `opendirs[dh]` is the remaining child entries to yield.
    opendirs: Vec<Option<OpenDir>>,
    /// `Some` only on the `mem_fs_crashy` variant (test-only crash injection); `None` on `mem_fs`.
    crash: Option<CrashCtl>,
    /// #2306 — what the store's tables cost ([`Self::tables_cost`]), charged to the store's payer,
    /// who pays for its files' bytes too: the domain the store was first granted to
    /// ([`MemFsHandle::bind`]). Until then, nobody: a store an embedder holds for itself.
    tables: HostCharge,
    /// Reusable bounce buffer (capped at [`COPY_CHUNK`]) for `FS_WRITE` so repeated writes do not
    /// allocate and zero a fresh `Vec<u8>` on every call (`#3577`).
    io_scratch: Vec<u8>,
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
    fn has_base(&self, key: &str) -> bool {
        !self.whiteouts.contains(key) && self.base_files.contains_key(key)
    }

    fn file_exists(&self, key: &str) -> bool {
        self.files.contains_key(key) || self.has_base(key)
    }

    /// Is `key` (already normalized) a directory in this flat store?
    fn is_dir(&self, key: &str) -> bool {
        key.is_empty() || self.dirs.contains(key) || {
            let prefix = format!("{key}/");
            self.files.keys().any(|k| k.starts_with(&prefix))
                || self
                    .base_files
                    .keys()
                    .any(|k| !self.whiteouts.contains(k) && k.starts_with(&prefix))
                || self.dirs.iter().any(|d| d.starts_with(&prefix))
        }
    }
    /// 72-byte [`StatBuf`] for normalized `key`, or `None` if `key` does not exist.
    fn stat_of(&self, key: &str) -> Option<[u8; STATBUF_LEN]> {
        // A file name wins over a same-named implicit dir prefix (there can't be both).
        let (mode, size) = if let Some(data) = self.files.get(key) {
            let len = data.lock().unwrap_or_else(|e| e.into_inner()).len() as i64;
            (S_IFREG | 0o644, len)
        } else if let Some(bytes) = (!self.whiteouts.contains(key))
            .then(|| self.base_files.get(key))
            .flatten()
        {
            (S_IFREG | 0o444, bytes.len() as i64)
        } else if self.is_dir(key) {
            // Owner-only (0700), the natural mode for a hermetic in-memory store — and the mode
            // Postgres' `checkDataDir` demands of its data directory (0700 or 0750).
            (S_IFDIR | 0o700, 0)
        } else {
            return None;
        };
        // A stable synthetic identity: mtime 0, one link, a hash-free ino of 0.
        Some(stat_bytes(
            mode,
            1,
            size,
            0,
            0,
            0,
            0,
            0,
            0,
            4096,
            (size + 511) / 512,
        ))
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
        for k in self.base_files.keys() {
            if !self.whiteouts.contains(k) {
                if let Some(c) = child(k) {
                    set.insert(c);
                }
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
        for (k, bytes) in &self.base_files {
            if !self.files.contains_key(k) && !self.whiteouts.contains(k) {
                files.push((k.clone(), bytes.to_vec()));
            }
        }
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
    /// names, whiteouts, open descriptors, and `opendir` snapshots. [`Self::tables`] holds it,
    /// kept current as each op changes them.
    fn tables_cost(&self) -> u64 {
        let named = |k: &String| ENTRY + k.len() as u64;
        let open = self.open.iter().flatten().count();
        self.files.keys().map(named).sum::<u64>()
            + self.whiteouts.iter().map(named).sum::<u64>()
            + self.dirs.iter().map(named).sum::<u64>()
            + ENTRY * open as u64
            + self
                .opendirs
                .iter()
                .flatten()
                .map(|dir| ENTRY + dir.entries_cost())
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
    fn bind(&mut self, payer: &CapPool) {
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
    fn rebind(&mut self, payer: &CapPool) -> bool {
        self.bind_each(payer, HostCharge::rebind, HostBuffer::rebind)
    }

    /// #2428 — [`Self::rebind`] within every ceiling as well ([`HostBuffer::bind_within`]): for a
    /// copy a guest's own act makes, a fork twin's.
    fn bind_within(&mut self, payer: &CapPool) -> bool {
        self.bind_each(payer, HostCharge::bind_within, HostBuffer::bind_within)
    }

    /// Bind the store's table charge with `table` and each buffer with `data`: `false` at the first
    /// part refused.
    fn bind_each(
        &mut self,
        payer: &CapPool,
        table: fn(&mut HostCharge, &CapPool) -> bool,
        data: fn(&mut HostBuffer, &CapPool) -> bool,
    ) -> bool {
        table(&mut self.tables, payer)
            && self
                .buffers()
                .all(|d| data(&mut d.lock().unwrap_or_else(|e| e.into_inner()), payer))
    }

    /// Every mutable overlay buffer the store holds: its files' and its open descriptors'.
    /// Immutable embedder-supplied `base_files` are never billed to the guest.
    fn buffers(&self) -> impl Iterator<Item = &FileData> {
        let opens = self
            .open
            .iter()
            .flatten()
            .filter_map(|o| o.data.as_overlay());
        self.files.values().chain(opens)
    }
}

/// The [`MemFsHandle::capture_state`] layout versions; any other refuses to decode.
/// - `1`: overlay-only format (no whiteouts or base-layer references).
/// - `2`: overlay + base-layer references (`#1719`, omits immutable `base_files` bytes).
const STATE_VERSION: u8 = 1;
const STATE_VERSION_OVERLAY: u8 = 2;

impl MemFsState {
    /// Serialize the guest-mutable overlay + descriptors (#1491, #1719). Immutable `base_files`
    /// bytes are **never** serialized: an open descriptor over a base file records only its base
    /// key and cursor, and is re-bound against the embedder's `base_files` on restore.
    fn encode(&self) -> Vec<u8> {
        let uses_overlay_v2 = !self.base_files.is_empty()
            || !self.whiteouts.is_empty()
            || self
                .open
                .iter()
                .flatten()
                .any(|o| matches!(o.data, MemFile::Base { .. }));
        let version = if uses_overlay_v2 {
            STATE_VERSION_OVERLAY
        } else {
            STATE_VERSION
        };

        let mut bufs: Vec<Vec<u8>> = Vec::new();
        let mut ids: HashMap<usize, u32> = HashMap::new();
        let mut id = |a: &FileData| -> u32 {
            *ids.entry(Arc::as_ptr(a) as usize).or_insert_with(|| {
                bufs.push(a.lock().unwrap_or_else(|e| e.into_inner()).to_vec());
                (bufs.len() - 1) as u32
            })
        };
        let mut out = vec![version];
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
        if version == STATE_VERSION_OVERLAY {
            let mut base_keys: Vec<&String> = self.base_files.keys().collect();
            base_keys.sort();
            put_u32(&mut out, base_keys.len());
            for k in base_keys {
                put_str(&mut out, k);
            }
            put_u32(&mut out, self.whiteouts.len());
            for w in &self.whiteouts {
                put_str(&mut out, w);
            }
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
                    let mode = o.readable as u8 | (o.writable as u8) << 1 | (o.append as u8) << 2;
                    match &o.data {
                        MemFile::Overlay(d) => {
                            out.push(1);
                            put_u32(&mut out, id(d) as usize);
                            put_u64(&mut out, o.pos as u64);
                            out.push(mode);
                        }
                        MemFile::Base { key, .. } => {
                            out.push(2);
                            put_str(&mut out, key);
                            put_u64(&mut out, o.pos as u64);
                            out.push(mode);
                        }
                    }
                }
            }
        }
        put_u32(&mut out, self.opendirs.len());
        for d in &self.opendirs {
            match d {
                None => out.push(0),
                Some(OpenDir::Names(names)) => {
                    out.push(1);
                    put_u32(&mut out, names.len());
                    for n in names {
                        put_str(&mut out, n);
                    }
                }
                Some(OpenDir::WithStat(entries)) => {
                    out.push(2);
                    put_u32(&mut out, entries.len());
                    for (n, stat) in entries {
                        put_str(&mut out, n);
                        out.extend_from_slice(stat);
                    }
                }
            }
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
    /// buffer id past the table, an un-supplied base key, or trailing bytes refuse the whole store.
    /// The store has no payer until it is bound to one ([`Self::bind`]).
    fn decode(bytes: &[u8]) -> Result<MemFsState, String> {
        Self::decode_with_base(bytes, &HashMap::new())
    }

    fn decode_with_base(
        bytes: &[u8],
        base_files: &HashMap<String, Arc<[u8]>>,
    ) -> Result<MemFsState, String> {
        enum OpenRef {
            Overlay(usize),
            Base(String),
        }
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
        let version = r.u8()?;
        if version != STATE_VERSION && version != STATE_VERSION_OVERLAY {
            return Err("memfs state: unsupported version".into());
        }
        let mut files = Vec::new();
        for _ in 0..r.u32()? {
            files.push((r.str()?, r.u32()?));
        }
        let mut whiteouts = std::collections::BTreeSet::new();
        if version == STATE_VERSION_OVERLAY {
            for _ in 0..r.u32()? {
                let key = r.str()?;
                if !base_files.contains_key(&key) {
                    return Err(format!("memfs state: missing base file {key:?}"));
                }
            }
            for _ in 0..r.u32()? {
                whiteouts.insert(r.str()?);
            }
        }
        let mut dirs = std::collections::BTreeSet::new();
        for _ in 0..r.u32()? {
            dirs.insert(r.str()?);
        }
        let mut open = Vec::new();
        for _ in 0..r.u32()? {
            open.push(match r.u8()? {
                0 => None,
                1 => Some((OpenRef::Overlay(r.u32()?), r.len()?, r.u8()?)),
                2 if version == STATE_VERSION_OVERLAY => {
                    Some((OpenRef::Base(r.str()?), r.len()?, r.u8()?))
                }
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
                    Some(OpenDir::Names(names))
                }
                2 => {
                    let mut entries = Vec::new();
                    for _ in 0..r.u32()? {
                        let name = r.str()?;
                        let mut stat = [0u8; STATBUF_LEN];
                        stat.copy_from_slice(r.take(STATBUF_LEN)?);
                        entries.push((name, stat));
                    }
                    Some(OpenDir::WithStat(entries))
                }
                _ => return Err("memfs state: bad opendir-slot tag".into()),
            });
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
        let resolve = |target: OpenRef| -> Result<MemFile, String> {
            match target {
                OpenRef::Overlay(i) => Ok(MemFile::Overlay(buf(i)?)),
                OpenRef::Base(key) => {
                    let bytes = base_files
                        .get(&key)
                        .cloned()
                        .ok_or_else(|| format!("memfs state: missing base file {key:?}"))?;
                    Ok(MemFile::Base { key, bytes })
                }
            }
        };
        let mut st = MemFsState {
            files: files
                .into_iter()
                .map(|(p, i)| Ok((p, buf(i)?)))
                .collect::<Result<_, String>>()?,
            base_files: base_files.clone(),
            whiteouts,
            dirs,
            open: open
                .into_iter()
                .map(|o| {
                    o.map(|(target, pos, mode)| {
                        Ok(MemOpen {
                            data: resolve(target)?,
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
            crash,
            tables: HostCharge::default(),
            io_scratch: Vec::new(),
        };
        st.tables.force(st.tables_cost());
        Ok(st)
    }

    fn handle(&mut self, op: u32, args: &[i64], region: &dyn SharedBacking) -> i64 {
        let a = |i: usize| args.get(i).copied().unwrap_or(0);
        match op {
            FS_OPEN => {
                let path = match read_path(region, a(0), a(1)).map(|p| norm(&p)) {
                    Ok(p) => p,
                    Err(e) => return e,
                };
                let flags = a(2);
                let existing = self.files.get(&path).cloned();
                let write_intent = flags & (O_CREATE | O_WRITE | O_APPEND | O_TRUNC) != 0;
                // Immutable base-layer lookup (`#1719`): zero-copy on read-only open, copy-on-write
                // into the overlay on write intent.
                if existing.is_none() && !self.whiteouts.contains(&path) {
                    if let Some(base_bytes) = self.base_files.get(&path).cloned() {
                        if !write_intent {
                            if !self.grow_tables(ENTRY) {
                                return ENOSPC;
                            }
                            let o = MemOpen {
                                data: MemFile::Base {
                                    key: path,
                                    bytes: base_bytes,
                                },
                                pos: 0,
                                // Honor `flags == 0` as read-only for base-layer files so reactor
                                // guests (`doom.temen`, `uxn.temen`, `fsread.temen`) work cleanly
                                // on `temen-fs` (#1719).
                                readable: flags == 0 || flags & O_READ != 0,
                                writable: false,
                                append: false,
                            };
                            let fd = alloc_fd(&mut self.open);
                            self.open[fd] = Some(o);
                            return fd as i64;
                        }
                        // Copy-on-write materialize into `self.files`.
                        let named = ENTRY + path.len() as u64;
                        if !self.grow_tables(ENTRY + named) {
                            return ENOSPC;
                        }
                        let d = self.new_file();
                        if flags & O_TRUNC == 0
                            && !d
                                .lock()
                                .unwrap_or_else(|e| e.into_inner())
                                .write_at(0, &base_bytes)
                        {
                            self.shrink_tables(ENTRY + named);
                            return ENOSPC;
                        }
                        self.files.insert(path, d.clone());
                        let o = MemOpen {
                            data: MemFile::Overlay(d),
                            pos: 0,
                            readable: flags & O_READ != 0,
                            writable: flags & (O_WRITE | O_APPEND) != 0,
                            append: flags & O_APPEND != 0,
                        };
                        let fd = alloc_fd(&mut self.open);
                        self.open[fd] = Some(o);
                        return fd as i64;
                    }
                }
                // A **read-only** open of an explicitly-tracked directory (`mkdir`'d or seeded) — e.g.
                // Postgres `fsync`s directories at checkpoint via `open(dir, O_RDONLY)` + `fsync`.
                // Return a read-only fd over an empty buffer: `sync`/`close` succeed, reads yield EOF,
                // writes are refused (matches a real directory fd). Narrow by design: only a read-only
                // open (a write/create never resolves to a dir), and only `dirs` (not the `""` root or
                // a mere file-key prefix), so an ordinary `open(name, "w")` that happens to prefix
                // another file still creates a file.
                let dir = existing.is_none() && !write_intent && self.dirs.contains(&path);
                let create = existing.is_none() && !dir;
                if create && flags & O_CREATE == 0 {
                    return ENOENT;
                }
                // #2306 — the descriptor is an entry of the store's tables, and so is a name it creates.
                let unwhiteout = create && self.whiteouts.contains(&path);
                let named = if create && !unwhiteout {
                    ENTRY + path.len() as u64
                } else {
                    0
                };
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
                        if unwhiteout {
                            self.whiteouts.remove(&path);
                        }
                        let d = self.new_file();
                        self.files.insert(path, d.clone());
                        d
                    }
                };
                let o = MemOpen {
                    data: MemFile::Overlay(data),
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
                let (off, len) = (a(1), a(2));
                if off < 0 || len < 0 {
                    return EINVAL;
                }
                let pos = o.pos;
                let res = o.data.with_bytes(|data| {
                    let avail = data.len().saturating_sub(pos);
                    let n = avail.min(len as usize);
                    if n > 0 {
                        write_region_slice(region, off, &data[pos..pos + n])?;
                    }
                    Ok(n)
                });
                match res {
                    Ok(n) => {
                        o.pos += n;
                        n as i64
                    }
                    Err(e) => e,
                }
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
                let Some(overlay) = o.data.as_overlay() else {
                    return EBADF;
                };
                let (off, len) = (a(1), a(2));
                if off < 0 || len < 0 {
                    return EINVAL;
                }
                let len_usize = match usize::try_from(len as u64) {
                    Ok(n) => n,
                    Err(_) => return EFAULT,
                };
                let owned_bytes;
                let slice: &[u8] = if len_usize <= COPY_CHUNK {
                    if self.io_scratch.len() < len_usize {
                        self.io_scratch.resize(len_usize, 0);
                    }
                    if let Err(e) = read_region_into(region, off, &mut self.io_scratch[..len_usize])
                    {
                        return e;
                    }
                    &self.io_scratch[..len_usize]
                } else {
                    owned_bytes = match read_region_slice(region, off, len) {
                        Ok(b) => b,
                        Err(e) => return e,
                    };
                    &owned_bytes
                };
                let mut data = overlay.lock().unwrap_or_else(|e| e.into_inner());
                if o.append {
                    o.pos = data.len();
                }
                // POSIX: writing past EOF zero-fills the gap. #2306: a file the store's payer has
                // no room to grow refuses the write, as a full disk would.
                if !data.write_at(o.pos as u64, slice) {
                    return ENOSPC;
                }
                drop(data);
                o.pos += slice.len();
                slice.len() as i64
            }
            FS_SEEK => {
                let Some(Some(o)) = self.open.get_mut(a(0) as usize) else {
                    return EBADF;
                };
                let size = o.data.len() as i64;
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
                if slot.take().is_none() {
                    return EBADF;
                }
                self.shrink_tables(ENTRY);
                0
            }
            FS_REMOVE => {
                let path = match read_path(region, a(0), a(1)).map(|p| norm(&p)) {
                    Ok(p) => p,
                    Err(e) => return e,
                };
                let in_overlay = self.files.contains_key(&path);
                let in_base = self.base_files.contains_key(&path);
                if in_overlay {
                    self.files.remove(&path);
                    if in_base {
                        // Overlay entry replaced by a whiteout of the exact same key cost.
                        self.whiteouts.insert(path);
                    } else {
                        self.shrink_tables(ENTRY + path.len() as u64);
                    }
                    0
                } else if in_base && !self.whiteouts.contains(&path) {
                    if !self.grow_tables(ENTRY + path.len() as u64) {
                        return ENOSPC;
                    }
                    self.whiteouts.insert(path);
                    0
                } else {
                    ENOENT
                }
            }
            FS_RENAME => {
                let from = match read_path(region, a(0), a(1)).map(|p| norm(&p)) {
                    Ok(p) => p,
                    Err(e) => return e,
                };
                let to = match read_path(region, a(2), a(3)).map(|p| norm(&p)) {
                    Ok(p) => p,
                    Err(e) => return e,
                };
                if !self.file_exists(&from) {
                    return ENOENT;
                }
                if from == to {
                    return 0;
                }
                let from_in_overlay = self.files.contains_key(&from);
                let from_in_base = self.base_files.contains_key(&from);
                let to_in_overlay = self.files.contains_key(&to);
                let to_whited = self.whiteouts.contains(&to);
                let come = if to_in_overlay || to_whited {
                    0
                } else {
                    ENTRY + to.len() as u64
                };
                let whiteout_cost = if from_in_base && !from_in_overlay {
                    ENTRY + from.len() as u64
                } else {
                    0
                };
                let gone = if from_in_overlay && !from_in_base {
                    ENTRY + from.len() as u64
                } else {
                    0
                };
                let net_grow = come + whiteout_cost;
                if net_grow > gone && !self.grow_tables(net_grow - gone) {
                    return ENOSPC;
                }
                let d = if from_in_overlay {
                    let d = self.files.remove(&from).expect("checked above");
                    if from_in_base {
                        self.whiteouts.insert(from);
                    }
                    d
                } else {
                    let base = self.base_files.get(&from).cloned().expect("checked above");
                    let d = self.new_file();
                    if !d
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .write_at(0, &base)
                    {
                        if net_grow > gone {
                            self.shrink_tables(net_grow - gone);
                        }
                        return ENOSPC;
                    }
                    self.whiteouts.insert(from);
                    d
                };
                self.shrink_tables(gone.saturating_sub(net_grow));
                self.whiteouts.remove(&to);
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
                let Some(overlay) = o.data.as_overlay() else {
                    return EBADF;
                };
                let len = a(1);
                if len < 0 {
                    return EINVAL;
                }
                // POSIX: shrink discards, grow zero-fills; the cursor is untouched. #2306: growth the
                // store's payer has no room for is refused.
                if !overlay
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
            FS_CRASH_ARM => arm_crash(self.crash.as_mut(), a(0)),
            FS_MAP_REGION => EINVAL,
            FS_STAT => {
                let key = match read_path(region, a(0), a(1)).map(|p| norm(&p)) {
                    Ok(k) => k,
                    Err(e) => return e,
                };
                let Some(buf) = self.stat_of(&key) else {
                    return ENOENT;
                };
                if a(2) < 0 || a(3) < STATBUF_LEN as i64 {
                    return EINVAL;
                }
                match write_region_slice(region, a(2), &buf) {
                    Ok(()) => 0,
                    Err(e) => e,
                }
            }
            FS_MKDIR => {
                let key = match read_path(region, a(0), a(1)).map(|p| norm(&p)) {
                    Ok(k) => k,
                    Err(e) => return e,
                };
                if key.is_empty() || self.is_dir(&key) || self.file_exists(&key) {
                    return EEXIST;
                }
                if !self.grow_tables(ENTRY + key.len() as u64) {
                    return ENOSPC;
                }
                self.dirs.insert(key);
                0
            }
            FS_RMDIR => {
                let key = match read_path(region, a(0), a(1)).map(|p| norm(&p)) {
                    Ok(k) => k,
                    Err(e) => return e,
                };
                if self.file_exists(&key) {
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
                let flags = a(2);
                if flags != 0 && flags != OPENDIR_STAT {
                    return EINVAL;
                }
                let key = match read_path(region, a(0), a(1)).map(|p| norm(&p)) {
                    Ok(k) => k,
                    Err(e) => return e,
                };
                if self.file_exists(&key) {
                    return ENOTDIR;
                }
                if !self.is_dir(&key) {
                    return ENOENT;
                }
                let mut kids = self.children_of(&key);
                kids.reverse(); // pop() yields them in sorted order
                let snap = if flags == OPENDIR_STAT {
                    let entries: Vec<(String, [u8; STATBUF_LEN])> = kids
                        .into_iter()
                        .filter_map(|name| {
                            let child = if key.is_empty() {
                                name.clone()
                            } else {
                                format!("{key}/{name}")
                            };
                            let stat = self.stat_of(&child)?;
                            Some((name, stat))
                        })
                        .collect();
                    OpenDir::WithStat(entries)
                } else {
                    OpenDir::Names(kids)
                };
                // #2306 — the snapshot is the guest's until it closes it: an entry, and one per item.
                if !self.grow_tables(ENTRY + snap.entries_cost()) {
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
                self.opendirs[dh] = Some(snap);
                dh as i64
            }
            FS_READDIR => {
                let Some(Some(snap)) = self.opendirs.get_mut(a(0) as usize) else {
                    return EBADF;
                };
                let OpenDir::Names(entries) = snap else {
                    return EINVAL;
                };
                let Some(name) = entries.pop() else {
                    return 0; // exhausted
                };
                let (off, cap) = (a(1), a(2));
                if off < 0 || cap < name.len() as i64 {
                    entries.push(name); // leave the walk where it was
                    return EINVAL;
                }
                match write_region_slice(region, off, name.as_bytes()) {
                    Ok(()) => {
                        let n = name.len() as i64;
                        self.shrink_tables(names_cost(std::slice::from_ref(&name)));
                        n
                    }
                    Err(e) => {
                        entries.push(name);
                        e
                    }
                }
            }
            FS_READDIR_STAT => {
                let Some(Some(snap)) = self.opendirs.get_mut(a(0) as usize) else {
                    return EBADF;
                };
                let OpenDir::WithStat(entries) = snap else {
                    return EINVAL;
                };
                let (rc, freed) = pack_readdir_stat(entries, region, a(1), a(2));
                if freed > 0 {
                    self.shrink_tables(freed);
                }
                rc
            }
            FS_CLOSEDIR => {
                let Some(Some(snap)) = self.opendirs.get_mut(a(0) as usize).map(Option::take)
                else {
                    return EBADF;
                };
                self.shrink_tables(ENTRY + snap.entries_cost());
                0
            }
            FS_REPLACE => {
                let path = match read_path(region, a(0), a(1)).map(|p| norm(&p)) {
                    Ok(p) => p,
                    Err(e) => return e,
                };
                let bytes = match read_region_slice(region, a(2), a(3)) {
                    Ok(b) => b,
                    Err(e) => return e,
                };
                if self.crash_frozen() {
                    return 0; // power-loss: nothing reaches the store
                }
                let existed_overlay = self.files.contains_key(&path);
                let existed_any = existed_overlay || self.has_base(&path);
                if !existed_any && self.is_dir(&path) {
                    return EISDIR;
                }
                // The barriers `host_fs` passes before its rename (its temporary file's sync, and the
                // rename itself), so a crash sweep counts alike on both: either leaves the old bytes.
                if self.crash_barrier() || self.crash_barrier() {
                    return 0;
                }
                // #2306 — a new name is an entry of the store's tables, and the bytes are charged
                // to the store's payer as they are written.
                let unwhiteout = !existed_overlay && self.whiteouts.contains(&path);
                let named = if existed_overlay || unwhiteout {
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
                // Descriptors open on the old bytes keep them, as a host's old file lives on for
                // whoever has it open.
                self.whiteouts.remove(&path);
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

/// A live handle onto an in-memory filesystem store, letting the caller serialize the **current**
/// filesystem back out — e.g. to persist a browser Postgres session across page reloads (snapshot
/// the data dir, stash the image, reboot from it next visit). Cloneable; every clone observes the
/// same live store.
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

    /// `#1719` — a store backed by an immutable embedder-owned base layer (`Arc<[u8]>`). Base
    /// files are served zero-copy on read, copy-on-write on mutation, never billed to the guest's
    /// budget, and **omitted from [`Self::capture_state`]** (only overlay writes, whiteouts, and
    /// open descriptor cursors are captured; the embedder re-supplies the base layer on restore).
    pub fn with_base(base_files: Vec<(String, Arc<[u8]>)>) -> MemFsHandle {
        let mut st = MemFsState::default();
        for (p, bytes) in base_files {
            st.base_files.insert(norm(&p), bytes);
        }
        MemFsHandle(Arc::new(Mutex::new(st)))
    }

    /// Convenience for [`Self::with_base`] with a single read-only base file (e.g. DOOM's WAD or
    /// Uxn's ROM/source, `#1719`).
    pub fn with_base_file(name: impl AsRef<str>, bytes: Arc<[u8]>) -> MemFsHandle {
        Self::with_base(vec![(name.as_ref().to_string(), bytes)])
    }

    /// `#2306` — bind this store to `payer`: charge all existing bytes unconditionally (seeded or
    /// restored state) and enforce `payer`'s `Budget.mem` ceiling on all future growth (`-ENOSPC`).
    /// A store bills only the first domain it is bound to.
    pub fn bind(&self, payer: &CapPool) {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).bind(payer);
    }

    /// `#2428` — like [`Self::bind`], enforcing every `Budget.mem` ceiling on the existing contents
    /// (for a copy created by a guest's `fork` / child spawn). Returns `false` when over ceiling.
    pub fn bind_within(&self, payer: &CapPool) -> bool {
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

    /// `#1719` — rebuild a store from a [`capture_state`](Self::capture_state) while re-attaching
    /// the embedder's immutable `base_files`. Fails closed if the captured state references a base
    /// file not present in `base_files`.
    pub fn from_state_with_base(
        bytes: &[u8],
        base_files: Vec<(String, Arc<[u8]>)>,
    ) -> Result<MemFsHandle, String> {
        let map: HashMap<String, Arc<[u8]>> =
            base_files.into_iter().map(|(p, b)| (norm(&p), b)).collect();
        Ok(MemFsHandle(Arc::new(Mutex::new(
            MemFsState::decode_with_base(bytes, &map)?,
        ))))
    }

    /// A store rebuilt from a [`capture_state`](Self::capture_state) and bound to `payer`.
    pub fn rebuild(bytes: &[u8], payer: &CapPool) -> Option<MemFsHandle> {
        let mut st = MemFsState::decode(bytes).ok()?;
        st.rebind(payer)
            .then(|| MemFsHandle(Arc::new(Mutex::new(st))))
    }

    /// `#1491` / `#1719` — the guest-mutable store as bytes: overlay files, whiteouts,
    /// directories, open descriptors (with cursors and base-file references), `opendir` handles
    /// and live mappings. Immutable `base_files` bytes are excluded.
    pub fn capture_state(&self) -> Vec<u8> {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).encode()
    }

    /// Replace this live store's contents with a [`capture_state`](Self::capture_state), in place,
    /// preserving any immutable `base_files` mounted on this handle so every handler already
    /// granted over it sees the restored store. `Err` (leaving the store unchanged) on bytes this
    /// version cannot fully read or referencing an absent base file.
    pub fn restore_state(&self, bytes: &[u8]) -> Result<(), String> {
        let mut st = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let mut restored = MemFsState::decode_with_base(bytes, &st.base_files)?;
        if let Some(payer) = st.tables.payer() {
            restored.bind(payer);
        }
        *st = restored;
        Ok(())
    }

    /// Dispatch a single fs wire op (`FS_*`) directly against this live store over `region`.
    pub fn dispatch(&self, op: u32, args: &[i64], region: &dyn SharedBacking) -> i64 {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .handle(op, args, region)
    }

    /// Native `temen-runtime` [`CapHandler`] over this live store backed by `<slot>.msg` `region`
    /// (`#3568` — never touches `GuestMem`).
    pub fn cap_handler(&self, region: Arc<dyn SharedBacking>) -> Arc<dyn CapHandler> {
        self.cap_handler_named("fs", region)
    }

    /// Like [`Self::cap_handler`], recording/restoring its `TAG_HOST_CAPS` snapshot blob under
    /// `state_name` during `DomainSession::freeze_idle` / `CoopPump::freeze_now` / thaw.
    pub fn cap_handler_named(
        &self,
        state_name: &'static str,
        region: Arc<dyn SharedBacking>,
    ) -> Arc<dyn CapHandler> {
        Arc::new(MemFsCapHandler {
            st: self.0.clone(),
            region,
            state_name,
        })
    }

    /// Build a Universal B [`temen_runtime::InitialGrant`] for `name` (typically `"fs"`) backed by
    /// this `MemFsHandle` and a companion `<name>.msg` `SharedRegion` of [`FS_MSG_REGION_SIZE`]
    /// bytes. Re-grants to child domains automatically mint isolated per-child message regions.
    pub fn initial_grant(&self, name: impl Into<String>) -> temen_runtime::InitialGrant {
        let fs = self.clone();
        temen_runtime::InitialGrant {
            name: name.into(),
            kind: temen_runtime::GrantKind::HostVtableWithMsg {
                type_id: temen_ir::cap_id::GUEST_IMPL_BASE,
                vtable: fs_vtable(),
                msg_size: FS_MSG_REGION_SIZE,
                make: Arc::new(move |region| fs.cap_handler(region)),
            },
        }
    }

    /// The current filesystem as a `(files, dirs)` seed (see [`MemFsState::snapshot`]).
    pub fn seed(&self) -> FsSeed {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).snapshot()
    }

    /// The current filesystem serialized straight to a shippable [`encode_image`] blob — the bytes a
    /// caller persists and later re-mounts via [`decode_image`] + [`MemFsHandle::seeded`].
    pub fn image(&self) -> Vec<u8> {
        let (files, dirs) = self.seed();
        encode_image(&files, &dirs)
    }
}

struct MemFsCapHandler {
    st: Arc<Mutex<MemFsState>>,
    region: Arc<dyn SharedBacking>,
    state_name: &'static str,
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
        _mem: Option<&dyn GuestMem>,
    ) -> CapOutcome {
        let r = self.st.lock().unwrap_or_else(|e| e.into_inner()).handle(
            op,
            args,
            self.region.as_ref(),
        );
        CapOutcome::Ready(vec![r])
    }

    fn call_ex(
        &self,
        _domain: DomainId,
        _ctx: ContextId,
        _handle: i32,
        _type_id: u32,
        op: u32,
        args: &[i64],
        _mem: Option<&dyn GuestMem>,
    ) -> temen_runtime::CapResult {
        let r = self.st.lock().unwrap_or_else(|e| e.into_inner()).handle(
            op,
            args,
            self.region.as_ref(),
        );
        temen_runtime::CapResult::ready1(r)
    }

    fn reexec_on_replay(&self, _handle: i32, _type_id: u32, _op: u32) -> bool {
        true
    }

    fn handler_parks(&self, _handle: i32, _type_id: u32) -> temen_runtime::OpParks {
        temen_runtime::OpParks::Never
    }

    fn bind_pool(&self, pool: CapPool) -> Result<(), i64> {
        let mut st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        if st.tables.payer().is_none() && !st.bind_within(&pool) {
            return Err(ENOMEM);
        }
        Ok(())
    }

    fn snapshot_host_caps(&self) -> Vec<(String, Vec<u8>)> {
        let bytes = self.st.lock().unwrap_or_else(|e| e.into_inner()).encode();
        vec![(self.state_name.to_string(), bytes)]
    }

    fn restore_host_caps(&self, caps: &[(String, Vec<u8>)]) -> Result<(), &'static str> {
        let Some((_, bytes)) = caps.iter().find(|(n, _)| n == self.state_name) else {
            return Ok(());
        };
        let mut st = self.st.lock().unwrap_or_else(|e| e.into_inner());
        let mut restored = MemFsState::decode_with_base(bytes, &st.base_files)
            .map_err(|_| "corrupt memfs host_cap state")?;
        if let Some(payer) = st.tables.payer() {
            restored.bind(payer);
        }
        *st = restored;
        Ok(())
    }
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
    use temen_kernel::{BudgetId, BudgetTree, Limits, MemSpaceId};

    struct VecRegion(Mutex<Vec<u8>>);

    impl VecRegion {
        fn new(len: usize) -> Arc<Self> {
            Arc::new(Self(Mutex::new(vec![0u8; len])))
        }
        fn with_bytes<R>(&self, f: impl FnOnce(&[u8]) -> R) -> R {
            let g = self.0.lock().unwrap();
            f(&g)
        }
        fn with_bytes_mut<R>(&self, f: impl FnOnce(&mut [u8]) -> R) -> R {
            let mut g = self.0.lock().unwrap();
            f(&mut g)
        }
        fn to_vec(&self) -> Vec<u8> {
            self.0.lock().unwrap().clone()
        }
    }

    impl SharedBacking for VecRegion {
        fn region_id(&self) -> u64 {
            1
        }
        fn mem_space(&self) -> MemSpaceId {
            MemSpaceId(1)
        }
        fn len(&self) -> u64 {
            self.0.lock().unwrap().len() as u64
        }
        fn read_into(&self, off: u64, out: &mut [u8]) {
            let g = self.0.lock().unwrap();
            let s = off as usize;
            let e = (s + out.len()).min(g.len());
            if s < g.len() {
                out[..e - s].copy_from_slice(&g[s..e]);
            }
        }
        fn write_from(&self, off: u64, src: &[u8]) {
            let mut g = self.0.lock().unwrap();
            let s = off as usize;
            let e = (s + src.len()).min(g.len());
            if s < g.len() {
                g[s..e].copy_from_slice(&src[..e - s]);
            }
        }
        fn atomic_load(&self, _off: u64, _width: u32) -> u64 {
            unimplemented!()
        }
        fn atomic_store(&self, _off: u64, _width: u32, _val: u64) {
            unimplemented!()
        }
        fn atomic_rmw(&self, _off: u64, _width: u32, _op: u8, _val: u64) -> u64 {
            unimplemented!()
        }
        fn atomic_cmpxchg(&self, _off: u64, _width: u32, _expected: u64, _desired: u64) -> u64 {
            unimplemented!()
        }
    }

    fn call_cap(h: &Arc<dyn CapHandler>, op: u32, args: &[i64]) -> i64 {
        match h.call(DomainId(0), ContextId(0), 0, 0, op, args, None) {
            CapOutcome::Ready(v) => v[0],
            other => panic!("unexpected CapOutcome: {other:?}"),
        }
    }

    #[test]
    fn iface_ops_match_op_indices() {
        let ops = fs_iface_ops();
        assert_eq!(ops.len(), 19);
        assert_eq!(ops[FS_OPEN as usize].0, "open");
        assert_eq!(ops[FS_READ as usize].0, "read");
        assert_eq!(ops[FS_WRITE as usize].0, "write");
        assert_eq!(ops[FS_SEEK as usize].0, "seek");
        assert_eq!(ops[FS_CLOSE as usize].0, "close");
        assert_eq!(ops[FS_REMOVE as usize].0, "remove");
        assert_eq!(ops[FS_RENAME as usize].0, "rename");
        assert_eq!(ops[FS_TRUNCATE as usize].0, "truncate");
        assert_eq!(ops[FS_SYNC as usize].0, "sync");
        assert_eq!(ops[FS_CRASH_ARM as usize].0, "crash_arm");
        assert_eq!(ops[FS_MAP_REGION as usize].0, "map_region");
        assert_eq!(ops[FS_STAT as usize].0, "stat");
        assert_eq!(ops[FS_MKDIR as usize].0, "mkdir");
        assert_eq!(ops[FS_RMDIR as usize].0, "rmdir");
        assert_eq!(ops[FS_OPENDIR as usize].0, "opendir");
        assert_eq!(ops[FS_READDIR as usize].0, "readdir");
        assert_eq!(ops[FS_CLOSEDIR as usize].0, "closedir");
        assert_eq!(ops[FS_REPLACE as usize].0, "replace");
        assert_eq!(ops[FS_READDIR_STAT as usize].0, "readdir_stat");
    }

    /// #1491 — a captured store comes back **whole**: run one op sequence against the original and
    /// against a store rebuilt from its capture, and every answer, every byte read and the final
    /// capture agree. The sequence leans on what an image-only snapshot would lose: a cursor mid-file,
    /// two descriptors sharing one file, a removed file still held open, a half-read `opendir`.
    #[test]
    fn a_captured_store_restores_its_descriptors_and_their_sharing() {
        let a = MemFsHandle::seeded(&[("keep".into(), b"k".to_vec())], &["empty".into()]);
        // Paths "a" at 0, "b" at 1 and "." at 2; payload "hello" at 16; reads land at 32.
        let reg = VecRegion::new(64);
        let fs = a.cap_handler(reg.clone());
        reg.with_bytes_mut(|b| {
            b[..3].copy_from_slice(b"ab.");
            b[16..21].copy_from_slice(b"hello");
        });
        let rw = call_cap(&fs, FS_OPEN, &[0, 1, O_CREATE | O_READ | O_WRITE]);
        assert_eq!(call_cap(&fs, FS_WRITE, &[rw, 16, 5]), 5);
        assert_eq!(call_cap(&fs, FS_SEEK, &[rw, 0, 1]), 1);
        let ro = call_cap(&fs, FS_OPEN, &[0, 1, O_READ]);
        let wb = call_cap(&fs, FS_OPEN, &[1, 1, O_CREATE | O_WRITE]);
        assert_eq!(call_cap(&fs, FS_REMOVE, &[1, 1]), 0);
        let dh = call_cap(&fs, FS_OPENDIR, &[2, 1]);
        assert!(call_cap(&fs, FS_READDIR, &[dh, 40, 16]) > 0);

        let bytes = a.capture_state();
        let b = MemFsHandle::from_state(&bytes).expect("a capture decodes");
        assert_eq!(
            b.capture_state(),
            bytes,
            "recapturing a restored store is byte-identical"
        );

        let after = |handle: &MemFsHandle| {
            let reg = VecRegion::new(64);
            let fs = handle.cap_handler(reg.clone());
            reg.with_bytes_mut(|buf| buf[16..17].copy_from_slice(b"!"));
            let mut out = vec![
                call_cap(&fs, FS_READ, &[rw, 32, 8]), // the cursor: "ello", not "hello"
                call_cap(&fs, FS_WRITE, &[rw, 16, 1]), // at the end: "hello!"
                call_cap(&fs, FS_READ, &[ro, 48, 8]), // the sharing: sees the "!"
                call_cap(&fs, FS_WRITE, &[wb, 16, 1]), // the removed file is still writable
                call_cap(&fs, FS_READDIR, &[dh, 40, 16]), // the rest of the listing
                call_cap(&fs, FS_READDIR, &[dh, 40, 16]),
            ];
            out.extend(reg.to_vec().into_iter().map(|x| x as i64));
            out
        };
        let want = after(&a);
        assert_eq!(
            &want[..3],
            &[4, 1, 6],
            "cursor at 1, then append, then the sharer reads all six"
        );
        assert_eq!(
            after(&b),
            want,
            "the restored store answers exactly as the original"
        );
        assert_eq!(
            b.capture_state(),
            a.capture_state(),
            "and ends in the same state"
        );
    }

    /// #2306 — a store bound to a `BudgetTree` whose `mem` ceiling is `ceiling`, its handler,
    /// region, and tree.
    fn bound(
        ceiling: u64,
        reg_len: usize,
    ) -> (
        MemFsHandle,
        Arc<dyn CapHandler>,
        Arc<VecRegion>,
        Arc<BudgetTree>,
    ) {
        let tree = Arc::new(BudgetTree::new(Limits {
            mem: ceiling,
            ..Limits::default()
        }));
        let payer = CapPool::new(Arc::clone(&tree), BudgetId::ROOT);
        let store = MemFsHandle::new(false);
        store.bind(&payer);
        let reg = VecRegion::new(reg_len);
        (store.clone(), store.cap_handler(reg.clone()), reg, tree)
    }

    /// #2306, #2335 — growth the payer has no room for is `-ENOSPC`, whichever op asks for it, and
    /// the store is left as it was: a far seek and a one-byte write used to allocate the whole gap
    /// and abort the host. What the file and its entries hold is handed back as they go.
    #[test]
    fn growth_past_the_payers_ceiling_is_refused_with_enospc() {
        let (_store, fs, reg, tree) = bound(1 << 20, 8192);
        reg.with_bytes_mut(|b| b[0] = b'f');
        let call = |op: u32, args: &[i64]| call_cap(&fs, op, args);
        let fd = call(FS_OPEN, &[0, 1, O_READ | O_WRITE | O_CREATE]);
        assert!(fd >= 0);
        assert_eq!(
            tree.used_mem(BudgetId::ROOT),
            2 * ENTRY + 1,
            "its name and descriptor"
        );
        assert_eq!(call(FS_SEEK, &[fd, 0, 1 << 40]), 1 << 40);
        assert_eq!(call(FS_WRITE, &[fd, 0, 1]), ENOSPC, "a far write");
        assert_eq!(call(FS_TRUNCATE, &[fd, 1 << 62]), ENOSPC, "a far truncate");
        assert_eq!(call(FS_TRUNCATE, &[fd, 4096]), 0, "one that fits");
        assert_eq!(
            tree.used_mem(BudgetId::ROOT),
            2 * ENTRY + 1 + 4096,
            "the file is as it was"
        );
        assert_eq!(call(FS_CLOSE, &[fd]), 0);
        assert_eq!(call(FS_REMOVE, &[0, 1]), 0);
        assert_eq!(
            tree.used_mem(BudgetId::ROOT),
            0,
            "and gone, it holds nothing"
        );
    }

    /// #2306 — every name, descriptor, and listing is an entry the payer pays for, so their
    /// number is bounded too, and the store keeps what it charges equal to what it holds.
    #[test]
    fn the_stores_tables_are_charged_as_they_change() {
        let (store, fs, reg, tree) = bound(64 * ENTRY, 4096);
        reg.with_bytes_mut(|b| b[..6].copy_from_slice(b"d/f000"));
        let call = |op: u32, args: &[i64]| {
            let r = call_cap(&fs, op, args);
            let st = store.0.lock().unwrap();
            assert_eq!(
                st.tables.bytes(),
                st.tables_cost(),
                "charged as held after op {op}"
            );
            r
        };
        assert_eq!(call(FS_MKDIR, &[0, 1]), 0);
        let mut made = 0;
        loop {
            reg.with_bytes_mut(|b| b[3..6].copy_from_slice(format!("{made:03}").as_bytes()));
            match call(FS_OPEN, &[0, 6, O_WRITE | O_CREATE]) {
                fd if fd >= 0 => assert_eq!(call(FS_CLOSE, &[fd]), 0),
                e => {
                    assert_eq!(e, ENOSPC, "the store's entries run out of room");
                    break;
                }
            }
            made += 1;
        }
        assert!(made > 10, "{made} files fit");
        assert_eq!(
            call(FS_OPENDIR, &[0, 1]),
            ENOSPC,
            "so does a listing of them"
        );
        for i in 2..made {
            reg.with_bytes_mut(|b| b[3..6].copy_from_slice(format!("{i:03}").as_bytes()));
            assert_eq!(call(FS_REMOVE, &[0, 6]), 0);
        }
        let dh = call(FS_OPENDIR, &[0, 1]);
        assert!(dh >= 0, "until enough of them are gone: {dh}");
        assert!(call(FS_READDIR, &[dh, 100, 64]) > 0);
        assert_eq!(call(FS_CLOSEDIR, &[dh]), 0);
        reg.with_bytes_mut(|b| b[..14].copy_from_slice(b"d/f000d/longer"));
        assert_eq!(call(FS_RENAME, &[0, 6, 6, 8]), 0);
        reg.with_bytes_mut(|b| b[..14].copy_from_slice(b"d/longerd/f001"));
        assert_eq!(call(FS_RENAME, &[0, 8, 8, 6]), 0, "over another file");
        let used = tree.used_mem(BudgetId::ROOT);
        drop(store);
        drop(fs);
        assert!(used > 0);
        assert_eq!(
            tree.used_mem(BudgetId::ROOT),
            0,
            "the store gone, its payer holds nothing"
        );
    }

    /// #2306 — a store is paid for by the domain it is first bound to: everything it holds then, past
    /// any ceiling, and what it grows by after. A restore in place keeps its payer.
    #[test]
    fn a_seeded_store_is_its_first_grantees_to_pay_for() {
        let store = MemFsHandle::seeded(&[("f".into(), vec![1; 1000])], &["d".into()]);
        let tree_a = Arc::new(BudgetTree::new(Limits::default()));
        let payer_a = CapPool::new(Arc::clone(&tree_a), BudgetId::ROOT);
        store.bind(&payer_a);
        let held = 1000 + 2 * ENTRY + 2;
        assert_eq!(
            tree_a.used_mem(BudgetId::ROOT),
            held,
            "the seed's bytes and its two names"
        );
        let tree_b = Arc::new(BudgetTree::new(Limits::default()));
        let payer_b = CapPool::new(Arc::clone(&tree_b), BudgetId::ROOT);
        store.bind(&payer_b);
        assert_eq!(
            (
                tree_a.used_mem(BudgetId::ROOT),
                tree_b.used_mem(BudgetId::ROOT)
            ),
            (held, 0)
        );
        let state = store.capture_state();
        store.restore_state(&state).expect("restore");
        assert_eq!(
            tree_a.used_mem(BudgetId::ROOT),
            held,
            "rebuilt, the same payer holds the same"
        );
        drop(store);
        assert_eq!(tree_a.used_mem(BudgetId::ROOT), 0);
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
        version[0] = STATE_VERSION_OVERLAY + 1;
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

    /// `MemFsHandle` snapshots the **live** store — writes and removes made through the granted
    /// `CapHandler` after the mount show up in `MemFsHandle::image`, and the image round-trips
    /// through `decode_image` back to a mountable seed.
    #[test]
    fn shared_handle_snapshots_live_writes() {
        let seed_files = vec![("base/1".to_string(), b"seed".to_vec())];
        let seed_dirs = vec!["pg_wal".to_string()];
        let handle = MemFsHandle::seeded(&seed_files, &seed_dirs);
        let reg = VecRegion::new(32);
        let fs = handle.cap_handler(reg.clone());

        let (f0, d0) = handle.seed();
        assert_eq!(f0, vec![("base/1".to_string(), b"seed".to_vec())]);
        assert_eq!(d0, vec!["pg_wal".to_string()]);

        reg.with_bytes_mut(|b| {
            b[..6].copy_from_slice(b"base/2");
            b[16..21].copy_from_slice(b"hello");
        });

        let fd = call_cap(&fs, FS_OPEN, &[0, 6, O_CREATE | O_WRITE]);
        assert!(fd >= 3, "fd = {fd}");
        assert_eq!(call_cap(&fs, FS_WRITE, &[fd, 16, 5]), 5);
        assert_eq!(call_cap(&fs, FS_CLOSE, &[fd]), 0);

        reg.with_bytes_mut(|b| b[..6].copy_from_slice(b"base/1"));
        assert_eq!(call_cap(&fs, FS_REMOVE, &[0, 6]), 0);

        let image = handle.image();
        let (files, dirs) = decode_image(&image).expect("round-trips");
        assert_eq!(files, vec![("base/2".to_string(), b"hello".to_vec())]);
        assert_eq!(dirs, vec!["pg_wal".to_string()]);

        let handle2 = MemFsHandle::seeded(&files, &dirs);
        assert_eq!(handle2.seed(), handle.seed());
        assert_eq!(handle.image(), handle.image());
    }

    /// Two independent `CapHandler`s minted from one `MemFsHandle` see each other's writes.
    #[test]
    fn two_grants_from_the_factory_share_one_store() {
        let handle = MemFsHandle::seeded(&[], &[]);
        let reg_a = VecRegion::new(32);
        let reg_b = VecRegion::new(32);
        let phase_a = handle.cap_handler(reg_a.clone());
        let phase_b = handle.cap_handler(reg_b.clone());

        reg_a.with_bytes_mut(|b| {
            b[..1].copy_from_slice(b"x");
            b[16..18].copy_from_slice(b"hi");
        });
        let fda = call_cap(&phase_a, FS_OPEN, &[0, 1, O_CREATE | O_WRITE]);
        assert!(fda >= 3, "phase A open: fd = {fda}");
        assert_eq!(call_cap(&phase_a, FS_WRITE, &[fda, 16, 2]), 2);
        assert_eq!(call_cap(&phase_a, FS_CLOSE, &[fda]), 0);

        reg_b.with_bytes_mut(|b| b[..1].copy_from_slice(b"x"));
        let fdb = call_cap(&phase_b, FS_OPEN, &[0, 1, O_READ]);
        assert!(fdb >= 3, "phase B open of A's file: fd = {fdb}");
        let n = call_cap(&phase_b, FS_READ, &[fdb, 16, 8]);
        assert_eq!(n, 2, "phase B read the 2 bytes A wrote");
        reg_b.with_bytes(|b| {
            assert_eq!(
                &b[16..18],
                b"hi",
                "phase B sees phase A's write across the domain boundary"
            );
        });
    }

    #[test]
    fn readdir_stat_batches_matches_stat_and_survives_freeze_thaw() {
        let handle = MemFsHandle::seeded(
            &[
                ("a.txt".into(), b"hello".to_vec()),
                ("sub/nested".into(), b"xyz".to_vec()),
                ("z.bin".into(), vec![0u8; 42]),
            ],
            &["empty_dir".into()],
        );
        let reg = VecRegion::new(4096);
        let fs = handle.cap_handler(reg.clone());
        reg.with_bytes_mut(|b| b[0] = b'.');

        // Unknown flags fail closed with -EINVAL.
        assert_eq!(call_cap(&fs, FS_OPENDIR, &[0, 1, 2]), EINVAL);

        // Plain opendir rejects FS_READDIR_STAT.
        let dh_plain = call_cap(&fs, FS_OPENDIR, &[0, 1, 0]);
        assert!(dh_plain >= 0);
        assert_eq!(call_cap(&fs, FS_READDIR_STAT, &[dh_plain, 64, 512]), EINVAL);
        assert_eq!(call_cap(&fs, FS_CLOSEDIR, &[dh_plain]), 0);

        // OPENDIR_STAT rejects FS_READDIR.
        let dh = call_cap(&fs, FS_OPENDIR, &[0, 1, OPENDIR_STAT]);
        assert!(dh >= 0);
        assert_eq!(call_cap(&fs, FS_READDIR, &[dh, 64, 64]), EINVAL);

        // Buffer too small for the next single entry returns -EINVAL without consuming it.
        assert_eq!(call_cap(&fs, FS_READDIR_STAT, &[dh, 64, 16]), EINVAL);

        // Read one entry with a tight buffer, then freeze/thaw mid-walk and finish reading.
        let n1 = call_cap(&fs, FS_READDIR_STAT, &[dh, 64, 85]);
        assert!(n1 > 0);
        let mut parsed: Vec<(String, [u8; STATBUF_LEN])> = Vec::new();
        let parse_into = |bytes: &[u8], out: &mut Vec<(String, [u8; STATBUF_LEN])>| {
            let mut at = 0;
            while at < bytes.len() {
                let nlen = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
                let mut sb = [0u8; STATBUF_LEN];
                sb.copy_from_slice(&bytes[at + 4..at + 4 + STATBUF_LEN]);
                let name =
                    std::str::from_utf8(&bytes[at + 4 + STATBUF_LEN..at + 4 + STATBUF_LEN + nlen])
                        .unwrap()
                        .to_string();
                out.push((name, sb));
                at += 4 + STATBUF_LEN + nlen;
            }
        };
        reg.with_bytes(|b| parse_into(&b[64..64 + n1 as usize], &mut parsed));
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].0, "a.txt");

        // Snapshot + restore mid-walk must preserve remaining WithStat entries identically.
        let snap = handle.capture_state();
        let restored = MemFsHandle::new(false);
        restored
            .restore_state(&snap)
            .expect("restore OpenDir::WithStat");
        let fs2 = restored.cap_handler(reg.clone());

        loop {
            let n = call_cap(&fs2, FS_READDIR_STAT, &[dh, 64, 1024]);
            assert!(n >= 0, "rc={n}");
            if n == 0 {
                break;
            }
            reg.with_bytes(|b| parse_into(&b[64..64 + n as usize], &mut parsed));
        }
        assert_eq!(call_cap(&fs2, FS_CLOSEDIR, &[dh]), 0);

        let names: Vec<&str> = parsed.iter().map(|(n, _)| n.as_str()).collect();
        assert_eq!(names, vec!["a.txt", "empty_dir", "sub", "z.bin"]);
        for (name, sb) in &parsed {
            reg.with_bytes_mut(|b| b[..name.len()].copy_from_slice(name.as_bytes()));
            assert_eq!(
                call_cap(
                    &fs2,
                    FS_STAT,
                    &[0, name.len() as i64, 256, STATBUF_LEN as i64]
                ),
                0
            );
            reg.with_bytes(|b| assert_eq!(sb.as_slice(), &b[256..256 + STATBUF_LEN]));
        }
    }

    /// `#1719`: an immutable base file (e.g. DOOM's 4 MiB WAD) is served zero-copy on read
    /// (including `flags == 0`), its open cursor rides `capture_state` / `restore_state` in ~50
    /// bytes without duplicating the base bytes, copy-on-write materializes only on mutation, and
    /// restore fails closed if the embedder omits the referenced base file.
    #[test]
    fn base_overlay_omits_base_bytes_from_capture_and_supports_cow_and_whiteout() {
        let wad: Arc<[u8]> = Arc::from(vec![0xA5u8; 256 * 1024]); // 256 KiB simulated WAD
        let handle = MemFsHandle::with_base_file("doom1.wad", Arc::clone(&wad));
        let reg = VecRegion::new(1024);
        let fs = handle.cap_handler(reg.clone());
        reg.with_bytes_mut(|b| b[..9].copy_from_slice(b"doom1.wad"));

        // Open with flags == 0 (reactor guest convention) and read first 8 bytes.
        let fd = call_cap(&fs, FS_OPEN, &[0, 9, 0]);
        assert!(fd >= 3, "fd={fd}");
        assert_eq!(call_cap(&fs, FS_SEEK, &[fd, 2, 0]), wad.len() as i64);
        assert_eq!(call_cap(&fs, FS_SEEK, &[fd, 0, 100]), 100);
        assert_eq!(call_cap(&fs, FS_READ, &[fd, 64, 8]), 8);
        reg.with_bytes(|b| assert_eq!(&b[64..72], &[0xA5; 8]));

        // Capture must NOT embed the 256 KiB WAD bytes!
        let snap = handle.capture_state();
        assert!(
            snap.len() < 256,
            "base-layer capture must omit base bytes, got {} bytes",
            snap.len()
        );

        // Advance cursor further, then restore in place: cursor rewinds to 108.
        assert_eq!(call_cap(&fs, FS_SEEK, &[fd, 0, 500]), 500);
        handle.restore_state(&snap).expect("restore in place");
        assert_eq!(call_cap(&fs, FS_SEEK, &[fd, 1, 0]), 108);

        // Fail-closed: restoring into a handle lacking the base file must Err.
        let wrong = MemFsHandle::new(false);
        assert!(wrong.restore_state(&snap).is_err());

        // Copy-on-write mutation + whiteout round-trip.
        let fd_w = call_cap(&fs, FS_OPEN, &[0, 9, O_READ | O_WRITE | O_TRUNC]);
        assert!(fd_w >= 3);
        reg.with_bytes_mut(|b| b[128..133].copy_from_slice(b"hello"));
        assert_eq!(call_cap(&fs, FS_WRITE, &[fd_w, 128, 5]), 5);
        assert_eq!(call_cap(&fs, FS_CLOSE, &[fd_w]), 0);
        // The original base Arc is untouched; overlay now has 5 bytes.
        assert_eq!(wad.len(), 256 * 1024);
        let fd_r = call_cap(&fs, FS_OPEN, &[0, 9, O_READ]);
        assert_eq!(call_cap(&fs, FS_SEEK, &[fd_r, 2, 0]), 5);
        assert_eq!(call_cap(&fs, FS_CLOSE, &[fd_r]), 0);

        // Removing the overlaid base file creates a whiteout so it disappears.
        assert_eq!(call_cap(&fs, FS_REMOVE, &[0, 9]), 0);
        assert_eq!(call_cap(&fs, FS_OPEN, &[0, 9, O_READ]), ENOENT);
        let snap_removed = handle.capture_state();
        let rebuilt = MemFsHandle::from_state_with_base(
            &snap_removed,
            vec![("doom1.wad".into(), Arc::clone(&wad))],
        )
        .expect("rebuild with whiteout");
        let fs_rebuilt = rebuilt.cap_handler(reg.clone());
        assert_eq!(call_cap(&fs_rebuilt, FS_OPEN, &[0, 9, O_READ]), ENOENT);
    }
}
