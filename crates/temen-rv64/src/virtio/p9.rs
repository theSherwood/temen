//! `virtio-9p` (device ID 9): 9P2000.L filesystem transport (`cache=none`) -> `Rv64HostIo::fs9p_*`.
//!
//! Supports Linux `mount -t 9p -o trans=virtio,version=9p2000.L,cache=none <tag> /mnt/unir`:
//! `Tversion`, `Tattach`, `Twalk`, `Tlopen`, `Tlcreate`, `Tread`, `Twrite`, `Tgetattr`,
//! `Tsetattr`, `Treaddir`, `Tunlinkat`, `Tmkdir`, `Tstatfs`, `Tflush`, `Tclunk`.

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use crate::dram::Dram;
use crate::host_io::{Fs9pStat, Rv64HostIo, EINVAL, ENOENT, ENOSYS};
use crate::virtio::{DescChain, VirtioDevice};

const VIRTIO_ID_9P: u32 = 9;
const VIRTIO_9P_F_MOUNT_TAG: u64 = 1 << 0;

// 9P2000.L message types.
pub const P9_RLERROR: u8 = 7;
pub const P9_TSTATFS: u8 = 8;
pub const P9_RSTATFS: u8 = 9;
pub const P9_TLOPEN: u8 = 12;
pub const P9_RLOPEN: u8 = 13;
pub const P9_TLCREATE: u8 = 14;
pub const P9_RLCREATE: u8 = 15;
pub const P9_TGETATTR: u8 = 24;
pub const P9_RGETATTR: u8 = 25;
pub const P9_TSETATTR: u8 = 26;
pub const P9_RSETATTR: u8 = 27;
pub const P9_TREADDIR: u8 = 40;
pub const P9_RREADDIR: u8 = 41;
pub const P9_TFSYNC: u8 = 50;
pub const P9_RFSYNC: u8 = 51;
pub const P9_TMKDIR: u8 = 72;
pub const P9_RMKDIR: u8 = 73;
pub const P9_TUNLINKAT: u8 = 76;
pub const P9_RUNLINKAT: u8 = 77;
pub const P9_TVERSION: u8 = 100;
pub const P9_RVERSION: u8 = 101;
pub const P9_TATTACH: u8 = 104;
pub const P9_RATTACH: u8 = 105;
pub const P9_TFLUSH: u8 = 108;
pub const P9_RFLUSH: u8 = 109;
pub const P9_TWALK: u8 = 110;
pub const P9_RWALK: u8 = 111;
pub const P9_TREAD: u8 = 116;
pub const P9_RREAD: u8 = 117;
pub const P9_TWRITE: u8 = 118;
pub const P9_RWRITE: u8 = 119;
pub const P9_TCLUNK: u8 = 120;
pub const P9_RCLUNK: u8 = 121;

const QID_TYPE_DIR: u8 = 0x80;
const QID_TYPE_FILE: u8 = 0x00;

struct P9Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> P9Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn u8(&mut self) -> Option<u8> {
        let v = *self.buf.get(self.pos)?;
        self.pos += 1;
        Some(v)
    }

    fn u16(&mut self) -> Option<u16> {
        let s = self.buf.get(self.pos..self.pos + 2)?;
        self.pos += 2;
        Some(u16::from_le_bytes([s[0], s[1]]))
    }

    fn u32(&mut self) -> Option<u32> {
        let s = self.buf.get(self.pos..self.pos + 4)?;
        self.pos += 4;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn u64(&mut self) -> Option<u64> {
        let s = self.buf.get(self.pos..self.pos + 8)?;
        self.pos += 8;
        Some(u64::from_le_bytes([
            s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
        ]))
    }

    fn string(&mut self) -> Option<String> {
        let len = usize::from(self.u16()?);
        let s = self.buf.get(self.pos..self.pos + len)?;
        self.pos += len;
        Some(String::from(core::str::from_utf8(s).ok()?))
    }

    fn bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.buf.get(self.pos..self.pos + n)?;
        self.pos += n;
        Some(s)
    }
}

struct P9Writer {
    buf: Vec<u8>,
}

impl P9Writer {
    fn start(msg_type: u8, tag: u16) -> Self {
        let mut buf = Vec::with_capacity(64);
        buf.extend_from_slice(&0u32.to_le_bytes()); // size placeholder
        buf.push(msg_type);
        buf.extend_from_slice(&tag.to_le_bytes());
        Self { buf }
    }

    fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    fn string(&mut self, s: &str) {
        let b = s.as_bytes();
        self.buf.extend_from_slice(&(b.len() as u16).to_le_bytes());
        self.buf.extend_from_slice(b);
    }

    fn qid(&mut self, stat: &Fs9pStat) {
        self.u8(if stat.is_dir() {
            QID_TYPE_DIR
        } else {
            QID_TYPE_FILE
        });
        self.u32(0); // version
        self.u64(stat.ino);
    }

    fn finish(mut self) -> Vec<u8> {
        let len = self.buf.len() as u32;
        self.buf[0..4].copy_from_slice(&len.to_le_bytes());
        self.buf
    }
}

fn join_clean(base: &str, seg: &str) -> Result<String, u32> {
    if seg.is_empty() || seg == "." {
        return Ok(String::from(base));
    }
    if seg == ".." {
        if let Some((parent, _)) = base.rsplit_once('/') {
            return Ok(String::from(parent));
        }
        return Ok(String::new());
    }
    if seg.contains('/') || seg.contains('\0') {
        return Err(EINVAL);
    }
    if base.is_empty() {
        Ok(String::from(seg))
    } else {
        Ok(alloc::format!("{base}/{seg}"))
    }
}

/// 9P2000.L `virtio-9p` device.
pub struct Virtio9p {
    mount_tag: String,
    msize: u32,
    fids: BTreeMap<u32, String>,
}

impl Virtio9p {
    pub fn new(mount_tag: impl Into<String>) -> Self {
        Self {
            mount_tag: mount_tag.into(),
            msize: 65536,
            fids: BTreeMap::new(),
        }
    }

    fn err_reply(tag: u16, errno: u32) -> Vec<u8> {
        let mut w = P9Writer::start(P9_RLERROR, tag);
        w.u32(errno);
        w.finish()
    }

    fn handle_p9(&mut self, req: &[u8], host: &mut dyn Rv64HostIo) -> Vec<u8> {
        let mut r = P9Reader::new(req);
        let Some(_size) = r.u32() else {
            return Self::err_reply(0, EINVAL);
        };
        let Some(msg_type) = r.u8() else {
            return Self::err_reply(0, EINVAL);
        };
        let Some(tag) = r.u16() else {
            return Self::err_reply(0, EINVAL);
        };

        match msg_type {
            P9_TVERSION => {
                let Some(msize) = r.u32() else {
                    return Self::err_reply(tag, EINVAL);
                };
                let _version = r.string().unwrap_or_default();
                self.msize = msize.clamp(4096, 1024 * 1024);
                self.fids.clear();
                let mut w = P9Writer::start(P9_RVERSION, tag);
                w.u32(self.msize);
                w.string("9P2000.L");
                w.finish()
            }
            P9_TATTACH => {
                let Some(fid) = r.u32() else {
                    return Self::err_reply(tag, EINVAL);
                };
                let _afid = r.u32();
                let _uname = r.string();
                let _aname = r.string();
                let stat = match host.fs9p_stat("") {
                    Ok(s) => s,
                    Err(e) => return Self::err_reply(tag, e),
                };
                self.fids.insert(fid, String::new());
                let mut w = P9Writer::start(P9_RATTACH, tag);
                w.qid(&stat);
                w.finish()
            }
            P9_TWALK => {
                let (Some(fid), Some(newfid), Some(nwname)) = (r.u32(), r.u32(), r.u16()) else {
                    return Self::err_reply(tag, EINVAL);
                };
                let Some(mut cur_path) = self.fids.get(&fid).cloned() else {
                    return Self::err_reply(tag, ENOENT);
                };
                let mut qids = Vec::with_capacity(usize::from(nwname));
                for _ in 0..nwname {
                    let Some(name) = r.string() else {
                        return Self::err_reply(tag, EINVAL);
                    };
                    let next = match join_clean(&cur_path, &name) {
                        Ok(p) => p,
                        Err(e) => return Self::err_reply(tag, e),
                    };
                    match host.fs9p_stat(&next) {
                        Ok(st) => {
                            cur_path = next;
                            qids.push(st);
                        }
                        Err(e) => {
                            if qids.is_empty() {
                                return Self::err_reply(tag, e);
                            }
                            break;
                        }
                    }
                }
                if qids.len() == usize::from(nwname) {
                    self.fids.insert(newfid, cur_path);
                }
                let mut w = P9Writer::start(P9_RWALK, tag);
                w.buf.extend_from_slice(&(qids.len() as u16).to_le_bytes());
                for st in &qids {
                    w.qid(st);
                }
                w.finish()
            }
            P9_TLOPEN => {
                let (Some(fid), Some(flags)) = (r.u32(), r.u32()) else {
                    return Self::err_reply(tag, EINVAL);
                };
                let Some(path) = self.fids.get(&fid).cloned() else {
                    return Self::err_reply(tag, ENOENT);
                };
                // O_TRUNC = 0o1000
                if (flags & 0o1000) != 0 {
                    let _ = host.fs9p_truncate(&path, 0);
                }
                let stat = match host.fs9p_stat(&path) {
                    Ok(s) => s,
                    Err(e) => return Self::err_reply(tag, e),
                };
                let mut w = P9Writer::start(P9_RLOPEN, tag);
                w.qid(&stat);
                w.u32(self.msize.saturating_sub(24));
                w.finish()
            }
            P9_TLCREATE => {
                let (Some(fid), Some(name), Some(_flags), Some(_mode), Some(_gid)) =
                    (r.u32(), r.string(), r.u32(), r.u32(), r.u32())
                else {
                    return Self::err_reply(tag, EINVAL);
                };
                let Some(dir_path) = self.fids.get(&fid).cloned() else {
                    return Self::err_reply(tag, ENOENT);
                };
                let full = match join_clean(&dir_path, &name) {
                    Ok(p) => p,
                    Err(e) => return Self::err_reply(tag, e),
                };
                let stat = match host.fs9p_create(&full, false) {
                    Ok(s) => s,
                    Err(e) => return Self::err_reply(tag, e),
                };
                self.fids.insert(fid, full);
                let mut w = P9Writer::start(P9_RLCREATE, tag);
                w.qid(&stat);
                w.u32(self.msize.saturating_sub(24));
                w.finish()
            }
            P9_TMKDIR => {
                let (Some(dfid), Some(name), Some(_mode), Some(_gid)) =
                    (r.u32(), r.string(), r.u32(), r.u32())
                else {
                    return Self::err_reply(tag, EINVAL);
                };
                let Some(dir_path) = self.fids.get(&dfid).cloned() else {
                    return Self::err_reply(tag, ENOENT);
                };
                let full = match join_clean(&dir_path, &name) {
                    Ok(p) => p,
                    Err(e) => return Self::err_reply(tag, e),
                };
                let stat = match host.fs9p_create(&full, true) {
                    Ok(s) => s,
                    Err(e) => return Self::err_reply(tag, e),
                };
                let mut w = P9Writer::start(P9_RMKDIR, tag);
                w.qid(&stat);
                w.finish()
            }
            P9_TREAD => {
                let (Some(fid), Some(offset), Some(count)) = (r.u32(), r.u64(), r.u32()) else {
                    return Self::err_reply(tag, EINVAL);
                };
                let Some(path) = self.fids.get(&fid).cloned() else {
                    return Self::err_reply(tag, ENOENT);
                };
                let max_count = count.min(self.msize.saturating_sub(16));
                let data = match host.fs9p_read(&path, offset, max_count) {
                    Ok(d) => d,
                    Err(e) => return Self::err_reply(tag, e),
                };
                let mut w = P9Writer::start(P9_RREAD, tag);
                w.u32(data.len() as u32);
                w.buf.extend_from_slice(&data);
                w.finish()
            }
            P9_TWRITE => {
                let (Some(fid), Some(offset), Some(count)) = (r.u32(), r.u64(), r.u32()) else {
                    return Self::err_reply(tag, EINVAL);
                };
                let Some(data) = r.bytes(count as usize) else {
                    return Self::err_reply(tag, EINVAL);
                };
                let Some(path) = self.fids.get(&fid).cloned() else {
                    return Self::err_reply(tag, ENOENT);
                };
                let written = match host.fs9p_write(&path, offset, data) {
                    Ok(n) => n,
                    Err(e) => return Self::err_reply(tag, e),
                };
                let mut w = P9Writer::start(P9_RWRITE, tag);
                w.u32(written);
                w.finish()
            }
            P9_TGETATTR => {
                let (Some(fid), Some(mask)) = (r.u32(), r.u64()) else {
                    return Self::err_reply(tag, EINVAL);
                };
                let Some(path) = self.fids.get(&fid).cloned() else {
                    return Self::err_reply(tag, ENOENT);
                };
                let stat = match host.fs9p_stat(&path) {
                    Ok(s) => s,
                    Err(e) => return Self::err_reply(tag, e),
                };
                let mut w = P9Writer::start(P9_RGETATTR, tag);
                w.u64(mask & 0x07ff); // valid mask
                w.qid(&stat);
                w.u32(stat.mode);
                w.u32(0); // uid
                w.u32(0); // gid
                w.u64(1); // nlink
                w.u64(0); // rdev
                w.u64(stat.size);
                w.u64(4096); // blksize
                w.u64(stat.size.div_ceil(512)); // blocks
                                                // atime/mtime/ctime/btime/gen/data_version = 0 (10 * u64)
                for _ in 0..10 {
                    w.u64(0);
                }
                w.finish()
            }
            P9_TSETATTR => {
                let (Some(fid), Some(valid)) = (r.u32(), r.u32()) else {
                    return Self::err_reply(tag, EINVAL);
                };
                let _mode = r.u32();
                let _uid = r.u32();
                let _gid = r.u32();
                let size = r.u64().unwrap_or(0);
                let Some(path) = self.fids.get(&fid).cloned() else {
                    return Self::err_reply(tag, ENOENT);
                };
                // P9_SETATTR_SIZE = 0x08
                if (valid & 0x08) != 0 {
                    if let Err(e) = host.fs9p_truncate(&path, size) {
                        return Self::err_reply(tag, e);
                    }
                }
                P9Writer::start(P9_RSETATTR, tag).finish()
            }
            P9_TREADDIR => {
                let (Some(fid), Some(offset), Some(count)) = (r.u32(), r.u64(), r.u32()) else {
                    return Self::err_reply(tag, EINVAL);
                };
                let Some(path) = self.fids.get(&fid).cloned() else {
                    return Self::err_reply(tag, ENOENT);
                };
                let entries = match host.fs9p_readdir(&path) {
                    Ok(e) => e,
                    Err(e) => return Self::err_reply(tag, e),
                };
                let mut payload = Vec::new();
                let limit = count.min(self.msize.saturating_sub(16)) as usize;
                for (i, ent) in entries.iter().enumerate() {
                    let next_off = (i as u64) + 1;
                    if next_off <= offset {
                        continue;
                    }
                    let rec_len = 13 + 8 + 1 + 2 + ent.name.len();
                    if payload.len() + rec_len > limit {
                        break;
                    }
                    payload.push(if ent.is_dir {
                        QID_TYPE_DIR
                    } else {
                        QID_TYPE_FILE
                    });
                    payload.extend_from_slice(&0u32.to_le_bytes());
                    payload.extend_from_slice(&ent.ino.to_le_bytes());
                    payload.extend_from_slice(&next_off.to_le_bytes());
                    payload.push(if ent.is_dir { 4 } else { 8 }); // DT_DIR / DT_REG
                    payload.extend_from_slice(&(ent.name.len() as u16).to_le_bytes());
                    payload.extend_from_slice(ent.name.as_bytes());
                }
                let mut w = P9Writer::start(P9_RREADDIR, tag);
                w.u32(payload.len() as u32);
                w.buf.extend_from_slice(&payload);
                w.finish()
            }
            P9_TUNLINKAT => {
                let (Some(dfid), Some(name), Some(_flags)) = (r.u32(), r.string(), r.u32()) else {
                    return Self::err_reply(tag, EINVAL);
                };
                let Some(dir_path) = self.fids.get(&dfid).cloned() else {
                    return Self::err_reply(tag, ENOENT);
                };
                let full = match join_clean(&dir_path, &name) {
                    Ok(p) => p,
                    Err(e) => return Self::err_reply(tag, e),
                };
                if let Err(e) = host.fs9p_unlink(&full) {
                    return Self::err_reply(tag, e);
                }
                P9Writer::start(P9_RUNLINKAT, tag).finish()
            }
            P9_TSTATFS => {
                let mut w = P9Writer::start(P9_RSTATFS, tag);
                w.u32(0x0102_1997); // V9FS_MAGIC
                w.u32(4096); // bsize
                w.u64(65536); // blocks
                w.u64(32768); // bfree
                w.u64(32768); // bavail
                w.u64(65536); // files
                w.u64(32768); // ffree
                w.u64(1); // fsid
                w.u32(255); // namelen
                w.finish()
            }
            P9_TFSYNC => P9Writer::start(P9_RFSYNC, tag).finish(),
            P9_TFLUSH => P9Writer::start(P9_RFLUSH, tag).finish(),
            P9_TCLUNK => {
                if let Some(fid) = r.u32() {
                    self.fids.remove(&fid);
                }
                P9Writer::start(P9_RCLUNK, tag).finish()
            }
            _ => Self::err_reply(tag, ENOSYS),
        }
    }
}

impl VirtioDevice for Virtio9p {
    fn device_id(&self) -> u32 {
        VIRTIO_ID_9P
    }

    fn features(&self) -> u64 {
        (1u64 << 32) | VIRTIO_9P_F_MOUNT_TAG
    }

    fn num_queues(&self) -> usize {
        1
    }

    fn read_config(&self, off: usize) -> u8 {
        let tag_bytes = self.mount_tag.as_bytes();
        let len_le = (tag_bytes.len() as u16).to_le_bytes();
        match off {
            0 => len_le[0],
            1 => len_le[1],
            i => *tag_bytes.get(i - 2).unwrap_or(&0),
        }
    }

    fn reset(&mut self) {
        self.fids.clear();
    }

    fn process_chain(
        &mut self,
        _queue_idx: usize,
        chain: DescChain,
        dram: &mut Dram,
        host: &mut dyn Rv64HostIo,
    ) -> Option<u32> {
        let reply = self.handle_p9(&chain.readable, host);
        Some(chain.write_response(dram, &reply))
    }
}
