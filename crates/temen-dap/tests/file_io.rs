//! #1323 / #3568 — the **debug** on-ramp mounts the same private, in-memory read-write memfs the
//! browser Run path does, over the Universal B grouped `fs` interface + companion `fs.msg`
//! `SharedRegion`, so a debugged program can open/write/seek/read scratch files under the DAP
//! bytecode powerbox.

use temen_dap::{DapServer, Json};

use crate::support;
use support::{req, response};

/// Open "f" (READ|WRITE|CREATE = 1|2|16 = 19, so the one fd both writes and reads) → fd, write the
/// byte 'A' from `fs.msg[32]`, seek to 0, read one byte back into `fs.msg[64]`, then store the
/// read byte at mem[16392] (cell 8, above the #1094 NULL guard) so `readMemory` can witness the
/// round-trip.
const FILE_IO: &str = r#"memory 16
type 0 func (i64, i64, i64) -> (i64)
type 1 interface { open: 0, read: 0, write: 0, seek: 0 }
import 0 interface "fs" 1
data 16420 "fs.msg"
func () -> (i64) {
block 0 () {
  vzero = i64.const 0
  vone = i64.const 1
  vmp = i64.const 16420
  vml = i64.const 6
  vmsg = self.resolve vmp vml
  vbase = i64.const 131072
  vrlen = i64.const 65536
  vprot = i32.const 3
  vmr = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vmsg (vbase, vzero, vrlen, vprot)
  vcf = i32.const 102
  i32.store8 vbase vcf
  vw_off = i64.const 32
  vwbuf = i64.add vbase vw_off
  vbA = i32.const 65
  i32.store8 vwbuf vbA
  vflags = i64.const 19
  vfd = call.import 0.open (vzero, vone, vflags)
  vwn = call.import 0.write (vfd, vw_off, vone)
  vsk = call.import 0.seek (vfd, vzero, vzero)
  vr_off = i64.const 64
  vrn = call.import 0.read (vfd, vr_off, vone)
  vrbuf = i64.add vbase vr_off
  vbyte = i64.load vrbuf
  vcell = i64.const 16392
  i64.store vcell vbyte
  return vbyte
  }
}
"#;

fn launch(s: &mut DapServer, src: &str) {
    s.handle(&req(1, "initialize", Json::obj(vec![])));
    let out = s.handle(&req(
        2,
        "launch",
        Json::obj(vec![
            ("programText", Json::s(src)),
            ("function", Json::i(0)),
            ("args", Json::Arr(vec![])),
            ("engine", Json::s("bytecode")),
            ("powerbox", Json::s("onramp")),
        ]),
    ));
    assert_eq!(
        response(&out).get("success"),
        Some(&Json::Bool(true)),
        "launch ok: {out:?}"
    );
}

/// A scratch file written then read back through the Universal B `fs` cap the debug on-ramp
/// grants: the byte 'A' (0x41 = 65) round-trips, landing at mem[16392].
#[test]
fn debug_onramp_serves_file_io_over_fs() {
    let mut s = DapServer::new();
    launch(&mut s, FILE_IO);
    let out = s.handle(&req(3, "continue", Json::obj(vec![])));
    assert!(
        out.iter()
            .any(|m| m.get("event").and_then(|e| e.as_str()) == Some("terminated")),
        "the file-I/O program ran to completion (no trap on fs)"
    );
    let out = s.handle(&req(
        4,
        "readMemory",
        Json::obj(vec![
            ("memoryReference", Json::s("16392")),
            ("count", Json::i(8)),
        ]),
    ));
    // 65 (0x41) little-endian over 8 bytes: the read byte 'A' followed by zeros.
    assert_eq!(
        response(&out)
            .get("body")
            .and_then(|b| b.get("data"))
            .cloned(),
        Some(Json::s("QQAAAAAAAAA=")),
        "the byte written to the scratch file reads back through the memfs"
    );
}

/// #1323 slice 3 — a program reads a file the launch **pre-seeded** into the memfs via `fsImage`.
/// Open "d" (READ), read one byte into `fs.msg[64]`, store it at mem[16392]. The seeded byte 'Z'
/// (0x5A = 90) reads back. Without the `fsImage` seed the memfs would be empty, `open` would return
/// ENOENT, and the stored byte would be 0.
const READ_SEEDED: &str = r#"memory 16
type 0 func (i64, i64, i64) -> (i64)
type 1 interface { open: 0, read: 0 }
import 0 interface "fs" 1
data 16420 "fs.msg"
func () -> (i64) {
block 0 () {
  vzero = i64.const 0
  vone = i64.const 1
  vmp = i64.const 16420
  vml = i64.const 6
  vmsg = self.resolve vmp vml
  vbase = i64.const 131072
  vrlen = i64.const 65536
  vprot = i32.const 3
  vmr = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vmsg (vbase, vzero, vrlen, vprot)
  vcd = i32.const 100
  i32.store8 vbase vcd
  vfd = call.import 0.open (vzero, vone, vone)
  vr_off = i64.const 64
  vrn = call.import 0.read (vfd, vr_off, vone)
  vrbuf = i64.add vbase vr_off
  vbyte = i64.load vrbuf
  vcell = i64.const 16392
  i64.store vcell vbyte
  return vbyte
  }
}
"#;

/// Minimal RFC 4648 base64 (standard alphabet, padded) — the `fsImage` launch-arg encoding.
fn b64(bytes: &[u8]) -> String {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0],
            *chunk.get(1).unwrap_or(&0),
            *chunk.get(2).unwrap_or(&0),
        ];
        let n = (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32;
        out.push(A[(n >> 18 & 63) as usize] as char);
        out.push(A[(n >> 12 & 63) as usize] as char);
        out.push(if chunk.len() > 1 {
            A[(n >> 6 & 63) as usize] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            A[(n & 63) as usize] as char
        } else {
            '='
        });
    }
    out
}

#[test]
fn debug_onramp_seeds_the_memfs_from_the_launch_fs_image() {
    // Seed the memfs with a file "d" = "Z" (0x5A) via the fsImage launch arg.
    let image = temen_fs::encode_image(&[("d".to_string(), vec![0x5A])], &[]);
    let mut s = DapServer::new();
    s.handle(&req(1, "initialize", Json::obj(vec![])));
    let out = s.handle(&req(
        2,
        "launch",
        Json::obj(vec![
            ("programText", Json::s(READ_SEEDED)),
            ("function", Json::i(0)),
            ("args", Json::Arr(vec![])),
            ("engine", Json::s("bytecode")),
            ("powerbox", Json::s("onramp")),
            ("fsImage", Json::s(b64(&image))),
        ]),
    ));
    assert_eq!(
        response(&out).get("success"),
        Some(&Json::Bool(true)),
        "launch ok: {out:?}"
    );
    let out = s.handle(&req(3, "continue", Json::obj(vec![])));
    assert!(
        out.iter()
            .any(|m| m.get("event").and_then(|e| e.as_str()) == Some("terminated")),
        "ran to completion"
    );
    let out = s.handle(&req(
        4,
        "readMemory",
        Json::obj(vec![
            ("memoryReference", Json::s("16392")),
            ("count", Json::i(8)),
        ]),
    ));
    // 90 (0x5A) little-endian over 8 bytes.
    assert_eq!(
        response(&out)
            .get("body")
            .and_then(|b| b.get("data"))
            .cloned(),
        Some(Json::s("WgAAAAAAAAA=")),
        "the seeded file's byte reads back through the memfs"
    );
}

/// `FILE_IO`'s open-write-seek-read, spread over two loops so a debug session has room to move: ~2500
/// turns before the file is opened (so the checkpoint ladder has rungs that predate the write), then
/// ~2000 between the write and the read (so a seek can stop with the write taped and the read not).
const FILE_IO_SPREAD: &str = r#"memory 16
type 0 func (i64, i64, i64) -> (i64)
type 1 interface { open: 0, read: 0, write: 0, seek: 0 }
import 0 interface "fs" 1
data 16420 "fs.msg"
func () -> (i64) {
block 0 () {
  vz0 = i64.const 0
  vmp = i64.const 16420
  vml = i64.const 6
  vmsg = self.resolve vmp vml
  vbase = i64.const 131072
  vrlen = i64.const 65536
  vprot = i32.const 3
  vmr = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vmsg (vbase, vz0, vrlen, vprot)
  vcf = i32.const 102
  i32.store8 vbase vcf
  vw_off = i64.const 32
  vwbuf = i64.add vbase vw_off
  vbA = i32.const 65
  i32.store8 vwbuf vbA
  br 1(vz0)
}
block 1 (vi: i64) {
  vlim = i64.const 500
  vone = i64.const 1
  vi1 = i64.add vi vone
  vlt = i64.lt_u vi1 vlim
  br_if vlt 1(vi1) 2()
}
block 2 () {
  vzero = i64.const 0
  vone2 = i64.const 1
  vw_off2 = i64.const 32
  vflags = i64.const 19
  vfd = call.import 0.open (vzero, vone2, vflags)
  vwn = call.import 0.write (vfd, vw_off2, vone2)
  br 3(vfd, vzero)
}
block 3 (vfd3: i64, vk: i64) {
  vlim3 = i64.const 400
  vone3 = i64.const 1
  vk1 = i64.add vk vone3
  vlt3 = i64.lt_u vk1 vlim3
  br_if vlt3 3(vfd3, vk1) 4(vfd3)
}
block 4 (vfd4: i64) {
  vz4 = i64.const 0
  vone4 = i64.const 1
  vsk = call.import 0.seek (vfd4, vz4, vz4)
  vr_off = i64.const 64
  vrn = call.import 0.read (vfd4, vr_off, vone4)
  vbase4 = i64.const 131072
  vrbuf = i64.add vbase4 vr_off
  vbyte = i64.load vrbuf
  vcell = i64.const 16392
  i64.store vcell vbyte
  return vbyte
  }
}
"#;

/// #1491 — the store survives a **reverse seek**. Seek to turn 3400, inside the second loop: the tape
/// now holds the open and the write, and nothing after. Seek back to 1500, inside the first loop,
/// before the file exists, and run on. The rebuilt session replays the open and the write from the
/// tape, which never enters the store, then runs the seek and the read *live*, past the tape's end,
/// so the store must already hold what the tape's end holds: the file and the open descriptor. It
/// used to be a freshly minted store (or, restored from the checkpoint at 1024, the store as it was
/// then), so the read returned nothing and the cell stayed 0.
#[test]
fn a_reverse_seek_keeps_the_files_the_guest_wrote() {
    let mut s = DapServer::new();
    launch(&mut s, FILE_IO_SPREAD);
    for (seq, t) in [(3, 3400), (4, 1500)] {
        let out = s.handle(&req(seq, "seek", Json::obj(vec![("t", Json::i(t))])));
        assert_eq!(
            response(&out).get("body").and_then(|b| b.get("t")).cloned(),
            Some(Json::i(t)),
            "landed at {t}"
        );
    }
    let out = s.handle(&req(5, "continue", Json::obj(vec![])));
    assert!(
        out.iter()
            .any(|m| m.get("event").and_then(|e| e.as_str()) == Some("terminated")),
        "the program ran to completion"
    );
    let out = s.handle(&req(
        6,
        "readMemory",
        Json::obj(vec![
            ("memoryReference", Json::s("16392")),
            ("count", Json::i(8)),
        ]),
    ));
    assert_eq!(
        response(&out)
            .get("body")
            .and_then(|b| b.get("data"))
            .cloned(),
        Some(Json::s("QQAAAAAAAAA=")),
        "the read past the tape sees the 'A' written before the seek"
    );
}

/// The inverse of [`b64`], for the `fsImage` reply.
fn unb64(s: &str) -> Vec<u8> {
    const A: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let digits: Vec<u32> = s
        .bytes()
        .filter(|&c| c != b'=')
        .map(|c| A.iter().position(|&a| a == c).expect("base64 digit") as u32)
        .collect();
    let mut out = Vec::new();
    for chunk in digits.chunks(4) {
        let n = chunk
            .iter()
            .enumerate()
            .fold(0u32, |n, (i, d)| n | d << (18 - 6 * i));
        out.extend_from_slice(&n.to_be_bytes()[1..chunk.len()]);
    }
    out
}

/// The `vm_fs` files at the current stop, read through the `fsImage` request.
fn files(s: &mut DapServer, seq: i64) -> Vec<(String, Vec<u8>)> {
    let out = s.handle(&req(seq, "fsImage", Json::obj(vec![])));
    let image = response(&out)
        .get("body")
        .and_then(|b| b.get("image"))
        .and_then(|i| i.as_str())
        .map(unb64)
        .expect("an fsImage reply");
    temen_fs::decode_image(&image).expect("a decodable image").0
}

/// The `fsImage` request shows the files as of the current stop, and they rewind with the program:
/// none at entry, `f` = "A" once the write has run, none again after a seek back to before the open,
/// and `f` once more when the run passes the write again. A debugger's Files panel reads this.
#[test]
fn the_fs_image_request_shows_the_files_at_the_current_stop() {
    let mut s = DapServer::new();
    launch(&mut s, FILE_IO_SPREAD);
    assert!(files(&mut s, 3).is_empty(), "nothing written at entry");
    s.handle(&req(4, "seek", Json::obj(vec![("t", Json::i(3400))])));
    let written = vec![("f".to_string(), b"A".to_vec())];
    assert_eq!(files(&mut s, 5), written, "the written file");
    s.handle(&req(6, "seek", Json::obj(vec![("t", Json::i(1500))])));
    assert!(
        files(&mut s, 7).is_empty(),
        "a seek back before the open removes it"
    );
    s.handle(&req(8, "continue", Json::obj(vec![])));
    assert_eq!(files(&mut s, 9), written, "the file again at the end");
    s.handle(&req(10, "reverseContinue", Json::obj(vec![])));
    assert!(
        files(&mut s, 11).is_empty(),
        "and gone again back at the entry"
    );
}
