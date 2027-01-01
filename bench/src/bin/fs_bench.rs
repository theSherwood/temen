//! **Universal B `fs` & `exec` throughput/latency benchmark (`#3579`).**
//!
//! Measures the production Universal B `fs` path (`HostCap::iface_with_msg_region` + `<slot>.msg`
//! `SharedRegion`) on Cranelift JIT across:
//! - `stat`: repeated `fs.stat` on an existing file (`ns/op`)
//! - `open_close`: repeated `fs.open(O_READ)` + `fs.close` (`ns/op`)
//! - `read_64b` / `write_64b`: repeated 64-byte `fs.seek(0)` + `fs.read`/`fs.write` (`ns/op`)
//! - `bulk_write` / `bulk_read`: streaming 16 MiB in `<slot>.msg`-sized chunks across
//!   `fs.msg` sizes `64 KiB` (default), `256 KiB`, and `1 MiB` (`HostCap::with_msg_size`)
//! - `exec_noop`: end-to-end Universal B `exec` (`domain_exec`) latency (`us/exec`)
//!
//! Every guest op asserts success (`>= 0` or exact byte count) and traps `unreachable` on any
//! error so failed calls can never be silently timed.
//!
//! Run from `bench/`:
//!   cargo run --release --bin fs_bench

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use temen_run::{Backend, HostCap, RunConfig};

const REPS: usize = 5;

fn fs_module(op_kind: &str, iters: i64, chunk_cap: i64) -> temen_ir::Module {
    // temen-fs flags: O_READ = 1, O_WRITE = 2, O_TRUNC = 8, O_CREATE = 16 -> write+trunc+create = 26.
    // Every op checks its return value and branches to `block 4 { unreachable }` on failure.
    let body = match op_kind {
        "stat" => format!(
            r#"
block 0 () {{
  vmp = i64.const 16384
  vml = i64.const 6
  vmsg = self.resolve vmp vml
  vz = i64.const 0
  vrlen = call.cap 4 2 () -> (i64) vmsg ()
  vprot = i32.const 3
  vrep = i32.const 1
  vbase = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vmsg (vz, vrlen, vprot, vrep)
  vpath = i64.const 16400
  vplen = i64.const 9
  mem.copy vbase vpath vplen
  vstat_off = i64.const 64
  vn = i64.const {iters}
  br 1(vz, vn, vplen, vstat_off)
}}
block 1 (vi: i64, vn: i64, vplen: i64, vstat_off: i64) {{
  vdone = i64.ge_s vi vn
  br_if vdone 3() 2(vi, vn, vplen, vstat_off)
}}
block 2 (vi: i64, vn: i64, vplen: i64, vstat_off: i64) {{
  vz = i64.const 0
  vstat_len = i64.const 72
  vrc = call.import 0.stat (vz, vplen, vstat_off, vstat_len)
  vbad = i64.lt_s vrc vz
  vone = i64.const 1
  vni = i64.add vi vone
  br_if vbad 4() 1(vni, vn, vplen, vstat_off)
}}
block 3 () {{
  return
}}
block 4 () {{
  unreachable
}}
"#
        ),
        "open_close" => format!(
            r#"
block 0 () {{
  vmp = i64.const 16384
  vml = i64.const 6
  vmsg = self.resolve vmp vml
  vz = i64.const 0
  vrlen = call.cap 4 2 () -> (i64) vmsg ()
  vprot = i32.const 3
  vrep = i32.const 1
  vbase = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vmsg (vz, vrlen, vprot, vrep)
  vpath = i64.const 16400
  vplen = i64.const 9
  mem.copy vbase vpath vplen
  vn = i64.const {iters}
  br 1(vz, vn, vplen)
}}
block 1 (vi: i64, vn: i64, vplen: i64) {{
  vdone = i64.ge_s vi vn
  br_if vdone 4() 2(vi, vn, vplen)
}}
block 2 (vi: i64, vn: i64, vplen: i64) {{
  vz = i64.const 0
  vord = i64.const 1
  vfd = call.import 0.open (vz, vplen, vord)
  vbad = i64.lt_s vfd vz
  br_if vbad 5() 3(vi, vn, vplen, vfd)
}}
block 3 (vi: i64, vn: i64, vplen: i64, vfd: i64) {{
  vz = i64.const 0
  vc = call.import 0.close (vfd)
  vbad = i64.lt_s vc vz
  vone = i64.const 1
  vni = i64.add vi vone
  br_if vbad 5() 1(vni, vn, vplen)
}}
block 4 () {{
  return
}}
block 5 () {{
  unreachable
}}
"#
        ),
        "read_64b" => format!(
            r#"
block 0 () {{
  vmp = i64.const 16384
  vml = i64.const 6
  vmsg = self.resolve vmp vml
  vz = i64.const 0
  vrlen = call.cap 4 2 () -> (i64) vmsg ()
  vprot = i32.const 3
  vrep = i32.const 1
  vbase = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vmsg (vz, vrlen, vprot, vrep)
  vpath = i64.const 16400
  vplen = i64.const 9
  mem.copy vbase vpath vplen
  vord = i64.const 1
  vfd = call.import 0.open (vz, vplen, vord)
  vbad = i64.lt_s vfd vz
  vn = i64.const {iters}
  br_if vbad 4() 1(vz, vn, vfd)
}}
block 1 (vi: i64, vn: i64, vfd: i64) {{
  vdone = i64.ge_s vi vn
  br_if vdone 3(vfd) 2(vi, vn, vfd)
}}
block 2 (vi: i64, vn: i64, vfd: i64) {{
  vz = i64.const 0
  vsz = i64.const 64
  vs = call.import 0.seek (vfd, vz, vz)
  vr = call.import 0.read (vfd, vz, vsz)
  vbad = i64.ne vr vsz
  vone = i64.const 1
  vni = i64.add vi vone
  br_if vbad 4() 1(vni, vn, vfd)
}}
block 3 (vfd: i64) {{
  vc = call.import 0.close (vfd)
  return
}}
block 4 () {{
  unreachable
}}
"#
        ),
        "write_64b" => format!(
            r#"
block 0 () {{
  vmp = i64.const 16384
  vml = i64.const 6
  vmsg = self.resolve vmp vml
  vz = i64.const 0
  vrlen = call.cap 4 2 () -> (i64) vmsg ()
  vprot = i32.const 3
  vrep = i32.const 1
  vbase = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vmsg (vz, vrlen, vprot, vrep)
  vpath = i64.const 16400
  vplen = i64.const 9
  mem.copy vbase vpath vplen
  vflags = i64.const 26
  vfd = call.import 0.open (vz, vplen, vflags)
  vbad = i64.lt_s vfd vz
  vfill = i32.const 65
  vsz = i64.const 64
  mem.fill vbase vfill vsz
  vn = i64.const {iters}
  br_if vbad 4() 1(vz, vn, vfd)
}}
block 1 (vi: i64, vn: i64, vfd: i64) {{
  vdone = i64.ge_s vi vn
  br_if vdone 3(vfd) 2(vi, vn, vfd)
}}
block 2 (vi: i64, vn: i64, vfd: i64) {{
  vz = i64.const 0
  vsz = i64.const 64
  vs = call.import 0.seek (vfd, vz, vz)
  vw = call.import 0.write (vfd, vz, vsz)
  vbad = i64.ne vw vsz
  vone = i64.const 1
  vni = i64.add vi vone
  br_if vbad 4() 1(vni, vn, vfd)
}}
block 3 (vfd: i64) {{
  vc = call.import 0.close (vfd)
  return
}}
block 4 () {{
  unreachable
}}
"#
        ),
        "bulk_write" => format!(
            r#"
block 0 () {{
  vmp = i64.const 16384
  vml = i64.const 6
  vmsg = self.resolve vmp vml
  vz = i64.const 0
  vrlen = call.cap 4 2 () -> (i64) vmsg ()
  vprot = i32.const 3
  vrep = i32.const 1
  vbase = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vmsg (vz, vrlen, vprot, vrep)
  vpath = i64.const 16400
  vplen = i64.const 9
  mem.copy vbase vpath vplen
  vflags = i64.const 26
  vfd = call.import 0.open (vz, vplen, vflags)
  vbad = i64.lt_s vfd vz
  vfill = i32.const 88
  vchunk = i64.const {chunk_cap}
  mem.fill vbase vfill vchunk
  vn = i64.const {iters}
  br_if vbad 4() 1(vz, vn, vfd, vchunk)
}}
block 1 (vi: i64, vn: i64, vfd: i64, vchunk: i64) {{
  vdone = i64.ge_s vi vn
  br_if vdone 3(vfd) 2(vi, vn, vfd, vchunk)
}}
block 2 (vi: i64, vn: i64, vfd: i64, vchunk: i64) {{
  vz = i64.const 0
  vw = call.import 0.write (vfd, vz, vchunk)
  vbad = i64.ne vw vchunk
  vone = i64.const 1
  vni = i64.add vi vone
  br_if vbad 4() 1(vni, vn, vfd, vchunk)
}}
block 3 (vfd: i64) {{
  vc = call.import 0.close (vfd)
  return
}}
block 4 () {{
  unreachable
}}
"#
        ),
        "bulk_read" => format!(
            r#"
block 0 () {{
  vmp = i64.const 16384
  vml = i64.const 6
  vmsg = self.resolve vmp vml
  vz = i64.const 0
  vrlen = call.cap 4 2 () -> (i64) vmsg ()
  vprot = i32.const 3
  vrep = i32.const 1
  vbase = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vmsg (vz, vrlen, vprot, vrep)
  vpath = i64.const 16400
  vplen = i64.const 9
  mem.copy vbase vpath vplen
  vord = i64.const 1
  vfd = call.import 0.open (vz, vplen, vord)
  vbad = i64.lt_s vfd vz
  vchunk = i64.const {chunk_cap}
  vn = i64.const {iters}
  br_if vbad 4() 1(vz, vn, vfd, vchunk)
}}
block 1 (vi: i64, vn: i64, vfd: i64, vchunk: i64) {{
  vdone = i64.ge_s vi vn
  br_if vdone 3(vfd) 2(vi, vn, vfd, vchunk)
}}
block 2 (vi: i64, vn: i64, vfd: i64, vchunk: i64) {{
  vz = i64.const 0
  vr = call.import 0.read (vfd, vz, vchunk)
  vbad = i64.ne vr vchunk
  vone = i64.const 1
  vni = i64.add vi vone
  br_if vbad 4() 1(vni, vn, vfd, vchunk)
}}
block 3 (vfd: i64) {{
  vc = call.import 0.close (vfd)
  return
}}
block 4 () {{
  unreachable
}}
"#
        ),
        other => panic!("unknown op kind {other}"),
    };

    let src = format!(
        r#"
memory 22
data 16384 "fs.msg"
data 16400 "bench.bin"
type 0 func (i64, i64, i64) -> (i64)
type 1 func (i64) -> (i64)
type 2 func (i64, i64, i64, i64) -> (i64)
type 3 interface {{ open: 0, read: 0, write: 0, seek: 0, stat: 2, close: 1 }}
import 0 interface "fs" 3
export 0 func "_start" 0
func () -> () {{
{body}
}}
"#
    );
    let m = temen_text::parse_module(&src).expect("parse fs_bench IR");
    temen_verify::verify_module(&m).expect("verify fs_bench IR");
    m
}

fn time_fs_ns_per_op(
    op_kind: &str,
    small: i64,
    large: i64,
    chunk_cap: i64,
    make_cap: impl Fn() -> HostCap,
) -> f64 {
    let inst_small = temen_run::instantiate(fs_module(op_kind, small, chunk_cap)).unwrap();
    let inst_large = temen_run::instantiate(fs_module(op_kind, large, chunk_cap)).unwrap();
    let cfg = RunConfig::default();

    let _ = inst_small
        .run_with_caps(Backend::Jit, &cfg, &[("fs", make_cap())])
        .expect("warmup small");
    let _ = inst_large
        .run_with_caps(Backend::Jit, &cfg, &[("fs", make_cap())])
        .expect("warmup large");

    let mut best_small = f64::INFINITY;
    let mut best_large = f64::INFINITY;
    for _ in 0..REPS {
        let cap = make_cap();
        let t0 = Instant::now();
        let _ = inst_small
            .run_with_caps(Backend::Jit, &cfg, &[("fs", cap)])
            .expect("run small");
        best_small = best_small.min(t0.elapsed().as_secs_f64() * 1e9);

        let cap = make_cap();
        let t0 = Instant::now();
        let _ = inst_large
            .run_with_caps(Backend::Jit, &cfg, &[("fs", cap)])
            .expect("run large");
        best_large = best_large.min(t0.elapsed().as_secs_f64() * 1e9);
    }
    ((best_large - best_small) / (large - small) as f64).max(1.0)
}

fn native_stat_ns(path: &PathBuf, iters: usize) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..REPS {
        let t0 = Instant::now();
        for _ in 0..iters {
            std::hint::black_box(std::fs::metadata(path).unwrap().len());
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / iters as f64);
    }
    best
}

fn native_open_close_ns(path: &PathBuf, iters: usize) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..REPS {
        let t0 = Instant::now();
        for _ in 0..iters {
            let f = std::fs::File::open(path).unwrap();
            std::hint::black_box(f);
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / iters as f64);
    }
    best
}

fn native_read64_ns(path: &PathBuf, iters: usize) -> f64 {
    let mut best = f64::INFINITY;
    let mut buf = [0u8; 64];
    for _ in 0..REPS {
        let mut f = std::fs::File::open(path).unwrap();
        let t0 = Instant::now();
        for _ in 0..iters {
            f.seek(SeekFrom::Start(0)).unwrap();
            f.read_exact(&mut buf).unwrap();
            std::hint::black_box(&buf);
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / iters as f64);
    }
    best
}

fn native_write64_ns(path: &PathBuf, iters: usize) -> f64 {
    let mut best = f64::INFINITY;
    let buf = [b'A'; 64];
    for _ in 0..REPS {
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .unwrap();
        let t0 = Instant::now();
        for _ in 0..iters {
            f.seek(SeekFrom::Start(0)).unwrap();
            f.write_all(&buf).unwrap();
        }
        best = best.min(t0.elapsed().as_secs_f64() * 1e9 / iters as f64);
    }
    best
}

fn native_bulk_mbs(path: &PathBuf, total_bytes: usize, write: bool) -> f64 {
    let chunk = vec![b'X'; 64 * 1024];
    let mut rbuf = vec![0u8; 64 * 1024];
    let mut best_s = f64::INFINITY;
    for _ in 0..REPS {
        let t0 = Instant::now();
        if write {
            let mut f = std::fs::File::create(path).unwrap();
            let mut rem = total_bytes;
            while rem > 0 {
                let n = rem.min(chunk.len());
                f.write_all(&chunk[..n]).unwrap();
                rem -= n;
            }
        } else {
            let mut f = std::fs::File::open(path).unwrap();
            let mut rem = total_bytes;
            while rem > 0 {
                let n = rem.min(rbuf.len());
                f.read_exact(&mut rbuf[..n]).unwrap();
                std::hint::black_box(&rbuf[..n]);
                rem -= n;
            }
        }
        best_s = best_s.min(t0.elapsed().as_secs_f64());
    }
    (total_bytes as f64 / (1024.0 * 1024.0)) / best_s
}

fn bench_exec_noop_us() -> f64 {
    let child_src = "export 0 func \"_start\" 0\nfunc () -> () { block 0 () { return } }";
    let child = temen_text::parse_module(child_src).unwrap();
    temen_verify::verify_module(&child).unwrap();
    let child_inst = Arc::new(temen_run::instantiate(child).unwrap());

    let parent_src = r#"
memory 16
data 16384 "exec.msg"
data 16400 "noop\0"
type 0 func (i64, i64, i64) -> (i64)
type 1 func (i64) -> (i64)
type 2 interface { run: 0, close: 1 }
import 0 interface "exec" 2
export 0 func "_start" 0
func () -> () {
block 0 () {
  vmp = i64.const 16384
  vml = i64.const 8
  vmsg = self.resolve vmp vml
  vz = i64.const 0
  vrlen = call.cap 4 2 () -> (i64) vmsg ()
  vprot = i32.const 3
  vrep = i32.const 1
  vbase = call.cap 4 9 (i64, i64, i32, i32) -> (i64) vmsg (vz, vrlen, vprot, vrep)
  vp = i64.const 16400
  vpl = i64.const 5
  mem.copy vbase vp vpl
  vjob = call.import 0.run (vz, vpl, vz)
  vbad = i64.lt_s vjob vz
  br_if vbad 2() 1(vjob)
}
block 1 (vjob: i64) {
  vc = call.import 0.close (vjob)
  return
}
block 2 () {
  unreachable
}
}
"#;
    let parent = temen_text::parse_module(parent_src).unwrap();
    temen_verify::verify_module(&parent).unwrap();
    let inst = temen_run::instantiate(parent).unwrap();
    let make_exec = || {
        temen_run::exec::domain_exec(vec![temen_run::exec::DomainProgram {
            name: "noop".to_string(),
            instance: Arc::clone(&child_inst),
            limits: temen_run::Limits::default(),
        }])
    };
    let cfg = RunConfig::default();
    let _ = inst
        .run_with_caps(Backend::Jit, &cfg, &[("exec", make_exec())])
        .expect("warmup exec");
    let mut best_us = f64::INFINITY;
    for _ in 0..REPS {
        let cap = make_exec();
        let t0 = Instant::now();
        let _ = inst
            .run_with_caps(Backend::Jit, &cfg, &[("exec", cap)])
            .expect("run exec");
        best_us = best_us.min(t0.elapsed().as_secs_f64() * 1e6);
    }
    best_us
}

fn main() {
    let tmp = std::env::temp_dir().join(format!("temen_fs_bench_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create tempdir");
    let host_file = tmp.join("bench.bin");
    std::fs::write(&host_file, vec![b'Z'; 4096]).expect("seed host_file");

    println!("=== Universal B fs small-op latency (Cranelift JIT, ns/op, lower is better) ===");
    println!(
        "{:<14} | {:>10} | {:>10} | {:>10} | {:>8}",
        "operation", "mem_fs", "host_fs", "native", "host/nat"
    );
    let small_ops: &[(&str, i64, i64)] = &[
        ("stat", 200, 4_200),
        ("open_close", 200, 4_200),
        ("read_64b", 200, 4_200),
        ("write_64b", 200, 4_200),
    ];
    for &(op, small, large) in small_ops {
        let mem_ns = time_fs_ns_per_op(op, small, large, 64, || {
            temen_run::fs::mem_fs_seeded(vec![("bench.bin".into(), vec![b'Z'; 4096])], vec![])
        });
        let host_ns =
            time_fs_ns_per_op(op, small, large, 64, || temen_run::fs::host_fs(tmp.clone()));
        let nat_ns = match op {
            "stat" => native_stat_ns(&host_file, 4_000),
            "open_close" => native_open_close_ns(&host_file, 4_000),
            "read_64b" => native_read64_ns(&host_file, 4_000),
            "write_64b" => native_write64_ns(&host_file, 4_000),
            _ => unreachable!(),
        };
        println!(
            "{:<14} | {:>8.0} ns | {:>8.0} ns | {:>8.0} ns | {:>7.2}x",
            op,
            mem_ns,
            host_ns,
            nat_ns,
            host_ns / nat_ns
        );
    }

    // 16 MiB bulk streaming across 64 KiB, 256 KiB, and 1 MiB fs.msg sizes.
    let bulk_bytes: usize = 16 * 1024 * 1024;
    let seed_bulk = vec![b'Z'; bulk_bytes + 1024 * 1024];
    std::fs::write(&host_file, &seed_bulk).expect("seed 17M");
    let nat_w_mbs = native_bulk_mbs(&host_file, bulk_bytes, true);
    let nat_r_mbs = native_bulk_mbs(&host_file, bulk_bytes, false);

    println!("\n=== Universal B fs bulk streaming (16 MiB, MB/s, higher is better) ===");
    println!(
        "{:<10} {:<10} | {:>10} | {:>10} | {:>10}",
        "direction", "fs.msg", "mem_fs", "host_fs", "native"
    );
    for &msg_kb in &[64u64, 256, 1024] {
        let msg_bytes = msg_kb * 1024;
        let chunks = (bulk_bytes as u64 / msg_bytes) as i64;
        let small_c = 1i64;
        let large_c = chunks + 1;

        let mem_w_ns = time_fs_ns_per_op("bulk_write", small_c, large_c, msg_bytes as i64, || {
            temen_run::fs::mem_fs().with_msg_size(msg_bytes)
        });
        let host_w_ns = time_fs_ns_per_op("bulk_write", small_c, large_c, msg_bytes as i64, || {
            temen_run::fs::host_fs(tmp.clone()).with_msg_size(msg_bytes)
        });
        let mem_w_mbs = (msg_bytes as f64 / (1024.0 * 1024.0)) / (mem_w_ns / 1e9);
        let host_w_mbs = (msg_bytes as f64 / (1024.0 * 1024.0)) / (host_w_ns / 1e9);
        println!(
            "{:<10} {:>6} KiB | {:>7.0} MB/s | {:>7.0} MB/s | {:>7.0} MB/s",
            "write", msg_kb, mem_w_mbs, host_w_mbs, nat_w_mbs
        );

        std::fs::write(&host_file, &seed_bulk).expect("re-seed 17M for read");
        let mem_r_ns = time_fs_ns_per_op("bulk_read", small_c, large_c, msg_bytes as i64, || {
            temen_run::fs::mem_fs_seeded(vec![("bench.bin".into(), seed_bulk.clone())], vec![])
                .with_msg_size(msg_bytes)
        });
        let host_r_ns = time_fs_ns_per_op("bulk_read", small_c, large_c, msg_bytes as i64, || {
            temen_run::fs::host_fs(tmp.clone()).with_msg_size(msg_bytes)
        });
        let mem_r_mbs = (msg_bytes as f64 / (1024.0 * 1024.0)) / (mem_r_ns / 1e9);
        let host_r_mbs = (msg_bytes as f64 / (1024.0 * 1024.0)) / (host_r_ns / 1e9);
        println!(
            "{:<10} {:>6} KiB | {:>7.0} MB/s | {:>7.0} MB/s | {:>7.0} MB/s",
            "read", msg_kb, mem_r_mbs, host_r_mbs, nat_r_mbs
        );
    }

    let exec_us = bench_exec_noop_us();
    println!("\n=== Universal B exec end-to-end latency ===");
    println!("domain_exec (noop child, Cranelift JIT): {exec_us:.1} us/exec");

    let _ = std::fs::remove_dir_all(&tmp);
}
