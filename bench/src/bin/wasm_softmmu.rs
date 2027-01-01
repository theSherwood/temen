//! **Node/V8 `wasm32` SoftMMU PTE tier-up benchmark (`#3580`).**
//!
//! Compares raw `wasm32` modules against `temen-wasm-jit`'s unified 1-level 64 KiB-page SoftMMU
//! PTE lowering (`compile_module_softmmu`, `#3446`) on Node/V8 for identical compute and
//! memory-heavy kernels. Verifies exact result equality before timing and isolates per-iteration
//! compute via `(t(large) - t(small)) / (large - small)` best-of-N.
//!
//! Run from `bench/`:
//!   cargo run --release --bin wasm_softmmu

use std::process::Command;

struct SoftMmuKernel {
    name: &'static str,
    ir: &'static str,
    wat32: &'static str,
    small: i64,
    large: i64,
}

const KERNELS: &[SoftMmuKernel] = &[
    SoftMmuKernel {
        name: "alu",
        ir: "\
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.ge_s v5 v3
  br_if v6 3(v4) 2(v3, v4, v5)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i64.const 6364136223846793005
  v11 = i64.mul v8 v10
  v12 = i64.const 1442695040888963407
  v13 = i64.add v11 v12
  v14 = i64.add v13 v9
  v15 = i64.const 1
  v16 = i64.add v9 v15
  br 1(v7, v14, v16)
}
block 3 (v17: i64) {
  return v17
}
}
",
        wat32: r#"
(module
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $acc
          (i64.add
            (i64.add
              (i64.mul (local.get $acc) (i64.const 6364136223846793005))
              (i64.const 1442695040888963407))
            (local.get $i)))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
        small: 1_000,
        large: 2_000_000,
    },
    SoftMmuKernel {
        name: "memsum",
        ir: "\
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.ge_s v5 v3
  br_if v6 3(v4) 2(v3, v4, v5)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i64.const 1023
  v11 = i64.and v9 v10
  v12 = i64.const 8
  v13 = i64.mul v11 v12
  v14 = i64.const 16384
  v15 = i64.add v13 v14
  i64.store v15 v9
  v16 = i64.load v15
  v17 = i64.add v8 v16
  v18 = i64.const 1
  v19 = i64.add v9 v18
  br 1(v7, v17, v19)
}
block 3 (v20: i64) {
  return v20
}
}
",
        wat32: r#"
(module
  (memory 1)
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64) (local $addr i32)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $addr
          (i32.mul (i32.and (i32.wrap_i64 (local.get $i)) (i32.const 1023)) (i32.const 8)))
        (i64.store offset=16384 (local.get $addr) (local.get $i))
        (local.set $acc (i64.add (local.get $acc) (i64.load offset=16384 (local.get $addr))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
        small: 1_000,
        large: 2_000_000,
    },
    SoftMmuKernel {
        name: "scatter",
        ir: "\
memory 16
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = i64.const 0
  br 1(v0, v1, v2)
}
block 1 (v3: i64, v4: i64, v5: i64) {
  v6 = i64.ge_s v5 v3
  br_if v6 3(v4) 2(v3, v4, v5)
}
block 2 (v7: i64, v8: i64, v9: i64) {
  v10 = i64.const 2654435761
  v11 = i64.mul v9 v10
  v12 = i64.const 1023
  v13 = i64.and v11 v12
  v14 = i64.const 8
  v15 = i64.mul v13 v14
  v16 = i64.const 16384
  v17 = i64.add v15 v16
  i64.store v17 v9
  v18 = i64.const 2246822519
  v19 = i64.mul v9 v18
  v20 = i64.and v19 v12
  v21 = i64.mul v20 v14
  v22 = i64.add v21 v16
  v23 = i64.load v22
  v24 = i64.add v8 v23
  v25 = i64.const 1
  v26 = i64.add v9 v25
  br 1(v7, v24, v26)
}
block 3 (v27: i64) {
  return v27
}
}
",
        wat32: r#"
(module
  (memory 1)
  (func (export "run") (param $n i64) (result i64)
    (local $acc i64) (local $i i64)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (i64.store offset=16384
          (i32.mul (i32.and (i32.wrap_i64 (i64.mul (local.get $i) (i64.const 2654435761)))
                            (i32.const 1023))
                   (i32.const 8))
          (local.get $i))
        (local.set $acc (i64.add (local.get $acc)
          (i64.load offset=16384
            (i32.mul (i32.and (i32.wrap_i64 (i64.mul (local.get $i) (i64.const 2246822519)))
                              (i32.const 1023))
                     (i32.const 8)))))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (local.get $acc)))
"#,
        small: 1_000,
        large: 2_000_000,
    },
    SoftMmuKernel {
        name: "simd",
        ir: "\
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 0
  v2 = v128.const 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0 0
  br 1(v0, v1, v2)
}
block 1 (v0: i64, v1: i64, v2: v128) {
  v3 = i64.ge_s v1 v0
  br_if v3 2(v0, v1, v2) 3(v0, v1, v2)
}
block 2 (v0: i64, v1: i64, v2: v128) {
  v3 = i32x4.extract_lane 0 v2
  v4 = i32x4.extract_lane 1 v2
  v5 = i32.add v3 v4
  v6 = i32x4.extract_lane 2 v2
  v7 = i32x4.extract_lane 3 v2
  v8 = i32.add v6 v7
  v9 = i32.add v5 v8
  v10 = i64.extend_i32_u v9
  return v10
}
block 3 (v0: i64, v1: i64, v2: v128) {
  v3 = v128.const 1 0 0 0 2 0 0 0 3 0 0 0 4 0 0 0
  v4 = i32x4.add v2 v3
  v5 = i64.const 1
  v6 = i64.add v1 v5
  br 1(v0, v6, v4)
}
}
",
        wat32: r#"
(module
  (func (export "run") (param $n i64) (result i64)
    (local $i i64) (local $acc v128)
    (block $done
      (loop $loop
        (br_if $done (i64.ge_s (local.get $i) (local.get $n)))
        (local.set $acc (i32x4.add (local.get $acc) (v128.const i32x4 1 2 3 4)))
        (local.set $i (i64.add (local.get $i) (i64.const 1)))
        (br $loop)))
    (i64.extend_i32_u
      (i32.add
        (i32.add (i32x4.extract_lane 0 (local.get $acc)) (i32x4.extract_lane 1 (local.get $acc)))
        (i32.add (i32x4.extract_lane 2 (local.get $acc)) (i32x4.extract_lane 3 (local.get $acc)))))))
"#,
        small: 1_000,
        large: 5_000_000,
    },
];

const NODE_DRIVER: &str = r#"
import { readFileSync } from 'node:fs';
import { performance } from 'node:perf_hooks';

const [rawPath, softPath, smallS, largeS] = process.argv.slice(2);
const small = BigInt(smallS);
const large = BigInt(largeS);
const delta = Number(large - small);

const rawMod = await WebAssembly.compile(readFileSync(rawPath));
const rawInst = await WebAssembly.instantiate(rawMod);
const rawRun = rawInst.exports.run;

const softMod = await WebAssembly.compile(readFileSync(softPath));
const mem = new WebAssembly.Memory({ initial: 8 }); // 512 KiB
const WIN_BASE = 65536;    // 64 KiB aligned physical frame
const ENV_PTR = 256;       // fuel/tls env cell
const PTE_BASE = 131072;   // 1-level PTE table (u32 per 64 KiB page)
const dv = new DataView(mem.buffer);
// Map virtual page 0 -> physical frame WIN_BASE with PROT_RW (bits 0|1 = 3).
dv.setUint32(PTE_BASE, WIN_BASE | 3, true);

const softInst = await WebAssembly.instantiate(softMod, {
  env: {
    memory: mem,
    trap: (code) => { throw new Error(`temen trap ${code}`); },
    call_interp: () => { throw new Error('unexpected call_interp'); },
  },
});
if (softInst.exports.mapped) softInst.exports.mapped.value = 65536n;
if (softInst.exports.pagestate) softInst.exports.pagestate.value = PTE_BASE;
if (softInst.exports.fuel) softInst.exports.fuel.value = (1n << 60n);
if (softInst.exports.win) softInst.exports.win.value = WIN_BASE;
dv.setBigInt64(ENV_PTR, (1n << 60n), true);

const softEntry = softInst.exports.f0;
const softRun = (n) => {
  if (softInst.exports.fuel) softInst.exports.fuel.value = (1n << 60n);
  dv.setBigInt64(ENV_PTR, (1n << 60n), true);
  return softEntry(WIN_BASE, ENV_PTR, n);
};

// Correctness check before timing.
const rRaw = rawRun(small);
const rSoft = softRun(small);
if (rRaw !== rSoft) {
  console.error(`MISMATCH: raw=${rRaw} softmmu=${rSoft}`);
  process.exit(1);
}

// Warm up V8 TurboFan.
for (let i = 0; i < 3; i++) {
  rawRun(large);
  softRun(large);
}

const timeBest = (fn) => {
  let best = Infinity;
  for (let rep = 0; rep < 7; rep++) {
    const t0 = performance.now();
    fn(small);
    const t1 = performance.now();
    fn(large);
    const t2 = performance.now();
    const ns = ((t2 - t1) - (t1 - t0)) * 1e6 / delta;
    if (ns > 0 && ns < best) best = ns;
  }
  return best;
};

const rawNs = timeBest(rawRun);
const softNs = timeBest(softRun);
console.log(`${rawNs.toFixed(4)} ${softNs.toFixed(4)} ${rRaw}`);
"#;

fn main() {
    let node_ok = Command::new("node")
        .arg("--version")
        .output()
        .is_ok_and(|o| o.status.success());
    if !node_ok {
        eprintln!("wasm_softmmu: `node` not found on PATH — skipping");
        return;
    }

    let tmp = std::env::temp_dir().join(format!("temen_wasm_softmmu_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).expect("create tempdir");
    let driver_path = tmp.join("driver.mjs");
    std::fs::write(&driver_path, NODE_DRIVER).expect("write driver.mjs");

    println!("=== Node/V8 wasm32 SoftMMU PTE benchmark (#3580 / #3446) ===");
    println!(
        "{:<12} | {:>12} | {:>14} | {:>10} | check",
        "kernel", "raw_w32", "softmmu_w32", "ratio"
    );
    for k in KERNELS {
        let raw_wasm = wat::parse_str(k.wat32).expect("parse wat32");
        let m = temen_text::parse_module(k.ir).expect("parse ir");
        temen_verify::verify_module(&m).expect("verify ir");
        let (soft_wasm, _) =
            temen_wasm_jit::compile_module_softmmu(&m, false, false).expect("compile softmmu");

        let raw_path = tmp.join(format!("{}_raw.wasm", k.name));
        let soft_path = tmp.join(format!("{}_soft.wasm", k.name));
        std::fs::write(&raw_path, &raw_wasm).unwrap();
        std::fs::write(&soft_path, &soft_wasm).unwrap();

        let out = Command::new("node")
            .arg(&driver_path)
            .arg(&raw_path)
            .arg(&soft_path)
            .arg(k.small.to_string())
            .arg(k.large.to_string())
            .output()
            .expect("run node");
        if !out.status.success() {
            panic!(
                "node failed on {}:\n{}",
                k.name,
                String::from_utf8_lossy(&out.stderr)
            );
        }
        let line = String::from_utf8_lossy(&out.stdout);
        let parts: Vec<&str> = line.split_whitespace().collect();
        let raw_ns: f64 = parts[0].parse().unwrap();
        let soft_ns: f64 = parts[1].parse().unwrap();
        println!(
            "{:<12} | {:>9.3} ns | {:>11.3} ns | {:>9.2}x | ok",
            k.name,
            raw_ns,
            soft_ns,
            soft_ns / raw_ns
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}
