// Stage 4 PIC dynamic libraries (`.temeno` / PIC `.temen`) in the wasm32 browser engine (#3515).
//
// Proves end-to-end on the compiled `temen_browser.wasm` cdylib:
//   1. `temen_onramp_stage_pic_lib` accepts real object-dialect `.temeno` shared libraries
//      (`pg_libc.temeno`, `pg_heap.temeno`) as well as PIC libraries with mutable data, hitting
//      the compile-once cache on repeat staging.
//   2. A Stage 4 PIC root module dynamically links against a staged PIC library (`bump`),
//      skips unused staged libraries, and runs on `temen_coop_open(..., COOP_NO_REGIONS)` over
//      lazy `Region::Sparse` memory.
//   3. A parent with `temen_onramp_stage_memory_log2(29)` (512 MiB sparse root window) spawns
//      TWO concurrent detached Stage 4 PIC child vats (`child_a`, `child_b`) staged via
//      `temen_onramp_stage_module`, sharing the compile-once library code with isolated mutable
//      library data.
//
// Usage: node browser/browser-pic-test.mjs [temen_browser.wasm]
import { readFileSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { instantiateEngine } from './engine-imports.mjs';

const HERE = dirname(fileURLToPath(import.meta.url));
const WASM = process.argv[2] ?? join(HERE, 'target/wasm32-unknown-unknown/release/temen_browser.wasm');
const PG_LIBC = join(HERE, 'web/assets/pg_libc.temeno');
const PG_HEAP = join(HERE, 'web/assets/pg_heap.temeno');

if (!existsSync(WASM)) {
  console.log(`SKIP: the wasm32 cdylib not built (${WASM})`);
  process.exit(0);
}

const COOP_RUN_DONE = 0;
const COOP_NO_REGIONS = 4;

const mod = await WebAssembly.compile(readFileSync(WASM));
const shared = WebAssembly.Module.imports(mod).some((i) => i.kind === 'memory')
  ? new WebAssembly.Memory({ initial: 2048, maximum: 16384, shared: true })
  : null;
const ex = await instantiateEngine(mod, shared);
const memory = shared || ex.memory;
const is64 = ex.temen_abi_is64() === 1;
const N = (x) => (is64 ? BigInt(x) : Number(x));
const u8 = () => new Uint8Array(memory.buffer);
const enc = new TextEncoder();
const dec = new TextDecoder();

function put(bytes) {
  const p = ex.temen_alloc(N(bytes.length));
  u8().set(bytes, Number(p));
  return [p, bytes.length];
}

function parse(src, asUnit = false) {
  const b = enc.encode(src);
  const [p, n] = put(b);
  const ok = asUnit ? ex.temen_parse_unit(p, N(n)) : ex.temen_parse(p, N(n));
  ex.temen_dealloc(p, N(n));
  const out = u8().slice(Number(ex.temen_parse_ptr()), Number(ex.temen_parse_ptr()) + Number(ex.temen_parse_len()));
  if (ok !== 1) throw new Error(`temen_parse${asUnit ? '_unit' : ''} failed: ${dec.decode(out)}`);
  return out;
}

function stagePicLib(bytes) {
  const [p, n] = put(bytes);
  const rc = ex.temen_onramp_stage_pic_lib(p, N(n));
  ex.temen_dealloc(p, N(n));
  return Number(rc);
}

function stageModule(name, bytes) {
  const nb = enc.encode(name);
  const [np, nn] = put(nb);
  const [mp, mn] = put(bytes);
  const rc = ex.temen_onramp_stage_module(np, N(nn), mp, N(mn));
  ex.temen_dealloc(np, N(nn));
  ex.temen_dealloc(mp, N(mn));
  return Number(rc);
}

let failed = false;
const ok = (m) => console.log(`  ok: ${m}`);
const fail = (m) => { failed = true; console.log(`  FAIL: ${m}`); };

// 0. Real committed `.temeno` libraries decode & compile-once in wasm32.
if (existsSync(PG_LIBC) && existsSync(PG_HEAP)) {
  const pgLibc = new Uint8Array(readFileSync(PG_LIBC));
  const pgHeap = new Uint8Array(readFileSync(PG_HEAP));
  const r1 = stagePicLib(pgLibc);
  const r2 = stagePicLib(pgHeap);
  r1 === 0 && r2 === 0
    ? ok(`staged committed .temeno units (pg_libc ${pgLibc.length} B + pg_heap ${pgHeap.length} B)`)
    : fail(`staging committed .temeno units failed: ${r1}, ${r2}`);
}

// Stage 4 PIC library with mutable private data (`data.self 65536`, initialized to 5) exporting `bump_counter(delta: i64) -> i64`.
const libSrc = `
memory 18
data 65536 "\\x05\\x00\\x00\\x00\\x00\\x00\\x00\\x00"
export 0 func "bump_counter" 0
func (i64) -> (i64) {
block 0 (vdelta: i64) {
  vp = data.self 65536
  vold = i64.load vp
  vnew = i64.add vold vdelta
  i64.store vp vnew
  return vnew
}
}
`;
const decoySrc = `
memory 18
export 0 func "unused_decoy" 0
func () -> (i64) {
block 0 () {
  v0 = i64.const 999
  return v0
}
}
`;
const progSrc = (delta) => `
memory 18
type 0 func (i64) -> (i64)
import 0 func "bump_counter" 0
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  vd = i32.const 0
  v1 = i64.const ${delta}
  vr1 = call.sym 0 vd (v1)
  v2 = i64.const 1
  vr2 = call.sym 0 vd (v2)
  return vr2
}
}
`;
const parentSrc = `
memory 18
data 65536 "child_a"
data 65568 "child_b"
data 65600 "budget"
data 65632 "instantiator"
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  vinst_p = i64.const 65632
  vinst_n = i64.const 12
  vinst = self.resolve vinst_p vinst_n
  vb_p = i64.const 65600
  vb_n = i64.const 6
  vbud = self.resolve vb_p vb_n
  va_p = i64.const 65536
  va_n = i64.const 7
  vmoda = self.resolve va_p va_n
  vc_p = i64.const 65568
  vc_n = i64.const 7
  vmodb = self.resolve vc_p vc_n
  vrec = i64.const 65792
  vz32 = i32.const 0
  vneg1 = i32.const -1
  vz64 = i64.const 0
  i32.store vrec vz32 offset=0
  i32.store vrec vneg1 offset=4
  i32.store vrec vmoda offset=8
  i32.store vrec vbud offset=12
  i64.store vrec vz64 offset=16
  i64.store vrec vz64 offset=24
  i64.store vrec vz64 offset=32
  i64.store vrec vz64 offset=40
  i32.store vrec vneg1 offset=48
  i32.store vrec vz32 offset=52
  i64.store vrec vz64 offset=56
  vha = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  i32.store vrec vmodb offset=8
  vhb = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vsa, vra = call.cap 6 1 (i32) -> (i64, i64) vinst (vha)
  vsb, vrb = call.cap 6 1 (i32) -> (i64, i64) vinst (vhb)
  vk = i64.const 1000
  vt = i64.mul vra vk
  vsum = i64.add vt vrb
  return vsum
}
}
`;

const libBytes = parse(libSrc, true);
const decoyBytes = parse(decoySrc, true);
const rootBytes = parse(progSrc(10), true);
const childABytes = parse(progSrc(10), true);
const childBBytes = parse(progSrc(100), true);
const parentBytes = parse(parentSrc, false);

// 1. PIC root executable dynamically linked against `bump_counter` (skips unused `decoy` + `pg_libc`/`pg_heap`).
const rLib = stagePicLib(libBytes);
const rDecoy = stagePicLib(decoyBytes);
if (rLib !== 0 || rDecoy !== 0) {
  fail(`stagePicLib failed: lib=${rLib}, decoy=${rDecoy}`);
} else {
  const [mp, mn] = put(rootBytes);
  const opened = Number(ex.temen_coop_open(mp, N(mn), N(0), N(0), shared ? 1 : 0, N(0), N(0), COOP_NO_REGIONS));
  ex.temen_dealloc(mp, N(mn));
  if (opened !== 0) {
    fail(`PIC root temen_coop_open failed: ${opened} (status ${ex.temen_status()})`);
  } else {
    const ev = Number(ex.temen_coop_run());
    const val = Number(ex.temen_coop_value());
    ex.temen_coop_close();
    // 5 + 10 + 1 = 16.
    ev === COOP_RUN_DONE && val === 16
      ? ok(`PIC root linked shared lib and returned ${val} (wasm heap ${(memory.buffer.byteLength / 1048576).toFixed(1)} MiB)`)
      : fail(`PIC root returned ev=${ev}, val=${val} (expect DONE, 16)`);
  }
}

// 2. Concurrent detached PIC children sharing compile-once `lib` with isolated mutable data + 512 MiB sparse root window.
const rLib2 = stagePicLib(libBytes);
ex.temen_set_mem_grant(1024n * 1024n * 1024n);
ex.temen_onramp_stage_budget(-1n, -1n, -1n);
const rMem = Number(ex.temen_onramp_stage_memory_log2(29));
const rA = stageModule('child_a', childABytes);
const rB = stageModule('child_b', childBBytes);
if (rLib2 !== 0 || rMem !== 0 || rA !== 0 || rB !== 0) {
  fail(`staging PIC children failed: lib=${rLib2}, mem=${rMem}, a=${rA}, b=${rB}`);
} else {
  const [mp, mn] = put(parentBytes);
  const opened = Number(ex.temen_coop_open(mp, N(mn), N(0), N(0), shared ? 1 : 0, N(0), N(0), COOP_NO_REGIONS));
  ex.temen_dealloc(mp, N(mn));
  if (opened !== 0) {
    fail(`parent with PIC children failed to open: ${opened} (status ${ex.temen_status()})`);
  } else {
    const ev = Number(ex.temen_coop_run());
    const val = Number(ex.temen_coop_value());
    const trap = dec.decode(u8().slice(Number(ex.temen_trap_ptr()), Number(ex.temen_trap_ptr()) + Number(ex.temen_trap_len())));
    const fault = ex.temen_fault_addr();
    ex.temen_coop_close();
    // child_a: 6 + 10 = 16; child_b: 6 + 100 = 106; 16 * 1000 + 106 = 16106.
    ev === COOP_RUN_DONE && val === 16106
      ? ok(`concurrent PIC children isolated mutable lib data (returned ${val}, wasm heap ${(memory.buffer.byteLength / 1048576).toFixed(1)} MiB)`)
      : fail(`concurrent PIC children returned ev=${ev}, val=${val}, status=${ex.temen_status()}, trap=${JSON.stringify(trap)}, fault=${fault} (expect DONE, 16106)`);
  }
}

console.log(failed ? '\nFAIL' : '\nPASS');
process.exit(failed ? 1 : 0);
