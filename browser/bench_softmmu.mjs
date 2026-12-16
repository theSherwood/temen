// #3445 — 64 KiB-page 1-level SoftMMU benchmark (Node.js / V8 TurboFan half).
//
// Run after `cargo run --release -p temen-wasm-jit --example softmmu_bench_emit`:
//   node browser/bench_softmmu.mjs target/softmmu_bench
import { readFileSync } from 'node:fs';
import { performance } from 'node:perf_hooks';
import { join } from 'node:path';

const dir = process.argv[2] ?? 'target/softmmu_bench';
const manifest = JSON.parse(readFileSync(join(dir, 'manifest.json'), 'utf8'));

const WIN_SIZE = 1 << manifest.win_log2; // 16 MiB
const PAGE_SIZE = 65536;
const NUM_PAGES = WIN_SIZE / PAGE_SIZE;
const ENV_PTR = 1024;
const WIN_BASE = 0x1_0000;
const TABLE_BASE = WIN_BASE + WIN_SIZE;
const FUEL = 1n << 61n;

function seedMemory(buf, mode) {
  const dv = new DataView(buf);
  const start = WIN_BASE + 65536;
  for (let i = 0; i < 1_000_000; i++) {
    const off = start + i * 8;
    if (off + 8 <= WIN_BASE + WIN_SIZE) {
      const v = BigInt.asUintN(64, BigInt(i) * 0x9E3779B97F4A7C15n);
      dv.setBigUint64(off, v, true);
    }
  }
  // 2 MiB pointer-chase random permutation cycle at 10 MiB..12 MiB (disjoint from 64 KiB..8.1 MiB seq_store).
  const chaseBase = 10 * 1024 * 1024;
  const nNodes = 262_144;
  const perm = new Int32Array(nNodes);
  for (let i = 0; i < nNodes; i++) perm[i] = i;
  let s = 0x123456789ABCDEF1n;
  for (let i = nNodes - 1; i >= 1; i--) {
    s = BigInt.asUintN(64, s * 6364136223846793005n + 1442695040888963407n);
    const j = Number((s >> 33n) % BigInt(i + 1));
    const t = perm[i];
    perm[i] = perm[j];
    perm[j] = t;
  }
  for (let i = 0; i < nNodes; i++) {
    const curVa = chaseBase + perm[i] * 8;
    const nxtVa = BigInt(chaseBase + perm[(i + 1) % nNodes] * 8);
    dv.setBigUint64(WIN_BASE + curVa, nxtVa, true);
  }
  if (mode === 'paged16') {
    const u8 = new Uint8Array(buf, TABLE_BASE, NUM_PAGES);
    u8[0] = 0;
    u8.fill(1, 1);
  } else if (mode === 'softmmu' || mode === 'softmmu_aligned') {
    const u32 = new Uint32Array(buf, TABLE_BASE, NUM_PAGES);
    u32[0] = 0;
    for (let vpn = 1; vpn < NUM_PAGES; vpn++) {
      u32[vpn] = ((WIN_BASE + vpn * PAGE_SIZE) | 3) >>> 0;
    }
  }
}

async function instantiate(file, mode) {
  const bytes = readFileSync(join(dir, file));
  const pages = Math.ceil((TABLE_BASE + NUM_PAGES * 4 + 65536) / 65536);
  const memory = new WebAssembly.Memory({ initial: pages });
  seedMemory(memory.buffer, mode);
  const { instance } = await WebAssembly.instantiate(bytes, {
    env: {
      memory,
      trap: (code) => { throw new Error(`guest trap ${code}`); },
      call_interp: () => { throw new Error('unexpected call_interp'); },
    },
  });
  const ex = instance.exports;
  ex.mapped.value = BigInt(WIN_SIZE);
  if (ex.pagestate) ex.pagestate.value = TABLE_BASE;
  return { ex, memory };
}

const flat = await instantiate('flat.wasm', 'flat');
const paged = await instantiate('paged16.wasm', 'paged16');
const soft = await instantiate('softmmu.wasm', 'softmmu');
const softAl = await instantiate('softmmu_aligned.wasm', 'softmmu_aligned');

const REPS = 5;
const CASES = [
  ['compute',        0, 20_000_000, 12345n],
  ['seq_load_8m',    1, 20_000_000, 1_048_575n],
  ['seq_store_8m',   2, 20_000_000, 1_048_575n],
  ['struct_8fld',    3,  5_000_000, 65536n],
  ['struct_unalign', 3,  5_000_000, 65536n + 3n],
  ['bulk_256k',      4,      5_000, 65536n],
  ['rand_load_8m',   5, 10_000_000, 1_048_575n],
  ['ptr_chase_2m',   6, 10_000_000, BigInt(10 * 1024 * 1024)],
];

function bench(inst, func, n, arg1) {
  const f = inst.ex[`f${func}`];
  const warmN = n > 100_000 ? 50_000n : 50n;
  inst.ex.fuel.value = FUEL;
  f(WIN_BASE, ENV_PTR, warmN, arg1);
  // Second warmup ensures V8 TurboFan tier-up finishes before timing.
  inst.ex.fuel.value = FUEL;
  f(WIN_BASE, ENV_PTR, BigInt(Math.min(n, 2_000_000)), arg1);

  let best = Infinity;
  let sum = 0n;
  for (let r = 0; r < REPS; r++) {
    inst.ex.fuel.value = FUEL;
    const t0 = performance.now();
    sum = f(WIN_BASE, ENV_PTR, BigInt(n), arg1);
    const ns = ((performance.now() - t0) * 1e6) / n;
    if (ns < best) best = ns;
  }
  return { ns: best, sum };
}

console.log(`\n=== V8 TurboFan (${process.version}) benchmark (ns/iter, min of ${REPS}) ===`);
console.log(
  `${'kernel'.padEnd(16)}${'flat'.padStart(10)}${'paged16'.padStart(10)}${'p/f'.padStart(7)}${'softmmu'.padStart(10)}${'s/f'.padStart(7)}${'soft_al'.padStart(10)}${'sa/f'.padStart(7)}`
);
let allOk = true;
for (const [name, func, n, arg1] of CASES) {
  const rf = bench(flat, func, n, arg1);
  const rp = bench(paged, func, n, arg1);
  const rs = bench(soft, func, n, arg1);
  const ra = bench(softAl, func, n, arg1);
  const ok = rf.sum === rp.sum && rf.sum === rs.sum && rf.sum === ra.sum;
  allOk = allOk && ok;
  console.log(
    `${name.padEnd(16)}${(rf.ns.toFixed(2) + 'ns').padStart(10)}${(rp.ns.toFixed(2) + 'ns').padStart(10)}${((rp.ns / rf.ns).toFixed(2) + 'x').padStart(7)}${(rs.ns.toFixed(2) + 'ns').padStart(10)}${((rs.ns / rf.ns).toFixed(2) + 'x').padStart(7)}${(ra.ns.toFixed(2) + 'ns').padStart(10)}${((ra.ns / rf.ns).toFixed(2) + 'x').padStart(7)}${ok ? '' : ' MISMATCH'}`
  );
}

console.log(`\n=== V8 WebAssembly.compile latency on real .temen assets (median of 5, ms) ===`);
console.log(
  `${'asset'.padEnd(18)}${'flat_ms'.padStart(10)}${'paged_ms'.padStart(10)}${'soft_ms'.padStart(10)}${'s/f'.padStart(7)}${'soft_al'.padStart(10)}`
);
async function timeCompile(file) {
  const bytes = readFileSync(join(dir, file));
  const times = [];
  for (let i = 0; i < 5; i++) {
    const t0 = performance.now();
    await WebAssembly.compile(bytes);
    times.push(performance.now() - t0);
  }
  times.sort((a, b) => a - b);
  return times[2];
}
for (const asset of manifest.assets) {
  const cf = await timeCompile(`${asset}_flat.wasm`);
  const cp = await timeCompile(`${asset}_paged16.wasm`);
  const cs = await timeCompile(`${asset}_softmmu.wasm`);
  const ca = await timeCompile(`${asset}_softmmu_al.wasm`);
  console.log(
    `${asset.padEnd(18)}${(cf.toFixed(1) + 'ms').padStart(10)}${(cp.toFixed(1) + 'ms').padStart(10)}${(cs.toFixed(1) + 'ms').padStart(10)}${((cs / cf).toFixed(2) + 'x').padStart(7)}${(ca.toFixed(1) + 'ms').padStart(10)}`
  );
}

if (!allOk) {
  console.error('FAIL: checksum mismatch');
  process.exit(1);
}
console.log('\nAll checksums matched across flat / paged16 / softmmu / softmmu_aligned.');
