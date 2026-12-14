// V8 (Node) end-to-end check of the **persistent Postgres session across a snapshot/reboot**, driving
// the *shipping wasm artifact* through the exact FFI the browser console uses (`temen_pg_open` /
// `temen_pg_query` / `temen_pg_snapshot` / `temen_pg_close`). The native `pg_snapshot_roundtrip` test proves
// the Rust logic; this proves the same round-trip survives the wasm boundary (reserved-window engine,
// shared linear memory, the snapshot buffer ABI `play.js` reads).
//
//   node pg_snapshot_test.mjs [temen_browser.wasm] [postgres_resolved.temen] [pgdata.img]
//
// Boots the backend twice (a few seconds each). Exits 0 on success, 1 on any mismatch.
import { readFileSync } from 'node:fs';
import { instantiateEngine } from './engine-imports.mjs';

const wasmPath = process.argv[2] ?? 'target/wasm32-unknown-unknown/release/temen_browser.wasm';
const modPath = process.argv[3] ?? 'web/assets/postgres_resolved.temen';
const imgPath = process.argv[4] ?? 'web/assets/pgdata.img';

const mod = await WebAssembly.compile(readFileSync(wasmPath));
// The threads build imports its linear memory as a shared memory (same shape as web/par.js). A plain
// build owns its own memory and ignores the import; pass one unconditionally so both work.
const memory = new WebAssembly.Memory({ initial: 2048, maximum: 16384, shared: true });
const ex = await instantiateEngine(mod, memory);
const is64 = ex.temen_abi_is64() === 1;
const N = (x) => (is64 ? BigInt(x) : Number(x));
const put = (bytes) => {
  const p = ex.temen_alloc(N(bytes.length));
  new Uint8Array(memory.buffer).set(bytes, Number(p));
  return p;
};
const readStdout = () => {
  const p = Number(ex.temen_stdout_ptr());
  const l = Number(ex.temen_stdout_len());
  return p && l ? Buffer.from(new Uint8Array(memory.buffer, p, l)).toString() : '';
};
const fail = (m) => {
  console.error(`FAIL: ${m}`);
  process.exit(1);
};

const modBytes = readFileSync(modPath);
async function drivePgTimers(rc) {
  let out = readStdout();
  while (rc === 1) {
    const ns = BigInt(ex.temen_pg_idle_timer());
    const ms = ns > 0n ? Number(ns / 1_000_000n) : 0;
    const t0 = performance.now();
    await new Promise((r) => setTimeout(r, ms));
    const elapsedNs = BigInt(Math.max(1, Math.round((performance.now() - t0) * 1e6)));
    ex.temen_pg_pass_time(elapsedNs > ns ? elapsedNs : ns);
    rc = Number(ex.temen_pg_resume());
    out += readStdout();
  }
  return { rc, out };
}
async function open(imgBytes) {
  const modP = put(modBytes);
  const imgP = put(imgBytes);
  const rc0 = Number(ex.temen_pg_open(modP, N(modBytes.length), imgP, N(imgBytes.length)));
  ex.temen_dealloc(modP, N(modBytes.length));
  ex.temen_dealloc(imgP, N(imgBytes.length));
  return drivePgTimers(rc0);
}
async function query(sql) {
  const b = Buffer.from(sql.endsWith('\n') ? sql : sql + '\n');
  const p = put(b);
  const rc0 = Number(ex.temen_pg_query(p, N(b.length)));
  ex.temen_dealloc(p, N(b.length));
  return drivePgTimers(rc0);
}

// 1) Boot from the pristine image.
const boot = await open(readFileSync(imgPath));
if (boot.rc !== 0) fail(`initial boot: status ${ex.temen_status()}`);
if (!boot.out.includes('backend>')) fail('no prompt after boot');
console.error('booted pristine backend');

// 2) Create + insert a sentinel row.
if ((await query('CREATE TABLE persist_probe (x int);')).rc !== 0) fail(`CREATE: status ${ex.temen_status()}`);
if ((await query('INSERT INTO persist_probe VALUES (424242);')).rc !== 0) fail(`INSERT: status ${ex.temen_status()}`);
console.error('created table + inserted row');

// 3) Snapshot the live data dir, copy the image out, tear the backend down.
if (Number(ex.temen_pg_snapshot()) !== 0) fail('snapshot');
const sp = Number(ex.temen_pg_snapshot_ptr());
const sl = Number(ex.temen_pg_snapshot_len());
if (!sp || !sl) fail('empty snapshot image');
const snapshot = Buffer.from(new Uint8Array(memory.buffer, sp, sl)); // copy before reopen
console.error(`snapshot image ${sl} B`);
ex.temen_pg_close();

// 4) Reboot a fresh backend from the snapshot (recovery runs here).
if ((await open(snapshot)).rc !== 0) fail(`reboot from snapshot: status ${ex.temen_status()}`);
console.error('rebooted from snapshot');

// 5) The row survives.
const { rc, out } = await query('SELECT x FROM persist_probe;');
if (rc !== 0) fail(`SELECT after reboot: status ${ex.temen_status()}`);
if (out.includes('ERROR')) fail(`SELECT errored:\n${out}`);
if (!out.includes('424242')) fail(`row did not survive; SELECT output:\n${out}`);
ex.temen_pg_close();

console.log('OK: Postgres session survived snapshot → close → reboot (row 424242 recovered)');
