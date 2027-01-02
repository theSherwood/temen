// Persistent IndexedDB cache for browser wasm-JIT emitted modules and Stage 4 PIC libraries (#3589).
//
// Shared by both Executor 2 (`par.js`) and Executor 1 (`coop`, `worker.mjs`) so cold-emitted Wasm
// bytes + compact eligibility/PIC metadata persist across page reloads, keyed by
// `(temen_wasm_cache_version(), kind, digest256, flags, page_log2)`.
//
// Fails soft (no-op) when `indexedDB` is unavailable (e.g. Node.js or restricted private contexts).

const DB_NAME = 'temen-emit-cache-v1';
const STORE_NAME = 'entries';
const RECORD_BYTES = 72; // [kind: u8, digest: 32, flags: u8, page_log2: u8, emit_key: 37]

let dbPromise = null;

function openDb() {
  if (typeof indexedDB === 'undefined') return Promise.resolve(null);
  if (dbPromise) return dbPromise;
  dbPromise = new Promise((resolve) => {
    try {
      const req = indexedDB.open(DB_NAME, 1);
      req.onupgradeneeded = () => {
        const db = req.result;
        if (!db.objectStoreNames.contains(STORE_NAME)) {
          db.createObjectStore(STORE_NAME);
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
      req.onblocked = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
  return dbPromise;
}

function bytesToHex(bytes) {
  let out = '';
  for (let i = 0; i < bytes.length; i++) {
    out += bytes[i].toString(16).padStart(2, '0');
  }
  return out;
}

function idbGetMany(db, keys) {
  if (!db || !keys.length) return Promise.resolve(new Map());
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readonly');
      const store = tx.objectStore(STORE_NAME);
      const out = new Map();
      let remaining = keys.length;
      for (const k of keys) {
        const req = store.get(k);
        req.onsuccess = () => {
          if (req.result && req.result.wasm && req.result.meta) {
            out.set(k, req.result);
          }
          if (--remaining === 0) resolve(out);
        };
        req.onerror = () => {
          if (--remaining === 0) resolve(out);
        };
      }
      tx.onerror = () => resolve(out);
      tx.onabort = () => resolve(out);
    } catch {
      resolve(new Map());
    }
  });
}

function idbPutMany(db, entries) {
  if (!db || !entries.length) return Promise.resolve();
  return new Promise((resolve) => {
    try {
      const tx = db.transaction(STORE_NAME, 'readwrite');
      const store = tx.objectStore(STORE_NAME);
      for (const [k, val] of entries) {
        store.put(val, k);
      }
      tx.oncomplete = () => resolve();
      tx.onerror = () => resolve();
      tx.onabort = () => resolve();
    } catch {
      resolve();
    }
  });
}

/**
 * Look up all currently staged modules & PIC libraries in IndexedDB, seed Rust's
 * `MODULE_WASM_CACHE` / `PIC_WASM_CACHE` for every hit, and optionally pre-compile every hit's
 * Wasm bytes asynchronously via `WebAssembly.compile` in parallel.
 *
 * Returns `{ seeded, total, compiledMods: Map<emitKeyHex, WebAssembly.Module> }`.
 */
export async function seedStagedFromEmitCache(
  ex,
  memory,
  { shared = false, parks = true, alloc, dealloc, compileAsync = false, onCompiled = null } = {},
) {
  const empty = { seeded: 0, total: 0, compiledMods: new Map(), compilePromise: Promise.resolve() };
  if (
    !ex ||
    typeof ex.temen_wasm_cache_version !== 'function' ||
    typeof ex.temen_wasm_cache_staged_keys_len !== 'function'
  ) {
    return empty;
  }
  const len = Number(ex.temen_wasm_cache_staged_keys_len(shared ? 1 : 0, parks ? 1 : 0));
  if (!len || len % RECORD_BYTES !== 0) return empty;

  const version = (ex.temen_wasm_cache_version() >>> 0).toString(16);
  const ptr = Number(ex.temen_wasm_cache_staged_keys_ptr());
  const raw = new Uint8Array(memory.buffer).slice(ptr, ptr + len);
  const count = len / RECORD_BYTES;
  const records = [];
  for (let i = 0; i < count; i++) {
    const off = i * RECORD_BYTES;
    const keyBytes = raw.subarray(off, off + 35);
    const kind = raw[off];
    const digest = raw.subarray(off + 1, off + 33);
    const flags = raw[off + 33];
    const pageLog2 = raw[off + 34];
    const prefix = kind === 1 ? 'program:' : 'pic:';
    const emitKeyHex = `${prefix}${bytesToHex(raw.subarray(off + 35, off + 72))}`;
    const idbKey = `${version}:${bytesToHex(keyBytes)}`;
    records.push({ kind, digest, flags, pageLog2, emitKeyHex, idbKey });
  }

  const db = await openDb();
  if (!db) return { seeded: 0, total: count, compiledMods: new Map(), compilePromise: Promise.resolve() };
  const hits = await idbGetMany(db, records.map((r) => r.idbKey));
  if (!hits.size) return { seeded: 0, total: count, compiledMods: new Map(), compilePromise: Promise.resolve() };

  const u8 = () => new Uint8Array(memory.buffer);
  const withBuf = (bytes, fn) => {
    const p = alloc(bytes.length);
    if (!p) return 0;
    u8().set(bytes, p);
    try {
      return fn(p, bytes.length);
    } finally {
      dealloc(p, bytes.length);
    }
  };

  let seeded = 0;
  const toCompile = [];
  for (const r of records) {
    const hit = hits.get(r.idbKey);
    if (!hit) continue;
    const wasmBytes = hit.wasm instanceof Uint8Array ? hit.wasm : new Uint8Array(hit.wasm);
    const metaBytes = hit.meta instanceof Uint8Array ? hit.meta : new Uint8Array(hit.meta);
    const ok = withBuf(r.digest, (dp) =>
      withBuf(wasmBytes, (wp, wl) =>
        withBuf(metaBytes, (mp, ml) =>
          r.kind === 1
            ? ex.temen_wasm_cache_seed_module(dp, r.flags, r.pageLog2, wp, wl, mp, ml)
            : ex.temen_wasm_cache_seed_pic(dp, r.flags, r.pageLog2, wp, wl, mp, ml),
        ),
      ),
    );
    if (ok === 1) {
      seeded++;
      if (compileAsync || onCompiled) toCompile.push([r.kind, r.emitKeyHex, wasmBytes]);
    }
  }
  // Compile monolithic child modules (kind=1) before PIC libs (kind=2) so early-spawning
  // service children hit compiledMods before larger UI PIC libs finish compiling.
  toCompile.sort((a, b) => a[0] - b[0]);

  const compiledMods = new Map();
  let compilePromise = Promise.resolve();
  if ((compileAsync || onCompiled) && toCompile.length) {
    compilePromise = Promise.all(
      toCompile.map(async ([, ek, wb]) => {
        try {
          const mod = await WebAssembly.compile(wb);
          compiledMods.set(ek, mod);
          if (onCompiled) onCompiled(ek, mod);
        } catch {
          // Fall back to Worker-side synchronous compile if async compile fails.
        }
      }),
    ).then(() => {});
    if (compileAsync && !onCompiled) {
      await compilePromise;
    }
  }
  return { seeded, total: count, compiledMods, compilePromise };
}

/**
 * Drain all newly emitted cache misses from Rust's `EMIT_CACHE_OUTBOX` and persist them to
 * IndexedDB asynchronously. Non-blocking (Rust uses `try_lock`).
 */
export async function drainEmitCacheOutbox(ex, memory) {
  if (!ex || typeof ex.temen_wasm_cache_take_next !== 'function') return 0;
  const version = (ex.temen_wasm_cache_version() >>> 0).toString(16);
  const toPut = [];
  for (;;) {
    const kind = ex.temen_wasm_cache_take_next();
    if (!kind) break;
    try {
      const view = new Uint8Array(memory.buffer);
      const kp = Number(ex.temen_wasm_cache_entry_key_ptr());
      const kl = Number(ex.temen_wasm_cache_entry_key_len());
      const mp = Number(ex.temen_wasm_cache_entry_meta_ptr());
      const ml = Number(ex.temen_wasm_cache_entry_meta_len());
      const wp = Number(ex.temen_wasm_cache_entry_wasm_ptr());
      const wl = Number(ex.temen_wasm_cache_entry_wasm_len());
      if (kl === 35 && wl > 0 && ml > 0) {
        const keyHex = bytesToHex(view.subarray(kp, kp + kl));
        const meta = view.slice(mp, mp + ml);
        const wasm = view.slice(wp, wp + wl);
        toPut.push([`${version}:${keyHex}`, { meta, wasm }]);
      }
    } finally {
      if (typeof ex.temen_wasm_cache_clear_entry === 'function') {
        ex.temen_wasm_cache_clear_entry();
      }
    }
  }
  if (!toPut.length) return 0;
  const db = await openDb();
  if (db) await idbPutMany(db, toPut);
  return toPut.length;
}
