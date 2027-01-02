// Shared page-side Worker orchestration — one Temen guest's vCPUs across real Web Workers over one
// shared `WebAssembly.Memory`. Extracted from `main.js` (THREADS.md 4c-wasm) so the validation page
// and the playground (`play.js`) drive the exact same machinery. The page creates every Worker (no
// nested Workers) and never blocks (a browser bans main-thread `Atomics.wait`); the Workers do all
// the blocking (`worker.js`).

// Resolved relative to this module's URL (not the document root) so the page works both at the
// origin root (local `serve.mjs`) and under a subpath (GitHub Pages serves a project site at
// `/<repo>/`). The deployed site keeps the same `web/` + `target/…` layout, so `../target/…`
// resolves correctly under either base.
import { instantiateEngine } from './engine-imports.js';
import { headerOf, registerForeign, releaseForeign } from './foreign-mem.js';
import { engineMemory } from './engine-mem.js';
import { jsCapServicer } from './coop-driver.js';
import { drainEmitCacheOutbox, seedStagedFromEmitCache } from './emit-cache.js';
const WASM = new URL('../target/wasm32-unknown-unknown/release/temen_browser.wasm', import.meta.url);
const STACK = 1 << 20;
const roundUp = (n, a) => (a > 1 ? Math.ceil(n / a) * a : n);

export async function fetchBytes(url) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`fetch ${url}: ${r.status}`);
  return new Uint8Array(await r.arrayBuffer());
}

// Compile + instantiate the threads wasm build over a fresh shared memory. Requires cross-origin
// isolation (the caller checks `self.crossOriginIsolated` first for a friendlier message).
//
// `prev` (an engine this returned earlier) reuses its compiled module: only a new memory and
// instance are made (~0.5 ms, against ~40 ms to fetch + compile). That is how a host runs many
// guests without accumulating memory: a run never frees what it allocates in the shared memory (its
// window, the vCPUs' stacks — some allocated inside Workers the page can only `terminate()`, with no
// signal that they have stopped), so the host drops the whole engine after a run and takes a fresh
// one for the next; the old memory goes with its Workers. Each memory holds an address-space
// reservation until the page collects it, though, so a fresh engine for every one of many quick runs
// runs out of them: the validation page (`main.js`) keeps its engine until a run ends other than by
// its root returning.
export async function loadEngine(prev = null, { maxPages: askPages, wasmUrl = WASM } = {}) {
  const bytes = prev ? prev.bytes : await fetchBytes(wasmUrl);
  const module = prev ? prev.module : await WebAssembly.compile(bytes);
  if (!WebAssembly.Module.imports(module).some((i) => i.kind === 'memory')) {
    throw new Error('not a threads build (no imported memory)');
  }
  // The engine's ceiling is the host's call, not the build's (`web/engine-mem.js`): `maxPages` asks
  // for one (the default otherwise), clamped to the `--max-memory` this build declares, so asking for
  // more than an older build allows yields that build's ceiling instead of a `LinkError`.
  const { memory, maxPages } = engineMemory(bytes, { maxPages: askPages });
  const ex = await instantiateEngine(module, memory);
  return { module, bytes, memory, ex, maxPages };
}

// Build the runner over a loaded engine. The returned `runAcrossWorkers(guest, opts)` runs one guest
// on the parallel driver (executor 2, #1414 B6): the whole run is one in-Rust call on the root's
// Worker, and each of its threads runs on a Worker of its own. It resolves `{ value, exit, started,
// tierups, childMems }`. `guest` is the **encoded module bytes** (a fetched `.temenc` or an in-browser
// `temen_parse` product). Options:
//   `jit`     ⇒ build the Rust-side §22 powerbox: a host-compiled unit the root is handed;
//   `jitCodegen` ⇒ the same, with a guest's `Jit.invoke` running the unit on emitted wasm on its
//               thread's Worker; `jitService` selects the unit (0 = i32 `service`, 1 = f64 `fservice`);
//   `jitRuntime` ⇒ publish the runtime-`Jit.compile` powerbox (the guest compiles its own units, in
//               one shared host); `jitRuntimeCodegen` runs their invokes on emitted wasm, and
//               `jitBlobs` stages the unit blobs into the window, where the guest's `compile (ptr,
//               len)` reads them;
//   `inst`    ⇒ publish the §14 recipe (root `Instantiator` over the window + the optional granted
//               `unit` module bytes + a `WindowMinter` of `minter` bytes when > 0, #1286) — a root's
//               detached spawn starts each child on its own `WebAssembly.Memory`, each of its threads
//               on a Worker of its own;
//   `io`      ⇒ publish the 4d shared I/O powerbox (a `Mutex<Host>` in shared memory every thread
//               dispatches `call.cap` through; read stdout back via `temen_par_stdout_*` after);
//   `onramp`  ⇒ publish the **on-ramp** powerbox the same way (#152): the grants a single-threaded
//               on-ramp run gets, manifest imports included, shared by every thread — so an on-ramp
//               `.temen` whose runtime spawns threads runs them on real Workers. `stdin` (bytes)
//               seeds its stdin, and `env` (an array of `KEY=VALUE` strings, #1777) its §3e
//               environment — how a runtime learns per-run settings such as JACL's worker count;
//               an `exit(code)` from any thread ends the run with `exit` = code;
//   none      ⇒ the recipes are explicitly cleared (`temen_par_powerbox_none`) so a plain compute run
//               isn't seeded by a previous run's recipe;
//   `tierup`  ⇒ each thread runs its task's tier-ups on its own Worker, over a window of `winSize`
//               that cannot grow; a detached child's root task runs its granted module's emit over
//               the child's own memory (#1414 ED-2). `tierups` counts the emitted calls.
//   `winSize` sizes the window; `signal` (an `AbortSignal`) stops the run: the engine ends it as one
//   whose fuel ran out (`temen_x2_stop`), its Workers leave as after any run, and the promise rejects
//   with `stopped`. The engine stays usable. Only a run that has not ended `STOP_GRACE_MS` after it
//   was told has its Workers torn down; that error carries `broken`, as the engine's locks may then be
//   left held;
//   `onOutput(stdout, stderr)` (`Uint8Array`s) gets the run's output as its threads write it, in the
//   order its buffers hold it, as the coop driver's does;
//   `caps` (names) ⇒ with `onramp`, the host-answered caps the page answers (#1414 5b-2): a call to
//   one comes to `onCapPark({ id, index, op, args })`, which resolves to the call's result (a Number or
//   BigInt) while the run's other tasks go on, or to `null` to stop the run, as the pump's driver's
//   does;
//   `onCap(slot, op, args, mem)` ⇒ with `onramp`, the JS capabilities the page staged for the run
//   (`temen_onramp_stage_js_cap`, #2579), answered inside each call as the pump's driver answers
//   them: the calling task's Worker sends the call here and waits inside it. The call runs with
//   its domain's host let go (#2645), so the run's other tasks make their host calls meanwhile.
//   `mem` is the calling task's window, a detached child's included. `onCap` reaches the engine
//   only through `mem`, since the page may not wait on the engine's locks;
//   `capModule` (a module URL) ⇒ instead of `onCap`, the same capabilities answered by the module's
//   `onCap` export, which every Worker of the run imports: each call is answered in the calling
//   task's own Worker, without a trip to the page (#2645). The module's JS state is each Worker's
//   own, and it has a Worker's APIs, not the page's;
//   `webgpuWorker` ⇒ a dedicated `OffscreenCanvas` WebGPU Worker from `webgpu.js`'s
//   `createWebGPUWorker(canvas, eng)` (#3558): each Executor 2 Worker receives a direct
//   `MessagePort` to it, keeping all `webgpu` calls and `op::WAIT` readback wakes off the main
//   thread;
//   `pinnedCaps` (`Map<slot, (port) => void>` or `{ [slot]: (port) => void }`) ⇒ Worker-pinned JS
//   capabilities (#3558): each Executor 2 Worker receives a direct `MessagePort` for each slot,
//   answering stateful off-main-thread host capabilities (OPFS, AudioWorklet, IndexedDB, etc.)
//   via shared-memory `Atomics.wait` / `Atomics.notify` with zero main-thread hops;
//   `stdinLater` ⇒ with `onramp`, the page feeds stdin as the run goes, through `feed(bytes)` and
//   `end()` on the run this returns: a read of empty stdin waits for more until `end()`. `onIdle()`
//   is called each time no task can run until the page acts, by answering or feeding.
// A run that ends in a trap rejects with an Error whose `faultAddr` is where a memory fault faulted,
// window-relative (`-1n` for none, #2275). The page services no authority: the powerboxes are
// in-Rust, and a Worker only hosts a thread the engine started. The page's main thread cannot wait
// on the engine's locks, so what it gives a run as it goes (answers, input) it leaves in the engine's
// memory with atomics alone (`temen_x2_answer`, `temen_x2_feed`), and wakes the Worker that pumps the
// run to take it (`temen_x2_wake`).
// #2444 — Warm Worker pool per engine `WebAssembly.Memory`. Starting a brand-new Web Worker,
// fetching its ES module graph, and instantiating the ~5.6 MB engine wasm costs ~20–35 ms per task;
// keeping clean idle Workers warm lets subsequent threads and subsequent runs on the same engine
// dispatch in <1 ms without re-allocating a 1 MiB stack + TLS block per task.
//
// Invariant on `pool.avail` (a 4-byte SharedArrayBuffer Int32Array shared with every Worker of this
// engine): at every quiescent point, `avail + in_flight_x2spawn_claims == idle.length + freeStacks.length`.
// Workers decrement `avail` atomically inside `x2_spawn` to claim an idle Worker or spare stack
// without touching dlmalloc; `par.js` never evicts or drains `pool.idle` while any run or Worker is
// active on `pool`, so eviction can never race an in-flight `x2_spawn`.
const pools = new WeakMap();
const allIdle = []; // LRU of `{ pool, w }` across engines for bounded global Worker count
const MAX_IDLE_PER_ENGINE = Math.min(Math.max(globalThis.navigator?.hardwareConcurrency || 4, 2), 8);
const MAX_IDLE_TOTAL = 8;
const IDLE_REAP_MS = 10_000;

function poolFor(memory) {
  let pool = pools.get(memory);
  if (pool === undefined) {
    const availSab = new SharedArrayBuffer(4);
    pool = {
      idle: [], // warm Workers ready for a `task` message
      freeStacks: [], // `{ stackTop, tlsBase }` pairs allocated by `x2_spawn` that hit a warm Worker
      availSab,
      avail: new Int32Array(availSab),
      sharedMods: new Map(), // EmitKey hex -> compiled WebAssembly.Module shared across Workers (#3589)
      activeRuns: 0,
      activeWorkers: 0,
      reapTimer: null,
      broken: false,
      drainWhenIdle: false,
    };
    pools.set(memory, pool);
  }
  return pool;
}

function tryClaimAvail(pool) {
  for (;;) {
    const n = Atomics.load(pool.avail, 0);
    if (n <= 0) return false;
    if (Atomics.compareExchange(pool.avail, 0, n, n - 1) === n) return true;
  }
}

function removeFromAllIdle(w) {
  const idx = allIdle.findIndex((e) => e.w === w);
  if (idx >= 0) allIdle.splice(idx, 1);
}

function drainPool(pool) {
  pool.drainWhenIdle = false;
  if (pool.reapTimer !== null) {
    clearTimeout(pool.reapTimer);
    pool.reapTimer = null;
  }
  while (pool.idle.length) {
    const w = pool.idle.pop();
    removeFromAllIdle(w);
    w.onmessage = null;
    w.onerror = null;
    w.terminate();
  }
  Atomics.store(pool.avail, 0, pool.freeStacks.length);
}

function scheduleReap(pool) {
  if (pool.activeRuns > 0 || pool.activeWorkers > 0 || pool.idle.length === 0) return;
  if (pool.drainWhenIdle) {
    drainPool(pool);
    return;
  }
  if (pool.reapTimer !== null) clearTimeout(pool.reapTimer);
  pool.reapTimer = setTimeout(() => {
    pool.reapTimer = null;
    if (pool.activeRuns === 0 && pool.activeWorkers === 0) drainPool(pool);
  }, IDLE_REAP_MS);
}

function evictOldIdle() {
  while (allIdle.length > MAX_IDLE_TOTAL) {
    // Prefer evicting an idle Worker belonging to an inactive engine so active engines stay warm.
    const idx = allIdle.findIndex((e) => e.pool.activeRuns === 0 && e.pool.activeWorkers === 0);
    if (idx < 0) break;
    const { pool, w } = allIdle.splice(idx, 1)[0];
    const pIdx = pool.idle.indexOf(w);
    if (pIdx >= 0) {
      pool.idle.splice(pIdx, 1);
      Atomics.sub(pool.avail, 0, 1);
    }
    w.onmessage = null;
    w.onerror = null;
    w.terminate();
  }
}

function releaseWorker(pool, w) {
  pool.activeWorkers = Math.max(0, pool.activeWorkers - 1);
  w.onmessage = null;
  w.onerror = null;
  if (pool.broken || pool.idle.length >= MAX_IDLE_PER_ENGINE) {
    w.terminate();
  } else {
    pool.idle.push(w);
    Atomics.add(pool.avail, 0, 1);
    allIdle.push({ pool, w });
    evictOldIdle();
  }
  scheduleReap(pool);
}

function discardWorker(pool, w) {
  pool.activeWorkers = Math.max(0, pool.activeWorkers - 1);
  w.onmessage = null;
  w.onerror = null;
  w.terminate();
  scheduleReap(pool);
}

// Pack `{ [name]: Uint8Array }`, `[[name, Uint8Array], ...]`, or `[{ name, bytes }, ...]` into the
// `[u32 count][u32 nameLen][name][u32 dataLen][data]...` registry blob expected by
// `parse_shell_cmds` / `blob_entries` in `browser/src/lib.rs` (#3362: single shared packer).
// A `Uint8Array` is passed through verbatim.
export function packBlob(entries) {
  if (entries instanceof Uint8Array) return entries;
  let list = [];
  if (Array.isArray(entries)) {
    list = entries.map((e) => (Array.isArray(e) ? e : [e.name, e.bytes]));
  } else if (entries) {
    list = Object.entries(entries);
  }
  if (!list.length) return new Uint8Array(0);
  const enc = new TextEncoder();
  const parts = list.map(([k, v]) => [enc.encode(k), v instanceof Uint8Array ? v : enc.encode(String(v))]);
  const total = 4 + parts.reduce((n, [k, v]) => n + 8 + k.length + v.length, 0);
  const out = new Uint8Array(total);
  const dv = new DataView(out.buffer);
  dv.setUint32(0, parts.length, true);
  let off = 4;
  for (const [k, v] of parts) {
    dv.setUint32(off, k.length, true); off += 4;
    out.set(k, off); off += k.length;
    dv.setUint32(off, v.length, true); off += 4;
    out.set(v, off); off += v.length;
  }
  return out;
}

export function makeRunner({ module, memory, ex }) {
  const u8 = () => new Uint8Array(memory.buffer);
  const tlsSize = ex.__tls_size.value, tlsAlign = ex.__tls_align.value || 1;
  const pool = poolFor(memory);
  const sigOff = typeof ex.temen_x2_signal_ptr === 'function' ? Number(ex.temen_x2_signal_ptr()) : 0;
  const readSig = () => (sigOff ? Atomics.load(new Int32Array(memory.buffer, sigOff, 1), 0) : 0);
  // #2765 — event-driven wait on `X2_SIGNAL` (no 1 ms `setTimeout` busy polling).
  const waitSignal = (before, timeoutMs) => {
    if (sigOff && typeof Atomics.waitAsync === 'function') {
      const view = new Int32Array(memory.buffer, sigOff, 1);
      const r = timeoutMs === undefined
        ? Atomics.waitAsync(view, 0, before)
        : Atomics.waitAsync(view, 0, before, timeoutMs);
      return r.async ? r.value : Promise.resolve();
    }
    return new Promise((r) => queueMicrotask(r));
  };

  // `ctl` gets what the run's caller feeds it with while it goes (`stdinLater`).
  const runOn = async (guest, { jit = false, jitCodegen = false, jitService = 0, inst = false, io = false, onramp = false, warm = false, posix = false, shell = false, nim = null, argv = null, bins = null, files = null, stdin = null, env = null, tierup = false, unit = null, minter = 0, winSize = 1 << 16, signal = null, onOutput = null, jitRuntime = false, jitRuntimeCodegen = false, jitBlobs = [], caps = [], onCapPark = null, onCap = null, capModule = null, stdinLater = false, onIdle = null, picLibs = null, modules = null, budget = null, memoryLog2 = null, webgpuWorker = null, pinnedCaps = null, emitCache = false } = {}, ctl) => {
    if ((caps.length || stdinLater || onCap || capModule || picLibs?.length || modules || budget || memoryLog2 !== null || webgpuWorker || pinnedCaps || emitCache) && !onramp && !warm) {
      throw new Error('`caps`, `onCap`, `capModule`, `stdinLater`, `picLibs`, `modules`, `budget`, `memoryLog2`, `webgpuWorker`, `pinnedCaps` and `emitCache` need the on-ramp or warm powerbox (`onramp` / `warm`)');
    }
    // A stop asked for a run before this one is withdrawn before this one starts, and what the page
    // left for an earlier run is dropped.
    ex.temen_x2_stop(0);
    // Once the run is over, neither its `signal` nor a stop it is still asking reaches the next run,
    // and nothing more is left for it.
    let finished = false, unlisten = null;
    // #1414 5b-2 / #2765: what the page leaves for the run, in order. Each `put` leaves one message
    // in the engine's inbox, or returns `false` while full; on contention we wait on `X2_SIGNAL`
    // via `Atomics.waitAsync` (bumped when the Worker drains the inbox or releases the door lock)
    // instead of 1 ms `setTimeout` polling.
    const pending = [];
    let waking = false;
    const wake = () => {
      if (finished || waking) return;
      const before = readSig();
      if (ex.temen_x2_wake()) return;
      waking = true;
      waitSignal(before).then(() => {
        waking = false;
        if (!finished) wake();
      });
    };
    let flushing = false;
    const flush = () => {
      if (flushing) return;
      flushing = true;
      (async () => {
        try {
          while (pending.length && !finished) {
            const before = readSig();
            if (pending[0]()) {
              pending.shift();
            } else {
              wake();
              await waitSignal(before);
            }
          }
          wake();
        } finally {
          flushing = false;
        }
      })();
    };
    const give = (put) => {
      if (finished) return;
      pending.push(put);
      if (pending.length === 1) flush();
    };
    if (stdinLater) {
      const feedCap = ex.temen_x2_feed_cap();
      ctl.feed = (bytes) => {
        for (let at = 0; at < bytes.length; at += feedCap) {
          const chunk = bytes.slice(at, at + feedCap);
          give(() => {
            u8().set(chunk, Number(ex.temen_x2_feed_ptr()));
            return ex.temen_x2_feed(chunk.length) === 1;
          });
        }
      };
      ctl.end = () => give(() => ex.temen_x2_feed_end() === 1);
    }
    // #3499: track per-run staging allocations and release them via `temen_par_dealloc` in
    // `finally` (when the engine stays healthy) so callers can reuse one engine and its warm
    // Worker pool across runs without accumulating linear memory.
    const parAllocs = [];
    const parAlloc = (len) => {
      if (!len) return 0;
      const p = ex.temen_par_alloc(len);
      if (p) parAllocs.push([p, len]);
      return p;
    };
    const guestBytes = guest || new Uint8Array(0);
    const gptr = parAlloc(guestBytes.length);
    if (guestBytes.length) u8().set(guestBytes, gptr);
    // #2251: every thread gets its own Worker, so a guest's `self.parallelism` is the page's core count.
    ex.temen_par_set_workers(globalThis.navigator?.hardwareConcurrency || 1);
    if (jit && ex.temen_par_powerbox(gptr, guestBytes.length) !== 1) throw new Error('temen_par_powerbox failed');
    if (jitCodegen) {
      ex.temen_par_jit_codegen_service(jitService);
      if (ex.temen_par_powerbox_jit_codegen(gptr, guestBytes.length) !== 1) throw new Error('temen_par_powerbox_jit_codegen failed');
    }
    if (jitRuntime) {
      if (ex.temen_par_powerbox_jit_runtime(gptr, guestBytes.length) !== 1) throw new Error('temen_par_powerbox_jit_runtime failed');
      ex.temen_par_jit_set_codegen(jitRuntimeCodegen ? 1 : 0);
    }
    // #1414 B6-2 / #2444 / #3589: declared before `seedStagedFromEmitCache` so background async
    // `WebAssembly.compile` completions can immediately populate `pool.sharedMods` and broadcast
    // `{ kind: 'cacheMod' }` to any Workers that have already booted while compilation ran.
    let root = null;
    const threads = new Set();
    const broadcastCompiledMod = (key, mod, exclude = null) => {
      if (!key || !mod) return;
      if (!pool.sharedMods.has(key) && pool.sharedMods.size >= 64) {
        pool.sharedMods.delete(pool.sharedMods.keys().next().value);
      }
      pool.sharedMods.set(key, mod);
      const msg = { kind: 'cacheMod', key, mod };
      for (const iw of pool.idle) {
        if (iw !== exclude) iw.postMessage(msg);
      }
      for (const aw of threads) {
        if (aw !== exclude) aw.postMessage(msg);
      }
      if (root && root !== exclude) root.postMessage(msg);
    };
    if (io && ex.temen_par_powerbox_io() !== 1) throw new Error('temen_par_powerbox_io failed');
    if (onramp || warm) {
      const enc = new TextEncoder();
      const withTemp = (bytes, fn) => {
        const len = bytes?.length ?? 0;
        const p = len ? ex.temen_par_alloc(len) : 0;
        if (len) u8().set(bytes, p);
        try {
          return fn(p, len);
        } finally {
          if (p) ex.temen_par_dealloc(p, len);
        }
      };
      if (picLibs?.length) {
        for (const lib of picLibs) {
          withTemp(lib, (lp, len) => {
            const rc = ex.temen_onramp_stage_pic_lib(lp, len);
            if (rc !== 0) throw new Error(`temen_onramp_stage_pic_lib failed (${rc})`);
          });
        }
      }
      if (modules) {
        const entries = Array.isArray(modules) ? modules : Object.entries(modules);
        for (const [name, bytes] of entries) {
          withTemp(enc.encode(name), (np, nlen) =>
            withTemp(bytes, (mp, mlen) => {
              const rc = ex.temen_onramp_stage_module(np, nlen, mp, mlen);
              if (rc !== 0) throw new Error(`temen_onramp_stage_module(${name}) failed (${rc})`);
            }),
          );
        }
      }
      // #3589: seed Rust's MODULE_WASM_CACHE / PIC_WASM_CACHE from IndexedDB BEFORE
      // `temen_par_powerbox_onramp` builds `X2_PREEMIT_QUEUE`, and kick off background
      // `WebAssembly.compile` on V8 native threads without blocking boot — each module broadcasts
      // to Workers as soon as compilation finishes.
      if (emitCache && tierup && typeof ex.temen_wasm_cache_enable === 'function') {
        ex.temen_wasm_cache_enable(1);
        await seedStagedFromEmitCache(ex, memory, {
          shared: true,
          parks: true,
          alloc: (n) => ex.temen_par_alloc(n),
          dealloc: (p, n) => ex.temen_par_dealloc(p, n),
          onCompiled: (k, m) => broadcastCompiledMod(k, m),
        });
      }
      if (budget) {
        ex.temen_onramp_stage_budget(BigInt(budget[0]), BigInt(budget[1]), BigInt(budget[2]));
      }
      if (memoryLog2 !== null) {
        const rc = ex.temen_onramp_stage_memory_log2(memoryLog2);
        if (rc !== 0) throw new Error(`temen_onramp_stage_memory_log2(${memoryLog2}) failed (${rc})`);
      }
      // Always set — an empty list clears — so one run's environment never reaches the next.
      withTemp(enc.encode((env || []).map((e) => `${e}\0`).join('')), (eptr, elen) => {
        if (ex.temen_set_run_env(eptr, elen) !== 0) {
          throw new Error('temen_set_run_env refused the environment (an entry without `=`, or too large)');
        }
      });
      // #3558: temporarily expose the dedicated WebGPU Worker's cached surface metadata on the
      // main thread ONLY for `webgpu::available()` during powerbox publication; all actual WebGPU
      // calls route Worker-to-Worker via `webgpuPort` with zero main-thread involvement.
      const hadWebgpu = !!globalThis.__temen_webgpu;
      const prevWebgpu = globalThis.__temen_webgpu;
      if (webgpuWorker && !hadWebgpu) globalThis.__temen_webgpu = webgpuWorker.surfaceStub();
      try {
        withTemp(stdin || new Uint8Array(0), (sptr, slen) =>
          withTemp(enc.encode(caps.join('\n')), (nptr, nlen) => {
            if (warm) {
              if (ex.temen_par_powerbox_warm(sptr, slen, nptr, nlen, stdinLater ? 1 : 0) !== 1) {
                throw new Error('temen_par_powerbox_warm failed (no open warm session, or invalid cap name)');
              }
            } else if (ex.temen_par_powerbox_onramp(gptr, guestBytes.length, sptr, slen, nptr, nlen, stdinLater ? 1 : 0) !== 1) {
              throw new Error('temen_par_powerbox_onramp failed (not an on-ramp module, or a cap name that is not UTF-8)');
            }
          }),
        );
      } finally {
        if (webgpuWorker && !hadWebgpu) globalThis.__temen_webgpu = prevWebgpu;
      }
    }
    if (posix) {
      const enc = new TextEncoder();
      const argvb = enc.encode((argv || []).map((a) => `${a}\0`).join(''));
      const aptr = parAlloc(argvb.length);
      if (argvb.length) u8().set(argvb, aptr);
      const sin = stdin || new Uint8Array(0);
      const sptr = parAlloc(sin.length);
      if (sin.length) u8().set(sin, sptr);
      const envb = enc.encode((env || []).map((e) => `${e}\0`).join(''));
      const eptr = parAlloc(envb.length);
      if (envb.length) u8().set(envb, eptr);
      if (ex.temen_set_run_env(eptr, envb.length) !== 0) throw new Error('temen_set_run_env refused the environment (an entry without `=`, or too large)');
      const binsb = packBlob(bins);
      const bptr = parAlloc(binsb.length);
      if (binsb.length) u8().set(binsb, bptr);
      const filesb = packBlob(files);
      const fptr = parAlloc(filesb.length);
      if (filesb.length) u8().set(filesb, fptr);
      if (ex.temen_par_powerbox_posix(gptr, guestBytes.length, aptr, argvb.length, sptr, sin.length, bptr, binsb.length, fptr, filesb.length) !== 1) {
        throw new Error('temen_par_powerbox_posix failed (not a valid POSIX module or missing grant)');
      }
    }
    if (shell) {
      const sin = stdin || new Uint8Array(0);
      const sptr = parAlloc(sin.length);
      if (sin.length) u8().set(sin, sptr);
      const binsb = packBlob(bins);
      const bptr = parAlloc(binsb.length);
      if (binsb.length) u8().set(binsb, bptr);
      if (ex.temen_par_powerbox_shell(gptr, guestBytes.length, sptr, sin.length, bptr, binsb.length) !== 1) {
        throw new Error('temen_par_powerbox_shell failed (not a valid shell module)');
      }
    }
    if (nim) {
      const enc = new TextEncoder();
      const filesb = packBlob(nim.files);
      const fptr = parAlloc(filesb.length);
      if (filesb.length) u8().set(filesb, fptr);
      const argvb = nim.argv instanceof Uint8Array
        ? nim.argv
        : enc.encode((nim.argv || []).map((a) => `${a}\0`).join(''));
      const aptr = parAlloc(argvb.length);
      if (argvb.length) u8().set(argvb, aptr);
      const cwdb = nim.cwd instanceof Uint8Array ? nim.cwd : enc.encode(nim.cwd || '/');
      const cptr = parAlloc(cwdb.length);
      if (cwdb.length) u8().set(cwdb, cptr);
      if (ex.temen_par_powerbox_nim(nim.token, fptr, filesb.length, aptr, argvb.length, cptr, cwdb.length) !== 1) {
        throw new Error('temen_par_powerbox_nim failed (invalid toolchain token or build config)');
      }
    }
    if (inst) {
      let uptr = 0, ulen = 0;
      if (unit) {
        uptr = parAlloc(unit.length);
        u8().set(unit, uptr);
        ulen = unit.length;
      }
      if (ex.temen_par_powerbox_inst(uptr, ulen, BigInt(minter)) !== 1) {
        throw new Error('temen_par_powerbox_inst failed');
      }
    }
    if (!jit && !jitCodegen && !io && !onramp && !warm && !posix && !shell && !nim && !inst && !jitRuntime) ex.temen_par_powerbox_none();
    // A runtime-compile guest reads its unit blobs from the window: they are staged here, and the run
    // copies them into its own window (`seedLen` bytes from `win`).
    const seedLen = jitBlobs.reduce((n, b) => Math.max(n, b.off + b.bytes.length), 0);
    const win = parAlloc(seedLen);
    if (seedLen && win === 0) throw new Error(`could not allocate ${seedLen} bytes to stage the unit blobs`);
    for (const b of jitBlobs) u8().set(b.bytes, win + b.off);

    // A shared i32 cell every Worker atomically bumps each time it runs an emitted call (a tier-up or
    // a §22 invoke), so the caller can prove the seam actually fired (a result match alone can't tell
    // "ran emitted wasm" from "silently interpreted"). Read back after the run.
    const counted = tierup || jitCodegen || jitRuntimeCodegen;
    const tierupCell = counted ? parAlloc(4) : 0;

    // `started`: total tasks dispatched on Workers in this run; `reused`: how many hit a warm pooled
    // Worker; `childMems`: how many threads ran over a detached child's own memory.
    let started = 0, reused = 0, childMems = 0;
    // The run's output as its Workers post it, handed on in `seq` order (see `stream_chunk`).
    const output = onOutput && outputInOrder(onOutput);
    // #2579: `onCap` over the calling task's window. A detached child's window is its own memory,
    // which the page addresses only once it has registered it under the id the child's Workers name
    // it by. An id names one memory across the engine memory's agents (`foreign-mem.js`), so the page
    // registers each once (`held`) and lets them all go after.
    const jsCap = onCap && jsCapServicer(ex, memory, onCap);
    const held = new Map();
    const jsCall = (cfg, m) => {
      if (finished || !jsCap) return -38n; // -ENOSYS: no servicer, or the run is over
      if (cfg.x2Mem && held.get(cfg.x2MemId) !== cfg.x2Mem) {
        if (held.has(cfg.x2MemId)) releaseForeign(memory, cfg.x2MemId);
        registerForeign(memory, cfg.x2Mem, headerOf(cfg.x2Mem).base, cfg.x2MemId);
        held.set(cfg.x2MemId, cfg.x2Mem);
      }
      return jsCap(m.slot, m.op, m.argsPtr, m.nArgs, m.mem);
    };
    const snapshotSharedMods = () => (pool.sharedMods.size ? Array.from(pool.sharedMods.entries()) : null);
    let emitDrainTimer = null;
    const scheduleEmitDrain = () => {
      if (!emitCache) return;
      if (emitDrainTimer !== null) clearTimeout(emitDrainTimer);
      // Debounce until 800 ms after the last cold emit so bulk IndexedDB writes happen in one
      // batch after initial startup/first-frame rather than competing with cold boot.
      emitDrainTimer = setTimeout(() => {
        emitDrainTimer = null;
        if (!pool.broken) drainEmitCacheOutbox(ex, memory).catch(() => {});
      }, 800);
    };
    const spawnFreshWorker = (stackTop, tlsBase) => {
      const w = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
      w.postMessage({ kind: 'init', module, memory, stackTop, tlsBase, avail: pool.availSab, sharedMods: snapshotSharedMods() });
      return w;
    };
    const acquireWorker = (cfg) => {
      let w = null;
      if (cfg.claimed) {
        // `x2_spawn` already decremented `pool.avail` by 1, so `idle` or `freeStacks` is non-empty.
        if (pool.idle.length) {
          w = pool.idle.pop();
          removeFromAllIdle(w);
          reused++;
        } else {
          const slot = pool.freeStacks.pop();
          w = spawnFreshWorker(slot.stackTop, slot.tlsBase);
        }
      } else if (cfg.stackTop !== undefined) {
        // `x2_spawn` allocated a fresh stack+TLS pair; if an idle Worker became available in the
        // meantime, reuse it and bank the fresh stack+TLS pair in `freeStacks` (net `avail` = 0).
        if (pool.idle.length && tryClaimAvail(pool)) {
          if (pool.idle.length) {
            w = pool.idle.pop();
            removeFromAllIdle(w);
            pool.freeStacks.push({ stackTop: cfg.stackTop, tlsBase: cfg.tlsBase });
            Atomics.add(pool.avail, 0, 1);
            reused++;
          } else {
            Atomics.add(pool.avail, 0, 1);
            w = spawnFreshWorker(cfg.stackTop, cfg.tlsBase);
          }
        } else {
          w = spawnFreshWorker(cfg.stackTop, cfg.tlsBase);
        }
      } else {
        // Root worker at run start: check idle pool / freeStacks first; otherwise allocate on main
        // thread (safe when `pool.activeWorkers === 0`, or wait: never block main thread if a
        // lingering worker is still exiting — `x2root` starts with exclusive main thread).
        if (pool.idle.length && tryClaimAvail(pool)) {
          if (pool.idle.length) {
            w = pool.idle.pop();
            removeFromAllIdle(w);
            reused++;
          } else {
            Atomics.add(pool.avail, 0, 1);
          }
        }
        if (w === null) {
          let slot = null;
          if (pool.freeStacks.length && tryClaimAvail(pool)) {
            if (pool.freeStacks.length) slot = pool.freeStacks.pop();
            else Atomics.add(pool.avail, 0, 1);
          }
          if (slot === null) {
            const stackTop = ex.temen_par_alloc(STACK) + STACK;
            const tlsBase = tlsSize > 0 ? roundUp(ex.temen_par_alloc(tlsSize + tlsAlign), tlsAlign) : 0;
            slot = { stackTop, tlsBase };
          }
          w = spawnFreshWorker(slot.stackTop, slot.tlsBase);
        }
      }
      pool.activeWorkers++;
      return w;
    };
    let tornDown = false;
    if (pool.reapTimer !== null) {
      clearTimeout(pool.reapTimer);
      pool.reapTimer = null;
    }
    pool.activeRuns++;
    try {
      const { value = null, exit = null } = await new Promise((resolve, reject) => {
        // `failed`: why the page stopped the run, when an `onCapPark` threw.
        let stopped = false, grace = null, failed = null;
        const stop = () => {
          stopped = true;
          // Asked until the run's lock was free to be told: never blocks on the main thread, and
          // waits on `X2_SIGNAL` via `Atomics.waitAsync` rather than 1 ms polling (#2765).
          (async () => {
            while (!finished) {
              const before = readSig();
              if (ex.temen_x2_stop(1)) return;
              await waitSignal(before, 16);
            }
          })();
          grace = setTimeout(() => {
            tornDown = true;
            reject(Object.assign(new Error('stopped'), { broken: true }));
          }, STOP_GRACE_MS);
        };
        if (signal) {
          if (signal.aborted) return reject(new Error('stopped'));
          signal.addEventListener('abort', stop, { once: true });
          unlisten = () => signal.removeEventListener('abort', stop);
        }
        // The run is over: the rest of its output, and how it ended — a stop's, when one was asked.
        const end = (settle) => {
          clearTimeout(grace);
          if (output) output.end(readParStdoutBytes({ memory, ex }), readParStderrBytes({ memory, ex }));
          if (stopped) reject(failed ?? new Error('stopped'));
          else settle();
        };
        const startWorker = (cfg) => {
          if (cfg.role !== 'x2preemit') started++;
          const w = acquireWorker(cfg);
          if (cfg.role === 'x2thread' || cfg.role === 'x2preemit') threads.add(w);
          else root = w;
          w.onmessage = (e) => {
            const m = e.data;
            if (m.kind === 'compiledMod') {
              if (m.key && m.mod) {
                broadcastCompiledMod(m.key, m.mod, w);
                scheduleEmitDrain();
              }
            } else if (m.kind === 'x2spawn') {
              // A thread of the run: the boxed closure at `start`, on a Worker of its own, with the
              // detached child's memory its window lives in, if any (B6-3c).
              if (m.x2Mem) childMems++;
              startWorker({ role: 'x2thread', start: m.start, claimed: !!m.claimed, stackTop: m.stackTop, tlsBase: m.tlsBase, x2Mem: m.x2Mem, x2MemId: m.x2MemId, x2MemMeta: m.x2MemMeta });
            } else if (m.kind === 'x2done') {
              threads.delete(w);
              releaseWorker(pool, w);
            } else if (m.kind === 'out') {
              if (output) output.chunk(m.fd, m.seq, m.bytes);
            } else if (m.kind === 'jscap') {
              // #2579: a JS capability call, which its thread waits inside: answered in its
              // Worker's cell (worker.js's `js_cap_call`), at once, and always, even with -EIO.
              let answer = -5n;
              try {
                answer = BigInt(jsCall(cfg, m));
              } catch (e) {
                console.error('JS capability call:', e);
              }
              new BigInt64Array(memory.buffer, m.cell + 8, 1)[0] = answer;
              const flag = new Int32Array(memory.buffer, m.cell, 1);
              Atomics.store(flag, 0, 1);
              Atomics.notify(flag, 0);
            } else if (m.kind === 'cap') {
              // #1414 5b-2: a call to a declared host-answered cap, which the page answers when it
              // can while the run goes on. An answer of `null` stops the run, and so does one that
              // is not an integer, with its error.
              Promise.resolve()
                .then(() => (onCapPark ? onCapPark({ id: m.id, index: m.index, op: m.op, args: m.args }) : null))
                .then((value) => {
                  if (value === null || value === undefined) return stop();
                  const answer = BigInt(value);
                  give(() => ex.temen_x2_answer(m.id, answer) === 1);
                })
                .catch((e) => {
                  failed = e;
                  stop();
                });
            } else if (m.kind === 'idle') {
              if (onIdle) onIdle();
            } else if (m.kind === 'done') {
              if (root === w) root = null;
              releaseWorker(pool, w);
              end(() => resolve({ value: BigInt(m.value) }));
            } else if (m.kind === 'exit') {
              if (root === w) root = null;
              releaseWorker(pool, w);
              end(() => resolve({ exit: m.code }));
            } else if (m.kind === 'trap') {
              if (root === w) root = null;
              releaseWorker(pool, w);
              end(() => reject(Object.assign(new Error(m.why || 'guest trap'), { faultAddr: m.faultAddr })));
            } else if (m.kind === 'fail') {
              if (root === w) root = null;
              threads.delete(w);
              tornDown = true;
              discardWorker(pool, w);
              end(() => reject(Object.assign(new Error(m.why || 'guest trap'), { faultAddr: m.faultAddr, broken: true })));
            }
          };
          w.onerror = (e) => {
            if (root === w) root = null;
            threads.delete(w);
            tornDown = true;
            discardWorker(pool, w);
            reject(Object.assign(new Error(e.message || 'worker error'), { broken: true }));
          };
          let webgpuPort = null;
          const capPorts = [];
          const transfer = [];
          if (cfg.role !== 'x2preemit') {
            if (webgpuWorker) {
              const ch = new MessageChannel();
              webgpuWorker.attachPort(ch.port1);
              webgpuPort = ch.port2;
              transfer.push(ch.port2);
            }
            if (pinnedCaps) {
              const entries = pinnedCaps instanceof Map ? pinnedCaps.entries() : Object.entries(pinnedCaps);
              for (const [slot, attach] of entries) {
                const ch = new MessageChannel();
                attach(ch.port1);
                capPorts.push([Number(slot), ch.port2]);
                transfer.push(ch.port2);
              }
            }
          }
          w.postMessage({
            kind: 'task',
            role: cfg.role,
            win,
            winSize,
            tierup,
            gptr,
            glen: guestBytes.length,
            tierupCell,
            seedLen,
            stream: !!onOutput,
            capModule: cfg.role === 'x2preemit' ? null : capModule,
            capFallback: cfg.role === 'x2preemit' ? false : !!(capModule && onCap),
            webgpuPort,
            capPorts: capPorts.length ? capPorts : null,
            sharedMods: snapshotSharedMods(),
            start: cfg.start,
            x2Mem: cfg.x2Mem,
            x2MemId: cfg.x2MemId,
            x2MemMeta: cfg.x2MemMeta,
          }, transfer);
        };
        // #3589: kick off 1 background Stage 4 PIC pre-emit Worker alongside root boot when
        // uncached PIC libraries are staged, so PIC emission + V8 compile overlap root/sibling boot.
        const wantPreemit = tierup && typeof ex.temen_x2_preemit_count === 'function' && ex.temen_x2_preemit_count() > 0;
        if (wantPreemit) startWorker({ role: 'x2preemit' });
        // The run starts on a Worker of its own (the page can't Atomics.wait).
        startWorker({ role: 'x2root' });
      });
      const tierups = counted ? Atomics.load(new Int32Array(memory.buffer), tierupCell >> 2) : 0;
      return { value, exit, started, reused, tierups, childMems };
    } finally {
      finished = true;
      if (emitDrainTimer !== null) {
        clearTimeout(emitDrainTimer);
        emitDrainTimer = null;
      }
      if (unlisten) unlisten();
      if (root) {
        tornDown = true;
        discardWorker(pool, root);
        root = null;
      }
      if (tornDown) {
        // #2246: terminating a Worker still running in shared memory can leave Chromium stopping it
        // ~2 s later inside dlmalloc's spinlock. Poison this pool so the caller rotates to a fresh
        // `WebAssembly.Memory` (`loadEngine(prev)`) instead of reusing this one.
        pool.broken = true;
        for (const w of threads) discardWorker(pool, w);
        threads.clear();
        drainPool(pool);
      }
      for (const id of held.keys()) releaseForeign(memory, id);
      if (emitCache && !pool.broken) {
        drainEmitCacheOutbox(ex, memory).catch(() => {});
      }
      if (!pool.broken && typeof ex.temen_par_dealloc === 'function') {
        for (const [p, len] of parAllocs) ex.temen_par_dealloc(p, len);
      }
      pool.activeRuns = Math.max(0, pool.activeRuns - 1);
      // #3310: after a multi-process build (many fork/execve foreign memories), terminate idle
      // pooled Workers as soon as the pool goes quiescent (including when an `x2done` message
      // arrives one tick after `root`'s `exit`/`done`) so V8 synchronously frees their Isolate
      // Wasm guard regions instead of starving the next run's `new WebAssembly.Memory`.
      if (childMems >= 4) pool.drainWhenIdle = true;
      scheduleReap(pool);
    }
  };
  // The run, which resolves as above, with `feed(bytes)` and `end()` for a run fed later.
  const fedLater = (f) => {
    if (!f) throw new Error('`feed` and `end` need a run fed later (`stdinLater`)');
    return f;
  };
  const runAcrossWorkers = function runAcrossWorkers(guest, opts) {
    const ctl = {};
    return Object.assign(runOn(guest, opts, ctl), {
      feed: (bytes) => fedLater(ctl.feed)(bytes),
      end: () => fedLater(ctl.end)(),
    });
  };
  runAcrossWorkers.close = () => drainPool(pool);
  runAcrossWorkers.isBroken = () => pool.broken;
  return runAcrossWorkers;
}

// How long a stopped run may take to end before its Workers are torn down (`signal` above).
const STOP_GRACE_MS = 5000;

// `onOutput` for a run whose chunks arrive from several Workers: each is handed on once every chunk
// numbered before it has been, so the stream reads as the run's buffers do. `end` hands on what the
// buffers hold past what was handed on, the chunks still on their way included; any that come later
// are dropped.
export function outputInOrder(onOutput) {
  const early = new Map();
  const sent = [0, 0, 0]; // bytes handed on, by fd
  let next = 1, over = false;
  const give = (fd, bytes) => {
    sent[fd] += bytes.length;
    if (fd === 2) onOutput(new Uint8Array(0), bytes);
    else onOutput(bytes, new Uint8Array(0));
  };
  return {
    chunk(fd, seq, bytes) {
      if (over) return;
      early.set(seq, { fd, bytes });
      for (let c; (c = early.get(next)); next++) {
        early.delete(next);
        give(c.fd, c.bytes);
      }
    },
    end(out, err) {
      over = true;
      const rest = [out.subarray(sent[1]), err.subarray(sent[2])];
      if (rest[0].length || rest[1].length) onOutput(rest[0], rest[1]);
    },
  };
}

// Read back the accumulated stdout of the last 4d I/O or on-ramp run (empty string when no I/O
// powerbox ran). `slice` (not `subarray`) copies out of the SharedArrayBuffer — TextDecoder rejects
// shared views. `readParStdoutBytes` is the raw form, for binary output.
export function readParStdoutBytes({ memory, ex }) {
  const len = ex.temen_par_stdout_len();
  const ptr = ex.temen_par_stdout_ptr();
  return new Uint8Array(memory.buffer).slice(ptr, ptr + len);
}
export function readParStdout(eng) {
  return new TextDecoder().decode(readParStdoutBytes(eng));
}
// The on-ramp run's stderr (the shared host's, as the single-threaded on-ramp run returns it).
export function readParStderrBytes({ memory, ex }) {
  const len = ex.temen_par_stderr_len();
  const ptr = ex.temen_par_stderr_ptr();
  return new Uint8Array(memory.buffer).slice(ptr, ptr + len);
}
export function readParStderr(eng) {
  return new TextDecoder().decode(readParStderrBytes(eng));
}
