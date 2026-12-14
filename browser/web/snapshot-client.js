// Main-thread client for the **snapshot workers** (issues #804/#805). Wraps a pool of Web Workers — one
// per warm module URL — in a promise-based request/reply protocol. Each worker owns its own engine
// instance + private memory + one warm session, so multiple warm cards (QuickJS, Lua) stay warm
// simultaneously (the engine holds a single warm session per instance, so a shared worker would evict one
// card's snapshot when the other pre-warms). The playground pre-warms each warm card on load (off the
// main thread, with a card indicator) and routes its Runs here, so neither the ~one-time runtime warmup
// nor a compute-heavy eval ever blocks the UI.
export class SnapshotClient {
  // `engineModule` is the already-compiled engine `WebAssembly.Module` (from `loadEngine`), posted to
  // each worker so it need not re-fetch/compile. `maxPages` is that engine's effective memory ceiling
  // (`loadEngine`'s, already clamped to the build) — a worker holds only the compiled module, never the
  // bytes, so it cannot work the ceiling out for itself and is told.
  constructor(engineModule, maxPages) {
    this._engineModule = engineModule;
    this._maxPages = maxPages;
    this._workers = new Map(); // url -> worker record
  }

  // Get-or-spawn the dedicated worker for `url` (one engine + memory + warm session per module).
  _workerFor(url) {
    let w = this._workers.get(url);
    if (w) return w;
    if (url === SnapshotClient.NIMC_KEY) this.nimWorkerSpawns = (this.nimWorkerSpawns || 0) + 1; // test hook: reuse ⇒ stays 1
    const worker = new Worker(new URL('./card-worker.js', import.meta.url), { type: 'module' });
    w = { worker, seq: 0, pending: new Map(), chunks: new Map(), bash: null, prewarm: null };
    w.ready = new Promise((resolve, reject) => {
      w._resolveReady = resolve;
      w._rejectReady = reject;
    });
    worker.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'ready') {
        w._resolveReady();
        return;
      }
      if (m.type === 'stdout-chunk') {
        // A live stdout chunk from a streaming Run — hand it to that request's sink as it arrives.
        const onChunk = w.chunks.get(m.id);
        if (onChunk) onChunk(m.bytes);
        return;
      }
      if (m.type === 'bash-out') {
        if (w.bash && w.bash.onOut) w.bash.onOut(m.text);
        return;
      }
      if (m.type === 'bash-done') {
        if (w.bash && w.bash.onDone) w.bash.onDone(m.rc);
        return;
      }
      if (m.type === 'bash-fail') {
        if (w.bash && w.bash.onFail) w.bash.onFail(m.why);
        return;
      }
      if (m.type === 'reply') {
        w.chunks.delete(m.id);
        const resolve = w.pending.get(m.id);
        if (resolve) {
          w.pending.delete(m.id);
          resolve(m);
        }
      }
    };
    worker.onerror = (e) => {
      const err = new Error(e.message || 'card worker error');
      w._rejectReady(err); // no-op once ready has settled
      // Fail every in-flight request so its caller can fall back / report, instead of hanging forever.
      for (const [id, resolve] of w.pending) resolve({ ok: false, error: err.message });
      w.pending.clear();
      if (w.bash && w.bash.onFail) w.bash.onFail(err.message);
    };
    worker.postMessage({ type: 'init', module: this._engineModule, maxPages: this._maxPages });
    this._workers.set(url, w);
    return w;
  }

  // Whether `url`'s pre-warm has been kicked off (⇒ its Run won't pay the first-Run warmup).
  isWarming(url) {
    const w = this._workers.get(url);
    return !!(w && w.prewarm);
  }

  _request(w, type, payload, onChunk) {
    const id = ++w.seq;
    if (onChunk) w.chunks.set(id, onChunk); // live stdout chunks for this request (streaming Runs)
    return new Promise((resolve) => {
      w.pending.set(id, resolve);
      w.worker.postMessage({ type, id, ...payload });
    });
  }

  // Terminate and forget the dedicated worker for `key` (private memory → safe anytime, #2246).
  terminate(key) {
    const w = this._workers.get(key);
    if (!w) return;
    w.bash = null;
    for (const [, resolve] of w.pending) resolve({ ok: false, error: 'terminated' });
    w.pending.clear();
    w.worker.terminate();
    this._workers.delete(key);
  }

  // Open the warm session for `url` on its worker (idempotent per URL). `getBytes()` fetches the module
  // bytes and is awaited only the first time. `primeJit` (default true) also pre-compiles the warm+JIT
  // tier in the worker (skip it for cards whose warm+JIT declines, e.g. Tcl). Resolves `{ ok, status }`.
  prewarm(url, getBytes, primeJit = true) {
    const w = this._workerFor(url);
    if (w.prewarm) return w.prewarm;
    w.prewarm = (async () => {
      await w.ready;
      const bytes = await getBytes();
      return this._request(w, 'prewarm', { url, bytes, primeJit });
    })();
    return w.prewarm;
  }

  // Evaluate `source` over `url`'s warm session (pre-warming first if needed), on `url`'s worker. `jit`
  // picks the warm+JIT tier. Resolves `{ ok, tier, status, value, stdout, stderr }`, or `{ ok:false,
  // error }` (the caller then falls back to the main-thread path).
  async evalWarm(url, getBytes, source, jit, onChunk) {
    const warm = await this.prewarm(url, getBytes);
    if (!warm.ok) return warm;
    return this._request(this._workers.get(url), 'eval', { url, source, jit }, onChunk);
  }

  // The reserved worker key for the nim full-compile card (its own engine instance, separate from any
  // warm-card worker). A non-URL sentinel so it never collides with a warm module URL.
  static NIMC_KEY = '__nimc__';

  // The reserved worker for **streamed plain-module Runs** (nim/C on-ramp guests): off the main thread so
  // the page paints each stdout chunk as the guest writes it (the worker's synchronous run still delivers
  // its `postMessage`s to the main thread's event loop). One shared worker — module Runs are independent
  // and short — keyed by a non-URL sentinel.
  static STREAM_KEY = '__stream__';

  // Run a plain on-ramp module off the main thread with **live stdout**: `onChunk(Uint8Array)` fires for
  // each write as it happens; resolves `{ ok, status, value, stdout, stderr }` (the full captured output),
  // or `{ ok:false, error }` (the caller then falls back to the synchronous main-thread path). `stdin` is
  // an optional `Uint8Array`.
  async runStream(bytes, stdin, onChunk) {
    const w = this._workerFor(SnapshotClient.STREAM_KEY);
    await w.ready;
    return this._request(w, 'runStream', { bytes, stdin: stdin || null }, onChunk);
  }

  // Run a module's `_start` on the **wasm-JIT tier** off the main thread with **live stdout** (#1141);
  // `onChunk(Uint8Array)` fires per write. Resolves `{ ok, status, value, stdout, stderr }`, or
  // `{ ok:false, error }` on a JIT decline/trap (the caller then falls back to the interpreter path).
  // `cacheKey` caches the emitted Module across Runs (same as the main-thread `runJitModule`).
  async runJitStream(bytes, stdin, cacheKey, onChunk) {
    const w = this._workerFor(SnapshotClient.STREAM_KEY);
    await w.ready;
    return this._request(w, 'runJitStream', { bytes, stdin: stdin || null, cacheKey }, onChunk);
  }

  // Compile a whole Nim program off the main thread, and run it. `getAssets()` resolves `{ bundle }`,
  // nimony's toolchain (the card's `nimony.blob.gz`, inflated by the caller); it is posted to the nim
  // worker once and kept there, so later Runs ship only `source`. Resolves `nimCompileRun`'s
  // `{ ok, status, exit, stdout, stderr, built, leaves, resumes }`, or `{ ok:false, error }` (the
  // caller then falls back to the main-thread path).
  async nimCompile(getAssets, source) {
    const w = this._workerFor(SnapshotClient.NIMC_KEY);
    await w.ready;
    if (!w.nimAssets) {
      w.nimAssets = (async () => {
        const a = await getAssets();
        return this._request(w, 'nimAssets', a);
      })();
    }
    let loaded;
    try {
      loaded = await w.nimAssets;
    } catch (e) {
      w.nimAssets = null; // a fetch/inflate failure: clear the cached (rejected) upload so a later Run retries
      throw e; // surfaces to runNimc's catch (fetch/build-hint error state)
    }
    if (!loaded.ok) {
      w.nimAssets = null; // worker rejected the upload: let a later Run retry it
      return { ok: false, error: loaded.error || 'nim assets failed to load' };
    }
    return this._request(w, 'nimCompile', { source });
  }

  // Abort an in-flight nim compile so a stuck/runaway guest (which can't be interrupted cooperatively)
  // never wedges the card: terminate the worker and drop its record, so the next `nimCompile` respawns a
  // fresh engine and re-sends assets. Pending requests on it never resolve — the caller drops them.
  //
  // Only fires when the worker is actually BUSY (a compile in flight). An IDLE worker is kept alive and
  // reused: it holds the inflated toolchain and an engine V8 has already optimized, and terminating it
  // would make the next Run pay both again (#1386). Reuse is safe: each Run is a fresh session over the
  // kept toolchain, and wasm memory plateaus at one Run's peak.
  cancelNim() {
    const w = this._workers.get(SnapshotClient.NIMC_KEY);
    if (!w) return;
    if (w.pending.size === 0) return; // idle → keep the warm worker; nothing to abort
    this.terminate(SnapshotClient.NIMC_KEY);
  }

  // Open an interactive `bash -i` session on a private-memory card worker (#3362, #2246, #2765,
  // #2575). Keystrokes arriving while the worker starts are buffered automatically and flushed on
  // open; `close()` terminates the isolated worker cleanly without affecting the page's engine.
  openBash(key, bytes, bins, { onOut, onDone, onFail }) {
    this.terminate(key);
    const w = this._workerFor(key);
    w.bash = { onOut, onDone, onFail };
    const queued = [];
    let opened = false;
    let closed = false;
    (async () => {
      try {
        await w.ready;
        if (closed) return;
        const r = await this._request(w, 'bashOpen', { bytes, bins: bins || null });
        if (closed) return;
        if (!r.ok) {
          if (onFail) onFail(r.error || 'bashOpen failed');
          return;
        }
        opened = true;
        for (const chunk of queued.splice(0)) {
          w.worker.postMessage({ type: 'bashKeys', bytes: chunk });
        }
      } catch (e) {
        if (!closed && onFail) onFail(String((e && e.message) || e));
      }
    })();
    return {
      sendKeys: (chunk) => {
        if (closed || !chunk || !chunk.length) return;
        if (!opened) queued.push(chunk);
        else w.worker.postMessage({ type: 'bashKeys', bytes: chunk });
      },
      close: () => {
        if (closed) return;
        closed = true;
        this.terminate(key);
      },
    };
  }

  // Persistent PostgreSQL `--single` session on a private-memory card worker (#3362, #2575):
  // keeps multi-second boot and queries off the main thread and honors real timers.
  async pgOpen(key, bytes, image) {
    const w = this._workerFor(key);
    await w.ready;
    return this._request(w, 'pgOpen', { bytes, image });
  }

  async pgQuery(key, sql) {
    const w = this._workers.get(key);
    if (!w) return { ok: false, error: 'postgres worker not open' };
    await w.ready;
    return this._request(w, 'pgQuery', { sql });
  }

  async pgSnapshot(key) {
    const w = this._workers.get(key);
    if (!w) return { ok: false, error: 'postgres worker not open' };
    await w.ready;
    return this._request(w, 'pgSnapshot', {});
  }

  async pgClose(key) {
    const w = this._workers.get(key);
    if (!w) return;
    try {
      await w.ready;
      await this._request(w, 'pgClose', {});
    } catch {
      /* worker already gone */
    }
    this.terminate(key);
  }

  // Worker-hosted DAP session (#3363): keeps long `continue` / `reverseContinue` / `seek`
  // off the main thread and transfers binary modules/artifacts without base64 JSON expansion.
  async dapReset(key = '__dap__') {
    const w = this._workerFor(key);
    await w.ready;
    return this._request(w, 'dapReset', {});
  }

  async dapStage(key, { module = null, artifact = null, fsName = null, fsData = null }) {
    const w = this._workerFor(key);
    await w.ready;
    return this._request(w, 'dapStage', { module, artifact, fsName, fsData });
  }

  async dapRequest(key, payload) {
    const w = this._workerFor(key);
    await w.ready;
    return this._request(w, 'dapRequest', { payload });
  }

  async dapFreeze(key, idle = false) {
    const w = this._workers.get(key);
    if (!w) return { ok: false, error: 'dap worker not open' };
    await w.ready;
    return this._request(w, 'dapFreeze', { idle });
  }

  dapClose(key = '__dap__') {
    this.terminate(key);
  }

  // Query `url`'s worker for its warm+JIT pre-compile state — `{ ok, jitPrimed, compiles, hits }` (for
  // tests/telemetry). Resolves `{ ok:false }` if no worker exists for `url` yet.
  stats(url) {
    const w = this._workers.get(url);
    if (!w) return Promise.resolve({ ok: false });
    return this._request(w, 'stats', {});
  }
}
