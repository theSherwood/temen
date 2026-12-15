// Unified private-memory Web Worker for playground card sessions (#3362, #2246, #2765, #2575).
//
// Owns its own `WebAssembly.Memory` and engine instance (reusing the page's compiled
// `WebAssembly.Module`), isolating every off-main-thread workload from the page's allocator so
// terminating a busy Worker can never deadlock the main thread or another card (#2246).
//
// Roles handled on this one worker script:
//   - Warm snapshot sessions (`prewarm` / `eval` / `stats`): QuickJS, Lua, MicroPython, Tcl
//   - Streamed on-ramp module runs (`runStream` / `runJitStream`)
//   - Nim full-compile toolchain (`nimAssets` / `nimCompile`)
//   - Interactive `bash -i` cooperative sessions (`bashOpen` / `bashKeys` / `bashClose`) —
//     event-driven suspend/resume with real `setTimeout` timers (#2575), zero 40 ms polling (#2765)
//   - Persistent PostgreSQL `--single` sessions (`pgOpen` / `pgQuery` / `pgSnapshot` / `pgClose`) —
//     off the main thread with real `setTimeout` timers (#2575)

import { instantiateEngine } from './engine-imports.js';
import { engineMemory } from './engine-mem.js';
import { runWarmCoop, primeWarmJit, jitCacheStats, runJitModule, nimToolchain, nimCompileRun } from './wasmjit-module.js';
import { readRunReport } from './telemetry.js';

let ex = null; // the worker's own engine exports
let memory = null; // the worker's own private WebAssembly.Memory

// ---- warm snapshot state ------------------------------------------------------------------------
let warmUrl = null;
let jitPrimePromise = null;
let jitPrimed = false;
let interpWarmPromise = null;

// ---- nim toolchain state ------------------------------------------------------------------------
let nim = null;
let nimTurn = Promise.resolve();

// ---- interactive bash coop state (#1122 / #2575 / #2765) ----------------------------------------
const BASH_COOP_DONE = 1;
const BASH_COOP_TRAP = 2;
const BASH_COOP_TIMER = 3;
const DRAIN_CAP = 1 << 16;
let bashDrainBuf = 0;
let bashActive = false;
let bashTimer = null;
let bashTimerStart = 0;
let bashDec = null;

// ---- persistent Postgres state (#2575) ----------------------------------------------------------
const PG_TIMER = 1;
let pgSessionOpen = false;
let pgTurn = Promise.resolve();
const runPgTurn = (fn) => {
  const p = pgTurn.then(fn);
  pgTurn = p.catch(() => {});
  return p;
};

// ---- live stdout relay for streaming runs -------------------------------------------------------
const relay = (id) => {
  globalThis.__temen_stream_chunk = (fd, seq, bytes) => {
    if (fd === 1) self.postMessage({ type: 'stdout-chunk', id, bytes }, [bytes.buffer]);
  };
};
const unrelay = () => {
  globalThis.__temen_stream_chunk = null;
};

const u8 = () => new Uint8Array(memory.buffer);
const readStr = (ptrFn, lenFn) => {
  const p = Number(ex[ptrFn]());
  const l = Number(ex[lenFn]());
  return p && l ? new TextDecoder().decode(u8().slice(p, p + l)) : '';
};
const readStdout = () => readStr('temen_stdout_ptr', 'temen_stdout_len');
const readStderr = () => readStr('temen_stderr_ptr', 'temen_stderr_len');

// ---- warm helpers -------------------------------------------------------------------------------
function ensureWarm(url, bytes) {
  if (warmUrl === url) return true;
  if (!bytes) return false;
  const p = Number(ex.temen_alloc(bytes.length));
  u8().set(bytes, p);
  const live = Number(ex.temen_warm_open(p, bytes.length));
  ex.temen_dealloc(p, bytes.length);
  if (live < 0 || ex.temen_status() !== 0) {
    warmUrl = null;
    return false;
  }
  warmUrl = url;
  return true;
}

async function evalWarm(source, jit) {
  const stdinBytes = source ? new TextEncoder().encode(source) : null;
  if (jit) {
    try {
      const status = await runWarmCoop(ex, memory, stdinBytes, `${warmUrl}#coop`, 1);
      return { tier: 'warm+JIT', status, value: Number(ex.temen_run_value()), stdout: readStdout(), stderr: readStderr() };
    } catch {
      // decline / trap → fall through to the warm interpreter
    }
  }
  let stdinP = 0;
  const len = stdinBytes ? stdinBytes.length : 0;
  if (len) {
    stdinP = Number(ex.temen_alloc(len));
    u8().set(stdinBytes, stdinP);
  }
  const value = Number(ex.temen_warm_eval(stdinP, len));
  const status = ex.temen_status();
  const stdout = readStdout();
  const stderr = readStderr();
  if (stdinP) ex.temen_dealloc(stdinP, len);
  return { tier: 'warm-snapshot', status, value, stdout, stderr };
}

// ---- bash coop helpers (#2575 / #2765) ----------------------------------------------------------
function clearBashTimer(advance) {
  if (bashTimer === null) return;
  clearTimeout(bashTimer);
  bashTimer = null;
  if (advance && bashActive) {
    const elapsedNs = BigInt(Math.max(0, Math.round((performance.now() - bashTimerStart) * 1e6)));
    if (elapsedNs > 0n) ex.temen_bash_coop_pass_time(elapsedNs);
  }
}

function drainBashCoop() {
  for (;;) {
    const n = Number(ex.temen_bash_coop_drain(bashDrainBuf, DRAIN_CAP));
    if (n === 0) break;
    self.postMessage({
      type: 'bash-out',
      text: bashDec.decode(u8().slice(bashDrainBuf, bashDrainBuf + n), { stream: true }),
    });
    if (n < DRAIN_CAP) break;
  }
}

function pumpBashCoop() {
  if (!bashActive) return;
  clearBashTimer(false);
  let st;
  try {
    st = Number(ex.temen_bash_coop_pump());
  } catch (err) {
    bashActive = false;
    self.postMessage({ type: 'bash-fail', why: String(err) });
    return;
  }
  drainBashCoop();
  if (st === BASH_COOP_DONE) {
    bashActive = false;
    self.postMessage({ type: 'bash-done', rc: Number(ex.temen_bash_coop_exit()) });
  } else if (st === BASH_COOP_TRAP) {
    bashActive = false;
    self.postMessage({ type: 'bash-fail', why: 'engine trap in the coop session' });
  } else if (st === BASH_COOP_TIMER) {
    // Wait out the guest's finite timer in real time (#2575). Keystrokes arriving earlier cancel
    // the timeout and advance the elapsed wall time before pumping.
    const ns = BigInt(ex.temen_bash_coop_idle_timer());
    if (ns >= 0n) {
      const ms = Math.max(0, Math.min(Number(ns / 1_000_000n), 0x7fffffff));
      bashTimerStart = performance.now();
      bashTimer = setTimeout(() => {
        bashTimer = null;
        if (!bashActive) return;
        const elapsedNs = BigInt(Math.max(1, Math.round((performance.now() - bashTimerStart) * 1e6)));
        ex.temen_bash_coop_pass_time(elapsedNs > ns ? elapsedNs : ns);
        pumpBashCoop();
      }, ms);
    }
  }
}

// ---- Postgres timer pump helper (#2575) ---------------------------------------------------------
async function drivePgTimers(rc) {
  let out = readStdout();
  while (rc === PG_TIMER) {
    const ns = BigInt(ex.temen_pg_idle_timer());
    const ms = ns > 0n ? Math.min(Number(ns / 1_000_000n), 0x7fffffff) : 0;
    const t0 = performance.now();
    await new Promise((r) => setTimeout(r, ms));
    const elapsedNs = BigInt(Math.max(1, Math.round((performance.now() - t0) * 1e6)));
    ex.temen_pg_pass_time(elapsedNs > ns ? elapsedNs : ns);
    rc = Number(ex.temen_pg_resume());
    out += readStdout();
  }
  return { rc, stdout: out };
}

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'init') {
      ({ memory } = engineMemory(null, { maxPages: msg.maxPages ?? 16384 }));
      ex = await instantiateEngine(msg.module, memory);
      // #2576: this private-memory Worker is off the browser main thread, so run-to-completion
      // timed waits can block on real wall-clock time via `memory.atomic.wait32`.
      ex.temen_set_worker_wall_clock?.(1);
      self.postMessage({ type: 'ready' });
      return;
    }

    // ---- warm sessions --------------------------------------------------------------------------
    if (msg.type === 'prewarm') {
      const ok = ensureWarm(msg.url, msg.bytes);
      self.postMessage({ type: 'reply', id: msg.id, ok, status: ok ? 0 : ex.temen_status() });
      if (ok && !interpWarmPromise) {
        interpWarmPromise = evalWarm('', false).catch(() => {});
        if (msg.primeJit !== false && !jitPrimePromise) {
          jitPrimePromise = interpWarmPromise
            .then(() => primeWarmJit(ex, memory, `${warmUrl}#coop`, 1))
            .catch(() => false)
            .finally(() => { jitPrimed = true; });
        }
      }
      return;
    }
    if (msg.type === 'eval') {
      if (!ensureWarm(msg.url, msg.bytes)) {
        self.postMessage({ type: 'reply', id: msg.id, ok: false, error: 'warm session unavailable' });
        return;
      }
      if (msg.jit) { if (jitPrimePromise) { try { await jitPrimePromise; } catch {} } }
      else if (interpWarmPromise) { try { await interpWarmPromise; } catch {} }
      relay(msg.id);
      let r;
      try {
        r = await evalWarm(msg.source, msg.jit);
      } finally {
        unrelay();
      }
      self.postMessage({ type: 'reply', id: msg.id, ok: true, ...r });
      return;
    }

    // ---- streamed module runs -------------------------------------------------------------------
    if (msg.type === 'runStream') {
      const mod = msg.bytes;
      const stdin = msg.stdin && msg.stdin.length ? msg.stdin : null;
      const mp = Number(ex.temen_alloc(mod.length));
      const sp = stdin ? Number(ex.temen_alloc(stdin.length)) : 0;
      const view = u8();
      view.set(mod, mp);
      if (sp) view.set(stdin, sp);
      relay(msg.id);
      ex.temen_set_observe_domains?.(1);
      let value;
      try {
        value = Number(ex.temen_run_onramp(mp, mod.length, sp, stdin ? stdin.length : 0));
      } finally {
        ex.temen_set_observe_domains?.(0);
        unrelay();
      }
      const status = ex.temen_status();
      const report = readRunReport(ex, memory);
      const fbw = Number(ex.temen_framebuffer_width());
      const fbh = Number(ex.temen_framebuffer_height());
      let fb = null;
      if (fbw && fbh) {
        const fp = Number(ex.temen_framebuffer_ptr());
        const fl = Number(ex.temen_framebuffer_len());
        fb = { w: fbw, h: fbh, rgba: u8().slice(fp, fp + fl) };
      }
      ex.temen_dealloc(mp, mod.length);
      if (sp) ex.temen_dealloc(sp, stdin.length);
      self.postMessage(
        { type: 'reply', id: msg.id, ok: true, status, value, stdout: readStdout(), stderr: readStderr(), fb, report },
        fb ? [fb.rgba.buffer] : [],
      );
      return;
    }
    if (msg.type === 'runJitStream') {
      const mod = msg.bytes;
      const stdin = msg.stdin && msg.stdin.length ? msg.stdin : null;
      relay(msg.id);
      ex.temen_set_observe_domains?.(1);
      let status;
      try {
        status = await runJitModule(ex, memory, mod, stdin, msg.cacheKey);
      } catch (err) {
        self.postMessage({ type: 'reply', id: msg.id, ok: false, error: String((err && err.message) || err) });
        return;
      } finally {
        ex.temen_set_observe_domains?.(0);
        unrelay();
      }
      const value = Number(ex.temen_run_value());
      const report = readRunReport(ex, memory);
      self.postMessage({ type: 'reply', id: msg.id, ok: true, status, value, stdout: readStdout(), stderr: readStderr(), report });
      return;
    }

    // ---- nim compiler ---------------------------------------------------------------------------
    if (msg.type === 'nimAssets') {
      nim = nimToolchain(msg.bundle);
      self.postMessage({ type: 'reply', id: msg.id, ok: true });
      return;
    }
    if (msg.type === 'nimCompile') {
      if (!nim) {
        self.postMessage({ type: 'reply', id: msg.id, ok: false, error: 'nim assets not loaded' });
        return;
      }
      const run = nimTurn.then(() => nimCompileRun(ex, memory, nim, msg.source));
      nimTurn = run.catch(() => {});
      const r = await run;
      const cache = { compiles: jitCacheStats.compiles, hits: jitCacheStats.hits, emits: ex.temen_coop_leaf_emits() };
      self.postMessage({ type: 'reply', id: msg.id, ok: true, ...r, ...cache });
      return;
    }

    // ---- interactive bash coop session (#1122 / #2575 / #2765) ----------------------------------
    if (msg.type === 'bashOpen') {
      clearBashTimer(false);
      bashDec = new TextDecoder();
      if (!bashDrainBuf) bashDrainBuf = Number(ex.temen_alloc(DRAIN_CAP));
      const mod = msg.bytes;
      const bins = msg.bins && msg.bins.length ? msg.bins : null;
      const mp = Number(ex.temen_alloc(mod.length));
      const bp = bins ? Number(ex.temen_alloc(bins.length)) : 0;
      const view = u8();
      view.set(mod, mp);
      if (bp) view.set(bins, bp);
      const rc = Number(ex.temen_bash_coop_open(mp, mod.length, bp, bins ? bins.length : 0));
      ex.temen_dealloc(mp, mod.length);
      if (bp) ex.temen_dealloc(bp, bins.length);
      if (rc !== 0) {
        bashActive = false;
        self.postMessage({ type: 'reply', id: msg.id, ok: false, error: `temen_bash_coop_open: ${rc}` });
        return;
      }
      bashActive = true;
      self.postMessage({ type: 'reply', id: msg.id, ok: true });
      pumpBashCoop();
      return;
    }
    if (msg.type === 'bashKeys') {
      if (!bashActive || !msg.bytes || !msg.bytes.length) return;
      clearBashTimer(true);
      const p = Number(ex.temen_alloc(msg.bytes.length));
      u8().set(msg.bytes, p);
      ex.temen_bash_coop_feed(p, msg.bytes.length);
      ex.temen_dealloc(p, msg.bytes.length);
      pumpBashCoop();
      return;
    }
    if (msg.type === 'bashClose') {
      clearBashTimer(false);
      bashActive = false;
      self.postMessage({ type: 'reply', id: msg.id, ok: true });
      return;
    }

    // ---- persistent Postgres session (#2575 / #3362) --------------------------------------------
    if (msg.type === 'pgOpen') {
      await runPgTurn(async () => {
        const mod = msg.bytes;
        const img = msg.image;
        const mp = Number(ex.temen_alloc(mod.length));
        const ip = Number(ex.temen_alloc(img.length));
        const view = u8();
        view.set(mod, mp);
        view.set(img, ip);
        const t0 = performance.now();
        const rc0 = Number(ex.temen_pg_open(mp, mod.length, ip, img.length));
        ex.temen_dealloc(mp, mod.length);
        ex.temen_dealloc(ip, img.length);
        const { rc, stdout } = await drivePgTimers(rc0);
        const ms = performance.now() - t0;
        const status = Number(ex.temen_status());
        pgSessionOpen = rc === 0;
        self.postMessage({ type: 'reply', id: msg.id, ok: true, rc, status, stdout, ms });
      });
      return;
    }
    if (msg.type === 'pgQuery') {
      await runPgTurn(async () => {
        if (!pgSessionOpen) {
          self.postMessage({ type: 'reply', id: msg.id, ok: false, error: 'postgres session not open' });
          return;
        }
        const b = new TextEncoder().encode(msg.sql.endsWith('\n') ? msg.sql : `${msg.sql}\n`);
        const p = Number(ex.temen_alloc(b.length));
        u8().set(b, p);
        const t0 = performance.now();
        const rc0 = Number(ex.temen_pg_query(p, b.length));
        ex.temen_dealloc(p, b.length);
        const { rc, stdout } = await drivePgTimers(rc0);
        const ms = performance.now() - t0;
        const status = Number(ex.temen_status());
        if (rc !== 0) pgSessionOpen = false;
        self.postMessage({ type: 'reply', id: msg.id, ok: true, rc, status, stdout, ms, sqlBytes: b.length });
      });
      return;
    }
    if (msg.type === 'pgSnapshot') {
      await runPgTurn(async () => {
        if (Number(ex.temen_pg_snapshot()) !== 0) {
          self.postMessage({ type: 'reply', id: msg.id, ok: false, error: 'snapshot unavailable' });
          return;
        }
        const p = Number(ex.temen_pg_snapshot_ptr());
        const l = Number(ex.temen_pg_snapshot_len());
        if (!p || !l) {
          self.postMessage({ type: 'reply', id: msg.id, ok: false, error: 'empty snapshot' });
          return;
        }
        const bytes = u8().slice(p, p + l);
        self.postMessage({ type: 'reply', id: msg.id, ok: true, bytes }, [bytes.buffer]);
      });
      return;
    }
    if (msg.type === 'pgClose') {
      await runPgTurn(async () => {
        ex.temen_pg_close();
        pgSessionOpen = false;
        self.postMessage({ type: 'reply', id: msg.id, ok: true });
      });
      return;
    }

    // ---- worker-hosted DAP server (#3363, #2341, #3344) -----------------------------------------
    if (msg.type === 'dapReset') {
      ex.temen_dap_reset();
      self.postMessage({ type: 'reply', id: msg.id, ok: true });
      return;
    }
    if (msg.type === 'dapStage') {
      let rc = 0;
      if (msg.module && msg.module.length) {
        const p = Number(ex.temen_alloc(msg.module.length));
        u8().set(msg.module, p);
        rc = Number(ex.temen_dap_stage_module(p, msg.module.length));
        ex.temen_dealloc(p, msg.module.length);
      }
      if (rc === 0 && msg.artifact && msg.artifact.length) {
        const p = Number(ex.temen_alloc(msg.artifact.length));
        u8().set(msg.artifact, p);
        rc = Number(ex.temen_dap_stage_artifact(p, msg.artifact.length));
        ex.temen_dealloc(p, msg.artifact.length);
      }
      if (rc === 0 && msg.fsName && msg.fsData) {
        const nb = new TextEncoder().encode(msg.fsName);
        const np = Number(ex.temen_alloc(nb.length));
        const dp = msg.fsData.length ? Number(ex.temen_alloc(msg.fsData.length)) : 0;
        const view = u8();
        view.set(nb, np);
        if (dp) view.set(msg.fsData, dp);
        rc = Number(ex.temen_dap_stage_fs_base(np, nb.length, dp, msg.fsData.length));
        ex.temen_dealloc(np, nb.length);
        if (dp) ex.temen_dealloc(dp, msg.fsData.length);
      }
      self.postMessage({ type: 'reply', id: msg.id, ok: rc === 0, rc });
      return;
    }
    if (msg.type === 'dapRequest') {
      const enc = new TextEncoder();
      const dec = new TextDecoder();
      const bytes = enc.encode(typeof msg.payload === 'string' ? msg.payload : JSON.stringify(msg.payload));
      const p = Number(ex.temen_alloc(bytes.length));
      u8().set(bytes, p);
      const rc = Number(ex.temen_dap_request(p, bytes.length));
      ex.temen_dealloc(p, bytes.length);
      if (rc !== 0) {
        self.postMessage({ type: 'reply', id: msg.id, ok: false, error: 'DAP request rejected (bad JSON)' });
        return;
      }
      const rp = Number(ex.temen_dap_response_ptr());
      const rl = Number(ex.temen_dap_response_len());
      const text = rl ? dec.decode(u8().slice(rp, rp + rl)) : '[]';
      const msgs = JSON.parse(text);
      const fw = Number(ex.temen_framebuffer_width());
      const fh = Number(ex.temen_framebuffer_height());
      let fb = null;
      if (fw && fh) {
        const fp = Number(ex.temen_framebuffer_ptr());
        const fl = Number(ex.temen_framebuffer_len());
        if (fp && fl) fb = { w: fw, h: fh, rgba: u8().slice(fp, fp + fl) };
      }
      self.postMessage(
        { type: 'reply', id: msg.id, ok: true, msgs, fb },
        fb ? [fb.rgba.buffer] : [],
      );
      return;
    }
    if (msg.type === 'dapFreeze') {
      const rc = Number(ex.temen_dap_freeze_artifact(msg.idle ? 1 : 0));
      if (rc !== 0) {
        self.postMessage({ type: 'reply', id: msg.id, ok: false, error: 'temen_dap_freeze_artifact failed' });
        return;
      }
      const rp = Number(ex.temen_dap_response_ptr());
      const rl = Number(ex.temen_dap_response_len());
      const bytes = rl ? u8().slice(rp, rp + rl) : new Uint8Array(0);
      self.postMessage({ type: 'reply', id: msg.id, ok: true, bytes }, [bytes.buffer]);
      return;
    }

    if (msg.type === 'stats') {
      self.postMessage({
        type: 'reply', id: msg.id, ok: true,
        jitPrimed, compiles: jitCacheStats.compiles, hits: jitCacheStats.hits,
      });
    }
  } catch (err) {
    self.postMessage({ type: 'reply', id: msg.id, ok: false, error: String((err && err.message) || err) });
  }
};
