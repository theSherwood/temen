// Canonical browser RunTelemetry & DomainTreeReport reader (#3407).
//
// Shared by all playground runners, workers, and DomainCard Perf tabs (INVARIANTS.md #15)
// so every demo reports the exact same regular stage breakdown, runtime counters, frame
// stats, and vs-previous / vs-oracle deltas.

export const TELEMETRY_STAGES = Object.freeze([
  'fetch',
  'decode',
  'verify',
  'compile_bc',
  'emit_jit',
  'exec',
]);

export const STAGE_LABELS = Object.freeze({
  fetch: 'Fetch',
  decode: 'Decode',
  verify: 'Verify',
  compile_bc: 'Bytecode',
  emit_jit: 'Wasm-JIT',
  exec: 'Exec',
});

export const STAGE_COLORS = Object.freeze({
  fetch: '#64748b',
  decode: '#38bdf8',
  verify: '#818cf8',
  compile_bc: '#a78bfa',
  emit_jit: '#f59e0b',
  exec: '#34d399',
});

const MAX_FRAME_SAMPLES = 120;
const _decoder = typeof TextDecoder !== 'undefined' ? new TextDecoder() : null;

export function nowMs() {
  return typeof performance !== 'undefined' && typeof performance.now === 'function'
    ? performance.now()
    : Date.now();
}

/**
 * Read the most recent `DomainTreeReport` (`version: 1`) JSON from a temen WASM instance.
 * Returns `null` if observation was disabled or no report was stashed.
 */
export function readRunReport(ex, memory) {
  if (!ex || typeof ex.temen_run_report_len !== 'function' || typeof ex.temen_run_report_ptr !== 'function') {
    return null;
  }
  const len = ex.temen_run_report_len() >>> 0;
  if (!len) return null;
  const ptr = ex.temen_run_report_ptr() >>> 0;
  if (!ptr) return null;
  const mem = memory || ex.memory;
  if (!mem || !mem.buffer) return null;
  const view = new Uint8Array(mem.buffer, ptr, len);
  // Copy out of SharedArrayBuffer before TextDecoder.decode (spec rejects SAB views).
  const bytes =
    typeof SharedArrayBuffer !== 'undefined' && mem.buffer instanceof SharedArrayBuffer
      ? new Uint8Array(view)
      : view;
  const text = _decoder
    ? _decoder.decode(bytes)
    : String.fromCharCode(...bytes);
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

/**
 * Aggregate regular counters across all domains and edges in a `DomainTreeReport`.
 */
export function summarizeReportTotals(report) {
  if (!report || !Array.isArray(report.domains)) {
    return {
      domains: 0,
      fuel_burned: 0,
      cap_calls: 0,
      tierups: 0,
      bounces: 0,
      vcpus_spawned: 0,
      fibers_created: 0,
      window_mapped: 0,
      pipe_bytes: 0,
      offer_calls: 0,
    };
  }
  let fuel_burned = 0;
  let cap_calls = 0;
  let tierups = 0;
  let bounces = 0;
  let vcpus_spawned = 0;
  let fibers_created = 0;
  let window_mapped = 0;
  for (const d of report.domains) {
    fuel_burned += Number(d.fuel_burned || 0);
    cap_calls += Number(d.cap_calls || 0);
    tierups += Number(d.tierups || 0);
    bounces += Number(d.bounces || 0);
    vcpus_spawned += Number(d.vcpus_spawned || 0);
    fibers_created += Number(d.fibers_created || 0);
    window_mapped += Number(d.window_mapped || 0);
  }
  let pipe_bytes = 0;
  for (const p of report.pipes || []) {
    pipe_bytes += Number(p.bytes_written || 0);
  }
  let offer_calls = 0;
  for (const o of report.offers || []) {
    offer_calls += Number(o.calls || 0);
  }
  return {
    domains: report.domains.length,
    fuel_burned,
    cap_calls,
    tierups,
    bounces,
    vcpus_spawned,
    fibers_created,
    window_mapped,
    pipe_bytes,
    offer_calls,
  };
}

/**
 * Create a mutable telemetry collector for one playground run.
 */
export function createRunTelemetry({
  demoId = '',
  mode = 'run',
  executor = 'x1',
  backend = 'bytecode',
} = {}) {
  const stages = {};
  for (const k of TELEMETRY_STAGES) stages[k] = 0;
  const frameSamples = [];
  let frameCount = 0;
  let report = null;
  let _executor = executor;
  let _backend = backend;
  let _mode = mode;
  let _extra = null;

  function addStage(name, ms) {
    if (!Object.prototype.hasOwnProperty.call(stages, name)) return;
    const v = Number(ms);
    if (Number.isFinite(v) && v >= 0) stages[name] += v;
  }

  function measure(name, fn) {
    const t0 = nowMs();
    try {
      return fn();
    } finally {
      addStage(name, nowMs() - t0);
    }
  }

  async function measureAsync(name, fn) {
    const t0 = nowMs();
    try {
      return await fn();
    } finally {
      addStage(name, nowMs() - t0);
    }
  }

  function recordFrame(ms) {
    const v = Number(ms);
    if (!Number.isFinite(v) || v < 0) return;
    frameCount += 1;
    frameSamples.push(v);
    if (frameSamples.length > MAX_FRAME_SAMPLES) frameSamples.shift();
  }

  function frameStats() {
    if (frameCount === 0 || frameSamples.length === 0) return null;
    const sorted = [...frameSamples].sort((a, b) => a - b);
    let sum = 0;
    for (const s of sorted) sum += s;
    const avg_ms = sum / sorted.length;
    const p95Idx = Math.min(sorted.length - 1, Math.floor(sorted.length * 0.95));
    const p95_ms = sorted[p95Idx];
    const last_ms = frameSamples[frameSamples.length - 1];
    const fps = avg_ms > 0 ? Math.min(240, 1000 / avg_ms) : 0;
    return { count: frameCount, avg_ms, p95_ms, last_ms, fps };
  }

  function snapshot(extra = null) {
    const stageCopy = {};
    let total_ms = 0;
    for (const k of TELEMETRY_STAGES) {
      stageCopy[k] = stages[k];
      total_ms += stages[k];
    }
    const mergedExtra = extra ? { ...(_extra || {}), ...extra } : _extra;
    return {
      version: 1,
      demoId,
      mode: _mode,
      executor: _executor,
      backend: _backend,
      timestamp: Date.now(),
      stages: stageCopy,
      total_ms,
      frames: frameStats(),
      totals: summarizeReportTotals(report),
      report,
      extra: mergedExtra,
    };
  }

  return {
    addStage,
    measure,
    measureAsync,
    recordFrame,
    setReport(r) {
      report = r || null;
    },
    setExecutor(e) {
      if (e) _executor = e;
    },
    setBackend(b) {
      if (b) _backend = b;
    },
    setMode(m) {
      if (m) _mode = m;
    },
    setExtra(e) {
      _extra = e ? { ...(_extra || {}), ...e } : _extra;
    },
    snapshot,
    finish(extra = null) {
      return snapshot(extra);
    },
  };
}

/**
 * Compute stage-by-stage and counter deltas between `curr` and a baseline (`prev` or oracle).
 */
export function computeTelemetryDelta(curr, prev) {
  if (!curr || !prev) return null;
  const stages = {};
  for (const k of TELEMETRY_STAGES) {
    const a = Number(curr.stages?.[k] || 0);
    const b = Number(prev.stages?.[k] || 0);
    stages[k] = {
      delta_ms: a - b,
      ratio: b > 0 ? a / b : null,
    };
  }
  const ct = Number(curr.total_ms || 0);
  const pt = Number(prev.total_ms || 0);
  const ca = curr.totals || {};
  const pa = prev.totals || {};
  return {
    total_ms_delta: ct - pt,
    total_ms_ratio: pt > 0 ? ct / pt : null,
    speedup: ct > 0 && pt > 0 ? pt / ct : null,
    prev_backend: prev.backend || null,
    curr_backend: curr.backend || null,
    stages,
    fuel_delta: Number(ca.fuel_burned || 0) - Number(pa.fuel_burned || 0),
    tierups_delta: Number(ca.tierups || 0) - Number(pa.tierups || 0),
    bounces_delta: Number(ca.bounces || 0) - Number(pa.bounces || 0),
    cap_calls_delta: Number(ca.cap_calls || 0) - Number(pa.cap_calls || 0),
  };
}

export function formatMs(ms) {
  const v = Number(ms);
  if (!Number.isFinite(v) || v === 0) return '0 ms';
  if (v < 0.01) return `${(v * 1000).toFixed(1)} µs`;
  if (v < 1) return `${v.toFixed(2)} ms`;
  if (v < 100) return `${v.toFixed(1)} ms`;
  if (v < 10000) return `${Math.round(v)} ms`;
  return `${(v / 1000).toFixed(2)} s`;
}

export function formatBytes(bytes) {
  const n = Number(bytes || 0);
  if (n < 1024) return `${n} B`;
  if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KiB`;
  return `${(n / (1024 * 1024)).toFixed(2)} MiB`;
}

export function formatCount(n) {
  const v = Number(n || 0);
  if (v >= 1_000_000) return `${(v / 1_000_000).toFixed(2)}M`;
  if (v >= 10_000) return `${(v / 1_000).toFixed(1)}K`;
  return String(v);
}

/**
 * Compact one-line summary string for status bars and structured console logs.
 */
export function formatTelemetrySummary(t) {
  if (!t) return '';
  const parts = [];
  if (t.executor) parts.push(t.executor);
  if (t.backend) parts.push(t.backend);
  parts.push(`total ${formatMs(t.total_ms)}`);
  if (t.stages?.exec > 0) parts.push(`exec ${formatMs(t.stages.exec)}`);
  if (t.totals?.domains > 0) parts.push(`${t.totals.domains} dom`);
  if (t.totals?.fuel_burned > 0) parts.push(`${formatCount(t.totals.fuel_burned)} fuel`);
  if (t.totals?.tierups > 0) parts.push(`${t.totals.tierups} jit`);
  if (t.frames) parts.push(`${t.frames.fps.toFixed(0)} fps`);
  return parts.join(' · ');
}

/**
 * Per-demo bounded history of recent `RunTelemetry` snapshots for automatic vs-previous deltas.
 */
export function createRunHistory(maxPerDemo = 10) {
  const byDemo = new Map();
  return {
    push(telemetry) {
      if (!telemetry) return null;
      const key = telemetry.demoId || '__default__';
      let list = byDemo.get(key);
      if (!list) {
        list = [];
        byDemo.set(key, list);
      }
      const prev = list.length > 0 ? list[list.length - 1] : null;
      list.push(telemetry);
      if (list.length > maxPerDemo) list.shift();
      return computeTelemetryDelta(telemetry, prev);
    },
    latest(demoId = '__default__') {
      const list = byDemo.get(demoId);
      return list && list.length > 0 ? list[list.length - 1] : null;
    },
    previous(demoId = '__default__') {
      const list = byDemo.get(demoId);
      return list && list.length > 1 ? list[list.length - 2] : null;
    },
    all(demoId = '__default__') {
      return [...(byDemo.get(demoId) || [])];
    },
    clear(demoId) {
      if (demoId == null) byDemo.clear();
      else byDemo.delete(demoId);
    },
  };
}
