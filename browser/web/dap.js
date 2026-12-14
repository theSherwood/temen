// Minimal **Debug Adapter Protocol client** — the browser half of DEBUGGING.md's DAP-over-bytecode
// path (#3363). Supports both:
//   - `createWorkerDapClient(snapshotClient, key)` — non-blocking, runs `temen-dap` inside a
//     private-memory `card-worker.js` with batched JSON arrays, binary module/artifact/fs staging,
//     and zero-copy framebuffer transfer on `display` frames.
//   - `createDapClient(ex, memory)` — synchronous main-thread fallback with the exact same
//     Promise-returning surface (`await send`, `await sendBatch`, `await stage*`, `await freezeArtifact`).

function splitSingle(msgs) {
  return {
    response: msgs.find((m) => m.type === 'response'),
    events: msgs.filter((m) => m.type === 'event'),
    all: msgs,
  };
}

export async function createWorkerDapClient(snapshotClient, key = '__dap__') {
  let seq = 0;
  await snapshotClient.dapReset(key);

  const stage = async (opts) => {
    const r = await snapshotClient.dapStage(key, opts);
    if (!r.ok) throw new Error(r.error || 'DAP stage failed');
  };

  const send = async (command, args = {}) => {
    const req = { seq: ++seq, type: 'request', command, arguments: args };
    const r = await snapshotClient.dapRequest(key, req);
    if (!r.ok) throw new Error(r.error || `DAP request failed: ${command}`);
    return { ...splitSingle(r.msgs || []), fb: r.fb || null };
  };

  const sendBatch = async (items) => {
    const reqs = items.map(([command, args = {}]) => ({
      seq: ++seq,
      type: 'request',
      command,
      arguments: args,
    }));
    const r = await snapshotClient.dapRequest(key, reqs);
    if (!r.ok) throw new Error(r.error || 'DAP batch request failed');
    const msgs = r.msgs || [];
    const responses = new Map();
    for (const m of msgs) {
      if (m.type === 'response') responses.set(m.request_seq, m);
    }
    return {
      responses: reqs.map((q) => responses.get(q.seq) || null),
      events: msgs.filter((m) => m.type === 'event'),
      all: msgs,
      fb: r.fb || null,
    };
  };

  const freezeArtifact = async (idle = false) => {
    const r = await snapshotClient.dapFreeze(key, idle);
    if (!r.ok || !r.bytes) throw new Error(r.error || 'DAP freezeArtifact failed');
    return r.bytes;
  };

  const close = () => {
    // Keep the worker warm across sessions; reset on next open. Caller may terminate on abort.
  };

  const abort = () => {
    snapshotClient.dapClose(key);
  };

  return { send, sendBatch, stage, freezeArtifact, close, abort };
}

export function createDapClient(ex, memory) {
  let seq = 0;
  const enc = new TextEncoder();
  const dec = new TextDecoder();
  ex.temen_dap_reset();

  const stage = async ({ module = null, artifact = null, fsName = null, fsData = null }) => {
    if (module && module.length) {
      const p = ex.temen_alloc(module.length);
      new Uint8Array(memory.buffer).set(module, p);
      const rc = ex.temen_dap_stage_module(p, module.length);
      ex.temen_dealloc(p, module.length);
      if (rc !== 0) throw new Error('temen_dap_stage_module failed');
    }
    if (artifact && artifact.length) {
      const p = ex.temen_alloc(artifact.length);
      new Uint8Array(memory.buffer).set(artifact, p);
      const rc = ex.temen_dap_stage_artifact(p, artifact.length);
      ex.temen_dealloc(p, artifact.length);
      if (rc !== 0) throw new Error('temen_dap_stage_artifact failed');
    }
    if (fsName && fsData) {
      const nb = enc.encode(fsName);
      const np = ex.temen_alloc(nb.length);
      const dp = fsData.length ? ex.temen_alloc(fsData.length) : 0;
      const view = new Uint8Array(memory.buffer);
      view.set(nb, np);
      if (dp) view.set(fsData, dp);
      const rc = ex.temen_dap_stage_fs_base(np, nb.length, dp, fsData.length);
      ex.temen_dealloc(np, nb.length);
      if (dp) ex.temen_dealloc(dp, fsData.length);
      if (rc !== 0) throw new Error('temen_dap_stage_fs_base failed');
    }
  };

  const pump = (payload) => {
    const bytes = enc.encode(JSON.stringify(payload));
    const p = ex.temen_alloc(bytes.length);
    new Uint8Array(memory.buffer).set(bytes, p);
    const rc = ex.temen_dap_request(p, bytes.length);
    ex.temen_dealloc(p, bytes.length);
    if (rc !== 0) throw new Error('DAP request rejected (bad JSON)');
    const rp = ex.temen_dap_response_ptr();
    const rl = ex.temen_dap_response_len();
    const text = rl ? dec.decode(new Uint8Array(memory.buffer).slice(rp, rp + rl)) : '[]';
    const msgs = JSON.parse(text);
    const fw = ex.temen_framebuffer_width();
    const fh = ex.temen_framebuffer_height();
    let fb = null;
    if (fw && fh) {
      const fp = ex.temen_framebuffer_ptr();
      const fl = ex.temen_framebuffer_len();
      if (fp && fl) fb = { w: fw, h: fh, rgba: new Uint8Array(memory.buffer).slice(fp, fp + fl) };
    }
    return { msgs, fb };
  };

  const send = async (command, args = {}) => {
    const req = { seq: ++seq, type: 'request', command, arguments: args };
    const { msgs, fb } = pump(req);
    return { ...splitSingle(msgs), fb };
  };

  const sendBatch = async (items) => {
    const reqs = items.map(([command, args = {}]) => ({
      seq: ++seq,
      type: 'request',
      command,
      arguments: args,
    }));
    const { msgs, fb } = pump(reqs);
    const responses = new Map();
    for (const m of msgs) {
      if (m.type === 'response') responses.set(m.request_seq, m);
    }
    return {
      responses: reqs.map((q) => responses.get(q.seq) || null),
      events: msgs.filter((m) => m.type === 'event'),
      all: msgs,
      fb,
    };
  };

  const freezeArtifact = async (idle = false) => {
    const rc = ex.temen_dap_freeze_artifact(idle ? 1 : 0);
    if (rc !== 0) throw new Error('temen_dap_freeze_artifact failed');
    const rp = ex.temen_dap_response_ptr();
    const rl = ex.temen_dap_response_len();
    return rl ? new Uint8Array(memory.buffer).slice(rp, rp + rl) : new Uint8Array(0);
  };

  return { send, sendBatch, stage, freezeArtifact, close: () => {}, abort: () => {} };
}
