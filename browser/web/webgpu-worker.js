// Dedicated WebGPU host Worker for Executor 2 (`#3558`).
//
// Owns an `OffscreenCanvas` and its `navigator.gpu` device off the page main thread, reusing
// `webgpu.js` verbatim (INVARIANTS #15). Executor 2 Workers send synchronous RPCs directly to this
// Worker over dedicated `MessagePort`s backed by the shared engine `WebAssembly.Memory`, waking on
// `Atomics.notify` with zero main-thread hops. When an engine `module` is supplied on `init`, this
// Worker also instantiates the engine to call `temen_webgpu_notify_readback` directly when a
// `mapAsync` readback completes, waking parked guest threads (`webgpu::op::WAIT`) off-main-thread.
import { instantiateEngine } from './engine-imports.js';
import { initWebGPU, resizeWebGPU, teardownWebGPU } from './webgpu.js';

let memory = null;
let ex = null;
const ports = new Set();

function handleRpc(m) {
  const g = globalThis.__temen_webgpu;
  let res = -19n; // -ENODEV
  try {
    if (g) {
      switch (m.op) {
        case 'submit':
          res = BigInt(g.submit(m.a0, memory, m.a1, m.a2, m.a3, m.a4));
          break;
        case 'read':
          res = BigInt(g.read(m.a0, memory, m.a1, m.a2, m.a3));
          break;
        case 'error':
          res = BigInt(g.error(m.a0, memory, m.a1, m.a2));
          break;
        case 'surface':
          res = BigInt(g.surface(memory, m.a0, m.a1, m.a2));
          break;
        case 'drop':
          g.drop(m.a0);
          res = 0n;
          break;
        default:
          res = -38n; // -ENOSYS
      }
    } else if (m.op === 'read') {
      res = -2n;
    } else if (m.op === 'error' || m.op === 'drop') {
      res = 0n;
    }
  } catch (e) {
    console.error('webgpu-worker RPC error:', e);
    res = -5n; // -EIO
  }
  if (m.cell) {
    new BigInt64Array(memory.buffer, m.cell + 8, 1)[0] = res;
    const flag = new Int32Array(memory.buffer, m.cell, 1);
    Atomics.store(flag, 0, 1);
    Atomics.notify(flag, 0, 1);
  }
}

self.onmessage = async (ev) => {
  const m = ev.data;
  if (m.kind === 'init') {
    try {
      memory = m.memory;
      await initWebGPU(m.canvas, { format: m.format });
      if (m.notifyPresent) {
        globalThis.__temen_webgpu_present = (session) => {
          self.postMessage({ kind: 'present', session: session >>> 0 });
        };
      }
      if (m.module) {
        ex = await instantiateEngine(m.module, memory, {}, (e) => {
          e.__stack_pointer.value = m.stackTop;
          if (e.__tls_size.value > 0) e.__wasm_init_tls(m.tlsBase);
        });
        globalThis.__temen_webgpu_wake = (session, buffer) => {
          ex.temen_webgpu_notify_readback?.(session >>> 0, buffer >>> 0);
        };
      }
      const dims = new Uint32Array(2);
      const fmtBuf = new Uint8Array(32);
      // Read back the configured canvas dimensions & preferred format from `webgpu.js`.
      const scratch = { buffer: new ArrayBuffer(48) };
      const n = globalThis.__temen_webgpu.surface(scratch, 0, 8, 32);
      const d = new Uint32Array(scratch.buffer, 0, 2);
      dims[0] = d[0];
      dims[1] = d[1];
      fmtBuf.set(new Uint8Array(scratch.buffer, 8, n));
      const format = new TextDecoder().decode(fmtBuf.subarray(0, n));
      self.postMessage({ kind: 'ready', width: dims[0], height: dims[1], format });
    } catch (e) {
      self.postMessage({ kind: 'error', message: e?.message ?? String(e) });
    }
    return;
  }
  if (m.kind === 'attach' && m.port) {
    const port = m.port;
    ports.add(port);
    port.onmessage = (e) => {
      if (e.data?.kind === 'close') {
        port.close();
        ports.delete(port);
        return;
      }
      handleRpc(e.data);
    };
    return;
  }
  if (m.kind === 'resize') {
    resizeWebGPU(m.width, m.height);
    if (m.id !== undefined) self.postMessage({ kind: 'resized', id: m.id, width: m.width, height: m.height });
    return;
  }
  if (m.kind === 'teardown') {
    globalThis.__temen_webgpu_wake = null;
    globalThis.__temen_webgpu_present = null;
    for (const p of ports) p.close();
    ports.clear();
    teardownWebGPU();
    self.postMessage({ kind: 'torn_down' });
  }
};
