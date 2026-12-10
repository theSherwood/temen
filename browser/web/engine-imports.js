// How every host instantiates the **engine** wasm (`temen_browser.wasm`), and the import object it
// supplies: the page's (`par.js`), each Worker's, and the Node harnesses' (`../engine-imports.mjs`).
// One definition (#2579, INVARIANTS #15): each `temen_host` seam reaches a `globalThis` hook its host
// may install, and does nothing without one. A host whose seam must do more passes its own in `hooks`:
// the executor-2 Worker's thread platform and output relay (`worker.js`).
//
// `memory` is the shared memory the threads build imports; the plain build owns its own, so a host
// of it passes none. (Emitted wasm-JIT *units* are a different module with their own imports —
// `env.{memory,trap,call_interp}`, no `temen_host` — so they do not use this.)
import { adoptEngine, foreignImports } from './foreign-mem.js';

function engineImports(memory, hooks = {}, getMemory = () => memory) {
  const temen_host = {
    // #1284 `Region::Foreign`: detached children's own memories; only the threads build imports them.
    ...(memory ? foreignImports(memory) : {}),
    // The `webgpu` capability's seams (#2665): a page installs `web/webgpu.js`'s executor, backed by
    // its <canvas> and `navigator.gpu` (play.js). The engine decodes and checks each stream itself and
    // hands these only checked work. With no executor there is no device: -19 (ENODEV), and no
    // readback (-2) or error (0). Each returns a BigInt.
    webgpu_submit: (session, json, jsonLen, blob, blobLen) => {
      const g = globalThis.__temen_webgpu;
      return BigInt(g ? g.submit(session, getMemory(), json, jsonLen, blob, blobLen) : -19);
    },
    webgpu_read: (session, buffer, dst, cap) => {
      const g = globalThis.__temen_webgpu;
      return BigInt(g ? g.read(session, getMemory(), buffer, dst, cap) : -2);
    },
    webgpu_error: (session, dst, cap) => {
      const g = globalThis.__temen_webgpu;
      return BigInt(g ? g.error(session, getMemory(), dst, cap) : 0);
    },
    webgpu_surface: (dims, name, cap) => {
      const g = globalThis.__temen_webgpu;
      return BigInt(g ? g.surface(getMemory(), dims, name, cap) : -19);
    },
    webgpu_drop: (session) => globalThis.__temen_webgpu?.drop(session),
    // One call to a JS capability (#1419, #2579): `slot` names it, `mem` is the opaque handle to the
    // calling guest's window. The coop driver installs a servicer for a run's `onCap`, and
    // `definePowerbox` for its run (`web/coop-driver.js`'s `jsCapServicer`). -ENOSYS with none.
    js_cap_call: (slot, op, argsPtr, nArgs, mem) => {
      const h = globalThis.__temen_js_cap_call;
      return h ? BigInt(h(Number(slot), Number(op), argsPtr, nArgs, mem)) : -38n;
    },
    // The live output tee (#1414 S5a, #2663): each write to a run's stdout (`fd` 1) or stderr (2),
    // as `[ptr, ptr+len)` in linear memory, numbered by `seq`. The coop driver installs a sink for an
    // `onOutput`; it gets a fresh copy of the chunk (the memory may move after). Uses `getMemory()`
    // so the plain build (which exports its own memory rather than importing one) works identically.
    stream_chunk: (fd, seq, ptr, len) => {
      const h = globalThis.__temen_stream_chunk;
      const m = getMemory();
      if (h && m) h(fd, seq >>> 0, new Uint8Array(m.buffer, ptr >>> 0, len >>> 0).slice());
    },
    // The parallel driver's platform (#1414 B6): only an executor-2 Worker starts a run's threads.
    // Anywhere else a refused `x2_spawn` ends such a run with `ThreadFault`.
    x2_spawn: () => -1,
    x2_now_ms: () => performance.timeOrigin + performance.now(),
    x2_tierup: () => -1,
    x2_invoke: () => -1,
    ...hooks,
  };
  return memory ? { env: { memory }, temen_host } : { temen_host };
}

/**
 * Instantiate the engine `module` (a `WebAssembly.Module`, or its bytes) over `memory` (none for the
 * plain build) with `engineImports(memory, hooks)`, and return its exports, adopted: the threads build's
 * detached children's windows are memories of their own, which the engine reaches through this
 * instance's table (`adoptEngine`). `init(exports)` runs first, for what must precede any call into the
 * engine: a Worker's stack pointer and TLS block. Every host of the engine instantiates it here, so none
 * can forget to adopt it.
 */
export async function instantiateEngine(module, memory, hooks = {}, init = () => {}) {
  let mem = memory;
  const made = await WebAssembly.instantiate(module, engineImports(memory, hooks, () => mem));
  const ex = (made.instance ?? made).exports;
  if (!mem) mem = ex.memory;
  init(ex);
  if (memory) adoptEngine(ex, memory);
  return ex;
}
