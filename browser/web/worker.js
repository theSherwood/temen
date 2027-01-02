// The Web Worker of a parallel run (executor 2, #1414 B6, #2444). One Worker instantiates the
// engine once on `init` (with its own stack and TLS block) and then handles sequential `task`
// messages (`x2root` or `x2thread`) from `par.js`'s warm Worker pool without re-fetching ES modules
// or re-instantiating the engine. The page creates every Worker (no nested Workers) and never blocks:
// a browser permits a blocking `Atomics.wait` only off the main thread, so the Workers do all the
// blocking.

import { adoptMemory, foreignMemory, foreignMeta, headerOf, registerForeign, releaseAllForeign, releaseForeign } from './foreign-mem.js';
import { instantiateEngine } from './engine-imports.js';
import { emittedTier, jsCapServicer, picKeyHex, tierupJitArg, tierupJitRes, windowTier, wirePicInstance, wirePicShims } from './coop-driver.js';
const STACK = 1 << 20; // per-Worker stack
const roundUp = (n, a) => (a > 1 ? Math.ceil(n / a) * a : n);

// Persistent per-Worker state initialized once on `init` (#2444).
let memory = null, ex = null, workerStackTop = 0, availCell = null;
let jsCell = 0;
const capModules = new Map(); // capModule URL -> jsCapServicer
// Small LRU cache of compiled emitted guest WebAssembly.Modules on this Worker (collision-free byte
// compare, max 4 entries) so repeat runs on a warm Worker skip synchronous `new WebAssembly.Module`.
const compiledMods = [];
const compileCached = (bytes) => {
  for (let i = 0; i < compiledMods.length; i++) {
    const e = compiledMods[i];
    if (e.bytes.length === bytes.length && e.bytes.every((b, j) => b === bytes[j])) {
      if (i > 0) {
        compiledMods.splice(i, 1);
        compiledMods.unshift(e);
      }
      return e.mod;
    }
  }
  const mod = new WebAssembly.Module(bytes);
  compiledMods.unshift({ bytes, mod });
  if (compiledMods.length > 4) compiledMods.pop();
  return mod;
};
// Content-addressed compile-once cache of Stage 4 PIC library and monolithic child
// `WebAssembly.Module`s on this Worker (`#3557`, `#3589`), keyed by `EmitKey` hex. Seeded from
// `par.js`'s engine-wide `sharedMods` on `init`/`task` and populated back to `par.js` on miss so
// sibling Workers share one compiled V8 module zero-copy instead of recompiling.
const picModCache = new Map();
const PIC_MOD_CACHE_MAX = 64;
const recordCompiledMod = (key, mod) => {
  if (!picModCache.has(key) && picModCache.size >= PIC_MOD_CACHE_MAX) {
    picModCache.delete(picModCache.keys().next().value);
  }
  picModCache.set(key, mod);
};
const compileByKeyCached = (key, readBytes) => {
  let mod = picModCache.get(key);
  if (mod === undefined) {
    const bytes = readBytes();
    if (!bytes) return null;
    mod = new WebAssembly.Module(bytes);
    recordCompiledMod(key, mod);
    self.postMessage({ kind: 'compiledMod', key, mod });
  }
  return mod;
};

// Per-task mutable state, set before each `task` runs and cleared in `finally`.
let taskStream = false, taskTierupCell = 0, taskX2Mem = null, taskX2MemId = -1, taskLocalCap = null;
const X2_SLICE = 1n << 20n;
let x2Tier = null, x2LeafTier = null, x2Over = 0, x2Win = 0, x2Slices = 0;
const x2Leaves = new Map();
const x2PicPrograms = new Map();
const x2EngineModules = new Map();
let x2Child = null, x2ChildModule = -1, x2ChildIsLeaf = false, x2ChildMemId = -1, x2ChildScratch = 0;

// Try to atomically claim an already-warm Worker or free stack+TLS slot in `par.js`'s pool (#2444).
const tryClaimAvail = () => {
  if (!availCell) return false;
  for (;;) {
    const n = Atomics.load(availCell, 0);
    if (n <= 0) return false;
    if (Atomics.compareExchange(availCell, 0, n, n - 1) === n) return true;
  }
};

// The parallel driver's platform (#1414 B6, `X2_PLATFORM` in lib.rs): each thread of its run is a
// Worker the page assigns on `x2spawn` (reusing a warm pooled Worker when `tryClaimAvail` succeeds,
// else allocating a stack and TLS block on this Worker where blocking on dlmalloc is legal).
const x2_spawn = (threadStart, memId, handOff) => {
  const claimed = tryClaimAvail();
  const msg = { kind: 'x2spawn', start: threadStart, claimed };
  if (!claimed) {
    const tlsSize = ex.__tls_size.value, tlsAlign = ex.__tls_align.value || 1;
    msg.stackTop = ex.temen_par_alloc(STACK) + STACK;
    msg.tlsBase = tlsSize > 0 ? roundUp(ex.temen_par_alloc(tlsSize + tlsAlign), tlsAlign) : 0;
  }
  if (memId >= 0) {
    Object.assign(msg, {
      x2Mem: foreignMemory(memory, memId),
      x2MemId: memId,
      x2MemMeta: handOff ? foreignMeta(memory, memId) : undefined,
    });
  }
  self.postMessage(msg);
  if (memId >= 0 && handOff) releaseForeign(memory, memId);
  return 0;
};

const x2DrawFuel = (cap = X2_SLICE) => ex.temen_x2_fuel_draw(cap);
const x2RefundFuel = (rem) => ex.temen_x2_fuel_refund(rem);
const x2RefillFuel = (extra = 0n, cap = X2_SLICE) => {
  // Rust's `temen_x2_fuel_refill` checks poll flags (`SIGSTOP` pause-wait, `SIGKILL`/end abort)
  // and refills from the task's `BudgetTree` (`#1997`, `#2280`).
  const res = ex.temen_x2_fuel_refill(cap, extra);
  if (res < 0n) return undefined;
  if (x2Child && ex.temen_x2_paged()) x2Child.pagestateAt();
  x2Slices++;
  return res;
};
const x2Bytes = (len) => {
  if (len === 0) return null;
  const p = Number(ex.temen_x2_bytes_ptr());
  return new Uint8Array(memory.buffer).slice(p, p + len);
};
// How a tier over the engine's memory reaches the run: the run's tier as it is, and a leaf's with an
// empty table.
const x2Opts = {
  tableLog2: () => ex.temen_x2_table_log2(),
  nfuncs: () => ex.temen_x2_nfuncs(),
  tableGen: () => ex.temen_x2_table_gen(),
  slotUnit: (slot) => ex.temen_x2_slot_unit(slot),
  slotFunc: (slot) => ex.temen_x2_slot_func(slot),
  slotUnitBytes: (slot) => x2Bytes(ex.temen_x2_slot_wasm_len(slot)),
  shimBytes: (slot) => x2Bytes(ex.temen_x2_shim_len(slot)),
  callInterp: (target, argsPtr, spillLen) => ex.temen_x2_call_interp(target, argsPtr, spillLen),
  paged: () => ex.temen_x2_paged(),
  mapped: () => ex.temen_x2_mapped_now(),
  mappedNow: () => ex.temen_x2_mapped_now(),
  pagestatePtr: () => ex.temen_x2_pagestate_ptr(),
  winPtr: () => x2Win,
  deliverFaultAddr: (addr) => ex.temen_x2_deliver_fault_addr(addr),
  spillBytes: () => ex.temen_x2_spill_bytes(),
  spillPtr: () => ex.temen_x2_spill_ptr(),
  drawFuel: x2DrawFuel,
  refundFuel: x2RefundFuel,
  refillFuel: x2RefillFuel,
  tls: () => ex.temen_x2_tls(),
  setTls: (v) => ex.temen_x2_set_tls(v),
};
const ensureAuxTier = () => {
  x2LeafTier ??= emittedTier(ex, memory, {
    ...x2Opts,
    tableLog2: () => 0,
    nfuncs: () => 0,
    slotUnit: () => -1n,
    slotFunc: () => 0,
    slotUnitBytes: () => null,
    shimBytes: () => null,
  });
  return x2LeafTier;
};
// What a tier-up of program `module` runs over the engine's memory, and the tier it runs on:
// 1. A Stage 4 compile-once PIC linked program (`#3557`: per-domain shared `WebAssembly.Table`
//    over cached compiled library `WebAssembly.Module`s + per-domain linear-memory GOTs + shims).
// 2. A leaf image (`#1414 5c`: root or exec'd/spawned leaf program).
// 3. A non-root monolithic child module emitted over engine linear memory (`module > 0`).
// 4. The run's own root region emit (`X2_WASM`, or §22 unit tier when `module === undefined`).
const x2Program = (module) => {
  if (module !== undefined) {
    let pic = x2PicPrograms.get(module);
    if (pic === undefined) {
      const picCount = ex.temen_x2_program_pic_count ? ex.temen_x2_program_pic_count(module) : 0;
      if (picCount > 0) {
        const tier = ensureAuxTier();
        const tableSize = ex.temen_x2_program_pic_table_size(module);
        const table = new WebAssembly.Table({ initial: tableSize, element: 'anyfunc' });
        const baseImports = tier.imports();
        const picImports = { env: { ...baseImports.env, __indirect_function_table: table } };
        const u8 = () => new Uint8Array(memory.buffer);
        for (let lib = 0; lib < picCount; lib++) {
          const wlen = ex.temen_x2_program_pic_lib_wasm_len(module, lib);
          if (wlen === 0) continue;
          const kn = ex.temen_x2_program_pic_lib_key(module, lib);
          const kp = Number(ex.temen_x2_program_key_ptr());
          const key = picKeyHex(u8(), kp, kn);
          const mod = compileByKeyCached(key, () => {
            const wptr = Number(ex.temen_x2_program_pic_lib_wasm_ptr(module, lib));
            return u8().slice(wptr, wptr + wlen);
          });
          const inst = new WebAssembly.Instance(mod, picImports).exports;
          wirePicInstance(
            inst,
            Number(ex.temen_x2_program_pic_lib_got_ptr(module, lib)),
            ex.temen_x2_program_pic_lib_fbase(module, lib),
            ex.temen_x2_program_pic_lib_nfuncs(module, lib),
            table,
            tier,
          );
        }
        const slen = ex.temen_x2_program_pic_shims_len(module);
        if (slen > 0) {
          const sptr = Number(ex.temen_x2_program_pic_shims_ptr(module));
          const smod = compileCached(u8().slice(sptr, sptr + slen));
          const sinst = new WebAssembly.Instance(smod, picImports).exports;
          wirePicShims(sinst, table, tier);
        }
        pic = { picTable: table };
      } else {
        pic = null;
      }
      x2PicPrograms.set(module, pic);
    }
    if (pic) return [x2LeafTier, pic];
  }
  let p = module === undefined ? null : x2Leaves.get(module);
  if (p === undefined) {
    const bytes = x2Bytes(ex.temen_x2_leaf_len(module));
    if (bytes) {
      const tier = ensureAuxTier();
      p = new WebAssembly.Instance(compileCached(bytes), tier.imports()).exports;
      tier.register(p);
    } else {
      p = null;
    }
    x2Leaves.set(module, p);
  }
  if (p) return [x2LeafTier, p];
  if (module !== undefined && module > 0) {
    let cm = x2EngineModules.get(module);
    if (cm === undefined) {
      let mod = null;
      const kn = ex.temen_x2_program_key ? ex.temen_x2_program_key(module) : 0;
      if (kn > 0) {
        const kp = Number(ex.temen_x2_program_key_ptr());
        const key = `program:${picKeyHex(new Uint8Array(memory.buffer), kp, kn).slice(4)}`;
        mod = compileByKeyCached(key, () => x2Bytes(ex.temen_x2_program_len(module)));
      } else {
        const bytes = x2Bytes(ex.temen_x2_program_len(module));
        if (bytes) mod = compileCached(bytes);
      }
      if (mod) {
        const tier = ensureAuxTier();
        cm = new WebAssembly.Instance(mod, tier.imports()).exports;
        tier.register(cm);
      } else {
        cm = null;
      }
      x2EngineModules.set(module, cm);
    }
    if (cm) return [x2LeafTier, cm];
  }
  if (x2Tier === null) {
    x2Tier = emittedTier(ex, memory, x2Opts);
    const at = Number(ex.temen_x2_wasm_ptr()), n = Number(ex.temen_x2_wasm_len());
    if (n > 0) {
      const bytes = new Uint8Array(memory.buffer).slice(at, at + n);
      x2Tier.setProgram(new WebAssembly.Instance(compileCached(bytes), x2Tier.imports()).exports);
    }
  }
  return [x2Tier, x2Tier.program()];
};
const x2Enter = (module, win, mapped, over) => {
  x2Win = win;
  x2Over = over;
  // Before the globals below are armed: they arm a leaf's instance made here too.
  const [tier, program] = x2Program(module);
  tier.syncTableSync();
  for (const g of tier.mappedGlobals) g.value = mapped;
  if (ex.temen_x2_paged()) {
    const ps = Number(ex.temen_x2_pagestate_ptr());
    for (const g of tier.pagestateGlobals) g.value = ps;
  }
  tier.resetFuelSpent();
  tier.armFuel();
  tier.armEnv();
  if (taskTierupCell) Atomics.add(new Int32Array(memory.buffer), taskTierupCell >> 2, 1); // the run's count
  return [tier, x2Win, program];
};
// A detached child's tier (#1414 ED-2): its granted module's emit over the child's own memory,
// which this Worker registered for the child's root task (`windowTier`, the pump's too).
const x2ChildEnter = (mem, module, mapped, over) => {
  const childMem = mem === taskX2MemId ? taskX2Mem : foreignMemory(memory, mem);
  if (!childMem) throw new Error(`memory ${mem} is not this Worker's`);
  x2Over = over;
  if (x2Child === null || x2ChildMemId !== mem) {
    if (!x2ChildScratch) x2ChildScratch = Number(ex.temen_alloc(ex.temen_wasmjit_call_scratch_bytes()));
    x2Child = windowTier(ex, memory, childMem, {
      context: ex.temen_x2_context_slot(),
      scratch: () => x2ChildScratch,
      tableGen: () => ex.temen_x2_table_gen(),
      callInterp: (target, argsPtr, spillLen) => ex.temen_x2_call_interp(target, argsPtr, spillLen),
      bounceSlots: (target) => ex.temen_x2_bounce_slots(target),
      paged: () => ex.temen_x2_paged(),
      mapped: () => ex.temen_x2_mapped_now(),
      mappedNow: () => ex.temen_x2_mapped_now(),
      pagestate: () => [
        Number(ex.temen_x2_pagestate_ptr()),
        ex.temen_x2_pagestate_len(),
        ex.temen_x2_pagestate_version(),
      ],
      deliverFaultAddr: (addr) => ex.temen_x2_deliver_fault_addr(addr),
      drawFuel: x2DrawFuel,
      refundFuel: x2RefundFuel,
      refillFuel: x2RefillFuel,
      tls: () => ex.temen_x2_tls(),
      setTls: (v) => ex.temen_x2_set_tls(v),
    });
    x2ChildMemId = mem;
    x2ChildModule = -1;
    x2ChildIsLeaf = false;
  }
  const leafLen = ex.temen_x2_leaf_len(module);
  const isLeaf = leafLen > 0;
  if (module !== x2ChildModule || isLeaf !== x2ChildIsLeaf) {
    // #2376: a child running over its own foreign memory may have been accepted whole as a leaf
    // (`X2_LEAVES`, e.g. an exec'd POSIX binary) or emitted as a region module (`X2_PROGRAMS`).
    const bytes = isLeaf ? x2Bytes(leafLen) : x2Bytes(ex.temen_x2_program_len(module));
    if (bytes === null) throw new Error(`program ${module} has no emit`);
    x2Child.setProgram(new WebAssembly.Instance(compileCached(bytes), x2Child.imports()).exports);
    x2ChildModule = module;
    x2ChildIsLeaf = isLeaf;
  }
  for (const g of x2Child.mappedGlobals) g.value = mapped;
  if (ex.temen_x2_paged()) {
    const at = x2Child.pagestateAt();
    for (const g of x2Child.pagestateGlobals) g.value = at;
  }
  x2Child.resetFuelSpent();
  x2Child.armFuel();
  x2Child.armEnv();
  if (taskTierupCell) Atomics.add(new Int32Array(memory.buffer), taskTierupCell >> 2, 1); // the run's count
  return [x2Child, x2Child.win, x2Child.program()];
};
// Enter a tier (`enter` returns it, the window's base, the emitted function and its arguments),
// call the function, and write its results at `out` (`res` makes each a slot). Whatever throws
// comes back as the task's trap, never out of the Worker: the emitted code's own, or MALFORMED when
// the tier could not be entered.
const x2Call = (enter, out, res) => {
  let tier, win, f, args;
  try {
    [tier, win, f, args] = enter();
  } catch {
    return -1 - 12; // temen_ir::trap_code::MALFORMED: e.g. a module that does not instantiate
  }
  try {
    const ret = f(win, tier.envCell, ...args);
    tier.commitFuel();
    tier.saveTls();
    const rets = ret === undefined ? [] : Array.isArray(ret) ? ret : [ret];
    const view = new BigInt64Array(memory.buffer); // the emitted code may have grown the memory
    for (let i = 0; i < rets.length; i++) view[(out >>> 3) + i] = res(rets[i], i);
    return rets.length;
  } catch (e) {
    tier.commitFuel();
    tier.saveTls();
    return -1 - tier.trapOf(e);
  }
};
// A tier-up of the thread's task: `f{func}` (or PIC table slot `func`) of program `module`'s emit.
// When `types !== 0 && nparams + nresults > 0`, marshals scalar `i32`/`i64`/`f32`/`f64` slots via
// `tierupJitArg`/`tierupJitRes` (`#3557`); otherwise all slots are `i64`. Over the engine's memory
// (`mem` -1) it is a PIC linked program, a leaf image, a non-root child module emit, or the run's
// own root emit; over a child's own foreign memory, the child's granted module. The fuel the call
// spent goes to `work`, for the run's tier-up profile.
const x2_tierup = (module, func, types, nparams, nresults, argv, argc, win, mapped, over, out, mem, work) => {
  const hasTypes = types !== 0 && (nparams > 0 || nresults > 0);
  const tc = hasTypes ? new Uint8Array(memory.buffer).slice(types, types + nparams + nresults) : null;
  let activeTier;
  const n = x2Call(() => {
    const [tier, base, program] =
      mem < 0 ? x2Enter(module, win, mapped, over) : x2ChildEnter(mem, module, mapped, over);
    activeTier = tier;
    const at = argv >>> 3, view = new BigInt64Array(memory.buffer);
    const args = [];
    for (let i = 0; i < argc; i++) {
      args.push(tc ? tierupJitArg(view[at + i], tc[i]) : view[at + i]);
    }
    const targetFn = program.picTable ? program.picTable.get(func) : program['f' + func];
    if (typeof targetFn !== 'function') throw new Error(`missing tierup target ${module}:${func}`);
    return [tier, base, targetFn, args];
  }, out, (r, i) => (tc ? tierupJitRes(r, tc[nparams + i]) : BigInt(r)));
  if (activeTier) {
    const spent = activeTier.takeFuelSpent();
    new BigUint64Array(memory.buffer)[work >>> 3] = spent > 0n ? spent : 0n;
  }
  return n;
};
// A §22 invoke of the unit with code handle `code`: its emitted module's `f0`, instantiated once
// per Worker, its slots marshalled by the types at `types`.
const x2_invoke = (code, wasm, wasmLen, types, nparams, nresults, argv, win, mapped, over, out) => {
  const tc = new Uint8Array(memory.buffer).slice(types, types + nparams + nresults);
  return x2Call(() => {
    const [tier, base] = x2Enter(undefined, win, mapped, over);
    const unit = tier.unitForSync(code, new Uint8Array(memory.buffer).slice(wasm, wasm + wasmLen));
    const at = argv >>> 3, view = new BigInt64Array(memory.buffer);
    const args = [];
    for (let i = 0; i < nparams; i++) args.push(tierupJitArg(view[at + i], tc[i]));
    return [tier, base, unit['f0'], args];
  }, out, (r, i) => tierupJitRes(r, tc[nparams + i]));
};
const stream_chunk = (fd, seq, ptr, len) => {
  if (!taskStream) return;
  const bytes = new Uint8Array(memory.buffer, ptr >>> 0, len >>> 0).slice();
  self.postMessage({ kind: 'out', fd, seq: seq >>> 0, bytes }, [bytes.buffer]);
};
// Shared synchronous Worker-to-Worker RPC over a `MessagePort` backed by a 16-byte cell
// (`[flag: i32, _, result: i64]`) in shared engine linear memory (`#3558`). Used for both
// dedicated `OffscreenCanvas` WebGPU Workers (`webgpu-worker.js`) and Worker-pinned JS capabilities
// (`pinnedCaps`), keeping the browser main thread completely off the hot path.
let taskWebgpuPort = null;
let taskCapPorts = null; // Map<number, MessagePort> | null
const syncPortRpc = (port, msg) => {
  jsCell ||= ex.temen_par_alloc(16);
  const flag = new Int32Array(memory.buffer, jsCell, 1);
  Atomics.store(flag, 0, 0);
  port.postMessage({ ...msg, cell: jsCell });
  while (Atomics.load(flag, 0) === 0) Atomics.wait(flag, 0, 0);
  return new BigInt64Array(memory.buffer, jsCell + 8, 1)[0];
};
const webgpuHooks = {
  webgpu_submit: (session, json, jsonLen, blob, blobLen) => {
    if (taskWebgpuPort) return syncPortRpc(taskWebgpuPort, { op: 'submit', a0: session, a1: json, a2: jsonLen, a3: blob, a4: blobLen });
    const g = globalThis.__temen_webgpu;
    return BigInt(g ? g.submit(session, memory, json, jsonLen, blob, blobLen) : -19);
  },
  webgpu_read: (session, buffer, dst, cap) => {
    if (taskWebgpuPort) return syncPortRpc(taskWebgpuPort, { op: 'read', a0: session, a1: buffer, a2: dst, a3: cap });
    const g = globalThis.__temen_webgpu;
    return BigInt(g ? g.read(session, memory, buffer, dst, cap) : -2);
  },
  webgpu_error: (session, dst, cap) => {
    if (taskWebgpuPort) return syncPortRpc(taskWebgpuPort, { op: 'error', a0: session, a1: dst, a2: cap });
    const g = globalThis.__temen_webgpu;
    return BigInt(g ? g.error(session, memory, dst, cap) : 0);
  },
  webgpu_surface: (dims, name, cap) => {
    if (taskWebgpuPort) return syncPortRpc(taskWebgpuPort, { op: 'surface', a0: dims, a1: name, a2: cap });
    const g = globalThis.__temen_webgpu;
    return BigInt(g ? g.surface(memory, dims, name, cap) : -19);
  },
  webgpu_drop: (session) => {
    if (taskWebgpuPort) {
      syncPortRpc(taskWebgpuPort, { op: 'drop', a0: session });
      return;
    }
    globalThis.__temen_webgpu?.drop(session);
  },
};
// A call this Worker's thread makes to a JS capability (#2579, #3558). Priority:
// 1. A Worker-pinned capability port (`pinnedCaps`, `#3558`): direct Worker-to-Worker RPC.
// 2. A per-Worker stateless `capModule` (`#2645`): answered locally in this Worker.
// 3. The page's `onCap`: posted to the page, waiting on this Worker's shared cell.
const js_cap_call = (slot, op, argsPtr, nArgs, mem) => {
  const pinnedPort = taskCapPorts?.get(Number(slot));
  if (pinnedPort) return syncPortRpc(pinnedPort, { kind: 'jscap', slot: Number(slot), op: Number(op), argsPtr, nArgs, mem });
  if (taskLocalCap) {
    const res = taskLocalCap(slot, op, argsPtr, nArgs, mem);
    if (res !== undefined) return res;
  }
  jsCell ||= ex.temen_par_alloc(16);
  const flag = new Int32Array(memory.buffer, jsCell, 1);
  Atomics.store(flag, 0, 0);
  self.postMessage({ kind: 'jscap', cell: jsCell, slot, op, argsPtr, nArgs, mem });
  while (Atomics.load(flag, 0) === 0) Atomics.wait(flag, 0, 0);
  return new BigInt64Array(memory.buffer, jsCell + 8, 1)[0];
};

const cleanupTask = () => {
  for (const tier of [x2Tier, x2LeafTier]) tier?.free();
  if (x2Child !== null) ex.temen_dealloc(x2ChildScratch, ex.temen_wasmjit_call_scratch_bytes());
  releaseAllForeign(memory, 1);
  if (taskWebgpuPort) {
    try { taskWebgpuPort.postMessage({ kind: 'close' }); } catch { /* ignore */ }
    taskWebgpuPort.close();
    taskWebgpuPort = null;
  }
  if (taskCapPorts) {
    for (const p of taskCapPorts.values()) {
      try { p.postMessage({ kind: 'close' }); } catch { /* ignore */ }
      p.close();
    }
    taskCapPorts = null;
  }
  x2Tier = null;
  x2LeafTier = null;
  x2Leaves.clear();
  x2PicPrograms.clear();
  x2EngineModules.clear();
  x2Child = null;
  x2ChildModule = -1;
  x2ChildIsLeaf = false;
  x2ChildMemId = -1;
  x2ChildScratch = 0;
  x2Over = 0;
  x2Win = 0;
  x2Slices = 0;
  taskStream = false;
  taskTierupCell = 0;
  taskX2Mem = null;
  taskX2MemId = -1;
  taskLocalCap = null;
};

const handleMessage = async (data) => {
  const role = data.kind === 'init' ? 'init' : data.role;
  // Liveness backstop: a trap here (the instantiate, or the engine past it) rejects this async
  // handler, and a Worker's unhandled rejection does NOT fire `Worker.onerror` on the page, so the
  // page would wait on a run that has ended. Wrap the entire body so ANY trap is reported as `fail`,
  // with the panic site the hook captured.
  try {
    if (data.kind === 'init') {
      memory = data.memory;
      workerStackTop = data.stackTop;
      availCell = data.avail ? new Int32Array(data.avail) : null;
      if (data.sharedMods) {
        for (const [k, m] of data.sharedMods) recordCompiledMod(k, m);
      }
      ex = await instantiateEngine(
        data.module,
        memory,
        { ...webgpuHooks, stream_chunk, x2_spawn, x2_tierup, x2_invoke, js_cap_call },
        (e) => {
          e.__stack_pointer.value = data.stackTop; // this Worker's private stack...
          if (e.__tls_size.value > 0) e.__wasm_init_tls(data.tlsBase); // ...and TLS block (per 4b)
        },
      );
      return;
    }

    // Ensure this Worker's memory view reflects any growth that occurred while it sat idle.
    adoptMemory(memory);
    ex.__stack_pointer.value = workerStackTop;

    const { win, winSize, tierup, gptr, glen, tierupCell, start, seedLen,
      x2Mem = null, x2MemId = -1, x2MemMeta = undefined, stream = false, capModule = null,
      capFallback = false, webgpuPort = null, capPorts = null, sharedMods = null } = data;
    if (sharedMods) {
      for (const [k, m] of sharedMods) recordCompiledMod(k, m);
    }
    taskStream = !!stream;
    taskTierupCell = tierupCell || 0;
    taskX2Mem = x2Mem;
    taskX2MemId = x2MemId;
    taskWebgpuPort = webgpuPort;
    taskCapPorts = capPorts?.length ? new Map(capPorts) : null;
    if (capModule) {
      const cacheKey = `${capFallback ? '1' : '0'}:${capModule}`;
      let serv = capModules.get(cacheKey);
      if (serv === undefined) {
        serv = jsCapServicer(ex, memory, (await import(capModule)).onCap, { fallbackOnUndefined: !!capFallback });
        capModules.set(cacheKey, serv);
      }
      taskLocalCap = serv;
    } else {
      taskLocalCap = null;
    }

    // #3589 — background Stage 4 PIC pre-emit task: emits uncached PIC libraries concurrently with
    // root/sibling startup, compiles each via async `WebAssembly.compile`, and hands the compiled
    // `WebAssembly.Module` back to `par.js` for zero-copy sharing across all Workers.
    if (role === 'x2preemit') {
      try {
        while (typeof ex.temen_x2_preemit_next === 'function') {
          const wlen = Number(ex.temen_x2_preemit_next());
          if (!wlen) break;
          const kp = Number(ex.temen_x2_program_key_ptr());
          const wp = Number(ex.temen_x2_preemit_wasm_ptr());
          const u8 = new Uint8Array(memory.buffer);
          const key = picKeyHex(u8, kp, 37);
          if (!picModCache.has(key)) {
            const bytes = u8.slice(wp, wp + wlen);
            const mod = await WebAssembly.compile(bytes);
            recordCompiledMod(key, mod);
            self.postMessage({ kind: 'compiledMod', key, mod });
          }
        }
      } finally {
        cleanupTask();
      }
      self.postMessage({ kind: 'x2done' });
      return;
    }

    // #1414 B6 — the parallel driver: the root's Worker pumps the run, and each of its threads is a
    // call on a Worker of its own (`x2_spawn` above). The root reports how the run ended.
    if (role === 'x2root') {
      try {
        // A runtime-compile guest reads its unit blobs from the window: the page staged them in `win`.
        if (ex.temen_x2_open(gptr, glen, winSize, tierup ? 1 : 0, win, seedLen) === 0) {
          // #1414 5b-2: a run the page has a part in tells this Worker of each call the page answers
          // and of each idle, as the pump's driver hears of them. The page leaves its answers and
          // input in the engine's memory, where each pump takes them, and wakes this Worker for them.
          for (;;) {
            const ev = ex.temen_x2_run();
            if (ev === 6 /* COOP_RUN_CAP_PARK */) {
              const n = ex.temen_coop_cap_len();
              const words = new BigInt64Array(memory.buffer, Number(ex.temen_coop_cap_ptr()), n).slice();
              self.postMessage({ kind: 'cap', id: words[0], index: Number(words[1]), op: Number(words[2]), args: Array.from(words.slice(3)) });
            } else if (ev === 7 /* COOP_RUN_IDLE */) {
              self.postMessage({ kind: 'idle' });
              ex.temen_x2_wait(); // until the page acts, a task makes a call, or the run ends
            } else {
              break; // 0 = done, 2 = trapped: the run's report is published
            }
          }
        }
      } finally {
        cleanupTask();
      }
      const status = ex.temen_status(); // lib.rs STATUS_*: 0 ok · 3 trap · 5 exit
      if (status === 0) {
        self.postMessage({ kind: 'done', value: ex.temen_run_value().toString() });
      } else if (status === 5) {
        self.postMessage({ kind: 'exit', code: ex.temen_exit_code() });
      } else if (status === 3) {
        const p = ex.temen_trap_ptr(), n = ex.temen_trap_len();
        const name = new TextDecoder().decode(new Uint8Array(memory.buffer).slice(p, p + n));
        self.postMessage({ kind: 'trap', why: `guest trap: ${name}`, faultAddr: ex.temen_fault_addr() });
      } else {
        self.postMessage({ kind: 'fail', why: `the parallel driver did not run the guest (status ${status})` });
      }
      return;
    }
    if (role === 'x2thread') {
      try {
        if (x2Mem) registerForeign(memory, x2Mem, headerOf(x2Mem).base, x2MemId, x2MemMeta);
        ex.temen_x2_thread(start);
      } finally {
        cleanupTask();
      }
      // The thread has counted itself out of its run cleanly: return this Worker to `par.js`'s
      // warm pool (#2444) instead of calling `self.close()`.
      self.postMessage({ kind: 'x2done' });
      return;
    }
    throw new Error(`unknown role ${role}`);
  } catch (err) {
    try { cleanupTask(); } catch { /* ignore cleanup error on trap */ }
    let why = `${role} setup/host trap: ${err && err.message ? err.message : err}`;
    try {
      const plen = ex && ex.temen_par_last_panic_len ? ex.temen_par_last_panic_len() : 0;
      if (plen > 0) {
        const p = Number(ex.temen_par_last_panic_ptr());
        why += ` | panic: ${new TextDecoder().decode(new Uint8Array(memory.buffer).slice(p, p + plen))}`;
      }
    } catch { /* accessor absent or memory unusable — the trap text alone still ships */ }
    self.postMessage({ kind: 'fail', why });
  }
};

// Serialize messages so a `task` posted immediately after `init` waits for `instantiateEngine`.
let queue = Promise.resolve();
self.onmessage = (e) => {
  if (e.data && e.data.kind === 'cacheMod') {
    if (e.data.key && e.data.mod) recordCompiledMod(e.data.key, e.data.mod);
    return;
  }
  queue = queue.then(() => handleMessage(e.data));
};
