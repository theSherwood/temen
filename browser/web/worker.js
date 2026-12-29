// The Web Worker of a parallel run (executor 2, #1414 B6, #2444). One Worker instantiates the
// engine once on `init` (with its own stack and TLS block) and then handles sequential `task`
// messages (`x2root` or `x2thread`) from `par.js`'s warm Worker pool without re-fetching ES modules
// or re-instantiating the engine. The page creates every Worker (no nested Workers) and never blocks:
// a browser permits a blocking `Atomics.wait` only off the main thread, so the Workers do all the
// blocking.

import { adoptMemory, foreignMemory, foreignMeta, headerOf, registerForeign, releaseAllForeign, releaseForeign } from './foreign-mem.js';
import { instantiateEngine } from './engine-imports.js';
import { emittedTier, jsCapServicer, tierupJitArg, tierupJitRes, windowTier } from './coop-driver.js';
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

// Per-task mutable state, set before each `task` runs and cleared in `finally`.
let taskStream = false, taskTierupCell = 0, taskX2Mem = null, taskX2MemId = -1, taskLocalCap = null;
const X2_SLICE = 1n << 20n;
let x2Tier = null, x2LeafTier = null, x2Over = 0, x2Win = 0, x2Slices = 0;
const x2Leaves = new Map();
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
// What a tier-up of program `module` runs over the engine's memory, and the tier it runs on: its
// leaf image, which this Worker instantiates the first time (#1414 5c: the root's is program 0,
// and an image a process execs or spawns has its own), or else the run's own region emit. The run
// takes a program as a leaf before any of its tier-ups, so what a Worker finds first holds for
// the run. An invoke (`undefined`) runs a unit, on the run's tier.
const x2Program = (module) => {
  let p = module === undefined ? null : x2Leaves.get(module);
  if (p === undefined) {
    const bytes = x2Bytes(ex.temen_x2_leaf_len(module));
    if (bytes) {
      x2LeafTier ??= emittedTier(ex, memory, {
        ...x2Opts,
        tableLog2: () => 0,
        nfuncs: () => 0,
        slotUnit: () => -1n,
        slotFunc: () => 0,
        slotUnitBytes: () => null,
        shimBytes: () => null,
      });
      p = new WebAssembly.Instance(compileCached(bytes), x2LeafTier.imports()).exports;
      x2LeafTier.register(p);
    }
    x2Leaves.set(module, p);
  }
  if (p) return [x2LeafTier, p];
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
// A tier-up of the thread's task: `f{func}` of program `module`'s emit, its slots all i64. Over
// the engine's memory (`mem` -1) it is a leaf image the run runs whole, or the run's own program;
// over a child's own memory, the child's granted module. The fuel the call spent goes to `work`,
// for the run's tier-up profile.
const x2_tierup = (module, func, argv, argc, win, mapped, over, out, mem, work) => {
  let activeTier;
  const n = x2Call(() => {
    const [tier, base, program] =
      mem < 0 ? x2Enter(module, win, mapped, over) : x2ChildEnter(mem, module, mapped, over);
    activeTier = tier;
    const at = argv >>> 3, view = new BigInt64Array(memory.buffer);
    const args = [];
    for (let i = 0; i < argc; i++) args.push(view[at + i]);
    return [tier, base, program['f' + func], args];
  }, out, (r) => BigInt(r));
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
// A call this Worker's thread makes to a JS capability (#2579). With the run's `capModule`
// (#2645), the module's `onCap`, imported into this Worker, answers it here, over the calling
// task's window. Otherwise its function lives on the page: the call goes there, and the thread
// waits inside it until the page has answered in this Worker's cell (`[flag: i32, _, result:
// i64]`).
const js_cap_call = (slot, op, argsPtr, nArgs, mem) => {
  if (taskLocalCap) return taskLocalCap(slot, op, argsPtr, nArgs, mem);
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
  x2Tier = null;
  x2LeafTier = null;
  x2Leaves.clear();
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
      ex = await instantiateEngine(data.module, memory, { stream_chunk, x2_spawn, x2_tierup, x2_invoke, js_cap_call }, (e) => {
        e.__stack_pointer.value = data.stackTop; // this Worker's private stack...
        if (e.__tls_size.value > 0) e.__wasm_init_tls(data.tlsBase); // ...and TLS block (per 4b)
      });
      return;
    }

    // Ensure this Worker's memory view reflects any growth that occurred while it sat idle.
    adoptMemory(memory);
    ex.__stack_pointer.value = workerStackTop;

    const { win, winSize, tierup, gptr, glen, tierupCell, start, seedLen,
      x2Mem = null, x2MemId = -1, x2MemMeta = undefined, stream = false, capModule = null } = data;
    taskStream = !!stream;
    taskTierupCell = tierupCell || 0;
    taskX2Mem = x2Mem;
    taskX2MemId = x2MemId;
    if (capModule) {
      let serv = capModules.get(capModule);
      if (serv === undefined) {
        serv = jsCapServicer(ex, memory, (await import(capModule)).onCap);
        capModules.set(capModule, serv);
      }
      taskLocalCap = serv;
    } else {
      taskLocalCap = null;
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
  queue = queue.then(() => handleMessage(e.data));
};
