// The **cooperative tier-up driver** (`driveCoopTierupRun`) — the JS host loop over the cdylib's
// `temen_coop_*` session, and the one driver every embedder runs it with (#1954): the playground's
// runners (`wasmjit-module.js`), the nimony card, and an embedder such as c_interpret, which stages
// this file beside the engine. It depends on nothing but the cdylib's exports, the platform and
// `foreign-mem.js` (a window's memory of its own), so the two can be copied as they are.
//
// The session runs one program: on the interpreter, with hot regions or (#1954) the whole root program
// running on emitted wasm. `driveCoopTierupRun(ex, memory, opts)` pumps it to the end and returns the
// run's status; what the embedder adds is in `opts` (see the function).

import { foreignMemory, headerOf } from './foreign-mem.js';

// Slice-1 browser cache (WASM_AOT.md): a cross-Run cache of the compiled `WebAssembly.Module`, keyed
// by a caller-supplied **stable module identity** (a URL / asset name — the same content key the
// native `temen_run::CompiledCache` uses, here supplied by the caller so no per-Run hashing is needed).
// The emitted `_start` is a pure function of the guest module (stdin/source are guest *input*, fed
// through memfs/stdin, never baked into the code), so the compiled Module is reused verbatim on every
// later Run of the same module — skipping `WebAssembly.compile` (V8 codegen). Only *code* is cached: a
// fresh instance, window, and env cell are built per Run, so no guest state crosses Runs. A missing
// key (undefined) disables caching for that call. Bounded so a session that Runs many distinct modules
// can't grow it without limit.
const jitModuleCache = new Map();
export const JIT_MODULE_CACHE_MAX = 64;
export function cacheGet(key) {
  return key === undefined ? undefined : jitModuleCache.get(key);
}
export function cachePut(key, mod) {
  if (key === undefined) return;
  // Simple LRU-ish bound: drop the oldest insertion when full (Map preserves insertion order).
  if (jitModuleCache.size >= JIT_MODULE_CACHE_MAX && !jitModuleCache.has(key)) {
    jitModuleCache.delete(jitModuleCache.keys().next().value);
  }
  jitModuleCache.set(key, mod);
}
// Test/telemetry hook: how many WebAssembly.compile calls the caches have served vs skipped.
export const jitCacheStats = { compiles: 0, hits: 0 };
export function moduleCacheClear() {
  jitModuleCache.clear();
  jitCacheStats.compiles = 0;
  jitCacheStats.hits = 0;
}

// Marshal one i64 slot to the wasm type an emitted unit's `f0` declares, and a JS return back to its
// i64 slot — worker.js's `jitArg`/`jitRes` twins for the single-shot pump (#835). Type codes:
// 0 = i32 (JS Number), 1 = i64 (BigInt), 2 = f32, 3 = f64 (Numbers via the slot's float bits).
const f64buf = new DataView(new ArrayBuffer(8));
export const tierupJitArg = (slot, tc) => tc === 0 ? Number(BigInt.asIntN(32, slot))
  : tc === 1 ? slot
  : (f64buf.setBigInt64(0, slot, true), tc === 2 ? f64buf.getFloat32(0, true) : f64buf.getFloat64(0, true));
export const tierupJitRes = (ret, tc) => tc === 0 ? BigInt(ret >>> 0)
  : tc === 1 ? BigInt(ret)
  : (f64buf.setBigInt64(0, 0n, true), tc === 2 ? f64buf.setFloat32(0, ret, true) : f64buf.setFloat64(0, ret, true), f64buf.getBigInt64(0, true));

// Shared Stage 4 compile-once PIC instance/table wiring helpers used by both the cooperative driver
// and Executor 2's Worker (`worker.js`, #3557, `INVARIANTS.md` #15).
export const picKeyHex = (bytes, ptr, len) =>
  `pic:${Array.from(bytes.subarray(ptr, ptr + len), (b) => b.toString(16).padStart(2, '0')).join('')}`;
export const wirePicInstance = (inst, gotPtr, fbase, nfuncs, table, tier) => {
  inst.got.value = gotPtr;
  tier.register(inst);
  for (let fi = 0; fi < nfuncs; fi++) {
    const fn = inst['f' + fi];
    if (fn !== undefined) table.set(fbase + fi, fn);
  }
};
export const wirePicShims = (sinst, table, tier) => {
  tier.register(sinst);
  for (const [name, fn] of Object.entries(sinst)) {
    if (name.startsWith('t') && typeof fn === 'function') {
      table.set(Number(name.slice(1)), fn);
    }
  }
};

// The **cooperative tier-up driver** (#926 slice 2; since #1026 the ONE fallback tier when the
// whole-program emit declines): the single-thread, no-Worker host loop for an InterpDriven guest —
// single-vCPU or genuinely threaded alike. It wraps the `temen_coop_*` cdylib (`CoopRun`), whose
// scheduler multiplexes every vCPU of the run — the root and its `thread.spawn` descendants — on
// this one wasm thread and services concurrency, fibers, and §22 install/invoke **internally**, so
// only tier-up, a §22 `Jit.invoke` of an emitted unit, and the run's end reach here.
//
// #1312: this run's window **grows** — a guest allocator's `vm_map` past the declared window commits
// real memory rather than being refused. A window in a memory of its own (#1414 5d: a root's or a
// detached child's, on the threads build) grows in place, past a header whose end never moves. One in
// the engine's memory (a process's, and every window of the plain build) grows by reallocating, so
// its base can move mid-run. Nothing here may cache that base or the length: `eventWin()` reads the
// base per event, and the `call_interp` bounce below republishes it to every live instance's `"win"`
// global (the emitted code reloads its `win` from that global after each call). The per-event
// contract (worker.js's PAR_TIERUP shape): sync the B2 shared driver table (`call_indirect` tiers
// up, #880) when its generation advances, re-arm `"fuel"`, write the event's `"mapped"` sync (#717;
// a paged run also points `"pagestate"` at the live table, #1009), call `f{func}(win, env, ...args)`
// over the cdylib's shared memory, and deliver the results (or the trap) back to the parked vCPU;
// `env.call_interp` is the live-state bounce. Proven observably identical to `onramp_exec` by
// tests/coop_tierup_driver.rs (wasmi playing this file's role).
// #1419, #2579 — the page's half of a JS capability, a call answered inside the call: the engine's
// `temen_host.js_cap_call(slot, op, argsPtr, nArgs, mem)` import reaches `globalThis.__temen_js_cap_call`.
// A handler never sees the guest's memory: `mem` is a bounds-checked view of the calling guest's
// window (`temen_jspb_read`/`temen_jspb_write` in `src/jspb.rs`), live only for the call — in a child,
// the child's window. `null` for a guest that declares no memory.
const capEnc = new TextEncoder();
const capDec = new TextDecoder();
export function windowView(ex, memory, mem) {
  if (!mem) return null;
  const N = ex.temen_abi_is64() === 1 ? BigInt : Number; // usize params: i64 on wasm64, i32 on wasm32
  return {
    /** The guest's bytes at `[ptr, ptr+len)`, or `null` if that is not wholly inside its window. */
    bytes(ptr, len) {
      const p = ex.temen_jspb_read(mem, BigInt(ptr), N(len));
      if (!p) return null;
      return new Uint8Array(memory.buffer, Number(p), Number(len)).slice();
    },
    /** The same range decoded as UTF-8 (`''` when out of bounds). */
    str(ptr, len) {
      const b = this.bytes(ptr, len);
      return b ? capDec.decode(b) : '';
    },
    /** Write bytes (or a string) into the guest's window at `ptr`. `true` iff it landed. */
    write(ptr, data) {
      const bytes = typeof data === 'string' ? capEnc.encode(data) : data;
      const buf = ex.temen_alloc(N(bytes.length));
      if (!buf) return false;
      new Uint8Array(memory.buffer).set(bytes, Number(buf));
      const r = ex.temen_jspb_write(mem, BigInt(ptr), buf, N(bytes.length));
      ex.temen_dealloc(buf, N(bytes.length));
      return r === 0;
    },
  };
}

// The `__temen_js_cap_call` servicer over `onCap(slot, op, args, mem)`: `args` are the call's i64
// arguments as BigInts and `mem` its window view. It returns the call's one i64 (a Number or BigInt;
// nothing is 0). A handler that throws answers -EIO (-5): it must not unwind through the engine.
export function jsCapServicer(ex, memory, onCap, { fallbackOnUndefined = false } = {}) {
  return (slot, op, argsPtr, nArgs, mem) => {
    try {
      const n = Number(nArgs);
      const args = n ? Array.from(new BigInt64Array(memory.buffer, Number(argsPtr), n)) : [];
      const res = onCap(slot, op, args, windowView(ex, memory, mem));
      if (fallbackOnUndefined && res === undefined) return undefined;
      return BigInt(res ?? 0);
    } catch (e) {
      console.error(`JS capability ${slot} (op ${op}):`, e);
      return -5n;
    }
  };
}

/// #1896 — whether this host can **suspend** a leaf's emitted frames where a call in it parks: JSPI
/// (`WebAssembly.Suspending` / `WebAssembly.promising`). Pass it to `temen_nim_open`: without it the
/// engine offers no leaf that can park, and such a process runs interpreted instead.
export const suspendsLeaves = typeof WebAssembly.Suspending === 'function'
  && typeof WebAssembly.promising === 'function';

/// `temen_coop_open` mode flags (`browser/src/lib.rs`).
export const COOP_LEAF_ROOT = 1;
export const COOP_LEAF_SUSPENDS = 2;
export const COOP_NO_REGIONS = 4;
export const COOP_CHILD_TIERUP = 8;

/// #3534 — recommended `temen_coop_open` mode for multi-vat browser hosts: sparse virtual root
/// window (`COOP_NO_REGIONS`), wasm-JIT tier-up for both monolithic and Stage 4 PIC children
/// (`COOP_CHILD_TIERUP`), and JSPI parking bounces (`COOP_LEAF_SUSPENDS`) whenever the host
/// supports JSPI so child vats stay on wasm across blocking cap/IPC waits.
export const coopMultiVatMode = () => COOP_NO_REGIONS
  | COOP_CHILD_TIERUP
  | (suspendsLeaves ? COOP_LEAF_SUSPENDS : 0);

// The **emitted tier** one host thread runs emitted code with (#1414 B6-3b): the shared dispatch table
// that code calls through (Model B2, #880), what fills it — the run's region emit, installed §22 units,
// and bounce shims for slots whose function stays on the interpreter — the globals every live
// instance shares, the env cell, the bounce back into the interpreter, and how a trap in emitted code
// is named. The coop driver keeps one for its run, and each thread of the parallel driver one on its
// Worker. `x` reads the run it serves:
// - `tableLog2()`, `nfuncs()`: the table's size, and its natural prefix (the program's functions);
// - `tableGen()`, `slotUnit(slot)`: the table's generation, and the `(domain, unit)` installed at a
//   slot (a BigInt; negative for none);
// - `slotUnitBytes(slot)`, `shimBytes(slot)`: the emitted wasm of a slot's installed unit, and a
//   slot's bounce shim, each `null` when there is none;
// - `callInterp(target, argsPtr, spillLen)`: one bounce into the interpreter (`0` returned, `1`
//   trapped, `2` parked: #1896);
// - `paged()`, `mapped()`, `mappedNow()`, `pagestatePtr()`, `winPtr()`: the window as emitted code
//   sees it — whether it is page-checked, the event's extent (a paged run's table coverage), the
//   extent now, the page-state table, and the base;
// - `deliverFaultAddr(addr)`: where a memory fault in emitted code faulted;
// - `spillBytes()`, `spillPtr()`: the spill stack a collecting guest's frames push to (#1627);
// - `fuelOut()` (optional): emitted code spent its fuel. Return more for every instance to run on
//   with, or nothing to let the code trap `OutOfFuel`; without it, it traps.
// - `envCell` (optional): where in `memory` the env cell is, when the host places it (in the header
//   of a window's own memory: #1414 ED-2, 5d, `windowTier`); without it, the tier allocates one in
//   the engine's memory.
// Everything here is synchronous but `syncTable` and `unitFor`, which the coop driver awaits at its
// event boundaries; a host that cannot await uses `syncTableSync` and `unitForSync`.
// #2126 — a native wasm trap (no `env.trap`) still names itself in its `RuntimeError` message. The
// wording is the engine's, not the spec's, so only messages that say exactly one of the interpreter's
// traps are named (their `temen_ir::trap_code`); any other stays unnamed (`0`). ("integer overflow" is
// not one: SpiderMonkey and JSC say it for an out-of-range float→int conversion too, which the
// interpreter calls `BadConversion`.)
const NATIVE_TRAPS = [
  [/^(divide by zero|remainder by zero|integer divide by zero|division by zero)$/i, 1], // DIV_BY_ZERO
  [/^divide result unrepresentable$/i, 2], // INT_OVERFLOW
  [/^(float unrepresentable in integer range|invalid conversion to integer|out of bounds trunc operation)$/i, 3], // BAD_CONVERSION
  [/^unreachable$/i, 4], // UNREACHABLE
  // #2409: V8 ("null function or function signature mismatch"), SpiderMonkey ("indirect call to
  // null" / "indirect call signature mismatch"), JSC ("call_indirect to a signature that does not
  // match" / "null function" / "call_indirect to null").
  [/^(null function or function signature mismatch|indirect call to null|indirect call signature mismatch|call_indirect to a signature that does not match|call_indirect to null|null function)$/i, 5], // INDIRECT_CALL_TYPE
];
const STACK_OVERFLOW_RE = /^(maximum call stack size exceeded|too much recursion|call stack size exceeded)$/i;
export const nativeTrap = (e) => {
  if (e instanceof RangeError) {
    return STACK_OVERFLOW_RE.test(e.message) ? 13 : 0; // STACK_OVERFLOW
  }
  if (!(e instanceof WebAssembly.RuntimeError)) return 0;
  const hit = NATIVE_TRAPS.find(([re]) => re.test(e.message));
  return hit ? hit[1] : 0;
};

export function emittedTier(ex, memory, x) {
  const mappedGlobals = []; // every live instance's "mapped" — the post-bounce fan-out set (#717)
  const fuelGlobals = [];
  const pagestateGlobals = []; // #1009 paged: the "pagestate" base globals (only a paged main module has one)
  // #1312: every live instance's "win" — the live window BASE. A window in the engine's memory grows
  // on a guest `vm_map` by reallocating, so its base can move mid-run. The emitted entry
  // publishes its own `win` argument here, so this set only has to be written when the base actually
  // changed: after a bounce that may have grown the window (below). Every emitted function reloads
  // its `win` local from this global after each call, so the write takes effect immediately.
  const winGlobals = [];
  let lastMapped = null, lastPs = null, lastWin = null;
  const register = (exports) => {
    if (exports.mapped) { mappedGlobals.push(exports.mapped); lastMapped = null; }
    if (exports.fuel) fuelGlobals.push(exports.fuel);
    if (exports.pagestate) { pagestateGlobals.push(exports.pagestate); lastPs = null; }
    if (exports.win) { winGlobals.push(exports.win); lastWin = null; }
  };
  // #846/#880 — the shared driver table (Model B2): the region emit and every §22 unit
  // `call_indirect` through it, and the host populates its slots from the run's dispatch table (an
  // installed unit's emitted `f0`, an emitted program function's `f{i}`, or a bounce shim for an
  // interpreter-resident target). `env.call_interp` bounces a cross-tier helper back through the
  // live-state bounce (routed to the tiering-up task's env), then fans the fresh "mapped" extent out
  // to every live instance. A non-shimmable guest reports `table_log2 == 0` (a 1-slot table) and
  // emits in local-table mode, so the shared table is inert for it.
  const tsize = 1 << x.tableLog2();
  const table = new WebAssembly.Table({ initial: tsize, maximum: tsize, element: 'anyfunc' });
  const envBytes = ex.temen_wasmjit_env_bytes();
  const placed = x.envCell !== undefined;
  const baseEnvCell = placed ? x.envCell : Number(ex.temen_alloc(envBytes));
  let envCell = baseEnvCell;
  // #1627: a collecting guest's emitted frames push their live words to a spill stack named by the
  // env cell's cursor pair; every event is an outermost entry, so each one re-arms it at the base.
  const spillBytes = x.spillBytes();
  const spillBase = spillBytes ? Number(x.spillPtr()) : 0;
  const spillOff = ex.temen_wasmjit_spill_sp_off();
  const faultOff = ex.temen_wasmjit_fault_off();
  const tlsOff = ex.temen_wasmjit_tls_off();
  const freezeStateOff = ex.temen_wasmjit_freeze_state_off ? ex.temen_wasmjit_freeze_state_off() : -1;
  const freezeCurOff = ex.temen_wasmjit_freeze_cur_off ? ex.temen_wasmjit_freeze_cur_off() : -1;
  const freezeEndOff = ex.temen_wasmjit_freeze_end_off ? ex.temen_wasmjit_freeze_end_off() : -1;
  const FREEZE_BUF_BYTES = 65536;
  let ownedFreezeBuf = 0;
  let lastFreezeBase = 0;
  // #1068: cache the DataView over `memory.buffer` (invalidated automatically if non-shared memory
  // grows and replaces its ArrayBuffer) to avoid 3 DataView allocations on every cross-tier bounce.
  let dvCache = null;
  const dvOf = () => {
    const buf = memory.buffer;
    if (dvCache === null || dvCache.buffer !== buf) dvCache = new DataView(buf);
    return dvCache;
  };
  const loadTls = () => {
    if (x.tls) dvOf().setBigInt64(envCell + tlsOff, x.tls(), true);
  };
  const saveTls = () => {
    if (x.setTls) x.setTls(dvOf().getBigInt64(envCell + tlsOff, true));
  };
  // #1997: budget-chain fuel accounting across slices, multi-instance tiers, and nested bounces.
  // `fuelArmed` is the value last published to every `fuelGlobals` entry; `fuelActive` tracks
  // whether a drawn slice is currently held by emitted frames (preventing double-refunds).
  let fuelArmed = 0n;
  let fuelActive = false;
  let fuelSpent = 0n;
  const resetFuelSpent = () => { fuelSpent = 0n; };
  const takeFuelSpent = () => {
    const s = fuelSpent;
    fuelSpent = 0n;
    return s;
  };
  const resetFuelArmed = () => {
    fuelArmed = 0n;
    fuelActive = false;
  };
  const armFuelExact = (n) => {
    fuelArmed = n;
    fuelActive = n >= 0n;
    for (const g of fuelGlobals) g.value = n;
    return n;
  };
  const armFuel = (cap) => {
    const drawn = x.drawFuel ? x.drawFuel(cap) : (1n << 61n);
    return armFuelExact(drawn);
  };
  const commitFuel = () => {
    if (!fuelActive) return 0n;
    let burned = 0n;
    for (const g of fuelGlobals) {
      const d = fuelArmed - g.value;
      if (d > 0n) burned += d;
    }
    const rem = fuelArmed > burned ? fuelArmed - burned : 0n;
    const spent = fuelArmed > rem ? fuelArmed - rem : 0n;
    fuelSpent += spent;
    fuelArmed = 0n;
    fuelActive = false;
    if (x.refundFuel && rem > 0n) x.refundFuel(rem);
    return spent;
  };
  const refillOnTrap = (cap) => {
    // The triggering instance's global just stepped from 0 -> -1 (spending `fuelArmed + 1n`).
    // Any other instance on this tier may also have burned fuel during this slice.
    let extra = 0n;
    if (fuelActive) {
      for (const g of fuelGlobals) {
        if (g.value >= 0n) {
          const d = fuelArmed - g.value;
          if (d > 0n) extra += d;
        }
      }
      fuelSpent += fuelArmed + 1n + extra;
    }
    fuelArmed = 0n;
    fuelActive = false;
    if (x.refillFuel) return x.refillFuel(extra, cap);
    if (x.fuelOut) return x.fuelOut();
    return undefined;
  };
  // #1822 — the code the running emitted frames last passed to `env.trap` before aborting (a memory
  // fault, spent fuel, a spill overflow), handed to the trap deliver so the guest sees that trap. Each
  // event's entry resets it (`armEnv`); `0` — no `env.trap` — is a native wasm trap (`nativeTrap`).
  let lastTrap = 0;
  const recordTrap = (code) => { lastTrap = code; };
  const armFreeze = () => {
    if (freezeStateOff < 0 || freezeCurOff < 0 || freezeEndOff < 0) return false;
    let base = 0;
    let bytes = 0;
    if (x.freezeBuf) {
      [base, bytes] = x.freezeBuf();
    } else {
      if (ownedFreezeBuf === 0) ownedFreezeBuf = Number(ex.temen_alloc(FREEZE_BUF_BYTES));
      base = ownedFreezeBuf;
      bytes = FREEZE_BUF_BYTES;
    }
    if (!base || bytes === 0) return false;
    lastFreezeBase = base;
    const dv = dvOf();
    dv.setInt32(envCell + freezeStateOff, 1 /* FREEZE_STATE_UNWINDING */, true);
    dv.setUint32(envCell + freezeCurOff, base >>> 0, true);
    dv.setUint32(envCell + freezeEndOff, (base + bytes) >>> 0, true);
    resetFuelArmed();
    return true;
  };
  const takeFreezeBytes = () => {
    if (freezeStateOff < 0 || !lastFreezeBase) return null;
    const dv = dvOf();
    if (dv.getInt32(envCell + freezeStateOff, true) !== 1) return null;
    const cur = dv.getUint32(envCell + freezeCurOff, true);
    dv.setInt32(envCell + freezeStateOff, 0, true);
    const len = cur > lastFreezeBase ? cur - lastFreezeBase : 0;
    return len > 0 ? { base: lastFreezeBase, len, foreign: Boolean(x.freezeBuf) } : null;
  };
  // The `env.trap` every instance made here imports. Emitted code calls it with `OUT_OF_FUEL` when
  // its fuel runs out, and runs on if the counter was refilled — or unwinds cooperatively if a
  // freeze is pending (#3547).
  const trap = (x.refillFuel || x.fuelOut)
    ? (code) => {
      if (code !== 11 /* temen_ir::trap_code::OUT_OF_FUEL */) return recordTrap(code);
      if (x.freezeRequested?.() === 1 && armFreeze()) return;
      const more = refillOnTrap();
      if (more === undefined || more < 0n) return recordTrap(code);
      armFuelExact(more);
    }
    : recordTrap;
  const armEnv = () => {
    lastTrap = 0;
    lastMapped = null;
    lastPs = null;
    lastWin = null;
    const dv = dvOf();
    dv.setBigInt64(envCell, fuelActive ? fuelArmed : (1n << 61n), true);
    if (freezeStateOff >= 0) dv.setInt32(envCell + freezeStateOff, 0, true);
    if (spillBase) {
      dv.setUint32(envCell + spillOff, spillBase, true);
      dv.setUint32(envCell + spillOff + 4, spillBase + spillBytes, true);
    }
    loadTls();
  };
  const bounce = (target, argsPtr) => {
    // #1997: refund exact unburned fuel to the task's `FuelCell` before entering the interpreter
    // so bounces (and nested bounces) share one fuel accounting chain without double-spending.
    commitFuel();
    saveTls();
    // #1627: a spilling run hands the bounce the words its emitted frames pushed, `[base, cursor)`.
    const spillLen = spillBase
      ? (dvOf().getUint32(envCell + spillOff, true) - spillBase) / 8
      : 0;
    return x.callInterp(target, argsPtr, spillLen);
  };
  // The region emit's exports, whose `f{i}` fill the table's natural prefix (`setProgram`).
  let program = {};
  // #1009: rebuild the table only when the run's dispatch table changed (a §22 install/uninstall
  // moves its generation) — a card that never installs syncs the table once, not per tier-up.
  let syncedGen = -1;
  // Shared table is inert when `tsize <= 1 && nfuncs === 0` (local-table child/leaf `windowTier`s):
  // skip the per-bounce `tableGen()` FFI probe there.
  const hasSharedTable = tsize > 1 || x.nfuncs() > 0;
  // What a bounce's return fans out to the live instances — and a parked call's (#1896).
  const afterBounce = (rc, fuelCap, force = false) => {
    if (force) {
      lastMapped = null;
      lastPs = null;
      lastWin = null;
    }
    // #1233: the bounce may have been a `Jit.install`/`uninstall` issued from the emitted frame
    // itself (Forth's outer interpreter defining a word, then `call.dyn`ing it) — the table moved
    // mid-event, and the frame's next `call_indirect` must find the new occupant, not a stale or
    // empty slot. Rebuild synchronously, before the globals fan-out below primes any instance this
    // creates (a word unit is tiny; one over the sync compile budget gets a bounce shim now and its
    // emitted unit at the next event-boundary sync).
    if (rc === 0 && hasSharedTable && x.tableGen() !== syncedGen) syncTableSync();
    // #1009 paged: the grow rebuilt the page-state table (in `call_interp`) — fan the fresh coverage
    // to "mapped" and re-point "pagestate"; else the #717 scalar extent (the pump's twin).
    if (mappedGlobals.length || pagestateGlobals.length) {
      if (x.paged()) {
        const cover = x.mapped();
        if (cover !== lastMapped) {
          for (const g of mappedGlobals) g.value = cover;
          lastMapped = cover;
        }
        const ps = Number(x.pagestatePtr());
        if (ps !== lastPs) {
          for (const g of pagestateGlobals) g.value = ps;
          lastPs = ps;
        }
      } else if (mappedGlobals.length) {
        const now = x.mappedNow();
        if (now !== lastMapped) {
          for (const g of mappedGlobals) g.value = now;
          lastMapped = now;
        }
      }
    }
    // #1312: the bounce ran interpreted guest code, which may have `vm_map`-grown the window. In the
    // engine's memory a grow reallocates the backing and can MOVE it, so publish the current base to
    // every live instance — the emitted frame reloads its `win` from this global on return from the
    // bounce. Read it fresh here (never cached): this is the one point in the run where it can change.
    // (A window in a memory of its own grows in place: its base is the header's end, always.)
    if (winGlobals.length) {
      const base = Number(x.winPtr());
      if (base !== lastWin) {
        for (const g of winGlobals) g.value = base;
        lastWin = base;
      }
    }
    loadTls();
    if (rc === 0) armFuel(fuelCap);
  };
  const callInterp = (target, argsPtr) => {
    const rc = bounce(target, argsPtr);
    afterBounce(rc);
    if (rc !== 0) throw new Error('bounce trap'); // unwind to the deliver below
  };
  const imports = (call_interp = callInterp, onTrap = trap) => ({ env: {
    memory,
    __indirect_function_table: table,
    trap: onTrap,
    call_interp,
  } });
  // The trap emitted frames ended with (`e`, what they threw): their `env.trap` code, else the native
  // trap's. A memory fault's guard left its faulting address in the env cell (#2126), which the run
  // reports as the interpreter would.
  const trapOf = (e) => {
    const code = lastTrap || nativeTrap(e);
    if (code === 8 /* MEMORY_FAULT */) {
      x.deliverFaultAddr(dvOf().getBigInt64(envCell + faultOff, true));
    }
    return code;
  };
  // Per-code-handle unit instances (a runtime-compiled §22 unit runs emitted on JIT_INVOKE — the
  // JACL macro-staging shape). Async instantiation: a macro unit can exceed the sync compile budget.
  const jitUnits = new Map();
  const shims = new Map();
  const instantiateUnit = async (bytes) => {
    const inst = await WebAssembly.instantiate(await WebAssembly.compile(bytes), imports());
    register(inst.exports);
    return inst.exports;
  };
  // #1233: the synchronous twin, for a rebuild inside a bounce (no event boundary to await at). An
  // instance created mid-event gets the active slice budget when `afterBounce` calls `armFuel`.
  const instantiateUnitSync = (bytes) => {
    const inst = new WebAssembly.Instance(new WebAssembly.Module(bytes), imports());
    register(inst.exports);
    if (inst.exports.fuel) inst.exports.fuel.value = fuelActive ? fuelArmed : (1n << 61n);
    return inst.exports;
  };
  const shimFor = async (slot, code) => {
    const key = `${slot}#${code}`;
    let f = shims.get(key);
    if (f === undefined) {
      const bytes = x.shimBytes(slot);
      if (bytes === null) return null;
      f = (await instantiateUnit(bytes))['t'];
      shims.set(key, f);
    }
    return f;
  };
  // Bounce shims are under 200 bytes each and a table rebuild instantiates one per interpreter-
  // resident slot (~200 on the JACL compiler card). Going through the ASYNC compile queue for them is
  // pathological: V8 can park one such `WebAssembly.instantiate` promise for seconds behind its own
  // background work on the big emitted module (measured: the SECOND warm-coop run's rebuild took
  // 6.2 s for 224 shims, one of them 6.15 s, while the first and third took ~50 ms — the playground's
  // tier-up mode failed its second compile on this). Synchronous instantiation is immune (~25 ms for
  // all 224) and a shim is far under the main-thread sync-compile budget; a shim that isn't (never
  // seen) falls back to the async path.
  const shimForFast = async (slot, code) => {
    try {
      return shimForSync(slot, code);
    } catch {
      return shimFor(slot, code);
    }
  };
  const shimForSync = (slot, code) => {
    const key = `${slot}#${code}`;
    let f = shims.get(key);
    if (f === undefined) {
      const bytes = x.shimBytes(slot);
      if (bytes === null) return null;
      f = instantiateUnitSync(bytes)['t'];
      shims.set(key, f);
    }
    return f;
  };
  // `key`: a surfaced JIT_INVOKE's code handle (a Number — live for that invoke), or an installed
  // slot's `(domain, unit)` identity (`slotUnit`, a BigInt) — distinct key types, one cache. An
  // installed slot is never keyed by handle: the guest revokes it right after `install`.
  // #1378 again, on the unit path: a guest-compiled §22 unit (a JACL macro body: ~1.1 KB) went through
  // the ASYNC compile queue, and V8 parks that behind its background work on the just-compiled emitted
  // module — measured 2.9 s / 3.7 s for the tour's two macro invokes on the first two warm-coop runs,
  // 88 ms on the third. Instantiate synchronously when the unit is under the main-thread sync-compile
  // budget (a `new WebAssembly.Module` over it throws — then the async path, as before).
  const unitFor = async (key, bytes) => {
    let unit = jitUnits.get(key);
    if (unit === undefined) {
      try {
        unit = instantiateUnitSync(bytes);
      } catch {
        unit = await instantiateUnit(bytes);
      }
      jitUnits.set(key, unit);
    }
    return unit;
  };
  // `unitFor` for a host that cannot await: a Worker, which may compile a module of any size.
  const unitForSync = (key, bytes) => {
    let unit = jitUnits.get(key);
    if (unit === undefined) {
      unit = instantiateUnitSync(bytes);
      jitUnits.set(key, unit);
    }
    return unit;
  };
  // Rebuild the shared table from the run's dispatch table whenever its generation moved: at each
  // event boundary (`syncTable`) and — #1233 — inside `env.call_interp` after a bounce that installed
  // or uninstalled (`syncTableSync`). A slot in the natural prefix holds the emitted program `f{slot}`
  // (or a bounce shim if that function stayed interpreted); a slot past it holds an installed unit's
  // `f0` (fetched by slot, cached by unit identity) or a shim for an interpreter-resident target.
  const nfuncs = x.nfuncs();
  const slotExport = (slot) => 'f' + (x.slotFunc ? x.slotFunc(slot) : 0);
  // #3499 — instantiate the whole static bounce-shim prefix in one wasm module (cached across runs
  // by `shimsCacheKey`) instead of compiling hundreds of individual 1-function shim modules.
  let shimBundle;
  const ensureShimBundle = async () => {
    if (shimBundle !== undefined) return shimBundle;
    if (!x.shimsBundle) { shimBundle = null; return null; }
    let mod = cacheGet(x.shimsCacheKey);
    if (mod === undefined) {
      const bytes = x.shimsBundle();
      if (!bytes || bytes.length === 0) { shimBundle = null; return null; }
      mod = await WebAssembly.compile(bytes);
      cachePut(x.shimsCacheKey, mod);
    }
    const inst = new WebAssembly.Instance(mod, imports());
    register(inst.exports);
    shimBundle = inst.exports;
    return shimBundle;
  };
  const ensureShimBundleSync = () => {
    if (shimBundle !== undefined) return shimBundle;
    if (!x.shimsBundle) { shimBundle = null; return null; }
    let mod = cacheGet(x.shimsCacheKey);
    if (mod === undefined) {
      const bytes = x.shimsBundle();
      if (!bytes || bytes.length === 0) { shimBundle = null; return null; }
      try {
        mod = new WebAssembly.Module(bytes);
        cachePut(x.shimsCacheKey, mod);
      } catch {
        shimBundle = null;
        return null;
      }
    }
    const inst = new WebAssembly.Instance(mod, imports());
    register(inst.exports);
    shimBundle = inst.exports;
    return shimBundle;
  };
  const syncTable = async () => {
    const gen = x.tableGen();
    if (gen === syncedGen) return;
    let bundle = shimBundle;
    for (let slot = 0; slot < tsize; slot++) {
      let entry = null;
      if (slot < nfuncs) {
        entry = program['f' + slot];
        if (entry === undefined) {
          if (bundle === undefined) bundle = await ensureShimBundle();
          entry = bundle?.['t' + slot] ?? await shimForFast(slot, -2);
        }
      } else {
        const uid = x.slotUnit(slot);
        if (uid >= 0n) {
          const exp = slotExport(slot);
          const shimKey = `${uid}#${exp}`;
          const cached = jitUnits.get(uid);
          if (cached !== undefined) entry = cached[exp] ?? await shimForFast(slot, shimKey);
          else {
            const bytes = x.slotUnitBytes(slot);
            entry = bytes !== null
              ? ((await unitFor(uid, bytes))[exp] ?? await shimForFast(slot, shimKey))
              : await shimForFast(slot, shimKey);
          }
        }
      }
      table.set(slot, entry);
    }
    syncedGen = gen;
  };
  const syncTableSync = () => {
    const gen = x.tableGen();
    if (gen === syncedGen) return;
    let bundle = shimBundle;
    for (let slot = 0; slot < tsize; slot++) {
      let entry = null;
      if (slot < nfuncs) {
        entry = program['f' + slot];
        if (entry === undefined) {
          if (bundle === undefined) bundle = ensureShimBundleSync();
          entry = bundle?.['t' + slot] ?? shimForSync(slot, -2);
        }
      } else {
        const uid = x.slotUnit(slot);
        if (uid >= 0n) {
          const exp = slotExport(slot);
          const shimKey = `${uid}#${exp}`;
          const cached = jitUnits.get(uid);
          if (cached !== undefined) entry = cached[exp] ?? shimForSync(slot, shimKey);
          else {
            const bytes = x.slotUnitBytes(slot);
            if (bytes !== null) {
              // Over the sync compile budget ⇒ a shim now; `syncTable` upgrades it at the next event.
              try {
                const u = instantiateUnitSync(bytes);
                jitUnits.set(uid, u);
                entry = u[exp] ?? shimForSync(slot, shimKey);
              } catch { entry = shimForSync(slot, shimKey); }
            } else entry = shimForSync(slot, shimKey);
          }
        }
      }
      table.set(slot, entry);
    }
    syncedGen = gen;
  };
  return {
    memory, imports, register, mappedGlobals, fuelGlobals, pagestateGlobals, envCell: baseEnvCell,
    getEnvCell: () => envCell,
    setEnvCell: (c) => { envCell = c; },
    armEnv, saveTls, bounce, armFreeze, takeFreezeBytes,
    afterBounce, callInterp, trap, recordTrap, trapOf, unitFor, unitForSync, syncTable, syncTableSync,
    needsSyncTable: () => x.tableGen() !== syncedGen,
    armFuel, armFuelExact, commitFuel, resetFuelArmed, resetFuelSpent, takeFuelSpent, refillOnTrap,
    // The region emit's exports, whose `f{i}` fill the table's natural prefix.
    program: () => program,
    setProgram: (exports) => {
      program = exports;
      register(exports);
    },
    free: () => {
      if (ownedFreezeBuf !== 0) {
        ex.temen_dealloc(ownedFreezeBuf, FREEZE_BUF_BYTES);
        ownedFreezeBuf = 0;
      }
      if (!placed) ex.temen_dealloc(baseEnvCell, envBytes);
    },
  };
}

// The emitted tier over a window's own memory (#1414 ED-2, 5d), a root's or a detached child's, on
// either executor: `emittedTier` over `windowMemory`, in context 0 of the memory's header
// (`headerOf`), its window from the header's end (`win`). A root's code calls through the run's shared
// table, so its `x` names the table as `emittedTier`'s does; a child's module dispatches through a
// table of its own functions, so its `x` leaves the table out and its shared table stays empty. The
// engine reads a bounce's slots from its own memory, so a bounce copies the call scratch there and
// back, and the words a spilling emit pushed to the engine's spill buffer, which `gc.roots` scans. A
// page-checked emit reads its page-state table from the context: `pagestateAt()` copies the engine's
// table in, when it changed, and answers where. Besides `emittedTier`'s, `x` has `scratch()`, the
// engine address of `temen_wasmjit_call_scratch_bytes()` bytes the bounces copy through, the
// caller's to free; `pagestate()`, the `[ptr, len, stamp]` of the table in the engine's memory, the
// stamp changing whenever the engine rebuilds it (`undefined`: copy it every time); and, for a
// spilling emit, `spillBytes()` and `spillPtr()`, the engine's spill buffer.
export function windowTier(ex, memory, windowMemory, x) {
  const h = headerOf(windowMemory);
  const ctx = x.context ?? 0;
  if (ctx < 0 || ctx >= h.contexts) throw new Error(`context ${ctx} out of range (${h.contexts})`);
  const env = h.context0 + ctx * h.stride;
  if (ex.temen_wasmjit_env_bytes() > h.tableOff) throw new Error('env cell does not fit the window header');
  // #2592: every thread (context) in a domain shares one page table (`INVARIANTS.md` #6), so all
  // contexts of this foreign `windowMemory` read the single shared table at context 0's slot.
  const tableAt = h.context0 + h.tableOff, spillAt = env + h.spillOff;
  const scratchBytes = ex.temen_wasmjit_call_scratch_bytes();
  const spillBytes = Math.min(h.spillBytes, x.spillBytes?.() ?? 0);
  const span = (m, at, n) => new Uint8Array(m.buffer, at, n);
  // What a bounce copies between, viewed once: a view of a shared memory stays valid as the memory
  // grows, the header never moves, and neither does the engine's scratch nor its spill buffer while
  // they are held. Made again only when one of them is not the one viewed.
  let views = null;
  const viewsFor = (argsPtr, scratch) => {
    const wb = windowMemory.buffer, eb = memory.buffer;
    if (views?.argsPtr !== argsPtr || views.scratch !== scratch || views.wb !== wb || views.eb !== eb) {
      const aligned = (argsPtr & 7) === 0 && (scratch & 7) === 0;
      const slots = scratchBytes >>> 3;
      views = {
        argsPtr,
        scratch,
        wb,
        eb,
        win: span(windowMemory, argsPtr, scratchBytes),
        eng: span(memory, scratch, scratchBytes),
        win64: aligned ? new BigInt64Array(wb, argsPtr, slots) : null,
        eng64: aligned ? new BigInt64Array(eb, scratch, slots) : null,
      };
    }
    return views;
  };
  // #2688/#1068: cache (inBytes, outBytes) per bounce target so `windowTier` copies only the live
  // argument/result slots across the foreign-memory boundary instead of all `scratchBytes`. Skip
  // the per-bounce `tableGen()` FFI probe when this tier has no shared table (`setProgram`/`imports`
  // already invalidate `slotCache`).
  const hasSharedTable = x.tableLog2 !== undefined && x.tableLog2() > 0;
  const slotCache = new Map();
  let slotGen = -1;
  const bounceBytes = (target) => {
    if (!x.bounceSlots) return [scratchBytes, scratchBytes];
    if (hasSharedTable && x.tableGen) {
      const gen = x.tableGen();
      if (gen !== slotGen) {
        slotCache.clear();
        slotGen = gen;
      }
    }
    let pair = slotCache.get(target);
    if (pair === undefined) {
      const packed = x.bounceSlots(target) >>> 0;
      pair = [
        Math.min((packed >>> 16) * 8, scratchBytes),
        Math.min((packed & 0xffff) * 8, scratchBytes),
      ];
      slotCache.set(target, pair);
    }
    return pair;
  };
  let spills = null;
  const spillsFor = (ptr) => {
    const wb = windowMemory.buffer, eb = memory.buffer;
    if (spills?.ptr !== ptr || spills.wb !== wb || spills.eb !== eb) {
      spills = {
        ptr,
        wb,
        eb,
        win: span(windowMemory, spillAt, spillBytes),
        eng: span(memory, ptr, spillBytes),
      };
    }
    return spills;
  };
  let copied; // the stamp of the table this context last observed
  const pagestateAt = () => {
    const [p, n, stamp] = x.pagestate();
    if (n > h.tableBytes) throw new Error('pagestate table does not fit the window header');
    if (stamp === undefined || stamp !== copied) {
      if (typeof SharedArrayBuffer !== 'undefined' && windowMemory.buffer instanceof SharedArrayBuffer) {
        // #3446: SoftMMU PTEs are 32-bit words; copy atomically per u32 word so sibling Workers
        // reading `windowMemory` never observe a torn PTE.
        const words = n >>> 2;
        const src = new Int32Array(memory.buffer, p, words);
        const dst = new Int32Array(windowMemory.buffer, tableAt, words);
        const sharedSrc = memory.buffer instanceof SharedArrayBuffer;
        for (let i = 0; i < words; i++) {
          const v = sharedSrc ? Atomics.load(src, i) : src[i];
          if (Atomics.load(dst, i) !== v) Atomics.store(dst, i, v);
        }
      } else {
        const src = span(memory, p, n);
        const dst = span(windowMemory, tableAt, n);
        dst.set(src);
      }
      copied = stamp;
    }
    return tableAt;
  };
  const tier = emittedTier(ex, windowMemory, {
    tableLog2: () => 0,
    nfuncs: () => 0,
    slotUnit: () => -1n,
    slotFunc: () => 0,
    slotUnitBytes: () => null,
    shimBytes: () => null,
    ...x,
    envCell: env,
    callInterp: (target, argsPtr, spillLen) => {
      const scratch = x.scratch();
      const v = viewsFor(argsPtr, scratch);
      const [inB, outB] = bounceBytes(target);
      if (inB) {
        if (v.win64) {
          for (let i = 0, n = inB >>> 3; i < n; i++) v.eng64[i] = v.win64[i];
        } else {
          v.eng.set(v.win.subarray(0, inB));
        }
      }
      if (spillLen) {
        const sp = spillsFor(Number(x.spillPtr()));
        sp.eng.set(sp.win.subarray(0, spillLen * 8));
      }
      const rc = x.callInterp(target, scratch, spillLen);
      if (outB) {
        if (v.win64) {
          for (let i = 0, n = outB >>> 3; i < n; i++) v.win64[i] = v.eng64[i];
        } else {
          v.win.set(v.eng.subarray(0, outB));
        }
      }
      return rc;
    },
    pagestatePtr: pagestateAt,
    winPtr: () => h.base,
    spillBytes: () => spillBytes,
    spillPtr: () => spillAt,
    freezeBuf: () => {
      const eb = ex.temen_wasmjit_env_bytes();
      return h.spillBytes > 0 ? [spillAt, h.spillBytes] : [env + eb, h.stride - eb];
    },
  });
  const setProgram = (exports) => {
    slotCache.clear();
    return tier.setProgram(exports);
  };
  const imports = (...a) => {
    slotCache.clear();
    return tier.imports(...a);
  };
  return { ...tier, setProgram, imports, win: h.base, pagestateAt };
}

// Free what a driver `session` kept (see `driveCoopTierupRun`): the emitted tiers it made, and with
// them the leaves instantiated over them.
export function endSession(session) {
  session.host?.free();
  session.host = undefined;
  session.windows = undefined;
}

//
// `opts` (all optional):
// - `cacheKey`: a stable identity for the run's region emit, to reuse its compiled Module across runs.
// - `counts`: an object to fill with what ran on the emitted tier (#1896): `leaves`, how many programs
//   ran whole there, and `resumes`, how many parked calls in them resumed.
// - `budget` (#1954): pump in slices of about this many interpreted ops (`temen_coop_run_for`), so the
//   embedder gets control back between them. Where the host suspends emitted frames (JSPI), a leaf is
//   sliced too: its fuel counter is armed with `leafBudget` (default `budget`) units — one per function
//   entry and taken back-edge — and when it runs out the leaf's frames suspend for `onSlice`, then run
//   on with a fresh slice. Elsewhere emitted code is not counted: a leaf runs until it returns or parks.
// - `leafBudget`: a leaf's slice, in emitted safepoints (see `budget`).
// - `onOutput(stdout, stderr)`: the run's output (`Uint8Array`s) as it writes it, handed over each time
//   the driver gets control back: at each pump return (each slice, with `budget`), and at a sliced
//   leaf's checkpoints. The stdout/stderr slots hold all of it once the run is over, as they do without
//   `onOutput`.
// - `onSlice()`: called, and awaited, when a slice is spent — interpreted or a leaf's. Resolve to carry on; resolve to `false` to
//   stop the run here (the session is closed and the driver returns `null`). This is where an embedder
//   yields to its event loop, and where it waits out a Pause.
// - `onCapPark({ id, index, op, args })`: a call to a declared host-completed cap (`temen_coop_open`'s
//   caps) parked its task, in any domain of the run (a child the cap was re-granted to files its
//   calls here too): `index` names the cap, `op` is the op the call dispatched with (0 for a flat
//   `call.sym` import, whose own op rides in `args[0]`), `args` are its arguments. Resolve to the call's
//   result (a Number or BigInt) and the driver delivers it before its next pump; resolve to `null`
//   to stop the run, as `onSlice` can. The run goes on meanwhile (#2557): its other tasks run, and
//   its timers fire in the page's time. With nothing left to run, the driver waits for an answer
//   or the run's next timer, whichever comes first. The run's window is readable meanwhile
//   through `temen_coop_read`.
// - `onCap(slot, op, args, mem)` (#2579): a call to a JS capability the embedder staged before the
//   open (`temen_onramp_stage_js_cap`, which returned `slot`), answered inside the call: `op` is the
//   guest's op, `args` its arguments (BigInts) and `mem` the calling guest's window, a child's
//   included (`windowView`). Return its result (a Number or BigInt); throwing answers -EIO. It is
//   installed for the run's duration, and runs synchronously: from the pump, or from a bounce out
//   of emitted code.
// - `trapDeclines` (default `true`): a trapped run throws ("declined to the interpreter"), for a host
//   that then re-runs the program interpreted. `false` returns the trap status (3) instead, with the
//   trap's name and fault address in the `temen_trap_*`/`temen_fault_addr` slots. That is exact for a
//   trap on the interpreter. A trap in emitted code (a hot region, or a leaf: `counts.leaves > 0`) is
//   named by the code its `env.trap` reported (#1822: a memory fault, spent fuel, a spill overflow),
//   but a native wasm trap (division by zero, an `unreachable`) reads as `Unreachable`, and no emitted
//   trap has a fault address. A host that shows those re-runs such a run interpreted, as c_interpret
//   does (replaying the cap answers the first run got).
// - `session` (#1414 S4-4): an object the caller keeps across runs of one program — a reactor's frames.
//   The driver keeps the emitted tiers it makes in it, with each leaf it instantiates over them, so a
//   run after the first instantiates nothing. A session's leaves never park (the engine offers a
//   reactor's leaf only when it cannot), so they run without JSPI, over imports the session keeps.
//   Free it with `endSession`.
//
// The driver closes the session before it returns; the run's value is `temen_run_value`, its files
// `temen_coop_fs_image`.
export async function driveCoopTierupRun(ex, memory, opts = {}) {
  const {
    cacheKey, counts = {}, budget, leafBudget = budget, onOutput, onSlice, onCapPark, onCap,
    trapDeclines = true, session,
  } = opts;
  // #1896: how many processes ran whole on the emitted tier, and how many parked calls in them
  // resumed. A caller that wants to know passes the object to fill.
  counts.leaves = 0;
  counts.resumes = 0;
  const u8 = () => new Uint8Array(memory.buffer);
  const i64 = () => new BigInt64Array(memory.buffer);
  // #1414 5d — the tier an event runs on is its window's memory's. A root's window and a detached
  // child's are memories of their own (`windowTier`), one tier per memory, made at the memory's first
  // event and kept as long as the memory: `windows` lets go of a tier once the registry lets go of its
  // memory. A root's tier calls through the run's shared table; a child's doesn't. A window still in
  // the engine's memory (a process's, and every window of the plain build) runs on the engine's tier,
  // `emittedTier` over the engine's memory, where the window is per event: the pending task's base
  // (`temen_coop_tierup_win_ptr`), read in each event arm, never cached across events.
  const eventWin = () => Number(ex.temen_coop_tierup_win_ptr());
  const runTable = {
    tableLog2: () => ex.temen_coop_table_log2(),
    nfuncs: () => ex.temen_coop_nfuncs(),
    tableGen: () => ex.temen_coop_table_gen(),
    slotUnit: (slot) => ex.temen_coop_slot_unit(slot),
    slotFunc: (slot) => ex.temen_coop_slot_func(slot),
    // The bytes of the unit installed at `slot` (`null` = interpreter-only), fetched **by slot** —
    // the guest typically `release`s the code handle right after `install` (the unit stays installed,
    // only its handle dies), so a by-handle fetch would come back empty and null the slot (#1233).
    slotUnitBytes: (slot) => {
      const len = ex.temen_coop_jit_wasm_by_slot_len(slot);
      if (len === 0) return null;
      const p = Number(ex.temen_coop_jit_wasm_by_handle_ptr());
      return u8().slice(p, p + len);
    },
    shimBytes: (slot) => {
      const len = ex.temen_coop_shim_wasm(slot);
      if (len === 0) return null;
      return u8().slice(Number(ex.temen_coop_shim_ptr()), Number(ex.temen_coop_shim_ptr()) + len);
    },
    shimsBundle: ex.temen_coop_shims_bundle ? () => {
      const len = ex.temen_coop_shims_bundle();
      if (len === 0) return null;
      const p = Number(ex.temen_coop_shims_bundle_ptr());
      return u8().slice(p, p + len);
    } : undefined,
    shimsCacheKey: cacheKey ? `${cacheKey}#shims` : undefined,
    spillBytes: () => ex.temen_coop_spill_bytes(),
    spillPtr: () => ex.temen_coop_spill_ptr(),
  };
  const COOP_FUEL_SLICE = 1n << 20n;
  const LEAF_SLICE_DEFAULT = 1n << 18n;
  const sliceLeaves = suspendsLeaves && budget !== undefined;
  const leafFuel = BigInt(leafBudget ?? 0);
  const leafSliceCap = sliceLeaves && leafFuel > 0n ? leafFuel : LEAF_SLICE_DEFAULT;
  const run = {
    tableGen: runTable.tableGen,
    callInterp: (target, argsPtr, spillLen) => ex.temen_coop_call_interp(target, argsPtr, spillLen),
    bounceSlots: ex.temen_coop_bounce_slots ? (target) => ex.temen_coop_bounce_slots(target) : undefined,
    paged: () => ex.temen_coop_paged(),
    mapped: () => ex.temen_coop_mapped(),
    mappedNow: () => ex.temen_coop_mapped_now(),
    deliverFaultAddr: (addr) => ex.temen_coop_deliver_fault_addr(addr),
    drawFuel: (cap = COOP_FUEL_SLICE) => ex.temen_coop_fuel_draw(cap),
    refundFuel: (rem) => ex.temen_coop_fuel_refund(rem),
    refillFuel: (extra = 0n, cap = COOP_FUEL_SLICE) => {
      const res = ex.temen_coop_fuel_refill(cap, extra);
      return res < 0n ? undefined : res;
    },
    tls: () => ex.temen_coop_tls(),
    setTls: (v) => ex.temen_coop_set_tls(v),
    freezeRequested: () => (ex.temen_coop_freeze_requested ? ex.temen_coop_freeze_requested() : 0),
  };
  let engine = session?.host;
  const engineTier = () => {
    engine ??= emittedTier(ex, memory, {
      ...runTable,
      ...run,
      pagestatePtr: () => ex.temen_coop_pagestate_ptr(),
      winPtr: () => ex.temen_coop_tierup_win_ptr(),
    });
    if (session) session.host = engine;
    return engine;
  };
  // The engine scratch a window tier's bounces copy through: one at a time runs, so they share it. It
  // is made at the first bounce of a run and freed at its end; a session's tiers find the next run's.
  const scratchBytes = ex.temen_wasmjit_call_scratch_bytes();
  const held = session ? (session.scratch ??= { at: 0 }) : { at: 0 };
  const scratch = () => (held.at ||= Number(ex.temen_alloc(scratchBytes)));
  const pagestate = () => [
    Number(ex.temen_coop_pagestate_ptr()), ex.temen_coop_pagestate_len(), ex.temen_coop_pagestate_stamp(),
  ];
  const windows = session ? (session.windows ??= new WeakMap()) : new WeakMap();
  const windowOf = (wm) => {
    let tier = windows.get(wm);
    if (tier === undefined) {
      const root = ex.temen_coop_tierup_root() !== 0;
      tier = windowTier(ex, memory, wm, { ...(root ? runTable : {}), ...run, scratch, pagestate });
      tier.child = !root;
      windows.set(wm, tier);
    }
    return tier;
  };

  // #1896 — a leaf's `call_interp` under JSPI. A call that parks (`2`) suspends the leaf's frames on
  // the promise returned here, and the driver runs on; `COOP_RUN_RESUME` resolves it once the call
  // has returned, with its results in the call's scratch, in its tier's memory.
  let parking = null; // the running leaf's parked call: its tier, its scratch, and what resumes its frames
  let parked = () => {}; // tells `settle` the running leaf parked
  const leafCallInterp = (tier) => suspendsLeaves
    ? new WebAssembly.Suspending((target, argsPtr) => {
      const rc = tier.bounce(target, argsPtr);
      if (rc === 2) {
        return new Promise((resolve) => {
          parking = { tier, argsPtr, resolve };
          parked();
        });
      }
      tier.afterBounce(rc, leafSliceCap);
      if (rc !== 0) throw new Error('bounce trap');
    })
    : tier.callInterp;
  // #1954 / #1997 / #2280 — a leaf's budget & preemption checkpoint under JSPI. Emitted code calls
  // `env.trap(OUT_OF_FUEL)` when `$fuel` decrements below 0 and aborts only if `$fuel` is still
  // negative afterwards. Here we refill from the task's `BudgetTree`, optionally yield to the
  // embedder (`onSlice`), and cooperatively yield back to `CoopPump` (`temen_coop_leaf_yield`)
  // when sibling tasks exist or the domain is `SIGSTOP`-paused. Returns synchronously (no JSPI
  // suspend cost) when no sibling task or `onSlice` needs control.
  let stopLeaf = () => {}; // tells `settle` the embedder stopped the run at a leaf's checkpoint
  const leafTrap = (tier) => (suspendsLeaves && !session)
    ? new WebAssembly.Suspending((code) => {
      if (code !== 11 /* temen_ir::trap_code::OUT_OF_FUEL */) return tier.recordTrap(code);
      if (ex.temen_coop_freeze_requested?.() === 1 && tier.armFreeze()) return;
      const more = tier.refillOnTrap(leafSliceCap);
      if (more === undefined) return tier.recordTrap(code);
      const afterSlice = () => {
        const y = ex.temen_coop_leaf_yield();
        if (y < 0) {
          if (more > 0n) ex.temen_coop_fuel_refund(more);
          tier.resetFuelArmed();
          return tier.recordTrap(code);
        }
        if (y > 0) {
          if (more > 0n) ex.temen_coop_fuel_refund(more);
          tier.resetFuelArmed();
          return new Promise((resolve) => {
            parking = { tier, argsPtr: 0, resolve, fuelYield: true };
            parked();
          });
        }
        tier.armFuelExact(more);
      };
      if (sliceLeaves) {
        handOutput();
        if (onSlice) {
          return Promise.resolve(onSlice()).then((keep) => {
            if (keep === false) {
              if (more > 0n) ex.temen_coop_fuel_refund(more);
              tier.resetFuelArmed();
              stopLeaf();
              return new Promise(() => {}); // never resumed: the session closes under the frames
            }
            return afterSlice();
          });
        }
      }
      return afterSlice();
    })
    : tier.trap;

  // The run's own emit (program 0), compiled once for the run and instantiated over each tier that
  // runs it. A nimony build (`temen_nim_open`) emits none of its own: its programs are the leaf images
  // its processes exec (#1896), each instantiated at its first TIERUP — and neither does a run whose
  // root program runs whole as a leaf (#1954): its program 0 is that leaf.
  let region = null;
  if (ex.temen_coop_wasm_len() > 0) {
    const coopKey = cacheKey === undefined ? undefined : `${cacheKey}#coop`;
    region = cacheGet(coopKey);
    if (region === undefined) {
      const wptr = Number(ex.temen_coop_wasm_ptr());
      const wlen = ex.temen_coop_wasm_len();
      region = await WebAssembly.compile(u8().slice(wptr, wptr + wlen));
      cachePut(coopKey, region);
      jitCacheStats.compiles++;
    } else {
      jitCacheStats.hits++;
    }
  }
  // What this run has instantiated over each tier: its programs, by index (the run's own), and its
  // leaves' JSPI imports. A child's tier runs its granted module alone; any other tier fills its
  // shared table's natural prefix from the run's own emit, when there is one.
  const drives = new WeakMap();
  const driveOf = async (tier) => {
    let d = drives.get(tier);
    if (d === undefined) {
      d = { programs: new Map(), leafImports: null };
      drives.set(tier, d);
      if (!tier.child) {
        const emitted = region ? (await WebAssembly.instantiate(region, tier.imports())).exports : {};
        tier.setProgram(emitted);
        if (region) d.programs.set(0, emitted);
      }
    }
    return d;
  };
  // A program the engine emitted on its own (#1896, #2248): a leaf image, run whole from its entry
  // (a root leaf is program 0, #1954), or a granted module a child runs, whose functions tier up as
  // the run's own do. Any other program is the run's own emit. The engine's answers, not guesses
  // from the index.
  const isLeaf = (m) => ex.temen_coop_program_leaf(m) !== 0;
  // Program `m`'s compiled module and its cache key. A program's index is the run's own, so the
  // cross-Run cache keys it by the engine's key: its image's digest and how it was emitted (#2087). A
  // later build's image of the same command is found without reading, hashing or compiling its
  // bytes. Holding the compiled Module keeps its code for the next build in this page: V8 otherwise
  // frees a Module nothing references, and the next build compiles it cold again.
  const compiled = async (m) => {
    const kn = ex.temen_coop_program_key(m);
    const kp = Number(ex.temen_coop_program_key_ptr());
    const key = `program:${Array.from(u8().subarray(kp, kp + kn), (b) => b.toString(16).padStart(2, '0')).join('')}`;
    let module = cacheGet(key);
    if (module === undefined) {
      const ptr = Number(ex.temen_coop_program_wasm_ptr(m));
      const bytes = u8().slice(ptr, ptr + ex.temen_coop_program_wasm_len(m));
      module = await WebAssembly.compile(bytes);
      cachePut(key, module);
      jitCacheStats.compiles++;
    } else {
      jitCacheStats.hits++;
    }
    return [key, module];
  };
  // Program `m` over `tier`. A session keeps its tiers' leaves, by key, for its next runs.
  // `#3515` Slice 2: Stage 4 compile-once PIC linked programs instantiate one shared
  // `WebAssembly.Table` across all libraries of domain `m`, reusing each library's compiled
  // `WebAssembly.Module` from `jitModuleCache` and pointing each instance's `"got"` global at its
  // per-domain linear-memory GOT.
  const programFor = async (tier, m) => {
    const d = await driveOf(tier);
    let p = d.programs.get(m);
    if (p !== undefined) return p;
    const picCount = ex.temen_coop_program_pic_count ? ex.temen_coop_program_pic_count(m) : 0;
    if (picCount > 0) {
      const tableSize = ex.temen_coop_program_pic_table_size(m);
      const table = new WebAssembly.Table({ initial: tableSize, element: 'anyfunc' });
      const leaf = isLeaf(m);
      const baseImports = leaf && suspendsLeaves && !session
        ? (d.leafImports ??= tier.imports(leafCallInterp(tier), leafTrap(tier)))
        : tier.imports();
      const picImports = { env: { ...baseImports.env, __indirect_function_table: table } };
      for (let lib = 0; lib < picCount; lib++) {
        const wlen = ex.temen_coop_program_pic_lib_wasm_len(m, lib);
        if (wlen === 0) continue;
        const kn = ex.temen_coop_program_pic_lib_key(m, lib);
        const kp = Number(ex.temen_coop_program_key_ptr());
        const key = picKeyHex(u8(), kp, kn);
        let mod = cacheGet(key);
        if (mod === undefined) {
          const wptr = Number(ex.temen_coop_program_pic_lib_wasm_ptr(m, lib));
          mod = await WebAssembly.compile(u8().slice(wptr, wptr + wlen));
          cachePut(key, mod);
          jitCacheStats.compiles++;
        } else {
          jitCacheStats.hits++;
        }
        const inst = (await WebAssembly.instantiate(mod, picImports)).exports;
        wirePicInstance(
          inst,
          Number(ex.temen_coop_program_pic_lib_got_ptr(m, lib)),
          ex.temen_coop_program_pic_lib_fbase(m, lib),
          ex.temen_coop_program_pic_lib_nfuncs(m, lib),
          table,
          tier,
        );
      }
      const slen = ex.temen_coop_program_pic_shims_len(m);
      if (slen > 0) {
        const sptr = Number(ex.temen_coop_program_pic_shims_ptr(m));
        const smod = await WebAssembly.compile(u8().slice(sptr, sptr + slen));
        const sinst = (await WebAssembly.instantiate(smod, picImports)).exports;
        wirePicShims(sinst, table, tier);
      }
      p = { picTable: table };
      d.programs.set(m, p);
      return p;
    }
    if (ex.temen_coop_program_wasm_len(m) === 0) p = tier.program();
    if (p === undefined) {
      const [key, module] = await compiled(m);
      const leaf = isLeaf(m);
      p = session && leaf ? tier.leaves?.get(key) : undefined;
      if (p === undefined) {
        const imports = leaf && suspendsLeaves && !session
          ? (d.leafImports ??= tier.imports(leafCallInterp(tier), leafTrap(tier)))
          : tier.imports();
        p = (await WebAssembly.instantiate(module, imports)).exports;
        tier.register(p);
        if (session && leaf) (tier.leaves ??= new Map()).set(key, p);
      }
      d.programs.set(m, p);
    }
    return p;
  };
  // The tier the pending event runs on, made ready for this run.
  const pendingTier = async () => {
    const mem = ex.temen_coop_tierup_mem();
    const tier = mem < 0 ? engineTier() : windowOf(foreignMemory(memory, mem));
    await driveOf(tier);
    return tier;
  };
  // Where the pending event's window starts in its tier's memory.
  const winOf = (tier) => (tier === engine ? eventWin() : tier.win);
  // #1009 paged: point the tier's page checks at the event's table — the engine's (its base can move
  // as the pump's Vec reallocates, so read it every event), or a window tier's copy in its header.
  const pointPagestate = (tier) => {
    if (!ex.temen_coop_paged()) return;
    const ps = tier === engine ? Number(ex.temen_coop_pagestate_ptr()) : tier.pagestateAt();
    for (const g of tier.pagestateGlobals) g.value = ps;
  };

  let resBuf = 0;
  let resCap = 0;
  const readTierupResultTypes = () => {
    const rn = ex.temen_coop_tierup_result_types_len ? ex.temen_coop_tierup_result_types_len() : 0;
    return rn > 0
      ? new Uint8Array(memory.buffer, Number(ex.temen_coop_tierup_result_types_ptr()), rn).slice()
      : null;
  };
  const deliver = (ret, rtypes = null) => {
    const rets = ret === undefined ? [] : Array.isArray(ret) ? ret : [ret];
    const rcount = rets.length;
    if (rcount > resCap || resBuf === 0) {
      if (resBuf !== 0) ex.temen_dealloc(resBuf, resCap * 8);
      resCap = Math.max(16, rcount);
      resBuf = Number(ex.temen_alloc(resCap * 8));
    }
    const v64 = i64();
    const base = resBuf >> 3;
    for (let i = 0; i < rcount; i++) {
      v64[base + i] = rtypes ? tierupJitRes(rets[i], rtypes[i]) : BigInt(rets[i]);
    }
    ex.temen_coop_deliver(resBuf, rcount);
  };
  // #1896 / #3534 — run a leaf's frames, its entry or its frames resuming, until the leaf ends or a
  // call in it parks: deliver the end, or hold the frames (`suspended`, by task) until the call
  // returns. Concurrent suspended tasks over engine linear memory each get their own `envCell` so
  // `ENV_SCRATCH_OFF`, `GROUP_SCRATCH_OFF`, and `ENV_TLS_OFF` never alias across sibling vats.
  const suspended = new Map();
  const envBytes = ex.temen_wasmjit_env_bytes();
  const taskEnvCells = new Map();
  const envCellFor = (task) => {
    let cell = taskEnvCells.get(task);
    if (cell === undefined) {
      cell = Number(ex.temen_alloc(envBytes));
      taskEnvCells.set(task, cell);
    }
    return cell;
  };
  const promisingCache = new WeakMap();
  const promisingOf = (fn) => {
    let p = promisingCache.get(fn);
    if (p === undefined) {
      p = WebAssembly.promising(fn);
      promisingCache.set(fn, p);
    }
    return p;
  };
  const deliverFreeze = (tier) => {
    const fz = tier.takeFreezeBytes();
    if (!fz) return false;
    if (!fz.foreign) {
      ex.temen_coop_deliver_freeze(fz.base, fz.len);
      return true;
    }
    const tmp = Number(ex.temen_alloc(fz.len));
    new Uint8Array(memory.buffer, tmp, fz.len).set(new Uint8Array(tier.memory.buffer, fz.base, fz.len));
    ex.temen_coop_deliver_freeze(tmp, fz.len);
    ex.temen_dealloc(tmp, fz.len);
    return true;
  };
  // Resolves to `true` when the embedder stopped the run at one of the leaf's budget checkpoints.
  const settle = async (task, tier, go, rtypes = null) => {
    const parks = new Promise((r) => { parked = r; });
    const stops = new Promise((r) => { stopLeaf = r; });
    const run = go();
    const end = await Promise.race([
      run.then((ret) => ({ ret }), (e) => ({ trapped: e })),
      parks.then(() => ({ parks: true })),
      stops.then(() => ({ stopped: true })),
    ]);
    parked = () => {};
    stopLeaf = () => {};
    if (end.stopped) return true;
    if (end.parks) {
      suspended.set(task, { run, envCell: tier.getEnvCell(), rtypes, ...parking });
      parking = null;
    } else if ('trapped' in end) {
      tier.commitFuel();
      tier.saveTls();
      ex.temen_coop_deliver_trap(tier.trapOf(end.trapped));
    } else {
      tier.commitFuel();
      tier.saveTls();
      const work = tier.takeFuelSpent();
      if (work > 0n) ex.temen_coop_set_emitted_work(work);
      if (!deliverFreeze(tier)) deliver(end.ret, rtypes);
    }
    return false;
  };

  // The run's output as it writes it, queued by the `stream_chunk` import's sink (#1414 S5a) and handed
  // to the embedder when the driver has control.
  const queued = [[], []];
  const sink = globalThis.__temen_stream_chunk;
  if (onOutput) globalThis.__temen_stream_chunk = (fd, seq, bytes) => queued[fd === 2 ? 1 : 0].push(bytes);
  const capCall = globalThis.__temen_js_cap_call;
  if (onCap) globalThis.__temen_js_cap_call = jsCapServicer(ex, memory, onCap);
  const handOutput = () => {
    if (!onOutput || !(queued[0].length || queued[1].length)) return;
    const [out, err] = queued.map((q) => {
      const all = new Uint8Array(q.reduce((n, b) => n + b.length, 0));
      q.reduce((at, b) => (all.set(b, at), at + b.length), 0);
      q.length = 0;
      return all;
    });
    onOutput(out, err);
  };
  // #2557: the answers `onCapPark` gave, in the order they came, each delivered before the next
  // pump; `answered` ends an idle wait when one comes.
  const answers = [];
  let answered = () => {};
  // #2838: `webgpu.js` notifies here when a `mapAsync` readback completes or fails, waking any
  // context parked on WebGPU `op::WAIT` and breaking an idle `COOP_RUN_IDLE` wait.
  const webgpuWake = globalThis.__temen_webgpu_wake;
  globalThis.__temen_webgpu_wake = (session, buffer) => {
    ex.temen_webgpu_notify_readback?.(session >>> 0, buffer >>> 0);
    answered();
  };
  const deliverAnswers = () => {
    while (answers.length) {
      const a = answers.shift();
      if (!a.ok) throw a.error;
      if (a.value === null || a.value === undefined) return false;
      ex.temen_coop_deliver_cap(a.id, BigInt(a.value));
    }
    return true;
  };
  let stopped = false;
  try {
    for (;;) {
      if (!deliverAnswers()) {
        stopped = true;
        break;
      }
      const ev = budget === undefined ? ex.temen_coop_run() : ex.temen_coop_run_for(BigInt(budget));
      handOutput();
      if (ev === 5 /* COOP_RUN_PAUSED */) {
        // #1954: the slice is spent — the embedder's turn (its event loop, or a Pause).
        if (onSlice && (await onSlice()) === false) {
          stopped = true;
          break;
        }
        continue;
      }
      if (ev === 6 /* COOP_RUN_CAP_PARK */) {
        // #1954: a declared cap call parked its task — `[id, cap index, op, args…]` — until it
        // is answered. #2557: the run goes on meanwhile, and the answer is delivered once it comes.
        if (!onCapPark) {
          stopped = true;
          break;
        }
        const n = ex.temen_coop_cap_len();
        const words = new BigInt64Array(memory.buffer, Number(ex.temen_coop_cap_ptr()), n).slice();
        const id = words[0];
        const call = { id, index: Number(words[1]), op: Number(words[2]), args: Array.from(words.slice(3)) };
        Promise.resolve(onCapPark(call))
          .then((value) => ({ id, ok: true, value }), (error) => ({ id, ok: false, error }))
          .then((a) => {
            answers.push(a);
            answered();
          });
        continue;
      }
      if (ev === 7 /* COOP_RUN_IDLE */) {
        // #2557: nothing can run until an answer comes, or until the run's next timer (`-1`: none).
        // Wait for whichever comes first, then let the time that passed pass in the run.
        if (answers.length === 0) {
          const timer = ex.temen_coop_idle_timer();
          const began = performance.now();
          await new Promise((wake) => {
            answered = wake;
            // A delay past 2^31 - 1 ms would fire at once: wait that long, and look again.
            if (timer >= 0n) setTimeout(wake, Math.min(Number(timer) / 1e6, 0x7fffffff));
          });
          answered = () => {};
          ex.temen_coop_pass_time(BigInt(Math.round((performance.now() - began) * 1e6)));
        }
        continue;
      }
      if (ev === 4 /* COOP_RUN_RESUME */) {
        // #1896 / #2280 / #3534: a leaf's parked call returned (or a fuel-yielded leaf was
        // re-scheduled). Restore its dedicated `envCell` (if over engine memory) and force-refresh
        // `mapped`/`pagestate`/`win` globals so sibling vats that ran while parked never bleed in.
        counts.resumes++;
        const task = ex.temen_coop_task();
        const leaf = suspended.get(task);
        suspended.delete(task);
        const { tier } = leaf;
        if (tier === engine) tier.setEnvCell(leaf.envCell);
        if (!leaf.fuelYield) {
          const from = Number(ex.temen_coop_argv_ptr()) >> 3;
          const to = new BigInt64Array(tier.memory.buffer);
          for (let i = 0; i < ex.temen_coop_argv_len(); i++) to[(leaf.argsPtr >> 3) + i] = i64()[from + i];
        }
        if (tier.needsSyncTable()) await tier.syncTable();
        tier.afterBounce(0, leafSliceCap, true);
        tier.armEnv();
        const stop = await settle(task, tier, () => {
          leaf.resolve();
          return leaf.run;
        }, leaf.rtypes);
        if (stop) {
          stopped = true;
          break;
        }
        continue;
      }
      if (ev === 3 /* COOP_RUN_JIT_INVOKE */) {
        // A guest-compiled §22 unit with emitted wasm: sync the table (its `call_indirect` may reach
        // installed units / program `f{i}`s / bounce shims), instantiate once per code handle, then
        // `f0(win, env, ...args)` with the per-event "mapped"/fuel sync fanned to every live instance.
        const tier = await pendingTier();
        await tier.syncTable();
        const code = ex.temen_coop_jit_code();
        const wptr = Number(ex.temen_coop_jit_wasm_ptr());
        const unit = await tier.unitFor(code, u8().slice(wptr, wptr + ex.temen_coop_jit_wasm_len()));
        const argvPtr = Number(ex.temen_coop_argv_ptr());
        const n = ex.temen_coop_argv_len();
        const ptypes = new Uint8Array(memory.buffer, Number(ex.temen_coop_jit_param_types_ptr()), n);
        const args = [];
        for (let i = 0; i < n; i++) args.push(tierupJitArg(i64()[(argvPtr >> 3) + i], ptypes[i]));
        const mapped = ex.temen_coop_mapped();
        for (const g of tier.mappedGlobals) g.value = mapped;
        tier.resetFuelSpent();
        tier.armFuel(COOP_FUEL_SLICE);
        // #1334 paged: the unit's `call_indirect` can reach a paged program `f{i}` — point its page
        // check at the table the engine refreshed for this event (as the TIERUP arm does below).
        if (tier === engine) tier.setEnvCell(tier.envCell);
        pointPagestate(tier);
        tier.armEnv();
        try {
          const ret = unit['f0'](winOf(tier), tier.getEnvCell(), ...args);
          tier.commitFuel();
          tier.saveTls();
          const rets = ret === undefined ? [] : Array.isArray(ret) ? ret : [ret];
          const rn = ex.temen_coop_jit_result_types_len();
          const rtypes = new Uint8Array(memory.buffer, Number(ex.temen_coop_jit_result_types_ptr()), rn).slice();
          const rlen = Math.max(1, rets.length) * 8;
          const rptr = Number(ex.temen_alloc(rlen));
          for (let i = 0; i < rets.length; i++) i64()[(rptr >> 3) + i] = tierupJitRes(rets[i], rtypes[i]);
          ex.temen_coop_deliver_jit(rptr, rets.length);
          ex.temen_dealloc(rptr, rlen);
        } catch (e) {
          tier.commitFuel();
          tier.saveTls();
          ex.temen_coop_deliver_jit_trap(tier.trapOf(e));
        }
        continue;
      }
      if (ev !== 1 /* COOP_RUN_TIERUP */) break; // 0 = done (slots staged), 2 = trapped (status 3)
      // #1414 5d: the call runs on its window's memory's tier.
      // #3534: stay synchronous on warm hits (tier already initialized, table generation unchanged,
      // program already instantiated) so a burst of tier-up crossings pays zero microtask awaits.
      const mem = ex.temen_coop_tierup_mem();
      const tier = mem < 0 ? engineTier() : windowOf(foreignMemory(memory, mem));
      let d = drives.get(tier);
      if (d === undefined) d = await driveOf(tier);
      // #880: a tiered-up leaf's `call_indirect` dispatches through the shared table — sync it before
      // running the region (the per-event "mapped"/fuel fan-out covers every instance it may reach).
      if (tier.needsSyncTable()) await tier.syncTable();
      const func = ex.temen_coop_func();
      // Before the per-event fan-out below, so a program instantiated now gets this event's sync.
      const m = ex.temen_coop_module();
      const leaf = isLeaf(m);
      if (leaf) counts.leaves++;
      let program = d.programs.get(m);
      if (program === undefined) program = await programFor(tier, m);
      const targetFn = program.picTable ? program.picTable.get(func) : program['f' + func];
      const argvPtr = Number(ex.temen_coop_argv_ptr());
      const n = ex.temen_coop_argv_len();
      const ptPtr = ex.temen_coop_tierup_param_types_ptr ? Number(ex.temen_coop_tierup_param_types_ptr()) : 0;
      const ptypes = ptPtr !== 0 && n > 0 ? new Uint8Array(memory.buffer, ptPtr, n) : null;
      const args = new Array(n);
      if (n > 0) {
        const v64 = i64();
        const base = argvPtr >> 3;
        for (let i = 0; i < n; i++) {
          const slot = v64[base + i];
          args[i] = ptypes ? tierupJitArg(slot, ptypes[i]) : slot;
        }
      }
      // #717 host sync: the event's committed extent → every live "mapped" global, so the emitted
      // bounds checks admit exactly what the interpreter's page map does for this call.
      const tmapped = ex.temen_coop_mapped();
      for (const g of tier.mappedGlobals) g.value = tmapped;
      const suspending = suspendsLeaves && leaf && !session;
      const task = suspending ? ex.temen_coop_task() : 0;
      if (tier === engine) {
        tier.setEnvCell(suspending ? envCellFor(task) : tier.envCell);
      }
      const fuelCap = suspending ? leafSliceCap : COOP_FUEL_SLICE;
      tier.resetFuelSpent();
      tier.armFuel(fuelCap);
      // #1009 paged: point the emitted page check at the freshly rebuilt table. Empty set /
      // `_paged==0` on an unpaged run.
      pointPagestate(tier);
      tier.armEnv();
      const rtypes = readTierupResultTypes();
      // #1896 / #3534: a suspending program runs under JSPI where there is one, so that a call in
      // it can park — but not a session's, which cannot.
      if (suspending) {
        const entry = promisingOf(targetFn);
        if (await settle(task, tier, () => entry(winOf(tier), tier.getEnvCell(), ...args), rtypes)) {
          stopped = true;
          break;
        }
        continue;
      }
      try {
        const ret = targetFn(winOf(tier), tier.getEnvCell(), ...args);
        tier.commitFuel();
        tier.saveTls();
        // #2474: the work the call did, for the run's tier-up profile.
        const work = tier.takeFuelSpent();
        if (work > 0n) ex.temen_coop_set_emitted_work(work);
        if (!deliverFreeze(tier)) deliver(ret, rtypes);
      } catch (e) {
        tier.commitFuel();
        tier.saveTls();
        ex.temen_coop_deliver_trap(tier.trapOf(e));
      }
    }
  } finally {
    suspended.clear();
    for (const cell of taskEnvCells.values()) ex.temen_dealloc(cell, envBytes);
    taskEnvCells.clear();
    if (!session) engine?.free();
    if (resBuf !== 0) {
      ex.temen_dealloc(resBuf, resCap * 8);
      resBuf = 0;
    }
    if (held.at) {
      ex.temen_dealloc(held.at, scratchBytes);
      held.at = 0;
    }
    globalThis.__temen_webgpu_wake = webgpuWake;
    ex.temen_coop_close();
    handOutput();
    if (onOutput) globalThis.__temen_stream_chunk = sink;
    if (onCap) globalThis.__temen_js_cap_call = capCall;
  }
  if (stopped) return null;
  const status = ex.temen_status();
  if (status === 3 /* STATUS_TRAP */ && trapDeclines) {
    throw new Error('cooperative tier-up run trapped (declined to the interpreter)');
  }
  return status;
}

