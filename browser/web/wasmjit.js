// Browser wasm-JIT tier — the JS linker (BROWSER.md § "wasm-JIT tier", slice 2). Given the Temen
// browser cdylib instance and an encoded Temen module, this: (1) asks the cdylib to emit a
// WebAssembly module for it (`temen_wasmjit_compile`), (2) instantiates the emitted bytes against the
// **cdylib's own linear memory** (so an `temen_alloc`ed window + env cell are addressable in both),
// and (3) calls the exported `f{i}(win, env, ...args)` **directly** — no Rust frame in the call
// path, so a guest trap's `unreachable` surfaces here as a catchable WebAssembly.RuntimeError (the
// slice-1 differential model, preserved). Compute-only, single-threaded: threads + a shared window
// are slice 4; tiering/interp-fallback for non-eligible modules is slice 3.
//
// `ex` is the cdylib's exports (must be the NON-threads build, whose `memory` is exported here;
// the threads build imports it and the caller passes that object instead — see `memoryOf`).

// Emitter trap codes — must match browser/src/lib.rs WASMJIT_TRAP_* (re-exported from temen-wasmjit),
// which are the one trap wire code (temen_ir::trap_code: OUT_OF_FUEL = 11, MEMORY_FAULT = 8).
export const TRAP_OUT_OF_FUEL = 11;
export const TRAP_MEMORY_FAULT = 8;

// Default per-call dispatcher fuel (debited once per block dispatch — a coarse §5 bound; huge so
// only a genuine runaway trips it).
const DEFAULT_FUEL = 1_000_000_000n;

// The cdylib's linear memory: exported by the plain build, or passed in by the threads build.
function memoryOf(ex, memory) {
  return memory ?? ex.memory;
}

// Compile `moduleBytes` (an encoded Temen module, already in a JS Uint8Array) to a callable JIT
// function, or return null if the module is not JIT-eligible (the host falls back to the
// interpreter). `ex` is the cdylib exports; `memory` overrides `ex.memory` for the threads build.
// Returns `{ call(args, { fuel, winSize }) }` where `call` runs the emitted `f0` and returns
// `{ value: BigInt }` or throws `{ trap: 'out_of_fuel' | 'memory_fault' | 'wasm' }`.
export async function compileJit(ex, moduleBytes, { memory = null } = {}) {
  const mem = memoryOf(ex, memory);
  // Hand the module to the cdylib emitter (reuse an temen_alloc buffer).
  const mptr = ex.temen_alloc(moduleBytes.length);
  new Uint8Array(mem.buffer).set(moduleBytes, Number(mptr));
  const ok = ex.temen_wasmjit_compile(mptr, moduleBytes.length);
  ex.temen_dealloc(mptr, moduleBytes.length);
  if (ok !== 1) return null; // not JIT-eligible → caller keeps the interpreter tier

  // Copy the emitted wasm out of linear memory (a later temen_alloc could move the stash).
  const wptr = Number(ex.temen_wasmjit_ptr());
  const wlen = ex.temen_wasmjit_len();
  const wasm = new Uint8Array(mem.buffer).slice(wptr, wptr + wlen);

  // The env.trap import records the last trap code; a trap is followed by `unreachable`, so the
  // recorded code + the caught RuntimeError together classify the fault.
  let lastTrap = 0;
  const envBytes = ex.temen_wasmjit_env_bytes(); // fuel counter + cross-tier scratch
  const module = await WebAssembly.compile(wasm);
  const instance = await WebAssembly.instantiate(module, {
    env: {
      memory: mem,
      trap: (code) => { lastTrap = code; },
      // Cross-tier call into the interpreter (mixed-tier guests, slice 3c): the emitted JITted code
      // hit an interp leaf. Re-enter the engine in-Rust (`temen_wasmjit_call_interp` runs the leaf on
      // the bytecode interpreter over the shared memory's arg slots); a nonzero return is a trap, so
      // we throw — unwinding the emitted wasm to the top-level `f0` call below (the trap model).
      call_interp: (func, argsPtr) => {
        if (ex.temen_wasmjit_call_interp(func, argsPtr) !== 0) throw new Error('cross-tier trap');
      },
    },
  });
  const f0 = instance.exports.f0;

  return {
    // `args` must already be correctly typed for the Temen entry's params: a JS Number for an i32
    // param, a BigInt for an i64 param (wasm rejects a mismatched JS type at the call).
    call(args = [], { fuel = DEFAULT_FUEL, winSize = 1 << 16 } = {}) {
      // SoftMMU (#3446): 4 KiB pages on wasm32, pages 0..4 = 16 KiB NULL guard (0), pages 4.. = RW.
      const PAGE = 4096;
      const NULL_PAGES = 16384 / PAGE;
      const pages = Math.max(NULL_PAGES, Math.ceil(winSize / PAGE));
      const allocWin = pages * PAGE + PAGE;
      const rawWin = Number(ex.temen_alloc(allocWin));
      const win = (rawWin + (PAGE - 1)) & ~(PAGE - 1);
      ex.temen_wasmjit_init_window(win, winSize); // lay the module's data segments into the window
      const pteBytes = pages * 4;
      const ptePtr = Number(ex.temen_alloc(pteBytes));
      const pteView = new Uint32Array(mem.buffer, ptePtr, pages);
      for (let p = 0; p < pages; p++) {
        pteView[p] = p < NULL_PAGES ? 0 : (((win + p * PAGE) | 3) >>> 0);
      }
      const env = Number(ex.temen_alloc(envBytes));
      new DataView(mem.buffer).setBigInt64(env, BigInt(fuel), true);
      if (instance.exports.fuel) instance.exports.fuel.value = BigInt(fuel);
      if (instance.exports.mapped) instance.exports.mapped.value = BigInt(pages * PAGE);
      if (instance.exports.pagestate) instance.exports.pagestate.value = ptePtr;
      if (instance.exports.win) instance.exports.win.value = win;
      lastTrap = 0;
      try {
        const value = f0(win, env, ...args);
        return { value: BigInt(value) };
      } catch (e) {
        if (e instanceof WebAssembly.RuntimeError || e.message === 'cross-tier trap') {
          const trap =
            lastTrap === TRAP_OUT_OF_FUEL ? 'out_of_fuel'
            : lastTrap === TRAP_MEMORY_FAULT ? 'memory_fault'
            : 'wasm'; // div0 / overflow / guest `unreachable` / a cross-tier leaf trap
          throw { trap, wasmError: e };
        }
        throw e;
      } finally {
        ex.temen_dealloc(rawWin, allocWin);
        ex.temen_dealloc(ptePtr, pteBytes);
        ex.temen_dealloc(env, envBytes);
      }
    },
  };
}
