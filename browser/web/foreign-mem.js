// Foreign memories (#1284, DETACHED_JIT.md §3.3): the engine cdylib addresses a window's own
// `WebAssembly.Memory`, a run's root's or a detached child's (#1414 5d), which its pointers cannot
// reach, through a small accessor instance over that memory, whose functions this module puts in the
// engine's function table. `Region::Foreign` in
// `temen-mem` calls one per access, wasm to wasm: no JavaScript runs on any access, word, span, fill,
// copy, atomic or grow (#1414 5d). This module is the registry (id → Memory), the accessor modules and
// the two imports that need JavaScript: `foreign_mint`, which makes a memory, and `foreign_release`,
// which lets it go, or keeps it for the next mint, once the engine's region over it is gone. Every
// instantiation of the THREADS engine build supplies `...foreignImports(memory)` in `temen_host` and
// then hands the instance to `adoptEngine` (`instantiateEngine` in `engine-imports.js` does both); the
// plain build imports none of this.
//
// A registry is per agent (page or Worker) and engine memory: a Memory registered here is addressable
// by the engine instances this agent adopted over that engine memory, each through its own table.

/**
 * Adopt a shared memory this agent was handed — a Worker's copy of the engine memory, or of a detached
 * child's — by making its length current. Call it once, before instantiating over the memory or viewing
 * its `buffer`. Returns the memory. It lives here, not in `engine-mem.js`, because every Worker loads
 * this module anyway: one more import in a Worker's module graph costs each Worker birth a fetch.
 *
 * V8 tells every agent sharing a memory when it grows, but an agent still deserializing the memory when
 * another thread grows it can miss the notice (#1996). Its `buffer`, and every instance it then builds
 * over the memory, keep the old length until the next grow. Loads and stores into the missed pages
 * still work, but atomics, `memory.fill`/`copy` and `memory.size` check the stale length and trap, and a
 * view over the stale `buffer` ends early. `grow(0)` makes V8 re-read the length for this agent and its
 * instances on the spot.
 */
export function adoptMemory(memory) {
  memory.grow(0);
  return memory;
}

/** The bytes at the start of a window memory that describe its header (`HEADER_DESC_BYTES` in `src/lib.rs`). */
const DESC_BYTES = 64;

/**
 * The layout of a window memory's header (`WindowHeader` in `src/lib.rs`), from the descriptor at its
 * start: where the window starts (`base`), how many contexts the header holds (`contexts`), where the
 * first starts (`context0`) and the bytes between them (`stride`), and, from a context's start, its
 * page-state table (`tableOff`, `tableBytes`) and its spill stack (`spillOff`, `spillBytes`). Every
 * memory the engine mints has one; any agent holding the memory reads it here.
 */
export function headerOf(memory) {
  const [base, contexts, context0, stride, tableOff, tableBytes, spillOff, spillBytes] =
    new Uint32Array(memory.buffer, 0, 8);
  return { base, contexts, context0, stride, tableOff, tableBytes, spillOff, spillBytes };
}

// This agent's registry for each engine memory it holds (#1414 5d), weakly, so a dropped engine memory
// takes its registry along:
// - `mems`: id -> { m: WebAssembly.Memory, base: byte offset of region offset 0, fns: accessor
//   exports, and, if this agent minted it, `maximum`, its maximum in pages, and `desc`, its header's
//   descriptor }. An id names one memory
//   among all the agents of the engine memory, page and Workers alike: the engine's shared counter
//   hands ids out (`temen_foreign_next_id`), so a memory one agent registers from another never meets
//   one it minted itself.
// - `engines`: the engine instances this agent adopted over the engine memory (`adoptEngine`).
// - `spares`: memories this agent minted whose region is gone, zeroed, and kept with their ids and
//   table slots for its next mints. V8 reserves address space for each memory, and frees a dead one's
//   only in a full collection, which it runs when a new memory finds none left: about every 125
//   memories, at tens of milliseconds each. So a burst of short-lived children reuses a few memories
//   instead of building one each. A spare's window holds nothing a child wrote. Past `SPARE_BYTES`
//   of window zeroing costs more than a fresh memory, so a bigger one goes back to the collector, as
//   one past `SPARE_MEMORIES` does.
const registries = new WeakMap();
export const SPARE_MEMORIES = 8, SPARE_BYTES = 32 << 20;

/** This agent's registry for `engineMemory`. */
function registry(engineMemory) {
  let reg = registries.get(engineMemory);
  if (reg === undefined) {
    registries.set(engineMemory, (reg = { mems: [], engines: [], spares: [], freeIds: [] }));
  }
  return reg;
}

// Each registered memory's functions sit at `slot0 + id * SLOTS + k` in every adopted engine's table,
// `slot0` being the table's length when it was adopted, which the engine is told (`temen_foreign_slots`):
// one per field of `temen_mem::ForeignOps`, in its order, so the engine's `Region` calls each of them
// directly, one call per access (`foreign_mem::ops` in `src/lib.rs`). The accessor serves the fields that
// stay inside the window; `read` and `write` move a span between the window and the engine's memory.
// Where this agent has multi-memory they are the copier's, one `memory.copy` across the two memories;
// where it hasn't (Safari), the engine's own `temen_foreign_read_words`/`temen_foreign_write_words`,
// which move the span through the loads and stores. Each agent fills its own table, so it never has to
// agree with another on which. An unregistered id finds empty slots and traps. Both modules are
// assembled from the WAT beside them, and `browser/tests/foreign_accessor.rs` pins the bytes to it.
const FIELDS = ['read', 'write', 'load', 'store', 'fill', 'copy', 'atomic', 'grow'];
const SLOTS = FIELDS.length;
/* wasm:accessor
(module
  (import "a" "m" (memory 0 65536 shared))
  (import "a" "base" (global i32))
  ;; Each function takes its `temen_mem::ForeignOps` field's arguments: the id first, which a memory's
  ;; own functions ignore, and region offsets and lengths as i64, which `Region` has bounded to the
  ;; window, so they fit in 32 bits.
  ;; load(id, off, width): the 1-, 2-, 4- or 8-byte word at base + off, zero-extended; any other
  ;; width traps
  (func (export "load") (param $id i32) (param $off i64) (param $width i32) (result i64)
    (local $p i32)
    local.get $off i32.wrap_i64 global.get 0 i32.add local.set $p
    block $bad block $w8 block $w4 block $w2 block $w1
      local.get $width br_table $bad $w1 $w2 $bad $w4 $bad $bad $bad $w8 $bad
    end local.get $p i64.load8_u return
    end local.get $p i64.load16_u return
    end local.get $p i64.load32_u return
    end local.get $p i64.load return
    end unreachable)
  ;; store(id, off, width, val): the low `width` bytes of val at base + off
  (func (export "store") (param $id i32) (param $off i64) (param $width i32) (param $val i64)
    (local $p i32)
    local.get $off i32.wrap_i64 global.get 0 i32.add local.set $p
    block $bad block $w8 block $w4 block $w2 block $w1
      local.get $width br_table $bad $w1 $w2 $bad $w4 $bad $bad $bad $w8 $bad
    end local.get $p local.get $val i64.store8 return
    end local.get $p local.get $val i64.store16 return
    end local.get $p local.get $val i64.store32 return
    end local.get $p local.get $val i64.store return
    end unreachable)
  ;; fill(id, off, len, b)
  (func (export "fill") (param $id i32) (param $off i64) (param $len i64) (param $b i32)
    local.get $off i32.wrap_i64 global.get 0 i32.add
    local.get $b local.get $len i32.wrap_i64 memory.fill)
  ;; copy(id, dst, src, len), inside the window
  (func (export "copy") (param $id i32) (param $dst i64) (param $src i64) (param $len i64)
    local.get $dst i32.wrap_i64 global.get 0 i32.add
    local.get $src i32.wrap_i64 global.get 0 i32.add
    local.get $len i32.wrap_i64 memory.copy)
  ;; atomic(id, kind, off, width, a, b) -> the old value, seq-cst, at base + off. kind: 0 load,
  ;; 1 store a, 2 add, 3 sub, 4 and, 5 or, 6 xor, 7 exchange (operand a), 8 compare-exchange
  ;; (expected a, replacement b). width 8 is the 64-bit form; any other is the 32-bit one, which
  ;; zero-extends the old value. Stores return 0; a kind past 8 traps.
  (func (export "atomic") (param $id i32) (param $kind i32) (param $off i64) (param $width i32)
                          (param $a i64) (param $b i64) (result i64)
    (local $p i32)
    local.get $off i32.wrap_i64 global.get 0 i32.add local.set $p
    block $bad
    block $c8 block $c4 block $g8 block $g4 block $x8 block $x4 block $o8 block $o4 block $n8
    block $n4 block $s8 block $s4 block $a8 block $a4 block $t8 block $t4 block $l8 block $l4
      local.get $kind i32.const 1 i32.shl local.get $width i32.const 8 i32.eq i32.or
      br_table $l4 $l8 $t4 $t8 $a4 $a8 $s4 $s8 $n4 $n8 $o4 $o8 $x4 $x8 $g4 $g8 $c4 $c8 $bad
    end local.get $p i64.atomic.load32_u return
    end local.get $p i64.atomic.load return
    end local.get $p local.get $a i64.atomic.store32 i64.const 0 return
    end local.get $p local.get $a i64.atomic.store i64.const 0 return
    end local.get $p local.get $a i64.atomic.rmw32.add_u return
    end local.get $p local.get $a i64.atomic.rmw.add return
    end local.get $p local.get $a i64.atomic.rmw32.sub_u return
    end local.get $p local.get $a i64.atomic.rmw.sub return
    end local.get $p local.get $a i64.atomic.rmw32.and_u return
    end local.get $p local.get $a i64.atomic.rmw.and return
    end local.get $p local.get $a i64.atomic.rmw32.or_u return
    end local.get $p local.get $a i64.atomic.rmw.or return
    end local.get $p local.get $a i64.atomic.rmw32.xor_u return
    end local.get $p local.get $a i64.atomic.rmw.xor return
    end local.get $p local.get $a i64.atomic.rmw32.xchg_u return
    end local.get $p local.get $a i64.atomic.rmw.xchg return
    end local.get $p local.get $a local.get $b i64.atomic.rmw32.cmpxchg_u return
    end local.get $p local.get $a local.get $b i64.atomic.rmw.cmpxchg return
    end unreachable)
  ;; grow(id, len) -> 1 once base + len bytes are addressable, growing the memory if need be, or 0
  ;; past its maximum. A len past 4 GiB is refused first, so the page count cannot wrap.
  (func (export "grow") (param $id i32) (param $len i64) (result i32)
    (local $pages i64)
    local.get $len i64.const 0x100000000 i64.gt_u
    if
      i32.const 0 return
    end
    local.get $len global.get 0 i64.extend_i32_u i64.add
    i64.const 65535 i64.add i64.const 16 i64.shr_u local.tee $pages
    memory.size i64.extend_i32_u i64.le_u
    if (result i32)
      i32.const 1
    else
      local.get $pages i64.const 65536 i64.gt_u
      if (result i32)
        i32.const 0
      else
        local.get $pages i32.wrap_i64 memory.size i32.sub memory.grow i32.const -1 i32.ne
      end
    end))
*/
const ACCESSOR_WASM = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x2d, 0x06, 0x60, 0x03, 0x7f, 0x7e, 0x7f,
  0x01, 0x7e, 0x60, 0x04, 0x7f, 0x7e, 0x7f, 0x7e, 0x00, 0x60, 0x04, 0x7f, 0x7e, 0x7e, 0x7f, 0x00,
  0x60, 0x04, 0x7f, 0x7e, 0x7e, 0x7e, 0x00, 0x60, 0x06, 0x7f, 0x7f, 0x7e, 0x7f, 0x7e, 0x7e, 0x01,
  0x7e, 0x60, 0x02, 0x7f, 0x7e, 0x01, 0x7f, 0x02, 0x15, 0x02, 0x01, 0x61, 0x01, 0x6d, 0x02, 0x03,
  0x00, 0x80, 0x80, 0x04, 0x01, 0x61, 0x04, 0x62, 0x61, 0x73, 0x65, 0x03, 0x7f, 0x00, 0x03, 0x07,
  0x06, 0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x07, 0x2e, 0x06, 0x04, 0x6c, 0x6f, 0x61, 0x64, 0x00,
  0x00, 0x05, 0x73, 0x74, 0x6f, 0x72, 0x65, 0x00, 0x01, 0x04, 0x66, 0x69, 0x6c, 0x6c, 0x00, 0x02,
  0x04, 0x63, 0x6f, 0x70, 0x79, 0x00, 0x03, 0x06, 0x61, 0x74, 0x6f, 0x6d, 0x69, 0x63, 0x00, 0x04,
  0x04, 0x67, 0x72, 0x6f, 0x77, 0x00, 0x05, 0x0a, 0x8a, 0x04, 0x06, 0x42, 0x01, 0x01, 0x7f, 0x20,
  0x01, 0xa7, 0x23, 0x00, 0x6a, 0x21, 0x03, 0x02, 0x40, 0x02, 0x40, 0x02, 0x40, 0x02, 0x40, 0x02,
  0x40, 0x20, 0x02, 0x0e, 0x09, 0x04, 0x00, 0x01, 0x04, 0x02, 0x04, 0x04, 0x04, 0x03, 0x04, 0x0b,
  0x20, 0x03, 0x31, 0x00, 0x00, 0x0f, 0x0b, 0x20, 0x03, 0x33, 0x01, 0x00, 0x0f, 0x0b, 0x20, 0x03,
  0x35, 0x02, 0x00, 0x0f, 0x0b, 0x20, 0x03, 0x29, 0x03, 0x00, 0x0f, 0x0b, 0x00, 0x0b, 0x4a, 0x01,
  0x01, 0x7f, 0x20, 0x01, 0xa7, 0x23, 0x00, 0x6a, 0x21, 0x04, 0x02, 0x40, 0x02, 0x40, 0x02, 0x40,
  0x02, 0x40, 0x02, 0x40, 0x20, 0x02, 0x0e, 0x09, 0x04, 0x00, 0x01, 0x04, 0x02, 0x04, 0x04, 0x04,
  0x03, 0x04, 0x0b, 0x20, 0x04, 0x20, 0x03, 0x3c, 0x00, 0x00, 0x0f, 0x0b, 0x20, 0x04, 0x20, 0x03,
  0x3d, 0x01, 0x00, 0x0f, 0x0b, 0x20, 0x04, 0x20, 0x03, 0x3e, 0x02, 0x00, 0x0f, 0x0b, 0x20, 0x04,
  0x20, 0x03, 0x37, 0x03, 0x00, 0x0f, 0x0b, 0x00, 0x0b, 0x10, 0x00, 0x20, 0x01, 0xa7, 0x23, 0x00,
  0x6a, 0x20, 0x03, 0x20, 0x02, 0xa7, 0xfc, 0x0b, 0x00, 0x0b, 0x15, 0x00, 0x20, 0x01, 0xa7, 0x23,
  0x00, 0x6a, 0x20, 0x02, 0xa7, 0x23, 0x00, 0x6a, 0x20, 0x03, 0xa7, 0xfc, 0x0a, 0x00, 0x00, 0x0b,
  0x8c, 0x02, 0x01, 0x01, 0x7f, 0x20, 0x02, 0xa7, 0x23, 0x00, 0x6a, 0x21, 0x06, 0x02, 0x40, 0x02,
  0x40, 0x02, 0x40, 0x02, 0x40, 0x02, 0x40, 0x02, 0x40, 0x02, 0x40, 0x02, 0x40, 0x02, 0x40, 0x02,
  0x40, 0x02, 0x40, 0x02, 0x40, 0x02, 0x40, 0x02, 0x40, 0x02, 0x40, 0x02, 0x40, 0x02, 0x40, 0x02,
  0x40, 0x02, 0x40, 0x20, 0x01, 0x41, 0x01, 0x74, 0x20, 0x03, 0x41, 0x08, 0x46, 0x72, 0x0e, 0x12,
  0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d, 0x0e, 0x0f,
  0x10, 0x11, 0x12, 0x0b, 0x20, 0x06, 0xfe, 0x16, 0x02, 0x00, 0x0f, 0x0b, 0x20, 0x06, 0xfe, 0x11,
  0x03, 0x00, 0x0f, 0x0b, 0x20, 0x06, 0x20, 0x04, 0xfe, 0x1d, 0x02, 0x00, 0x42, 0x00, 0x0f, 0x0b,
  0x20, 0x06, 0x20, 0x04, 0xfe, 0x18, 0x03, 0x00, 0x42, 0x00, 0x0f, 0x0b, 0x20, 0x06, 0x20, 0x04,
  0xfe, 0x24, 0x02, 0x00, 0x0f, 0x0b, 0x20, 0x06, 0x20, 0x04, 0xfe, 0x1f, 0x03, 0x00, 0x0f, 0x0b,
  0x20, 0x06, 0x20, 0x04, 0xfe, 0x2b, 0x02, 0x00, 0x0f, 0x0b, 0x20, 0x06, 0x20, 0x04, 0xfe, 0x26,
  0x03, 0x00, 0x0f, 0x0b, 0x20, 0x06, 0x20, 0x04, 0xfe, 0x32, 0x02, 0x00, 0x0f, 0x0b, 0x20, 0x06,
  0x20, 0x04, 0xfe, 0x2d, 0x03, 0x00, 0x0f, 0x0b, 0x20, 0x06, 0x20, 0x04, 0xfe, 0x39, 0x02, 0x00,
  0x0f, 0x0b, 0x20, 0x06, 0x20, 0x04, 0xfe, 0x34, 0x03, 0x00, 0x0f, 0x0b, 0x20, 0x06, 0x20, 0x04,
  0xfe, 0x40, 0x02, 0x00, 0x0f, 0x0b, 0x20, 0x06, 0x20, 0x04, 0xfe, 0x3b, 0x03, 0x00, 0x0f, 0x0b,
  0x20, 0x06, 0x20, 0x04, 0xfe, 0x47, 0x02, 0x00, 0x0f, 0x0b, 0x20, 0x06, 0x20, 0x04, 0xfe, 0x42,
  0x03, 0x00, 0x0f, 0x0b, 0x20, 0x06, 0x20, 0x04, 0x20, 0x05, 0xfe, 0x4e, 0x02, 0x00, 0x0f, 0x0b,
  0x20, 0x06, 0x20, 0x04, 0x20, 0x05, 0xfe, 0x49, 0x03, 0x00, 0x0f, 0x0b, 0x00, 0x0b, 0x45, 0x01,
  0x01, 0x7e, 0x20, 0x01, 0x42, 0x80, 0x80, 0x80, 0x80, 0x10, 0x56, 0x04, 0x40, 0x41, 0x00, 0x0f,
  0x0b, 0x20, 0x01, 0x23, 0x00, 0xad, 0x7c, 0x42, 0xff, 0xff, 0x03, 0x7c, 0x42, 0x10, 0x88, 0x22,
  0x02, 0x3f, 0x00, 0xad, 0x58, 0x04, 0x7f, 0x41, 0x01, 0x05, 0x20, 0x02, 0x42, 0x80, 0x80, 0x04,
  0x56, 0x04, 0x7f, 0x41, 0x00, 0x05, 0x20, 0x02, 0xa7, 0x3f, 0x00, 0x6b, 0x40, 0x00, 0x41, 0x7f,
  0x47, 0x0b, 0x0b, 0x0b, 0x00, 0x93, 0x02, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x02, 0x8b, 0x01, 0x06,
  0x00, 0x04, 0x00, 0x02, 0x69, 0x64, 0x01, 0x03, 0x6f, 0x66, 0x66, 0x02, 0x05, 0x77, 0x69, 0x64,
  0x74, 0x68, 0x03, 0x01, 0x70, 0x01, 0x05, 0x00, 0x02, 0x69, 0x64, 0x01, 0x03, 0x6f, 0x66, 0x66,
  0x02, 0x05, 0x77, 0x69, 0x64, 0x74, 0x68, 0x03, 0x03, 0x76, 0x61, 0x6c, 0x04, 0x01, 0x70, 0x02,
  0x04, 0x00, 0x02, 0x69, 0x64, 0x01, 0x03, 0x6f, 0x66, 0x66, 0x02, 0x03, 0x6c, 0x65, 0x6e, 0x03,
  0x01, 0x62, 0x03, 0x04, 0x00, 0x02, 0x69, 0x64, 0x01, 0x03, 0x64, 0x73, 0x74, 0x02, 0x03, 0x73,
  0x72, 0x63, 0x03, 0x03, 0x6c, 0x65, 0x6e, 0x04, 0x07, 0x00, 0x02, 0x69, 0x64, 0x01, 0x04, 0x6b,
  0x69, 0x6e, 0x64, 0x02, 0x03, 0x6f, 0x66, 0x66, 0x03, 0x05, 0x77, 0x69, 0x64, 0x74, 0x68, 0x04,
  0x01, 0x61, 0x05, 0x01, 0x62, 0x06, 0x01, 0x70, 0x05, 0x03, 0x00, 0x02, 0x69, 0x64, 0x01, 0x03,
  0x6c, 0x65, 0x6e, 0x02, 0x05, 0x70, 0x61, 0x67, 0x65, 0x73, 0x03, 0x7e, 0x03, 0x00, 0x05, 0x00,
  0x03, 0x62, 0x61, 0x64, 0x01, 0x02, 0x77, 0x38, 0x02, 0x02, 0x77, 0x34, 0x03, 0x02, 0x77, 0x32,
  0x04, 0x02, 0x77, 0x31, 0x01, 0x05, 0x00, 0x03, 0x62, 0x61, 0x64, 0x01, 0x02, 0x77, 0x38, 0x02,
  0x02, 0x77, 0x34, 0x03, 0x02, 0x77, 0x32, 0x04, 0x02, 0x77, 0x31, 0x04, 0x13, 0x00, 0x03, 0x62,
  0x61, 0x64, 0x01, 0x02, 0x63, 0x38, 0x02, 0x02, 0x63, 0x34, 0x03, 0x02, 0x67, 0x38, 0x04, 0x02,
  0x67, 0x34, 0x05, 0x02, 0x78, 0x38, 0x06, 0x02, 0x78, 0x34, 0x07, 0x02, 0x6f, 0x38, 0x08, 0x02,
  0x6f, 0x34, 0x09, 0x02, 0x6e, 0x38, 0x0a, 0x02, 0x6e, 0x34, 0x0b, 0x02, 0x73, 0x38, 0x0c, 0x02,
  0x73, 0x34, 0x0d, 0x02, 0x61, 0x38, 0x0e, 0x02, 0x61, 0x34, 0x0f, 0x02, 0x74, 0x38, 0x10, 0x02,
  0x74, 0x34, 0x11, 0x02, 0x6c, 0x38, 0x12, 0x02, 0x6c, 0x34,
]);
/* wasm:copier
(module
  (import "a" "m" (memory 0 65536 shared))
  (import "a" "e" (memory 0 65536 shared))
  (import "a" "base" (global i32))
  ;; read(id, off, dst, len): the window's [base + off, +len) into the engine's memory at dst
  (func (export "read") (param $id i32) (param $off i64) (param $dst i32) (param $len i32)
    local.get $dst local.get $off i32.wrap_i64 global.get 0 i32.add local.get $len memory.copy 1 0)
  ;; write(id, off, src, len): the engine's [src, +len) into the window at base + off
  (func (export "write") (param $id i32) (param $off i64) (param $src i32) (param $len i32)
    local.get $off i32.wrap_i64 global.get 0 i32.add local.get $src local.get $len memory.copy 0 1))
*/
const COPIER_WASM = new Uint8Array([
  0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, 0x01, 0x08, 0x01, 0x60, 0x04, 0x7f, 0x7e, 0x7f,
  0x7f, 0x00, 0x02, 0x1f, 0x03, 0x01, 0x61, 0x01, 0x6d, 0x02, 0x03, 0x00, 0x80, 0x80, 0x04, 0x01,
  0x61, 0x01, 0x65, 0x02, 0x03, 0x00, 0x80, 0x80, 0x04, 0x01, 0x61, 0x04, 0x62, 0x61, 0x73, 0x65,
  0x03, 0x7f, 0x00, 0x03, 0x03, 0x02, 0x00, 0x00, 0x07, 0x10, 0x02, 0x04, 0x72, 0x65, 0x61, 0x64,
  0x00, 0x00, 0x05, 0x77, 0x72, 0x69, 0x74, 0x65, 0x00, 0x01, 0x0a, 0x23, 0x02, 0x10, 0x00, 0x20,
  0x02, 0x20, 0x01, 0xa7, 0x23, 0x00, 0x6a, 0x20, 0x03, 0xfc, 0x0a, 0x01, 0x00, 0x0b, 0x10, 0x00,
  0x20, 0x01, 0xa7, 0x23, 0x00, 0x6a, 0x20, 0x02, 0x20, 0x03, 0xfc, 0x0a, 0x00, 0x01, 0x0b, 0x00,
  0x32, 0x04, 0x6e, 0x61, 0x6d, 0x65, 0x02, 0x2b, 0x02, 0x00, 0x04, 0x00, 0x02, 0x69, 0x64, 0x01,
  0x03, 0x6f, 0x66, 0x66, 0x02, 0x03, 0x64, 0x73, 0x74, 0x03, 0x03, 0x6c, 0x65, 0x6e, 0x01, 0x04,
  0x00, 0x02, 0x69, 0x64, 0x01, 0x03, 0x6f, 0x66, 0x66, 0x02, 0x03, 0x73, 0x72, 0x63, 0x03, 0x03,
  0x6c, 0x65, 0x6e,
]);
let accessor = null, copier = null;
// A page can leave the copier out (`globalThis.__temenNoMultiMemory = true` before this module loads) and
// move spans as a browser without multi-memory does; it changes this agent's tables only.
const MULTI_MEMORY = !globalThis.__temenNoMultiMemory && WebAssembly.validate(COPIER_WASM);

// An adopted engine instance (a registry's `engines`) holds its exports (its table and span fallbacks),
// its table's `slot0`, and its memory, the copier's second memory. Weak, so an engine a host drops keeps
// no window alive.
const adopted = new WeakSet();

/** Put registered memory `id`'s functions into engine `e`'s table. */
function install(reg, e, ex, id) {
  const { m, base, fns } = reg.mems[id];
  const table = ex.__indirect_function_table, lo = e.slot0 + SLOTS * id;
  if (table.length < lo + SLOTS) table.grow(lo + SLOTS - table.length);
  let spans = { read: ex.temen_foreign_read_words, write: ex.temen_foreign_write_words };
  if (MULTI_MEMORY) {
    copier ??= new WebAssembly.Module(COPIER_WASM);
    spans = new WebAssembly.Instance(copier, { a: { m, e: e.memory.deref(), base } }).exports;
  }
  FIELDS.forEach((f, k) => table.set(lo + k, fns[f] ?? spans[f]));
}

/** Each engine adopted into `reg` that is still alive, with its exports. */
function* liveEngines(reg) {
  const { engines } = reg;
  for (let i = engines.length - 1; i >= 0; i--) {
    const ex = engines[i].ex.deref();
    if (ex === undefined) engines.splice(i, 1);
    else yield [engines[i], ex];
  }
}

/**
 * Let engine instance `ex` (the exports of a threads-build instance over `engineMemory`) address this
 * agent's foreign memories: tell it where their slots start in its table, and fill the slots of every
 * memory registered so far. Call it once per instance, right after instantiating; later registrations
 * reach it on their own. A build without the seam (the plain build) is left alone.
 */
export function adoptEngine(ex, engineMemory) {
  const table = ex.__indirect_function_table;
  if (table === undefined || ex.temen_foreign_slots === undefined || adopted.has(table)) return;
  adopted.add(table);
  const e = { ex: new WeakRef(ex), slot0: table.length, memory: new WeakRef(engineMemory) };
  // Every instance of one build starts with the same table, so every agent on one engine memory names
  // the same slots; a mismatch would be a different build on the same memory.
  if (!ex.temen_foreign_slots(e.slot0)) throw new Error(`engine table slot base ${e.slot0} disagrees`);
  const reg = registry(engineMemory);
  reg.engines.push(e);
  reg.mems.forEach((r, id) => r !== undefined && install(reg, e, ex, id));
}

/**
 * Register a window's `WebAssembly.Memory` for the engine instances over `engineMemory`; returns the id
 * they name it by. `base` is where the engine's region offset 0 lands in the memory — a window starts
 * past its memory's header (`headerOf(memory).base`), so its region is `[base, …)` and the header below
 * stays the host's (DETACHED_JIT.md §3.1). `id` is a fresh one from the engine, or the id another agent
 * gave the memory, for one the memory was handed to with it (#1414 B6-3c).
 */
export function registerForeign(engineMemory, memory, base = 0, id = undefined, meta = undefined) {
  const reg = registry(engineMemory);
  if (id === undefined) {
    const [, ex] = liveEngines(reg).next().value ?? [];
    if (ex === undefined) throw new Error('foreign memory: no engine adopted over this memory gives ids');
    id = reg.freeIds.length > 0 ? reg.freeIds.pop() : ex.temen_foreign_next_id();
  }
  if (reg.mems[id] !== undefined) throw new Error(`foreign memory ${id} is already registered`);
  accessor ??= new WebAssembly.Module(ACCESSOR_WASM);
  // a window's memory, shared by its threads' Workers
  const fns = new WebAssembly.Instance(accessor, { a: { m: adoptMemory(memory), base } }).exports;
  const entry = { m: memory, base, fns };
  if (meta?.maximum !== undefined && meta?.desc !== undefined) {
    entry.maximum = meta.maximum;
    entry.desc = meta.desc;
  }
  reg.mems[id] = entry;
  for (const [e, ex] of liveEngines(reg)) install(reg, e, ex, id);
  return id;
}

/**
 * Return a fully retired owned memory id to the cross-agent free list (`#2651` Part 2) so later
 * mints reuse its indirect function-table slots instead of growing every engine table monotonically.
 */
function recycleId(reg, id) {
  const [, ex] = liveEngines(reg).next().value ?? [];
  if (typeof ex?.temen_foreign_recycle_id === 'function') {
    ex.temen_foreign_recycle_id(id);
  } else if (reg.freeIds.length < 4096) {
    reg.freeIds.push(id);
  }
}

/**
 * Metadata (`{ maximum, desc }`) for a memory minted by this agent, so a `handOff` transfer
 * (`x2_spawn`) can pass ownership of recycling eligibility to the receiving Worker (`#3310`).
 */
export function foreignMeta(engineMemory, id) {
  const r = registry(engineMemory).mems[id];
  return r?.maximum !== undefined && r?.desc !== undefined
    ? { maximum: r.maximum, desc: r.desc }
    : undefined;
}

/**
 * Let go of the memory registered for `engineMemory` as `id`: its slots in every adopted engine empty.
 * Does not recycle `id` on its own (callers that handed off ownership to another Worker keep `id`
 * live there); full retirement in `retireForeign` / spare eviction recycles owned ids.
 */
export function releaseForeign(engineMemory, id) {
  const reg = registry(engineMemory);
  reg.mems[id] = undefined;
  const spare = reg.spares.indexOf(id);
  if (spare >= 0) reg.spares.splice(spare, 1);
  for (const [e, ex] of liveEngines(reg)) {
    const table = ex.__indirect_function_table, lo = e.slot0 + SLOTS * id;
    for (let k = 0; k < SLOTS && lo + k < table.length; k++) table.set(lo + k, null);
  }
}

/**
 * Release every spare memory this agent holds for `engineMemory` back to the collector, freeing
 * their virtual address space reservations and recycling their ids/table slots (`#2651`).
 */
export function drainSpares(engineMemory) {
  const reg = registries.get(engineMemory);
  if (!reg) return;
  while (reg.spares.length > 0) {
    const id = reg.spares.pop();
    releaseForeign(engineMemory, id);
    recycleId(reg, id);
  }
}

/**
 * Release every non-spare foreign memory this agent holds for `engineMemory` (stopping `execve`
 * memory leaks where `Region::Foreign` drops on another Worker, `#3310`) while optionally keeping
 * up to `keepSpares` already-zeroed spares so pooled Workers reuse their memories across bursts
 * of short-lived child processes without churning V8's process-wide Wasm guard-region cap.
 */
export function releaseAllForeign(engineMemory, keepSpares = 0) {
  const reg = registries.get(engineMemory);
  if (!reg) return;
  while (reg.spares.length > keepSpares) {
    const id = reg.spares.shift();
    releaseForeign(engineMemory, id);
    recycleId(reg, id);
  }
  const kept = keepSpares > 0 ? new Set(reg.spares) : null;
  for (let id = 0; id < reg.mems.length; id++) {
    if (reg.mems[id] !== undefined && !(kept && kept.has(id))) releaseForeign(engineMemory, id);
  }
  if (!kept || kept.size === 0) reg.mems.length = 0;
}

/**
 * The engine's region over memory `id` is gone (`foreign_release`). A memory this agent minted is kept
 * as a spare, zeroing only the `[base, base + dirtyLen)` prefix the region could have touched (#2651),
 * while that prefix fits within `SPARE_BYTES` and there is room; any other owned memory is let go
 * (`releaseForeign`) and its id/table slots are recycled for future mints (`#2651` Part 2).
 */
function retireForeign(engineMemory, id, dirtyLen = undefined) {
  const reg = registry(engineMemory), r = reg.mems[id];
  const owned = r?.maximum !== undefined;
  if (!owned || reg.spares.length >= SPARE_MEMORIES) {
    releaseForeign(engineMemory, id);
    if (owned) recycleId(reg, id);
    return;
  }
  // Refresh `r.m.buffer.byteLength` in case another Worker grew the shared memory (#1996) so
  // `zeroLen` never stops short of pages the remote Worker committed.
  adoptMemory(r.m);
  const avail = r.m.buffer.byteLength - r.base;
  const zeroLen = dirtyLen === undefined ? avail : Math.min(Number(dirtyLen), avail);
  if (zeroLen > SPARE_BYTES) {
    releaseForeign(engineMemory, id);
    recycleId(reg, id);
    return;
  }
  // The header stays: a mint whose descriptor matches reuses it as it is. Any tail past `zeroLen`
  // was either never written or already zeroed when an earlier owner retired it.
  if (zeroLen > 0) new Uint8Array(r.m.buffer, r.base, zeroLen).fill(0);
  reg.spares.push(id);
}

/** The Memory registered for `engineMemory` as `id`; `undefined` once it is released. */
export function foreignMemory(engineMemory, id) {
  return registry(engineMemory).mems[id]?.m;
}

/** The `temen_host` import entries for an engine instance whose linear memory is `engineMemory`. */
export function foreignImports(engineMemory) {
  // Every threads-engine instantiation comes through here, so this is where an agent handed the engine
  // memory adopts it: before the instance built over these imports (#1996).
  adoptMemory(engineMemory);
  const reg = registry(engineMemory);
  return {
    // Mint a shared window memory of `initial`..`maximum` pages (header included) whose header the
    // `DESC_BYTES` at `desc` in the engine's memory describe (#1286, #1414 5d): the smallest spare
    // with that header that fits (best-fit, preferring the most recent on tie), or a fresh one with
    // the descriptor written at its start, registered with the header's end as the region origin.
    // Returns the id, or -1 if the constructor refused, or if this agent adopted no engine: then no
    // table would hold the memory's functions, and every access to it would trap.
    foreign_mint: (desc, initial, maximum) => {
      if (reg.engines.length === 0) {
        console.error('foreign_mint: this agent adopted no engine instance (a host calls adoptEngine)');
        return -1;
      }
      const d = new Uint8Array(engineMemory.buffer, desc >>> 0, DESC_BYTES).slice();
      const same = (a) => a.every((b, i) => b === d[i]);
      const needBytes = initial * 65536;
      let spare = -1, bestBytes = Infinity;
      let growSpare = -1, biggestSmall = -1;
      for (let i = reg.spares.length - 1; i >= 0; i--) {
        const r = reg.mems[reg.spares[i]];
        if (r.maximum !== maximum || !same(r.desc)) continue;
        const len = r.m.buffer.byteLength;
        if (len >= needBytes && len < bestBytes) {
          spare = i;
          bestBytes = len;
          if (len === needBytes) break;
        } else if (len < needBytes && len > biggestSmall) {
          growSpare = i;
          biggestSmall = len;
        }
      }
      if (spare >= 0) return reg.spares.splice(spare, 1)[0];
      if (growSpare >= 0) {
        const id = reg.spares[growSpare];
        const r = reg.mems[id];
        const delta = (needBytes - r.m.buffer.byteLength) >>> 16;
        try {
          if (delta > 0) r.m.grow(delta);
          reg.spares.splice(growSpare, 1);
          return id;
        } catch { /* fall through to fresh allocation / drain */ }
      }
      const alloc = () => {
        const m = new WebAssembly.Memory({ initial, maximum, shared: true });
        new Uint8Array(m.buffer).set(d);
        const id = registerForeign(engineMemory, m, headerOf(m).base);
        Object.assign(reg.mems[id], { maximum, desc: d });
        return id;
      };
      try {
        return alloc();
      } catch {
        // Under virtual-address-space pressure, drop non-fitting spares so V8 can reclaim their
        // reservations and retry once.
        if (reg.spares.length > 0) {
          drainSpares(engineMemory);
          try { return alloc(); } catch { return -1; }
        }
        return -1;
      }
    },
    // The engine's region over memory `id` is gone (#1414 5d, #2651).
    foreign_release: (id, dirtyLen) => retireForeign(engineMemory, id, dirtyLen),
  };
}
