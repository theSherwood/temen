// The Temen **playground** — the human-facing demo the THREADS/BROWSER work builds toward: type Temen
// text, it parses/verifies/encodes *inside the wasm sandbox* (`temen_parse`), and runs across real Web
// Workers (`par.js`, the same orchestration the validation page uses). The powerbox select picks the
// run's recipe: none (compute only), 4d host I/O (stdout read back onto the page), §22 guest-JIT, or
// a §14 root `Instantiator` (sandboxed children on their own Workers). The page services no
// authority either way — all of it is Rust-side, in shared linear memory.

import { loadEngine, makeRunner, packBlob, readParStdout } from './par.js';
import { openSession } from './session.js';
import {
  runJitModule, runWarmCoop, runJitCompiler, runJitSelfhost, nimToolchain, nimCompileRun,
  nimCompileRunParallel,
} from './wasmjit-module.js';
import { SnapshotClient } from './snapshot-client.js';
import { NIM_PROGRAMS } from './nim-programs.js';
import { createDapClient, createWorkerDapClient } from './dap.js';
import { initWebGPU, teardownWebGPU, webgpuAvailable } from './webgpu.js';
import { createEditor, setVimAll, refreshAll } from './editor.js';
import { formatPgOutput } from './pg-format.js';
import { definePowerbox } from './powerbox.js';
import { runPlan, validatePlan } from './plan.js';
import { createRunTelemetry, createRunHistory, readRunReport, formatTelemetrySummary, formatBytes } from './telemetry.js';
import { createWorkbenchController, mutatePlanJson } from './domain-card.js';

const $ = (id) => document.getElementById(id);

// Each example: the Temen text, its powerbox mode, and what to expect. The kernels are the proven
// schedule-independent ones from `gencorpus.rs` (same ground truths the validation page asserts).
const EXAMPLES = {
  hello: {
    mode: 'io',
    desc: 'One vCPU call.cap-writes a greeting through the host-I/O powerbox and returns the byte ' +
      'count (14). stdout comes back onto the page after the run.',
    src: `memory 16
data 16384 "hello, world!\\n"
func (i32) -> (i64) {
block 0 (v0: i32) {
  v1 = i64.const 16384
  v2 = i64.const 14
  v3 = call.cap 0 1 (i64, i64) -> (i64) v0(v1, v2)
  return v3
  }
}
`,
  },
  threads: {
    mode: 'plain',
    desc: 'thread.spawn fans 8 vCPUs out — each onto its own real Web Worker — every one ' +
      'atomic.rmw.adds a shared counter 500 times, the root joins them and returns 4000 on every ' +
      'interleaving.',
    src: `memory 16
func () -> (i64) {
block 0 () {
  v0 = i64.const 0
  br 1(v0)
}
block 1 (v1: i64) {
  v2 = i64.const 8
  v3 = i64.lt_u v1 v2
  br_if v3 2(v1) 3()
}
block 2 (v4: i64) {
  v5 = i64.const 500
  v6 = thread.spawn 1 v5 v5
  v7 = i64.const 4
  v8 = i64.mul v4 v7
  v9 = i64.const 16400
  v10 = i64.add v9 v8
  i32.store v10 v6
  v11 = i64.const 1
  v12 = i64.add v4 v11
  br 1(v12)
}
block 3 () {
  v13 = i64.const 0
  br 4(v13)
}
block 4 (v14: i64) {
  v15 = i64.const 8
  v16 = i64.lt_u v14 v15
  br_if v16 5(v14) 6()
}
block 5 (v17: i64) {
  v18 = i64.const 4
  v19 = i64.mul v17 v18
  v20 = i64.const 16400
  v21 = i64.add v20 v19
  v22 = i32.load v21
  v23_st, v23 = thread.join v22
  v24 = i64.const 1
  v25 = i64.add v17 v24
  br 4(v25)
}
block 6 () {
  v26 = i64.const 16384
  v27 = i64.atomic.load v26
  return v27
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, v0: i64) {
  br 1(v0)
}
block 1 (v1: i64) {
  v2 = i64.const 0
  v3 = i64.eq v1 v2
  br_if v3 3() 2(v1)
}
block 2 (v4: i64) {
  v5 = i64.const 16384
  v6 = i64.const 1
  v7 = i64.atomic.rmw.add v5 v6
  v8 = i64.const -1
  v9 = i64.add v4 v8
  br 1(v9)
}
block 3 () {
  v10 = i64.const 0
  return v10
  }
}
`,
  },
  io: {
    mode: 'io',
    desc: '8 worker vCPUs (one Web Worker each) all call.cap-write "tick\\n" through the run\'s ONE ' +
      'shared powerbox and bump a shared counter — result 8, stdout "tick\\n" × 8, on every schedule.',
    src: `memory 16
data 16384 "tick\\n"
func (i32) -> (i64) {
block 0 (v0: i32) {
  vh0 = i64.extend_i32_u v0
  v1 = i64.const 0
  br 1(v1, vh0)
}
block 1 (vi: i64, vhh: i64) {
  v2 = i64.const 8
  v3 = i64.lt_u vi v2
  br_if v3 2(vi, vhh) 3()
}
block 2 (vi2: i64, vhh2: i64) {
  vsp = i64.const 0
  vt = thread.spawn 1 vsp vhh2
  v4 = i64.const 4
  v5 = i64.mul vi2 v4
  v6 = i64.const 16400
  v7 = i64.add v6 v5
  i32.store v7 vt
  v8 = i64.const 1
  v9 = i64.add vi2 v8
  br 1(v9, vhh2)
}
block 3 () {
  v10 = i64.const 0
  br 4(v10)
}
block 4 (vj: i64) {
  v11 = i64.const 8
  v12 = i64.lt_u vj v11
  br_if v12 5(vj) 6()
}
block 5 (vj2: i64) {
  v13 = i64.const 4
  v14 = i64.mul vj2 v13
  v15 = i64.const 16400
  v16 = i64.add v15 v14
  v17 = i32.load v16
  v18_st, v18 = thread.join v17
  v19 = i64.const 1
  v20 = i64.add vj2 v19
  br 4(v20)
}
block 6 () {
  v21 = i64.const 16392
  v22 = i64.atomic.load v21
  return v22
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, vh: i64) {
  vhandle = i32.wrap_i64 vh
  vptr = i64.const 16384
  vlen = i64.const 5
  vw = call.cap 0 1 (i64, i64) -> (i64) vhandle(vptr, vlen)
  v1 = i64.const 16392
  v2 = i64.const 1
  v3 = i64.atomic.rmw.add v1 v2
  v4 = i64.const 0
  return v4
  }
}
`,
  },
  'JS powerbox (capabilities defined in JavaScript)': {
    kind: 'jspb',
    editable: true,
    desc: 'Everywhere else on this page a guest’s capabilities are implemented Rust-side. Here the ' +
      'page adds its own: the JavaScript below is a set of capabilities — one function per capability ' +
      'the guest imports, joining the run’s powerbox and bound by name when the module is instantiated. ' +
      'The guest logs a line, has the ' +
      'host uppercase a string inside its own window (proving the host can write back, bounds-checked), ' +
      'and reads the host clock. Edit either pane and Run; give the guest an import the JS doesn’t ' +
      'define and the run is refused before a single guest op executes.',
    src: `; Every capability this guest calls is implemented in JavaScript, bound by name at instantiation.
memory 16
data 16384 "hello from the guest\\n"
data 16448 "the host is javascript\\n"
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  ; js.log(ptr, len) -> bytes written
  v0 = i32.const 0
  v1 = i64.const 16384
  v2 = i64.const 21
  v3 = call.sym "js.log" (i64, i64) -> (i64) v0 (v1, v2)
  ; js.upper(ptr, len) uppercases those bytes inside the guest's OWN window ...
  v4 = i32.const 0
  v5 = i64.const 16448
  v6 = i64.const 23
  v7 = call.sym "js.upper" (i64, i64) -> (i64) v4 (v5, v6)
  ; ... and the guest logs them back, so the host's write is visible from inside
  v8 = i32.const 0
  v9 = call.sym "js.log" (i64, i64) -> (i64) v8 (v5, v6)
  ; js.now() -> the host clock, returned as the guest's result
  v10 = i32.const 0
  v11 = call.sym "js.now" () -> (i64) v10 ()
  return v11
  }
}
`,
    js: `// The powerbox: one entry per capability the guest imports. A handler gets the call's
// i64 args (BigInt) and \`mem\`, a bounds-checked view of the guest's window that is live
// for this call only. Return a number or BigInt (negative = an errno the guest can test).
({
  'js.log': (args, mem) => {
    print(mem.str(args[0], args[1]));   // into this card's output pane
    return args[1];                     // bytes written
  },

  'js.upper': (args, mem) => {
    const s = mem.str(args[0], args[1]);
    return mem.write(args[0], s.toUpperCase()) ? 0 : -14;  // -EFAULT if it didn't fit
  },

  'js.now': () => BigInt(Date.now()),
})
`,
  },

  jit: {
    mode: 'jit',
    desc: '§22 guest-JIT: 8 worker vCPUs each install a host-compiled unit into the SHARED Domain ' +
      '(a freshly raced dispatch slot) and call_indirect it — service(6,7) = 142, folded to 1136.',
    src: `memory 16
func (i32, i32) -> (i64) {
block 0 (v0: i32, v1: i32) {
  vje = i64.extend_i32_u v0
  vce = i64.extend_i32_u v1
  vc32 = i64.const 32
  vchi = i64.shl vce vc32
  vpacked = i64.or vchi vje
  vi0 = i64.const 0
  br 1(vi0, vpacked)
}
block 1 (vi: i64, vp: i64) {
  vn = i64.const 8
  vlt = i64.lt_u vi vn
  br_if vlt 2(vi, vp) 3()
}
block 2 (vi2: i64, vp2: i64) {
  vsp = i64.const 0
  vt = thread.spawn 1 vsp vp2
  v4 = i64.const 4
  v5 = i64.mul vi2 v4
  v6 = i64.const 16400
  v7 = i64.add v6 v5
  i32.store v7 vt
  v8 = i64.const 1
  v9 = i64.add vi2 v8
  br 1(v9, vp2)
}
block 3 () {
  vj0 = i64.const 0
  br 4(vj0)
}
block 4 (vj: i64) {
  vn2 = i64.const 8
  vlt2 = i64.lt_u vj vn2
  br_if vlt2 5(vj) 6()
}
block 5 (vj2: i64) {
  v13 = i64.const 4
  v14 = i64.mul vj2 v13
  v15 = i64.const 16400
  v16 = i64.add v15 v14
  v17 = i32.load v16
  v18_st, v18 = thread.join v17
  v19 = i64.const 1
  v20 = i64.add vj2 v19
  br 4(v20)
}
block 6 () {
  v21 = i64.const 16392
  v22 = i64.atomic.load v21
  return v22
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, vp: i64) {
  vmask = i64.const 4294967295
  vjit64 = i64.and vp vmask
  vjit = i32.wrap_i64 vjit64
  vsh = i64.const 32
  vcode = i64.shr_u vp vsh
  vslot = call.cap 9 3 (i64) -> (i64) vjit (vcode)
  vslot32 = i32.wrap_i64 vslot
  va = i32.const 6
  vb = i32.const 7
  vr = call.dyn (i32, i32) -> (i32) vslot32 (va, vb)
  vr64 = i64.extend_i32_u vr
  vc8 = i64.const 16392
  vold = i64.atomic.rmw.add vc8 vr64
  vret = i64.const 0
  return vret
  }
}
`,
  },
  inst: {
    mode: 'inst',
    desc: '§14 sandboxing: the root spawns 8 **detached** copies of itself — each on its OWN Web Worker, ' +
      'in a fresh 64 KiB window of its own `WebAssembly.Memory`, paid from the budget the root was ' +
      'granted — joins them and sums 8 × 5 = 40. A copy starts at the program’s `_child` export: the ' +
      'host grants the program its **child image** as `child`, and one op-17 spawn record serves all eight.',
    src: `memory 16
data 16384 "child"
export 0 func "_child" 1   ; where a copy of this program starts: the host grants its image as "child"
; the root: (instantiator, budget) -> sum
func (i32, i32) -> (i64) {
block 0 (v0: i32, vbud: i32) {
  vcn = i64.const 16384
  vcl = i64.const 5
  vchild = self.resolve vcn vcl         ; this program's child image, by name
  ; the op-17 spawn record at 17408 (temen_ir::SpawnRec, 64 bytes): size_log2 0 (the declared
  ; window) | pager none, the child image | budget, region -1 (none). Everything else — grants, args,
  ; child_off — stays zero.
  vr0 = i64.const 17408
  vf0 = i64.const -4294967296           ; size_log2 0, pager u32::MAX
  i64.store vr0 vf0
  vr1 = i64.const 17416
  i32.store vr1 vchild                  ; module: the child image
  vr1b = i64.const 17420
  i32.store vr1b vbud                   ; budget
  vr6 = i64.const 17456
  vnone = i32.const -1
  i32.store vr6 vnone                   ; region -1 (none)
  vi0 = i64.const 0
  br 1(vi0, v0)
}
block 1 (vi: i64, vinst: i32) {
  vn = i64.const 8
  vlt = i64.lt_u vi vn
  br_if vlt 2(vi, vinst) 3(vinst)
}
block 2 (vi2: i64, vinst2: i32) {
  vrp = i64.const 17408
  vh = call.cap 6 0 (i64) -> (i32) vinst2 (vrp)
  v4 = i64.const 4
  vholo = i64.mul vi2 v4
  v16 = i64.const 16400
  vhoff = i64.add v16 vholo
  i32.store vhoff vh
  vone = i64.const 1
  vinext = i64.add vi2 vone
  br 1(vinext, vinst2)
}
block 3 (vinst3: i32) {
  vj0 = i64.const 0
  vs0 = i64.const 0
  br 4(vj0, vs0, vinst3)
}
block 4 (vj: i64, vs: i64, vinst4: i32) {
  vn2 = i64.const 8
  vlt2 = i64.lt_u vj vn2
  br_if vlt2 5(vj, vs, vinst4) 6(vs)
}
block 5 (vj2: i64, vs2: i64, vinst5: i32) {
  v4b = i64.const 4
  vjlo = i64.mul vj2 v4b
  v16b = i64.const 16400
  vjoff = i64.add v16b vjlo
  vhh = i32.load vjoff
  vr_st, vr = call.cap 6 1 (i32) -> (i64, i64) vinst5 (vhh)
  vsn = i64.add vs2 vr
  v1b = i64.const 1
  vjn = i64.add vj2 v1b
  br 4(vjn, vsn, vinst5)
}
block 6 (vs3: i64) {
  return vs3
  }
}
; a copy: its own window, its own Worker
func (i64) -> (i64) {
block 0 (v0: i64) {
  v1 = i64.const 5
  return v1
  }
}
`,
  },

  '§14 attenuation: two children, two powerboxes (Temen)': {
    kind: 'module',
    editable: true,
    lang: 'temen',
    mode: 'io',
    desc: 'A parent spawns the **same child twice** with **different grant lists** — that is ' +
      'the whole mechanism of per-child attenuation (DESIGN.md §3c "attenuation needs no new IR"): a ' +
      'child\'s powerbox is exactly the handles its parent lists at spawn. The parent resolves its own ' +
      '`instantiator`, `budget`, `stdout` and `child` (its child image, which starts at its `_child` ' +
      'export) by name, fills the op-17 spawn record (a detached window of its own paid from the budget, ' +
      'no fuel cap) and a 16-byte grant ' +
      'record, and spawns child A with `{"stdout" → its stdout}` and child B with an empty list. Each ' +
      'child `self.resolve`s `"stdout"`: A finds a re-grant of the parent\'s stream and prints through ' +
      'it; B finds nothing and returns 0. Result 10 (= A·10 + B), stdout "granted" once. Edit the grant ' +
      'count (`vn1`/`vn0`) to explore; runs on the bytecode engine with in-process confined children.',
    src: `; Two children, two powerboxes — attenuation is the grant list (#1509).
memory 20
data 16384 "instantiator"
data 16400 "stdout"
data 16408 "granted\\n"
data 16424 "budget"
data 16432 "child"
export 0 func "_start" 0    ; the powerbox entry shape: both reference hosts grant the named powerbox
export 1 func "_child" 1    ; where a child starts: the host grants this program's child image as "child"

; parent: spawn the child (func 1, through the child image) twice — A with {"stdout"}, B with nothing —
; return A*10 + B
func () -> (i64) {
block 0 () {
  vnp = i64.const 16384
  vnl = i64.const 12
  vinst = self.resolve vnp vnl          ; this domain's Instantiator, by name
  vop = i64.const 16400
  vol = i64.const 6
  vout = self.resolve vop vol           ; this domain's stdout, by name
  vbp = i64.const 16424
  vbud = self.resolve vbp vol           ; the Budget each child's window is paid from
  vcp = i64.const 16432
  vcl = i64.const 5
  vchild = self.resolve vcp vcl         ; this program's child image
  ; the grant record at 17536: {name_off: "stdout", name_len: 6, handle: stdout, flags: 0}
  vg0 = i64.const 17536
  vopn = i32.const 16400
  i32.store vg0 vopn
  vg1 = i64.const 17540
  vln = i32.const 6
  i32.store vg1 vln
  vg2 = i64.const 17544
  i32.store vg2 vout
  ; the op-17 spawn record at 17408 (temen_ir::SpawnRec, 64 bytes): size_log2 20 (the declared
  ; window) | pager none, the child image | budget, grants_ptr, grants_n, region -1 (none).
  ; Everything else — args, child_off — stays zero.
  vr0 = i64.const 17408
  vf0 = i64.const -4294967276           ; size_log2 20, pager u32::MAX
  i64.store vr0 vf0
  vr1 = i64.const 17416
  i32.store vr1 vchild                  ; module: the child image
  vr1b = i64.const 17420
  i32.store vr1b vbud                   ; budget
  vr2 = i64.const 17424
  i64.store vr2 vg0                     ; grants_ptr
  vr6 = i64.const 17456
  vnone = i32.const -1
  i32.store vr6 vnone                   ; region -1 (none)
  ; child A: one grant
  vr3 = i64.const 17432
  vn1 = i64.const 1
  i64.store vr3 vn1
  vha = call.cap 6 0 (i64) -> (i32) vinst (vr0)
  vra_st, vra = call.cap 6 1 (i32) -> (i64, i64) vinst (vha)
  ; child B: no grants — A's window went back to the budget when A ended, so B fits
  vn0 = i64.const 0
  i64.store vr3 vn0
  vhb = call.cap 6 0 (i64) -> (i32) vinst (vr0)
  vrb_st, vrb = call.cap 6 1 (i32) -> (i64, i64) vinst (vhb)
  vten = i64.const 10
  vm = i64.mul vra vten
  vsum = i64.add vm vrb
  return vsum
  }
}

; child (_child): its own window starts with this module's data segments, so the strings are already
; there; it resolves "stdout" — a re-grant if the parent listed it — and prints through it, else returns 0
func (i64) -> (i64) {
block 0 (v0: i64) {
  vop = i64.const 16400
  vol = i64.const 6
  vh = self.resolve vop vol
  vz = i32.const 0
  vmiss = i32.lt_s vh vz
  br_if vmiss 1() 2(vh)
}
block 1 () {
  vzero = i64.const 0
  return vzero
}
block 2 (vh2: i32) {
  vtx2 = i64.const 16408
  vlen = i64.const 8
  vw = call.cap 0 1 (i64, i64) -> (i64) vh2 (vtx2, vlen)
  vone = i64.const 1
  return vone
  }
}
`,
  },

  detached: {
    mode: 'onramp',
    debug: true, // steppable: the debug scheduler services the spawn (#1528), under the on-ramp powerbox
    bp: 42, // a breakpoint just past the join, where `vj` holds what the detached child returned
    desc: '§5 detached child + a **pre-mapped SharedRegion**: the parent mints a ' +
      '64 KiB region, maps it at 65536 in its own window and stores 41 there, then spawns **a copy of itself** ' +
      '(its child image, which starts at its `_child` export) as a DETACHED child — a fresh 128 KiB window ' +
      'of its own, nothing of the parent addressable — with ' +
      'the region pre-mapped at 65536 of the child’s window before it starts. The spawn is an op-17 ' +
      '**spawn record** the parent lays in its own window: the child’s module, its window size, the ' +
      '`Budget` that pays for it, the region and where it maps; no pager, grants or args. The child needs no ' +
      'handle, no `map`, no page-size query: it reads 41 at 65536, stores 82 at 65544, returns 42. After ' +
      '`join` the parent reads 82 back through its own mapping and returns 1000 × 42 + 82 = **42082**. ' +
      'The parent finds its `instantiator`, `addrspace`, `budget` (the detached-window allowance) and ' +
      '`child` (its child image) by name through `self.resolve` — the on-ramp powerbox, one thread, ' +
      'the bulk data plane between a parent and a child whose memory it cannot otherwise address.',
    src: `memory 17
data 20480 "instantiator"
data 20496 "addrspace"
data 20512 "budget"
data 20528 "child"
export 0 func "_start" 0
export 1 func "_child" 1
func () -> (i64) {
block 0 () {
  vp0 = i64.const 20480
  vl0 = i64.const 12
  vinst = self.resolve vp0 vl0
  vp1 = i64.const 20496
  vl1 = i64.const 9
  vas = self.resolve vp1 vl1
  vp2 = i64.const 20512
  vl2 = i64.const 6
  vbud = self.resolve vp2 vl2
  vp3 = i64.const 20528
  vl3 = i64.const 5
  vchild = self.resolve vp3 vl3
  vlen = i64.const 65536
  vrh64 = call.cap 3 4 (i64) -> (i64) vas (vlen)
  vrh = i32.wrap_i64 vrh64
  vwo = i64.const 65536
  vro = i64.const 0
  vprot = i32.const 3
  vm0 = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vrh (vwo, vro, vlen, vprot)
  vin = i64.const 41
  i64.store vwo vin
  ; the spawn record (op 17), 64 bytes at 20544; a field left 0 is none
  vrec = i64.const 20544
  vlog = i32.const 17
  i32.store vrec vlog ; @0 a 128 KiB window
  vnone = i32.const -1
  i32.store vrec vnone offset=4 ; @4 no pager
  i32.store vrec vchild offset=8 ; @8 the module: this program's child image
  i32.store vrec vbud offset=12 ; @12 the Budget its window spends
  i32.store vrec vrh offset=48 ; @48 the region, pre-mapped ...
  i64.store vrec vwo offset=56 ; @56 ... at 65536 of the child's window
  vc = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vj_st, vj = call.cap 6 1 (i32) -> (i64, i64) vinst (vc)
  vk = i64.const 1000
  vm = i64.mul vj vk
  vob = i64.const 65544
  vo = i64.load vob
  vr = i64.add vm vo
  return vr
  }
}
func (i64) -> (i64) {
block 0 (v0: i64) {
  va = i64.const 65536
  vin = i64.load va
  vtwo = i64.const 2
  vout = i64.mul vin vtwo
  vb = i64.const 65544
  i64.store vb vout
  vone = i64.const 1
  vr = i64.add vin vone
  return vr
  }
}
`,
  },

  'Debugger (Temen — breakpoints, step, variables)': {
    debug: true,
    bp: 7, // a breakpoint pre-placed on line 8 (0-based 7), the loop body
    mode: 'plain',
    desc: 'The §DEBUGGING Debug Adapter Protocol debugger, running on the bytecode engine right here ' +
      'in the sandbox — no `debug` section needed. The engine auto-derives a line table and names the ' +
      'SSA values straight from the Temen text, so any program you write here is debuggable. Click the ' +
      'gutter to set/clear breakpoints (one is pre-placed on line 8), then press Debug: it stops at the ' +
      'line, highlights it, and shows the in-scope values (i / acc) in the Variables pane. Step and ' +
      'Continue walk the loop — watch acc accumulate. Run executes it normally (→ 15). Same DAP server ' +
      'VS Code speaks, driven over the wasm FFI.',
    src: `; Sum i = n..1 into acc. Click the gutter to set a breakpoint, then press Debug.
func () -> (i64) {
block 0 () {
  n = i64.const 5
  acc0 = i64.const 0
  br 1(n, acc0)
}
block 1 (i: i64, acc: i64) {
  sum = i64.add acc i
  one = i64.const 1
  next = i64.sub i one
  done = i64.eqz next
  br_if done 2(sum) 1(next, sum)
}
block 2 (r: i64) {
  return r
  }
}
`,
  },

  'Debugger (Temen — watchpoints / data breakpoints)': {
    debug: true,
    bp: 11, // a breakpoint pre-placed on line 12 (0-based 11), the loop body, so a session pauses to arm
    mode: 'plain',
    desc: 'The same DAP debugger, showing data breakpoints (watchpoints) on the bytecode engine. ' +
      'A counter lives at a fixed window address, named `count` by the `debug` section. Press Debug: it ' +
      'stops at the pre-placed breakpoint (line 12) with `count` in the Variables pane. Click the ● next ' +
      'to `count` to break when it changes, then Continue — the debugger stops the instant the loop-body ' +
      'store writes it (stop reason “data breakpoint”), before the write lands. Continue again to watch ' +
      'it climb 0 → 1 → 2. A promoted SSA value has no address, so its ● is greyed — honestly ' +
      'unwatchable. This is DEBUGGING.md slice 5 (the engine-side watchpoints) reaching the playground.',
    src: `; A counter lives at a fixed window address. Set a watch on \`count\` in the
; Variables pane (click its ● toggle), then Continue: the debugger stops the
; instant a store changes it — stop reason "data breakpoint".
memory 16
func () -> (i64) {
block 0 () {
  a0 = i64.const 16384
  z = i64.const 0
  i64.store a0 z
  br 1(z)
}
block 1 (i: i64) {
  a1 = i64.const 16384
  one = i64.const 1
  n = i64.add i one
  i64.store a1 n
  limit = i64.const 3
  done = i64.ge_s n limit
  br_if done 2(n) 1(n)
}
block 2 (r: i64) {
  a2 = i64.const 16384
  out = i64.load a2
  return out
  }
}

debug.file 0 "counter.temt"
debug.fname 0 "count_up"
debug.loc 0 0 0 0 7 3
debug.loc 0 0 1 0 8 3
debug.loc 0 0 2 0 9 3
debug.loc 0 1 0 0 12 3
debug.loc 0 1 1 0 13 3
debug.loc 0 1 2 0 14 3
debug.loc 0 1 3 0 15 3
debug.loc 0 1 4 0 16 3
debug.loc 0 1 5 0 17 3
debug.loc 0 2 0 0 20 3
debug.loc 0 2 1 0 21 3
debug.type 0 base "long" signed 8
debug.var 0 "count" fixed 16384 "long" 0
`,
  },

  'Debugger (Temen — threads)': {
    debug: true,
    bp: 19, // a breakpoint pre-placed on line 20 (0-based 19), the worker's atomic increment
    mode: 'plain',
    desc: 'The DAP debugger going multithreaded, on the bytecode engine. The root spawns two worker ' +
      'vCPUs that each atomically bump a shared counter, then joins them. A breakpoint is pre-placed in ' +
      'the worker (line 20): press Debug and it stops in the first worker. The Variables pane grows a ' +
      'thread selector — one chip per live vCPU (the one that hit the stop is marked ●). Click another ' +
      'thread to inspect its stack without resuming; Step/Continue always drive the stopped thread. ' +
      'Continue again to catch the second worker, then finish (→ 2). Because the schedule is ' +
      'deterministic, ◀◀ Reverse walks *backward* to the previous worker breakpoint (replay to an ' +
      'earlier global turn), and a data breakpoint fires in whichever thread touches the range. A ' +
      'cooperative debug scheduler runs the whole interleaving right here in the sandbox — DEBUGGING.md ' +
      'Milestone B on the bytecode engine.',
    src: `; The root spawns two worker vCPUs; each atomically bumps a shared counter,
; then the root joins them and returns the total (→ 2). A breakpoint is pre-
; placed in the worker — press Debug, then use the thread selector that appears.
memory 16
func () -> (i64) {
block 0 () {
  sp = i64.const 0
  one = i64.const 1
  h0 = thread.spawn 1 sp one
  h1 = thread.spawn 1 sp one
  j0_st, j0 = thread.join h0
  j1_st, j1 = thread.join h1
  addr = i64.const 16384
  total = i64.atomic.load addr
  return total
  }
}
func (i64, i64) -> (i64) {
block 0 (sp: i64, inc: i64) {
  addr = i64.const 16384
  old = i64.atomic.rmw.add addr inc
  z = i64.const 0
  return z
  }
}
`,
  },

  'Debugger (Temen — wait / notify)': {
    debug: true,
    bp: 27, // a breakpoint pre-placed on line 28 (0-based 27), the worker's read *after* the futex wait
    mode: 'plain',
    desc: 'A futex handoff, debugged on the multithreaded bytecode engine. The root (producer) stores a ' +
      'value into mem[8], sets a flag and atomic.notify’s mem[0], then joins; the worker (consumer) ' +
      'atomic.wait’s on mem[0] until woken, then reads mem[8] (→ 987654). A breakpoint is pre-placed on ' +
      'the worker’s read (line 28) — press Debug: the worker parks on the wait, the root’s notify wakes ' +
      'it, and the debugger stops at the read. The thread selector shows both vCPUs; the debug scheduler ' +
      'drives the whole wait/notify handoff deterministically right here in the sandbox.',
    src: `; A futex handoff. The root stores 987654 to mem[8], flags + notifies mem[0],
; and joins. The worker waits on mem[0], then reads mem[8]. A breakpoint sits
; on the worker's read (line 28) — it fires once the root's notify wakes it.
memory 16
func () -> (i64) {
block 0 () {
  a8 = i64.const 16392
  val = i64.const 987654
  i64.atomic.store a8 val
  sp = i64.const 0
  h = thread.spawn 1 sp sp
  a0 = i64.const 16384
  one = i32.const 1
  i32.atomic.store a0 one
  a0n = i64.const 16384
  n1 = i32.const 1
  woke = atomic.notify a0n n1
  r_st, r = thread.join h
  return r
  }
}
func (i64, i64) -> (i64) {
block 0 (sp: i64, arg: i64) {
  a0 = i64.const 16384
  exp = i32.const 0
  tmo = i64.const 1000000000
  st = i32.atomic.wait a0 exp tmo
  a8 = i64.const 16392
  got = i64.atomic.load a8
  return got
  }
}
`,
  },

  'Debugger (Temen — fibers / generators)': {
    debug: true,
    bp: 18, // a breakpoint pre-placed on line 19 (0-based 18), inside the fiber body
    mode: 'plain',
    desc: 'Debugging §12 fibers (cooperative coroutines / generators) on the bytecode engine. The root ' +
      'cont.new’s a fiber, then cont.resume’s it twice: the fiber runs, suspends a value back, and on ' +
      'the second resume finishes — the root sums the two (→ 36). A breakpoint sits inside the fiber ' +
      '(line 19): press Debug and the debugger follows cont.resume *into* the fiber and stops there, its ' +
      'own frame live. Step walks the fiber; Continue runs the suspend/resume handoff. ◀◀ Reverse ' +
      'replays across the switches too. The debugger tracks the active continuation as it switches ' +
      'between the root and the fiber, right here in the sandbox.',
    src: `; A generator fiber. The root creates it (cont.new) and resumes it twice; the
; fiber suspends 11 back, then on the next resume returns 25 — the root sums
; them (→ 36). The breakpoint on line 19 fires once cont.resume enters the fiber.
func () -> (i64) {
block 0 () {
  mk = ref.func 1
  z = i64.const 0
  gen = cont.new mk z
  a = i64.const 10
  s0, v0 = cont.resume gen a
  b = i64.const 20
  s1, v1 = cont.resume gen b
  sum = i64.add v0 v1
  return sum
  }
}
func (i64, i64) -> (i64) {
block 0 (sp: i64, arg: i64) {
  one = i64.const 1
  bumped = i64.add arg one
  got = suspend bumped
  five = i64.const 5
  out = i64.add got five
  return out
  }
}
`,
  },

  'Debugger (Temen — fibers + threads)': {
    debug: true,
    bp: 36, // a breakpoint pre-placed on line 37 (0-based 36), inside the fiber body
    mode: 'plain',
    desc: 'Fibers composed with threads on the scheduled bytecode engine. Two worker threads each run a ' +
      '§12 generator fiber: the worker cont.new’s the fiber, cont.resume’s it twice (it suspends 11, then ' +
      'returns 25), and atomically adds the 25 into mem[0] — two workers → 50. A breakpoint sits inside ' +
      'the fiber body (line 37): press Debug and a *worker* vCPU (not the root) stops there, its own ' +
      'fiber frame live. The thread selector switches between the workers; Continue lets the other ' +
      'worker’s fiber hit it too, then the run finishes. ◀◀ Reverse replays the whole schedule — ' +
      'fibers-on-threads included — deterministically. Fibers and threads, composed under one debugger.',
    src: `; Two worker threads, each running a generator fiber. Each worker cont.new’s a
; fiber, resumes it twice (it suspends 11, then returns 25), and atomically adds
; the returned 25 into mem[0]. Two workers → 50. The breakpoint on line 37 fires
; once a worker’s cont.resume enters the fiber — a *worker* vCPU, not the root.
memory 16
func () -> (i64) {
block 0 () {
  sp = i64.const 0
  a = i64.const 0
  w0 = thread.spawn 1 sp a
  w1 = thread.spawn 1 sp a
  j0_st, j0 = thread.join w0
  j1_st, j1 = thread.join w1
  addr = i64.const 16384
  total = i64.atomic.load addr
  return total
  }
}
func (i64, i64) -> (i64) {
block 0 (sp: i64, arg: i64) {
  mk = ref.func 2
  z = i64.const 0
  gen = cont.new mk z
  a = i64.const 10
  s0, v0 = cont.resume gen a
  b = i64.const 20
  s1, v1 = cont.resume gen b
  addr = i64.const 16384
  rmw = i64.atomic.rmw.add addr v1
  zero = i64.const 0
  return zero
  }
}
func (i64, i64) -> (i64) {
block 0 (sp2: i64, arg2: i64) {
  one = i64.const 1
  bumped = i64.add arg2 one
  got = suspend bumped
  five = i64.const 5
  out = i64.add got five
  return out
  }
}
`,
  },

  // ---- on-ramp modules: real C/C++ guests, compiled through clang → temen-llvm and run as a
  //      pre-built .temen via `temen_run_onramp` (no in-browser parse). Built by
  //      `build-onramp-assets.mjs` at `--host-page 65536` (the wasm page). ------------------------
  'Forth (a JIT-compiling Forth written in Temen IR)': {
    kind: 'module',
    // #1233: the kernel's outer interpreter tiers up onto emitted wasm and defines/dispatches its
    // words from there (browser-forth-coop-test). Thread words (`spawn`/`join`) reached from that
    // emitted frame decline the run to the interpreter (logged) — the card's default program uses
    // them; delete those lines to watch it run on the wasm-JIT tier.
    jit: true,
    editable: true,
    lang: 'forth',
    url: './assets/forth.temen',
    mode: 'io',
    desc: 'crates/temen-run/demos/forth/forth.temt — a sectorforth-class Forth whose **kernel is ' +
      'hand-written Temen text IR** (no C, no runtime) and whose every colon definition is compiled ' +
      'to a verified Temen IR unit through the guest-driven **Jit** capability (DESIGN.md §22), ' +
      'inside the sandbox, in your browser. The data stack is SSA, not memory: a word’s declared ' +
      'stack effect `( a b -- c )` *is* its function signature, `dup`/`swap`/`over` cost nothing, and ' +
      '`if`/`begin` are IR blocks whose params carry the live stack. Fibers are words over ' +
      '`cont.new`/`cont.resume`/`suspend` (`task`/`resume`/`yield`), threads over `thread.spawn` ' +
      '(`spawn`/`join`), atomics are one-op templates. Each line you type is itself compiled as an ' +
      'anonymous unit, installed, called, and uninstalled. Edit the Forth on the left and click Run: ' +
      'it is fed to the kernel as stdin and the output appears below. Tick **wasm-JIT** and the ' +
      'kernel’s outer loop itself runs on emitted wasm, defining and dispatching the words from ' +
      'there; a program using the thread words (`spawn`/`join`) declines back to the interpreter ' +
      '(logged). Issue #1214, #1233.',
    src: `\ Forth on Temen: every word below is JIT-compiled to a verified IR unit.
: sq ( n -- n ) dup * ;
: fact ( n -- n ) dup 1 > if dup 1- recurse * else drop 1 then ;
5 sq . 10 fact . cr

\ loops: begin/until, begin/while/repeat
: countdown ( n -- ) begin dup . 1- dup 0= until drop cr ;
5 countdown
: sum-to ( n -- s ) 0 swap begin dup 0 > while tuck + swap 1- repeat drop ;
100 sum-to . cr

\ counted loops: do/loop, i is the index; the accumulator stays on the data stack
: sumsq ( n -- s ) 0 swap 0 do i i * + loop ;
5 sumsq . cr

\ memory: variables, strings, the heap
variable x   42 x !   x @ 1+ x !   x @ . cr
." hello, forth" cr

\ fibers: a generator word is a task; resume it from any later line
: counter ( x -- y ) begin 1+ dup yield drop again ;
' counter task
dup 0 resume . . cr
dup 10 resume . . cr
drop

\ threads: run a word on another vCPU, join its result; atomics on a shared cell
: work ( x -- y ) 1000 * ;
' work 7 spawn join . cr
variable hits
: bump ( n -- y ) begin dup 0 > while 1 hits atomic+! drop 1- repeat ;
' bump 100 spawn ' bump 100 spawn join swap join + . hits @ . cr

\ capstone: a whole program — the sieve of Eratosthenes counts primes below N
variable arr   variable lim
: primes ( n -- c )
  lim !  here arr !  lim @ allot  0
  lim @ 2 do
    arr @ i + c@ 0= if
      1+  i dup * lim @ < if
        lim @ i dup * do  1 arr @ i + c!  j +loop
      then
    then
  loop ;
10 primes . 100 primes . 1000 primes . cr
`,
  },
  'hello (C → Temen)': {
    kind: 'module',
    jit: true, // _start is wasm-JIT-emittable (proven byte-identical by browser-jit-module-test)
    url: './assets/hello_c.temen',
    mode: 'io',
    desc: 'crates/temen-run/demos/hello.c — a C program compiled with stock clang, translated by the ' +
      'LLVM on-ramp, and run through the powerbox: it write(1, …)s a greeting and exits. The output ' +
      'below is the guest’s real stdout. Toggle "wasm-JIT" to run the whole program (_start) on ' +
      'emitted wasm instead of the interpreter — "Prove interp ≡ JIT" checks the stdout matches.',
  },
  'gradient (C → framebuffer)': {
    kind: 'module',
    url: './assets/gradient.temen',
    mode: 'io',
    desc: 'crates/temen-run/demos/display/gradient.c — a C guest renders a 128×128 RGBA image and ' +
      'presents one frame through the `display` capability (resolved by name, like Lua’s io / ' +
      'SQLite’s VFS). The host reads the frame out of guest memory and blits it to the canvas on the ' +
      'right. This is the framebuffer output path the graphical demos (Doom) ride.',
  },
  'bounce (interactive — arrow keys)': {
    kind: 'session',
    jit: true, // tick() is wasm-JIT-emittable (proven byte-identical by browser-jit-reactor-test)
    url: './assets/bounce.temen',
    jit: true, // tick() emits after cap-call outlining — toggle "wasm-JIT" to run it near-natively
    mode: 'io',
    desc: 'crates/temen-run/demos/display/bounce.c — a C guest whose exported tick() runs one frame. ' +
      'Click Run, then steer the box with the arrow keys: the page calls tick() once per animation ' +
      'frame (the reactor run model), feeding key events in through the `keyboard` capability and ' +
      'blitting the frame it presents through `display`. State persists between frames. This is the ' +
      'interactive per-frame loop + input path Doom rides. Toggle "wasm-JIT" to run the whole tick() ' +
      'on emitted wasm instead of the interpreter. Click Stop to end the loop.',
  },
  'life (Conway — heap persistence)': {
    kind: 'session',
    jit: true, // tick() is wasm-JIT-emittable (proven byte-identical by browser-jit-reactor-test)
    url: './assets/life.temen',
    jit: true, // tick() emits after cap-call outlining — toggle "wasm-JIT" to run it near-natively
    mode: 'io',
    desc: 'crates/temen-run/demos/display/life.c — Conway’s Game of Life. Its cell grid lives in the ' +
      'malloc heap (which the on-ramp grows above the mapped window — exactly where Doom’s allocator ' +
      'will sit). Each tick computes the next generation from the current one, so the glider only ' +
      'advances if the reactor persists the guest’s whole memory (heap included) between frames. ' +
      'Click Run to watch it evolve; Stop to end. Toggle "wasm-JIT" to run the whole tick() on ' +
      'emitted wasm instead of the interpreter. This is the heap-persistence proof Doom needs.',
  },
  'Mandelbrot zoom (interactive — arrow keys)': {
    kind: 'session',
    jit: true, // tick() is wasm-JIT-emittable (proven byte-identical by browser-jit-reactor-test)
    url: './assets/mandelzoom.temen',
    jit: true, // f64 tick() emits after cap-call outlining — toggle "wasm-JIT" for a ~24× speedup
    mode: 'io',
    desc: 'crates/temen-run/demos/display/mandelzoom.c — a C guest whose exported tick() computes a ' +
      'full double-precision Mandelbrot for the current view (in the sandbox, on the CPU — no GPU) ' +
      'and presents the RGBA frame through the `display` capability. Click Run: it auto-zooms toward ' +
      'a seahorse valley with a cycling rainbow palette; steer the zoom target with the arrow keys. ' +
      'Every frame is a fresh ~43k-pixel escape-time render; on the wasm interpreter that runs at a ' +
      'few FPS, so toggle "wasm-JIT" to run the whole tick() on emitted wasm — the f64 escape loop ' +
      'then runs near-natively (~24× faster here) and the frame rate jumps (shown live). The compute ' +
      'is all guest code; only the finished frame crosses the capability boundary. Click Stop to end.',
  },
  'GPU: Mandelbrot zoom (WebGPU shader)': {
    kind: 'session',
    url: './assets/gpu_shader.temen',
    mode: 'io',
    webgpu: true,
    desc: 'crates/temen-run/demos/display/gpu_shader.c — a sandboxed C guest builds a render pipeline ' +
      'from a WGSL fragment shader through the `webgpu` capability, then draws and presents a frame each ' +
      'tick. The Mandelbrot escape-time loop runs on the **GPU** (via the browser’s WebGPU / navigator.gpu), ' +
      'so it stays smooth at 640×480 while zooming into a seahorse valley. Per frame only a short command ' +
      'stream crosses the capability boundary — the same protocol temen serves natively over wgpu — and ' +
      'the guest never holds a GPU pointer. ' +
      'Needs a WebGPU-capable browser (Chrome/Edge, recent Firefox). Click Stop to end.',
  },
  'DOOM (1993 — arrow keys, Ctrl fires)': {
    kind: 'session',
    url: './assets/doom.temen',
    file: './assets/doom1.wad', // served to the guest through the `fs` capability as `fileName`
    fileName: 'doom1.wad',
    jit: true, // the whole tick() is wasm-JIT-emittable — the "wasm-JIT" toggle runs it near-natively
    mode: 'io',
    desc: 'Shareware DOOM (via doomgeneric), compiled from id Software’s C through the LLVM on-ramp ' +
      'and run in the sandbox. Click Run: _start reads the IWAD through the `fs` capability and boots ' +
      'Doom’s whole engine, then the page calls the guest’s tick() once per animation frame (the ' +
      'reactor loop), blitting each 320×200 frame it presents through `display`. Arrow keys move, ' +
      'Ctrl fires, Space uses doors/switches, Esc/Enter drive the menus. The zone heap persists in ' +
      'the guest window between frames (slice 3a). Boot takes a few seconds on the wasm interpreter — ' +
      'the renderer is byte-exact to a native build (the §18 differential). Toggle "wasm-JIT" to run ' +
      'the whole tick() on emitted wasm (near-native) instead of the interpreter — it multiplies the ' +
      'frame rate (shown live). Click Stop to end.',
  },
  'Uxn (Varvara — arrow keys, letters cycle the palette)': {
    kind: 'session',
    url: './assets/uxn.temen',
    file: './assets/uxn_demo.rom',
    fileName: 'boot.rom',
    pickFile: 'ROM', // a file picker / drop target: run your own .rom in place of the demo (served as boot.rom)
    mouse: true, // pointer + wheel events over the canvas feed the `mouse` capability (the Varvara Mouse device)
    jit: true, // tick() (the whole Uxn interpreter + compositor) emits — toggle "wasm-JIT" to run it near-natively
    mode: 'io',
    desc: 'crates/temen-run/demos/uxn — the Uxn virtual machine (an 8-bit stack machine, 32 opcodes × ' +
      'three mode bits) with its Varvara devices (System, Console, Screen, Controller, Datetime), written ' +
      'in C from the spec and compiled through the LLVM on-ramp as a reactor guest. Click Run: _start reads ' +
      'the demo ROM (demo.tal, assembled by the in-tree uxnasm) through the `fs` capability and runs its ' +
      'reset vector; then each animation frame the page calls tick(), which drains the `keyboard` ' +
      'capability into the Controller device, fires the Screen vector, and presents the two composed 2-bit ' +
      'layers as RGBA through `display`; pointer events over the canvas feed the Varvara Mouse device through ' +
      'the `mouse` capability. Arrow keys steer the player, or click to put it under the pointer; any letter ' +
      'key or a wheel notch cycles the palette; Space resets the swarm. Pick or drop a `.rom` of your own to ' +
      'run it instead of the demo (it is served to the guest as boot.rom). A frame-hash differential pins the ' +
      'guest byte-exact to a native build of the same C. Click Stop to end.',
  },
  'Uxntal (write & run — assembled in the sandbox)': {
    kind: 'session',
    editable: true,
    lang: 'tal',
    url: './assets/uxn.temen',
    fileName: 'boot.tal', // the editor text is served to the guest under this name; it assembles it at _start
    mouse: true,
    jit: true,
    mode: 'io',
    desc: 'Write Uxntal (the Uxn assembly language) on the left and click Run: the same uxn.temen guest as ' +
      'the Uxn card receives your source as boot.tal through the `fs` capability, assembles it **inside the ' +
      'sandbox** with the in-tree uxnasm (compiled into the guest), and runs the ROM — the Screen vector per ' +
      'frame, the Controller and Mouse devices fed from the keyboard and the canvas. An assembly error ' +
      'appears in the stdout pane with its line. The starter is a paint program: drag with the left button ' +
      'to draw, 1–3 pick a color, Space clears. Console/write output shows up in stdout too.',
    src: `( paint.tal — draw with the mouse. Keys 1-3 pick a color, Space clears. )

|00 @System &vector $2 &expansion $2 &wst $1 &rst $1 &metadata $2 &r $2 &g $2 &b $2 &debug $1 &state $1
|20 @Screen &vector $2 &width $2 &height $2 &auto $1 &pad $1 &x $2 &y $2 &addr $2 &pixel $1 &sprite $1
|80 @Controller &vector $2 &button $1 &key $1
|90 @Mouse &vector $2 &x $2 &y $2 &state $1 &pad $3 &scrollx $2 &scrolly $2

|0000
@color $1

|0100 @on-reset ( -> )
  #0180 .Screen/width DEO2
  #00f0 .Screen/height DEO2
  ( palette: 0 ink-dark, 1 white, 2 orange, 3 sky )
  #1ff3 .System/r DEO2
  #1f5b .System/g DEO2
  #1f3f .System/b DEO2
  #02 .color STZ
  ( draw 3 starter color swatches in the top-left corner so the canvas is visibly live )
  ;brush .Screen/addr DEO2
  #0010 .Screen/y DEO2
  #0010 .Screen/x DEO2 #01 .Screen/sprite DEO
  #001e .Screen/x DEO2 #02 .Screen/sprite DEO
  #002c .Screen/x DEO2 #03 .Screen/sprite DEO
  ;on-mouse .Mouse/vector DEO2
  ;on-key .Controller/vector DEO2
  ( say hello on the console — it shows in the stdout pane )
  ;hello print
BRK

@on-mouse ( -> )
  ( left button held: stamp the brush at the pointer, on the background layer )
  .Mouse/state DEI #01 AND #00 EQU ?{
    .Mouse/x DEI2 #0003 SUB2 .Screen/x DEO2
    .Mouse/y DEI2 #0003 SUB2 .Screen/y DEO2
    ;brush .Screen/addr DEO2
    .color LDZ .Screen/sprite DEO }
BRK

@on-key ( -> )
  .Controller/key DEI
  ( Space: fill the background with color 0 from the origin )
  DUP #20 EQU #00 EQU ?{
    #0000 .Screen/x DEO2
    #0000 .Screen/y DEO2
    #80 .Screen/pixel DEO }
  ( '1'..'3': pick a color )
  #31 SUB DUP #03 LTH #00 EQU ?{ POP BRK }
  INC .color STZ
BRK

@print ( str* -- )
  &loop
    LDAk #18 DEO
    INC2 LDAk ?&loop
  POP2
JMP2r

@hello "Uxntal, 20 "assembled 20 "in 20 "the 20 "sandbox. 0a 00

@brush ( 1bpp, a round dot )
  3c7e ffff ffff 7e3c
`,
  },
  'Lua (5.4.7 — write & run)': {
    kind: 'module',
    warm: true, // issue #805: the two-phase `lua_snapshot` driver (warmup + eval_run) — init the Lua
    // runtime + editor libs once, snapshot, then restore-and-eval per Run. Runs on the snapshot worker
    // (pre-warmed off the main thread), so the first Run is instant like the QuickJS card.
    jit: true, // eval_run is also wasm-JIT-emittable; ticking "wasm-JIT" runs warm+JIT (near-native eval
    // over the restored snapshot), falling back to warm-interp if the eval declines.
    editable: true,
    lang: 'lua',
    url: './assets/lua_snapshot.temen',
    mode: 'io',
    desc: 'Lua 5.4.7 — its core (lexer, parser, GC, bytecode VM) plus the base/string/table/math/' +
      'coroutine/io/os libraries, compiled through the LLVM on-ramp. Edit the Lua on the left and ' +
      'click Run: your code is piped to the guest as stdin, evaluated, and its output appears below. ' +
      'Real Lua, running client-side in the sandbox. By default it uses a warm-runtime snapshot ' +
      '(pre-warmed on a worker at page load): the Lua runtime + libraries are initialized once, then ' +
      'every Run restores that warm image and evaluates only your code (each Run starts clean). Tick ' +
      '"wasm-JIT" to evaluate on emitted wasm over that same warm image (warm+JIT — near-native eval); ' +
      '"Prove interp ≡ JIT" checks the stdout is byte-identical on both tiers.',
    src: `-- Write Lua here, then click Run.
print("Hello from " .. _VERSION)

-- recursion
local function fib(n) return n < 2 and n or fib(n - 1) + fib(n - 2) end
local out = {}
for i = 1, 10 do out[i] = fib(i) end
print("fib(1..10):", table.concat(out, " "))

-- tables + sort
local t = { 5, 3, 8, 1, 9, 2, 7 }
table.sort(t)
print("sorted:", table.concat(t, ", "))

-- string.format + math
print(string.format("pi ~ %.4f, 255 in hex = 0x%X", math.pi, 255))

-- io.write (stdout via the Stream capability — no trailing newline)
io.write("counting: ")
for i = 1, 5 do io.write(i, " ") end
io.write("\\n")

-- coroutines: a lazy generator
local function squares(n)
  return coroutine.wrap(function()
    for i = 1, n do coroutine.yield(i * i) end
  end)
end
local sq = {}
for v in squares(6) do sq[#sq + 1] = v end
print("squares:", table.concat(sq, " "))
`,
  },
  'C compiler (chibicc → Temen — compile & run)': {
    kind: 'chibicc',
    debug: true, // source-level C debugging: tick "debug info (-g)", then Debug (see the debugger below)
    jit: true, // chibicc's _start emits to wasm (333 funcs; cap-call/float helpers bounce cross-tier) —
    //          toggle "wasm-JIT" to run the compile several× faster (byte-identical IR, gated by
    //          coop_tierup_driver.rs's `coop_open_fs_compiles_c_with_chibicc_as_a_root_leaf`)
    editable: true,
    lang: 'c',
    url: './assets/chibicc.temen',
    mode: 'io',
    desc: 'A real C compiler — chibicc, itself compiled through the LLVM on-ramp — running client-side ' +
      'in the sandbox. Edit the C on the left and click Run: the page runs chibicc.temen over your source ' +
      '(seeded on an fs capability at /in.c), which emits Temen IR; the page then temen_parse-es that IR into ' +
      'a module and runs it. Your program’s output (what printf writes) appears in the pane, with the ' +
      'emitted Temen IR below it, and main()’s return value as the result. A libc ships as headers ' +
      '(seeded under /include) — #include <stdio.h>/<string.h>/<stdlib.h>/<ctype.h>/<math.h>/<assert.h>/' +
      '<limits.h>/<stddef.h>/<errno.h> as guest C over the powerbox’s ambient write, including %f/%e/%g float ' +
      'formatting (correctly rounded to the requested precision — not a bignum shortest-round-trip, so a few ' +
      'exact-tie roundings can differ from glibc). Split the editor into a multi-file project with `//// file: name` ' +
      'marker lines — the code above the first marker is /in.c, and it can #include "name" the sibling files ' +
      '(headers or extra .c, unity-build style). A `//// child: name.c` line starts a separate program ' +
      'instead: the page compiles it on its own and grants it to yours as `name`, a module it can spawn as ' +
      'a §14 child (the §14 C cards below do). Compile a program and run it, entirely in the browser, on the Temen.',
    src: `// Write C here, then click Run. printf output shows in the pane on the
// right; the emitted Temen IR appears below it, and main()'s return is the result.
#include <stdio.h>

int main(void) {
  printf("Hello from C — compiled to Temen IR in your browser!\\n\\n");

  // A little numerical integration: estimate pi via the Leibniz series.
  double pi = 0.0;
  for (int k = 0; k < 20000; k++)
    pi += (k % 2 ? -4.0 : 4.0) / (2 * k + 1);

  printf("  pi  ~ %.6f   (%%e: %e)\\n", pi, pi);
  printf("  e   ~ %.10g\\n", 2.718281828459045);
  printf("  1/7 = %.4f,  2^0.5 rounds to %.3g\\n", 1.0 / 7.0, 1.41421356);
  return 0;
}
`,
  },
  '§14 attenuation from C (chibicc + <temen/spawn.h>)': {
    kind: 'chibicc',
    jit: true,
    editable: true,
    lang: 'c',
    url: './assets/chibicc.temen',
    mode: 'io',
    desc: 'The same two-children demo written in **C**, compiled in your browser by chibicc.temen: ' +
      '`<temen/spawn.h>` (the tree\'s `posix_libc/spawn.c`, seeded as a header) turns the op-17 spawn ' +
      'record into one call — `vm_spawn(module, size_log2, grants, n, args, args_len, scratch)` — so ' +
      'per-child attenuation is just **which `vm_grant`s you list**. The child is a program of its own: ' +
      'the `//// child: worker.c` line starts it, and the page compiles it separately, links it to run as a ' +
      'child and grants it to `main` as `worker`. The parent spawns it twice, each into a **window of its ' +
      'own** (paid from the `budget` grant and returned when the child ends): A with `{"stdout"}`, B with ' +
      'none. A resolves the re-granted stream and prints "granted"; B finds nothing. main() prints both ' +
      'results and returns A·10 + B = 10.',
    src: `// Two children, two powerboxes — attenuation is the grant list (#1509).
#include <stdio.h>
#include <temen.h>
#include <temen/spawn.h>

static long scratch[16];     /* the spawn record + one grant record (8-byte aligned) */

int main(void) {
  int out = (int)__vm_resolve("stdout", 6);    /* this program's own stdout handle */
  long worker = __vm_resolve("worker", 6);     /* worker.c below, granted by the page */
  /* size 0: each child's window is its module's declared memory, paid from the "budget" grant. */
  vm_grant g[1];
  g[0].name = "stdout";
  g[0].handle = out;
  long st;                                              /* how a child ended: 0 = it returned */
  long a = vm_spawn(worker, 0, g, 1, 0, 0, scratch);    /* A: stdout re-granted */
  long ra = vm_join(a, &st);
  long b = vm_spawn(worker, 0, g, 0, 0, 0, scratch);    /* B: empty grant list */
  long rb = vm_join(b, &st);
  printf("child A (granted stdout) returned %ld\\n", ra);
  printf("child B (no grants)      returned %ld\\n", rb);
  return (int)(ra * 10 + rb);
}

//// child: worker.c
// The child: a program of its own, in a window of its own (its own data image, none of the parent's
// memory). Its powerbox is what the parent listed: it resolves "stdout", a re-grant or nothing.
#include <temen.h>

long __vm_write(int h, void *buf, long len);

int main(void) {
  long h = __vm_resolve("stdout", 6);
  if (h < 0) return 0;
  __vm_write((int)h, "granted\\n", 8);    /* through the re-grant */
  return 1;
}
`,
  },

  'detached child over a pre-mapped region (chibicc → Temen)': {
    kind: 'chibicc',
    jit: false, // the parent spawns + joins a §5 detached child: interpreter-serviced, no wasm-JIT tier
    editable: true,
    lang: 'c',
    url: './assets/chibicc.temen',
    mode: 'io',
    desc: 'The **IR card above, in C**: `main` mints a SharedRegion, maps it into its own window, fills it ' +
      'with 1…8, and spawns `square.c` — a program of its own, below the `//// child:` line, which the page ' +
      'compiles separately and grants as `square` — as a **detached** child (`Instantiator` op 17, a ' +
      '`struct vm_spawn_rec` from `<temen.h>`) with the region **pre-mapped** into the child’s fresh window. The child squares the ' +
      'numbers in place through plain pointer access — it holds no handle and calls no capability — and ' +
      'after `join` the parent prints the results it reads back through its own mapping. Everything the ' +
      'parent needs comes by name from the powerbox (`__vm_resolve`: `instantiator`, `budget`, `square`) ' +
      'plus the `<temen.h>` builtins — the region ops, `__vm_budget_read`, and the spawn/join themselves, ' +
      'each a static `call.cap` on the handle it names. Compiled by chibicc in your browser, linked against ' +
      'the prebuilt libc, run on the bytecode engine.',
    src: `// A detached child that shares memory with its parent: a pre-mapped SharedRegion.
//
// The parent mints a SharedRegion, maps it into its own window, fills it with numbers, and spawns
// square.c (below, a program of its own) as a DETACHED child: a fresh window of its own, with nothing
// of the parent's memory addressable — except the region, which the runtime pre-maps into the child's
// window at CHILD_OFF before it starts. The child squares the numbers in place; after join the parent
// reads the results back through its own mapping. No copying, nothing for the child to resolve or map:
// the shared pages are just memory at a fixed offset.
#include <stdio.h>
#include <temen.h>

#define N 8
#define REGION_LEN 65536  // one 64 KiB region (the map granule)
#define CHILD_OFF 1048576 // where square.c sees it: 1 MiB into its window, clear of its data and stack

int main(void) {
  int inst = (int)__vm_resolve("instantiator", 12); // spawn authority
  int budget = (int)__vm_resolve("budget", 6);       // the detached-window allowance
  int square = (int)__vm_resolve("square", 6);       // square.c, granted by the page
  // The allowance is one window's worth of detached memory: this program's own size.
  long win = __vm_budget_read(budget, 1); // field 1 = memory, in bytes
  int region = (int)__vm_region_create(REGION_LEN);
  long *p = (long *)(win - REGION_LEN); // the parent's view: its top 64 KiB, above all its data
  __vm_region_map(region, (long)p, 0, REGION_LEN, 3);
  for (int i = 0; i < N; i++) p[i] = i + 1;
  // The spawn record: square.c, run from its own start in its declared window (size 0), paid from
  // budget, with the region at CHILD_OFF. Every field VM_SPAWN_REC_INIT leaves is none.
  struct vm_spawn_rec rec = VM_SPAWN_REC_INIT;
  rec.module = square;
  rec.budget = budget;
  rec.region = region;
  rec.child_off = CHILD_OFF;
  long h = __vm_instantiate_rec(inst, (long)&rec);
  if (h < 0) {
    printf("spawn refused: %ld\\n", h);
    return 1;
  }
  long st; // how the child ended: 0 if it returned, else its trap's code
  long r = __vm_instantiate_join(inst, h, &st);
  if (st != 0) {
    printf("child trapped: %ld\\n", st);
    return 1;
  }
  printf("child returned %ld; the region now holds:", r);
  for (int i = 0; i < N; i++) printf(" %ld", p[i]);
  printf("\\n");
  return 0;
}

//// child: square.c
// The child: squares the numbers its parent left in the region, which the runtime mapped at CHILD_OFF
// before it started. It holds no handle and calls no capability: the shared pages are just memory.
#define N 8
#define CHILD_OFF 1048576

int main(void) {
  long *p = (long *)CHILD_OFF;
  for (int i = 0; i < N; i++) p[i] = p[i] * p[i];
  return N;
}
`,
  },
  'C source-level debugging (chibicc → Temen — breakpoints on C lines)': {
    kind: 'chibicc',
    debug: true,
    gOn: true, // debug info starts ON: this card is ready to Debug (the compiler emits chibicc's -g waist)
    bp: 8, // pre-place a breakpoint on the `acc += i;` line (0-based editor line 8)
    jit: false,
    editable: true,
    lang: 'c',
    url: './assets/chibicc.temen',
    mode: 'io',
    desc: 'Debug a **C program at source level**, entirely in the browser. chibicc compiles this C with ' +
      '`-g` (the DEBUGGING.md §6 debug-info waist — source lines + variable names), and the DAP debugger ' +
      'runs the emitted IR on the bytecode engine: set a breakpoint in the gutter on a C line, press ' +
      'Debug, and it stops on that C line with the C locals (i, acc) named in the Variables pane. This ' +
      'program **`printf`s** — the debugger runs it under the on-ramp **I/O powerbox**, so its output ' +
      'streams into the stdout pane as you step, and **reverse debugging rewinds the output** (the ' +
      'capability-input tape replays faithfully). Step / Continue / Step Back / Reverse all work; a ' +
      'breakpoint is pre-placed on the `acc += i;` line. Untick "debug info (-g)" to compile clean, ' +
      'faster IR (and disable the debugger).',
    src: `// Debug a C program with printf — the debugger runs it under the I/O powerbox,
// so its output streams into the pane and reverse rewinds it. A breakpoint is
// pre-placed on "acc += i;": press Debug, step, watch i/acc, then Continue.
#include <stdio.h>

int main(void) {
  int acc = 0;
  for (int i = 3; i > 0; i--) {
    acc += i;
    printf("i=%d, acc=%d\\n", i, acc);
  }
  printf("sum = %d\\n", acc);
  return 0;
}
`,
  },
  'chibicc compiles its own source (self-host → Temen)': {
    kind: 'selfhost',
    jit: true, // chibicc's _start emits to wasm; every cc1 TU (giants included) compiles in a few hundred ms
    editable: false,
    url: './assets/chibicc.temen',
    image: './assets/chibicc_selfhost.img',
    // The tractable cc1 TUs (SELFHOST_C.md); the giants (preprocess/parse/codegen_ir) are added next.
    tus: ['strings.c', 'hashmap.c', 'unicode.c', 'type.c', 'tokenize.c'],
    mode: 'io',
    desc: 'The self-host capstone (SELFHOST_C.md): **chibicc compiles its own source, in your browser.** ' +
      'Pick one of chibicc’s own cc1 translation units — its tokenizer, parser, type system — and click ' +
      'Run: chibicc.temen (itself a C compiler, compiled to Temen IR through the LLVM on-ramp) compiles that ' +
      'file in `--emit-object` mode into a linkable TEMEN-IR object, reading the ~96-file glibc header ' +
      'closure `chibicc.h` pulls from an in-memory filesystem seeded into the sandbox — no server, no ' +
      '/usr/include, all client-side. The emitted object is **byte-identical to a native chibicc build** ' +
      '(gated in CI). On the wasm-JIT even the 3400-line giants compile in a few hundred milliseconds; ' +
      '“Prove interp ≡ JIT” recompiles on both engines and checks the objects match to the byte.',
  },
  'nim: compile & run a Nim program (nimony, in your browser)': {
    kind: 'nimc',
    parallel: true, // #2376: run process tree + Nim threads across Web Workers (Executor 2)
    editable: true,
    lang: 'nim',
    mode: 'io',
    // nimony's own toolchain, each tool built by nimony with no C compiler (`scripts/nim-toolchain.sh`),
    // with nimony's library and that library prebuilt: one gzipped registry blob (temen-run's
    // `nim_card_bundle`).
    url: './assets/nimony.blob.gz',
    // The dropdown (`nim-programs.js`): picking one loads it into the editor (#2374).
    programs: NIM_PROGRAMS,
    desc: "**Compile a whole Nim program in your browser, with nimony's own driver** (#958, #763). Pick " +
      "a program, or write your own, and click Run: `nimony t -r --novalidate --isMain prog.nim` builds it the way it " +
      "does on a host, then runs it. nimony plans the build and nifmake runs every step through " +
      "`/bin/sh`: `nifler2` parses each module, `nimsem` checks it (and builds and runs a program of its " +
      "own for a macro, or for anything evaluated at compile time), `shoggoth` lowers it, and `temen-link` " +
      "links the whole program into one Temen module. Every tool is a verified Temen module that " +
      "**nimony built from its own source, with no C compiler**; they fork, exec and wait on each other " +
      "in one sandboxed process tree over an in-memory filesystem. The tree runs on the interpreter, " +
      "while the processes that only compute (the parser, the lowering, and your program unless it " +
      "starts threads) run on emitted wasm, suspended by JSPI where one waits on a pipe. Your program " +
      "can start threads and processes of its own: all of them run on this card's one Worker, taking " +
      "turns. Most of the standard library comes prebuilt (`strutils`, `tables`, `json`, `macros`, " +
      "`osproc`, `rawthreads`, …), so a build compiles only your own modules. The output below is your " +
      "program's real stdout. (The toolchain ships as one gzipped asset and inflates in-browser.)",
  },
  'temen-leng: translate real nimony Leng → Temen IR (self-host)': {
    kind: 'module',
    jit: true, // #1011: `compile_jit(Batch)` is WasmDriven with ~281/282 funcs emitted — the whole
    // translator runs as emitted wasm (the old "folds to the tree-walker" note conflated this with the
    // *native* Cranelift JIT's 64 MiB window cap, which the wasm-JIT doesn't have). Defaults to the
    // wasm-JIT tier; a decline/trap falls back to the interpreter, and "Prove interp ≡ JIT" checks parity.
    editable: true,
    lang: 'temen',
    url: './assets/temen-leng.temen',
    mode: 'io',
    desc: "The **leng self-host capstone** (NIM.md §3e): temen-leng — the Leng→TEMEN-IR translator, itself compiled to a verified Temen module through the LLVM on-ramp — **running client-side in the sandbox**. The editor holds a **real hexer Leng file** (verbatim `hexer c` output from Nim's `system/stringimpl` — string types, `=wasMoved`, ARC). Click Run: the page pipes it to `temen-leng.temen` on stdin, the translator parses the NIF and emits **Temen IR text** on stdout (shown below), and the run's exit code is the result (0 = ok, 2 = an unsupported/malformed Leng construct). The emitted IR is **byte-identical to running temen-leng natively** (gated in CI by `leng_selfhost_asset.rs`). By default the translator runs on the **wasm-JIT tier** (the whole `_start` emitted to wasm — #1011); untick *wasm-JIT* to compare the interpreter, or *Prove interp ≡ JIT* to check they agree byte-for-byte. Edit the Leng to translate your own — the same real translator, no server, all in your browser, on the Temen.",
    src: `(stmts
 (type :string.0. . (object . (fld :bytes.0 . (u 64)) (fld :more.0 . (ptr LongString.0.))))
 (type :LongString.0. . (object . (fld :fullLen.0 . (i +64)) (fld :rc.0 . (i +64)) (fld :capImpl.0 . (i +64)) (fld :data.0 . (uarray (c 8)))))
 (proc@,1g,nimony/lib/std/system/stringimpl.nim :=wasMoved.2.@5
  (params@H
   (param@1 :s.40 .
    (ptr@3 string.0.@4))).
  (pragmas@X
   (exportc "nimStrWasMoved")
   (inline 0 0)
   (smry~X
    (param 0 0 reads writes)))
  (stmts@2,1
   (asgn@8
    (dot~7
     (deref~1 s.40)bytes.0 0)
    (conv@2
     (u@B,c,nimony/lib/std/system/basic_types.nim 64)0))))
 (proc@,1j,nimony/lib/std/system/stringimpl.nim :=destroy.2.@5
  (params@G
   (param@1 :s.41 . string.0.@3)).
  (pragmas@S
   (exportc "nimStrDestroy")
   (inline 0 150)
   (smry~S writeGlobal readGlobal callsUnknown
    (param 0 0 reads writes escapes)))
  (stmts@2,1
   (if
    (elif@3
     (eq@9
      (conv~9,~13
       (i@U,E,nimony/lib/std/system/defaults.nim 64)
       (deref@1
        (cast
         (ptr@5
          (u@4 8))
         (addr@K
          (dot@1 s.41~G,13 bytes.0 0)))))
      (suf@1,~1Y 255 "i64"))
     (stmts~1,1
      (var@3 :\`x.223 .
       (bool@J,A,nimony/lib/std/system/arcops.nim)
       (call arcDec.0.
        (addr@D
         (dot
          (deref
           (dot~5 s.41~1 more.0 0))rc.0 0))))
      (if
       (elif@3 \`x.223
        (stmts~1,1
         (call dealloc.1.
          (conv@9
           (ptr@J,2f,nimony/lib/std/system/memory.nim
            (void))
           (dot s.41~1 more.0 0)))))))))))
 (proc@,1o,nimony/lib/std/system/stringimpl.nim :=copy.2.@5
  (params@D
   (param@1 :dest.11 .
    (ptr@6 string.0.@4))
   (param@J :src.6 . string.0.@5)).
  (pragmas@j
   (exportc "nimStrCopy")
   (smry~j writeGlobal readGlobal callsUnknown
    (param 0 0 reads writes escapes)
    (param 1 1 reads escapes)))
  (stmts@2,1
   (var@4 :ssrc.0 .
    (i@7,~1B 64)
    (conv~1,~18
     (i@U,E,nimony/lib/std/system/defaults.nim 64)
     (deref@1
      (cast
       (ptr@5
        (u@4 8))
       (addr@K
        (dot@1 src.6~8,18 bytes.0 0))))))
   (if@,1
    (elif@3
     (le@5 ssrc.0~5
      (suf@a,~1b 14 "i64"))
     (stmts~1,2
      (var@4 :sdest.0 .
       (i@5,~1E 64)
       (conv~3,~1B
        (i@U,E,nimony/lib/std/system/defaults.nim 64)
        (deref@1
         (cast
          (ptr@5
           (u@4 8))
          (addr@K
           (dot@1
            (deref~5,1B dest.11)bytes.0 0))))))
      (if@,1
       (elif@3
        (eq@6 sdest.0~6
         (suf@2,~1h 255 "i64"))
        (stmts~1,1
         (var@3 :\`x.224 .
          (bool@J,A,nimony/lib/std/system/arcops.nim)
          (call arcDec.0.
           (addr@G
            (dot
             (deref
              (dot~5
               (deref~4 dest.11)more.0 0))rc.0 0))))
         (if
          (elif@3 \`x.224
           (stmts~1,1
            (call dealloc.1.
             (conv@C
              (ptr@J,2f,nimony/lib/std/system/memory.nim
               (void))
              (dot
               (deref~4 dest.11)more.0 0)))))))))
      (call@,4 copyMem.0.
       (conv@D
        (ptr@P,O,nimony/lib/std/system/memory.nim
         (void))
        (addr
         (dot@4
          (deref~4 dest.11)bytes.0 0)))
       (conv@U
        (ptr@P,O,nimony/lib/std/system/memory.nim
         (void))
        (addr
         (dot@3 src.6~3 bytes.0 0)))
       (sizeof@l string.0.@1))))
    (else
     (stmts
      (stmts
       (stmts
        (stmts@2,9
         (if
          (elif@3
           (eq@B
            (addr~7
             (deref@1 dest.11))
            (addr@7 src.6@1))
           (stmts@P
            (ret .))))
         (var@4,1 :sdest.1 .
          (i@5,~1M 64)
          (conv~3,~1J
           (i@U,E,nimony/lib/std/system/defaults.nim 64)
           (deref@1
            (cast
             (ptr@5
              (u@4 8))
             (addr@K
              (dot@1
               (deref~5,1J dest.11)bytes.0 0))))))
         (if@,2
          (elif@3
           (eq@6 sdest.1~6
            (suf@2,~1p 255 "i64"))
           (stmts~1,1
            (var@3 :\`x.225 .
             (bool@J,A,nimony/lib/std/system/arcops.nim)
             (call arcDec.0.
              (addr@G
               (dot
                (deref
                 (dot~5
                  (deref~4 dest.11)more.0 0))rc.0 0))))
            (if
             (elif@3 \`x.225
              (stmts~1,1
               (call dealloc.1.
                (conv@C
                 (ptr@J,2f,nimony/lib/std/system/memory.nim
                  (void))
                 (dot
                  (deref~4 dest.11)more.0 0)))))))))
         (if@,5
          (elif@3
           (eq@5 ssrc.0~5
            (suf@3,~1s 255 "i64"))
           (stmts~1,1
            (call arcInc.0.
             (addr@F
              (dot
               (deref
                (dot~5 src.6~3 more.0 0))rc.0 0))))))
         (call@,7 copyMem.0.
          (conv@D
           (ptr@P,O,nimony/lib/std/system/memory.nim
            (void))
           (addr
            (dot@4
             (deref~4 dest.11)bytes.0 0)))
          (conv@U
           (ptr@P,O,nimony/lib/std/system/memory.nim
            (void))
           (addr
            (dot@3 src.6~3 bytes.0 0)))
          (sizeof@l string.0.@1)))))))))))
`,
  },
  'Declarative Plan (version 1 — §14 pipe graph)': {
    kind: 'plan',
    editable: true,
    lang: 'js',
    mode: 'io',
    desc: 'A run as data (#1717 Option C, #1807, #1721): edit the canonical version-1 JSON graph ' +
      'document below and click Run. The sandbox compiles your plan into one verified Temen IR ' +
      'root guest (temen_plan_validate → temen_plan_run), which spawns each stage as a detached ' +
      '§14 child with its own window, split budget, and named grants, mints Pipe/SharedRegion/Offer ' +
      'edges inside the sandbox, and joins the pipeline. Module 0 = echo, Module 1 = ASCII upper ' +
      'filter, Module 2 = cat. Try removing "stdout" from node 2 or setting a tight fuel budget.',
    modules: [
      // Module 0: echo — writes a greeting line to its resolved `stdout` stream.
      `memory 16
data 20480 "stdout"
data 20496 "hello from declarative plan!\\n"
func () -> (i64) {
block 0 () {
  vn = i64.const 20480
  vl = i64.const 6
  vh = self.resolve vn vl
  vb = i64.const 20496
  vbl = i64.const 29
  vw = call.cap 0 1 (i64, i64) -> (i64) vh (vb, vbl)
  return vw
  }
}
export 0 func "_start" 0
`,
      // Module 1: upper — uppercases ASCII a..z bytes from `stdin` to `stdout`.
      `memory 16
data 20480 "stdin"
data 20496 "stdout"
func () -> (i64) {
block 0 () {
  vinn = i64.const 20480
  vinl = i64.const 5
  vin = self.resolve vinn vinl
  voutn = i64.const 20496
  voutl = i64.const 6
  vout = self.resolve voutn voutl
  vz = i64.const 0
  br 1(vin, vout, vz)
  }
block 1 (hi: i32, ho: i32, tot: i64) {
  vbuf = i64.const 24576
  vone = i64.const 1
  vn = call.cap 0 0 (i64, i64) -> (i64) hi (vbuf, vone)
  vzero = i64.const 0
  vdone = i64.le_s vn vzero
  br_if vdone 2(tot) 3(hi, ho, tot)
  }
block 2 (t: i64) {
  return t
  }
block 3 (hi3: i32, ho3: i32, tot3: i64) {
  vbuf3 = i64.const 24576
  vb = i32.load8_u vbuf3
  va = i32.const 97
  vz = i32.const 122
  vge = i32.ge_u vb va
  vle = i32.le_u vb vz
  vis = i32.and vge vle
  br_if vis 4(hi3, ho3, tot3, vb) 5(hi3, ho3, tot3)
  }
block 4 (hi4: i32, ho4: i32, tot4: i64, c: i32) {
  vd = i32.const 32
  vu = i32.sub c vd
  vbuf4 = i64.const 24576
  i32.store8 vbuf4 vu
  br 5(hi4, ho4, tot4)
  }
block 5 (hi5: i32, ho5: i32, tot5: i64) {
  vbuf5 = i64.const 24576
  vone5 = i64.const 1
  vw = call.cap 0 1 (i64, i64) -> (i64) ho5 (vbuf5, vone5)
  vt = i64.add tot5 vone5
  br 1(hi5, ho5, vt)
  }
}
export 0 func "_start" 0
`,
      // Module 2: cat — copies `stdin` to `stdout` and returns total bytes forwarded.
      `memory 16
data 20480 "stdin"
data 20496 "stdout"
func () -> (i64) {
block 0 () {
  vinn = i64.const 20480
  vinl = i64.const 5
  vin = self.resolve vinn vinl
  voutn = i64.const 20496
  voutl = i64.const 6
  vout = self.resolve voutn voutl
  vz = i64.const 0
  br 1(vin, vout, vz)
  }
block 1 (hi: i32, ho: i32, tot: i64) {
  vbuf = i64.const 24576
  vcap = i64.const 64
  vn = call.cap 0 0 (i64, i64) -> (i64) hi (vbuf, vcap)
  vzero = i64.const 0
  vdone = i64.le_s vn vzero
  br_if vdone 2(tot) 3(hi, ho, tot, vn)
  }
block 2 (t: i64) {
  return t
  }
block 3 (hi3: i32, ho3: i32, tot3: i64, n: i64) {
  vbuf3 = i64.const 24576
  vw = call.cap 0 1 (i64, i64) -> (i64) ho3 (vbuf3, n)
  vt = i64.add tot3 n
  br 1(hi3, ho3, vt)
  }
}
export 0 func "_start" 0
`,
    ],
    src: `{
  "version": 1,
  "caps": ["stdout"],
  "nodes": [
    { "module": 0, "window_log2": 16, "grants": [] },
    { "module": 1, "window_log2": 16, "grants": [], "budget": { "fuel": 500000, "mem": 1048576, "tasks": 4 } },
    { "module": 2, "window_log2": 16, "grants": ["stdout"] }
  ],
  "pipes": [
    { "from": 0, "from_name": "stdout", "to": 1, "to_name": "stdin" },
    { "from": 1, "from_name": "stdout", "to": 2, "to_name": "stdin" }
  ]
}
`,
  },
  'Compiled C Workspace Pipeline (Plan v1 — hello_c.temen | fs + upper)': {
    kind: 'plan',
    editable: true,
    lang: 'js',
    mode: 'io',
    desc: 'Real committed compiled-C asset + shared temen-fs workspace in a declarative version-1 Plan (#1721): ' +
      'Node 0 runs the clang-compiled ./assets/hello_c.temen binary and pipes its stdout into Node 1, ' +
      'which reads "note.txt" from the mounted temen-fs workspace ("fs" capability) and uppercases both.',
    modules: [
      // Module 0: committed clang-compiled C binary fetched by runPlanCard.
      { url: './assets/hello_c.temen' },
      // Module 1: reads "note.txt" via `fs` (op 0 = open O_READ, op 1 = read) then streams `stdin`,
      // uppercasing ASCII a..z to `stdout`.
      `memory 16
data 20480 "fs"
data 20496 "stdin"
data 20512 "stdout"
data 20528 "note.txt"
func () -> (i64) {
block 0 () {
  vfnp = i64.const 20480
  vfnl = i64.const 2
  vfs = self.resolve vfnp vfnl
  vinp = i64.const 20496
  vinl = i64.const 5
  vin = self.resolve vinp vinl
  vonp = i64.const 20512
  vonl = i64.const 6
  vout = self.resolve vonp vonl
  vpp = i64.const 20528
  vpl = i64.const 8
  vfl = i64.const 1
  vfd = call.cap 268435456 0 (i64, i64, i64) -> (i64) vfs (vpp, vpl, vfl)
  vbuf = i64.const 24576
  vcap = i64.const 128
  vn = call.cap 268435456 1 (i64, i64, i64) -> (i64) vfs (vfd, vbuf, vcap)
  vw0 = call.cap 0 1 (i64, i64) -> (i64) vout (vbuf, vn)
  br 1(vin, vout, vw0)
  }
block 1 (hi: i32, ho: i32, tot: i64) {
  vbuf1 = i64.const 24576
  vone = i64.const 1
  vn1 = call.cap 0 0 (i64, i64) -> (i64) hi (vbuf1, vone)
  vz = i64.const 0
  vdone = i64.le_s vn1 vz
  br_if vdone 2(tot) 3(hi, ho, tot)
  }
block 2 (t: i64) {
  return t
  }
block 3 (hi3: i32, ho3: i32, tot3: i64) {
  vbuf3 = i64.const 24576
  vb = i32.load8_u vbuf3
  va = i32.const 97
  vz3 = i32.const 122
  vge = i32.ge_u vb va
  vle = i32.le_u vb vz3
  vis = i32.and vge vle
  br_if vis 4(hi3, ho3, tot3, vb) 5(hi3, ho3, tot3)
  }
block 4 (hi4: i32, ho4: i32, tot4: i64, c: i32) {
  vd = i32.const 32
  vu = i32.sub c vd
  vbuf4 = i64.const 24576
  i32.store8 vbuf4 vu
  br 5(hi4, ho4, tot4)
  }
block 5 (hi5: i32, ho5: i32, tot5: i64) {
  vbuf5 = i64.const 24576
  vone5 = i64.const 1
  vw5 = call.cap 0 1 (i64, i64) -> (i64) ho5 (vbuf5, vone5)
  vt = i64.add tot5 vone5
  br 1(hi5, ho5, vt)
  }
}
export 0 func "_start" 0
`,
    ],
    src: `{
  "version": 1,
  "caps": ["exit", "fs", "stdout"],
  "workspace": {
    "dirs": ["tmp"],
    "files": {
      "note.txt": "workspace: "
    }
  },
  "nodes": [
    { "module": 0, "window_log2": 17, "grants": ["exit"] },
    { "module": 1, "window_log2": 16, "grants": ["fs", "stdout"] }
  ],
  "pipes": [
    { "from": 0, "from_name": "stdout", "to": 1, "to_name": "stdin" }
  ]
}
`,
  },
  'Shell (temen-posix — write & run a script)': {
    kind: 'shell',
    parallel: true, // #2376: run pipeline stages & external commands across Web Workers (Executor 2)
    jit: false, // the shell carries Instantiator/SharedRegion call.caps → bytecode cooperative engine
    editable: true,
    lang: 'shell',
    url: './assets/shell.temen',
    // The shell's PATH registry: the __stage ring-filter runner (concurrent pipelines) and the `primes`
    // external command (a separate compiled-C program the shell exec's as an op-13 §14 child).
    cmds: [
      { name: '__stage', url: './assets/stage_runner.temen' },
      { name: 'primes', url: './assets/primes.temen' },
      { name: 'upper', url: './assets/upper.temen' },
    ],
    mode: 'io',
    desc: 'A real POSIX-style shell — a command interpreter compiled by the in-tree chibicc C ' +
      'compiler onto the temen-posix personality — running client-side in the sandbox. The same shell ' +
      'the differential test suite runs (crates/temen/tests/c_shell.rs), on the bytecode cooperative ' +
      'engine. Type a script on the left and click Run: it is fed to the shell as stdin and the ' +
      'output appears below. Builtins include echo (with $VARs), cd/pwd, cat/grep/wc/head/tail/sort/' +
      'uniq/ls, test/[ ], redirection (> >> <), command lists (; && ||), if/then/else, and globbing ' +
      '— all over an in-memory filesystem. Pipelines run as concurrent stages over shared-memory ' +
      'rings (detached §14 children + SharedRegion + futex); an unknown name like `primes` (a ' +
      'generator) or `upper` (a filter that reads stdin) is exec’d as a separate compiled-C program, ' +
      'a detached §14 child (op 17) — all spawned client-side in the sandbox.',
    src: `# A real shell, running in the sandbox. Type commands, then click Run.
echo hello from the sandbox

# variables
NAME=world
echo hi $NAME

# primes and upper are not builtins — they are separate compiled-C programs
# the shell exec's as sandboxed children. primes generates; upper is a filter
# that reads its stdin.
echo -- primes up to 30 --
primes 30
echo -- upper (a stdin filter) --
echo shout this line | upper

# a file, then a concurrent ring pipeline: sort and dedupe run as separate
# stages, streaming over shared-memory rings with backpressure.
echo banana > fruits
echo apple >> fruits
echo banana >> fruits
echo cherry >> fruits
echo -- sorted, deduped --
cat fruits | sort | uniq

if test -f fruits; then echo fruits exists; fi
`,
  },
  'bash (real GNU bash 5.2, AOT-compiled)': {
    kind: 'bash',
    parallel: true, // #2376: run fork/execve coreutils across Web Workers + emitted leaves (Executor 2)
    jit: false, // setjmp/longjmp + fork/exec run on the bytecode cooperative engine
    editable: true,
    lang: 'shell',
    url: './assets/bash.temen',
    // The /bin registry: the 13 repo-owned coreutils (chibicc-compiled command modules) bash
    // `fork → execve`s as separate sandboxed programs. Names are full paths — bash resolves
    // `seq` → `/bin/seq` through PATH=/bin.
    cmds: [
      { name: '/bin/true', url: './assets/bin_true.temen' },
      { name: '/bin/false', url: './assets/bin_false.temen' },
      { name: '/bin/echo', url: './assets/bin_echo.temen' },
      { name: '/bin/cat', url: './assets/bin_cat.temen' },
      { name: '/bin/seq', url: './assets/bin_seq.temen' },
      { name: '/bin/head', url: './assets/bin_head.temen' },
      { name: '/bin/wc', url: './assets/bin_wc.temen' },
      { name: '/bin/sort', url: './assets/bin_sort.temen' },
      { name: '/bin/uniq', url: './assets/bin_uniq.temen' },
      { name: '/bin/ls', url: './assets/bin_ls.temen' },
      { name: '/bin/pwd', url: './assets/bin_pwd.temen' },
      { name: '/bin/grep', url: './assets/bin_grep.temen' },
      { name: '/bin/tr', url: './assets/bin_tr.temen' },
    ],
    mode: 'io',
    desc: 'The real GNU bash 5.2 binary — compiled whole-program to LLVM bitcode, translated ' +
      'through the AOT on-ramp, and running client-side on the bytecode cooperative engine under ' +
      'the temen-posix personality (#802/#1080). Not a reimplementation: bash’s own parser, ' +
      'expansion, job control, setjmp/longjmp error paths, fork/exec/wait and pipes, with the ' +
      '13 coreutils in /bin run as separate compiled programs bash fork→execve’s in the ' +
      'sandbox. Edit the script and click Run: it executes as `bash -c ‘script’` and the ' +
      'captured stdout appears below. bash is GPLv3 and never committed — this card’s module ' +
      'is built at deploy (node build-bash-assets.mjs).',
    src: `# Real GNU bash, AOT-compiled, running in your browser's sandbox.
echo hello from bash $BASH_VERSION

# variables + arithmetic — bash's own expansion machinery
N=world
echo hi $N
echo $((6 * 7))

# external commands: each is a separate compiled program bash fork+execve's
# (seq, head, wc, sort, uniq live in /bin — type 'type seq' to see)
seq 5 | head -n 3

# pipelines run as real fork'd stages over capability pipes
printf 'banana\\napple\\nbanana\\n' | sort | uniq

for i in 1 2 3; do echo loop $i; done
if [ -n "$N" ]; then echo N is set; fi
type seq
`,
  },
  'bash -i (an interactive terminal)': {
    kind: 'bash-i',
    jit: false, // the session runs on the cooperative bytecode engine, inside a dedicated Worker
    url: './assets/bash.temen',
    // The same /bin registry as the batch bash card — full paths, resolved through PATH=/bin.
    cmds: [
      { name: '/bin/true', url: './assets/bin_true.temen' },
      { name: '/bin/false', url: './assets/bin_false.temen' },
      { name: '/bin/echo', url: './assets/bin_echo.temen' },
      { name: '/bin/cat', url: './assets/bin_cat.temen' },
      { name: '/bin/seq', url: './assets/bin_seq.temen' },
      { name: '/bin/head', url: './assets/bin_head.temen' },
      { name: '/bin/wc', url: './assets/bin_wc.temen' },
      { name: '/bin/sort', url: './assets/bin_sort.temen' },
      { name: '/bin/uniq', url: './assets/bin_uniq.temen' },
      { name: '/bin/ls', url: './assets/bin_ls.temen' },
      { name: '/bin/pwd', url: './assets/bin_pwd.temen' },
      { name: '/bin/grep', url: './assets/bin_grep.temen' },
      { name: '/bin/tr', url: './assets/bin_tr.temen' },
    ],
    mode: 'io',
    desc: 'A live bash session (#1122): the real GNU bash binary running `-i` on the bytecode ' +
      'engine inside a dedicated Web Worker, over the sandbox’s controlling terminal. Click Run, ' +
      'then type at the prompt below — each line you send goes through the terminal’s line ' +
      'discipline into bash’s parked read; the prompt and output stream back. External commands ' +
      '(seq, sort, …) fork→execve as separate compiled programs, exactly like the batch card. ' +
      'Ctrl+D (or typing `exit`) ends the session. bash is GPLv3 and never committed — this ' +
      'card’s module is built at deploy (node build-bash-assets.mjs).',
  },
  'bash -i (cooperative session)': {
    kind: 'bash-i-coop',
    jit: false,
    url: './assets/bash.temen',
    cmds: [
      { name: '/bin/true', url: './assets/bin_true.temen' },
      { name: '/bin/false', url: './assets/bin_false.temen' },
      { name: '/bin/echo', url: './assets/bin_echo.temen' },
      { name: '/bin/cat', url: './assets/bin_cat.temen' },
      { name: '/bin/seq', url: './assets/bin_seq.temen' },
      { name: '/bin/head', url: './assets/bin_head.temen' },
      { name: '/bin/wc', url: './assets/bin_wc.temen' },
      { name: '/bin/sort', url: './assets/bin_sort.temen' },
      { name: '/bin/uniq', url: './assets/bin_uniq.temen' },
      { name: '/bin/ls', url: './assets/bin_ls.temen' },
      { name: '/bin/pwd', url: './assets/bin_pwd.temen' },
      { name: '/bin/grep', url: './assets/bin_grep.temen' },
      { name: '/bin/tr', url: './assets/bin_tr.temen' },
    ],
    mode: 'io',
    desc: 'The same live `bash -i` session on the SUSPEND/RESUME driver (#1122 route (a)): instead of a ' +
      'Worker blocked in the engine and woken across threads, one Worker owns a resumable run and ' +
      'pumps it — whenever bash waits at the prompt the engine hands control back (idle), your ' +
      'keystrokes are fed into the terminal, and the run resumes. No doorbell, no blocking, no ' +
      'SharedArrayBuffer needed by the driver itself; the deterministic cooperative schedule is ' +
      'unchanged. Same readline line editing, job control, and /bin as the card above.',
  },
  'SQLite (:memory: — write & run SQL)': {
    kind: 'module',
    jit: true, // _start is wasm-JIT-emittable (proven byte-identical by browser-jit-module-test)
    editable: true,
    lang: 'sql',
    url: './assets/sqlite_repl.temen',
    mode: 'io',
    desc: 'The unmodified SQLite 3.50.2 amalgamation (~257k lines of C), compiled through the LLVM ' +
      'on-ramp. Edit the SQL on the left and click Run: it executes against a fresh in-memory ' +
      'database (each Run starts clean) and prints result tables, change counts, and errors below. ' +
      'Real SQLite, running client-side in the sandbox. Toggle "wasm-JIT" to run the whole engine on ' +
      'emitted wasm (near-native); "Prove interp ≡ JIT" checks the stdout is byte-identical on both tiers.',
    src: `-- Write SQL here, then click Run. Each Run is a fresh :memory: database.
CREATE TABLE users(id INTEGER PRIMARY KEY, name TEXT, age INT);
INSERT INTO users(name, age) VALUES ('Ada', 36), ('Alan', 41), ('Grace', 45), ('Edsger', 40);

SELECT name, age FROM users WHERE age >= 40 ORDER BY age DESC;

SELECT count(*) AS n, avg(age) AS avg_age, max(age) AS oldest FROM users;

-- a recursive CTE: the first 10 Fibonacci numbers
WITH RECURSIVE fib(n, a, b) AS (
  SELECT 1, 0, 1 UNION ALL SELECT n + 1, b, a + b FROM fib WHERE n < 10
)
SELECT n, a AS fib FROM fib;
`,
  },
  'JavaScript (QuickJS — write & run JS)': {
    kind: 'module',
    warm: true, // WASM_AOT.md warm-runtime snapshot: init the QuickJS runtime once, then restore that
    // warm image and eval-only per Run — the "trivial program takes >1s" fixed init is paid once, so
    // later Runs are ~milliseconds. Fresh-per-Run isolation is enforced in the engine (temen_warm_eval
    // restores the same post-warmup image each Run). Default path for this card.
    jit: true, // tick "wasm-JIT" for the **warm+JIT** tier (WASM_AOT.md): `eval_run` emitted to wasm and
    // run over the restored warm image — init stays paid-once, the eval runs near-native (the win is
    // compute-heavy JS; a trivial program is already ~instant on warm-interp). `runModule` routes a warm
    // card's JIT toggle to `runWarmCoop` (not the cold `_start` path). See LLVM.md "Active target — QuickJS".
    editable: true,
    lang: 'js',
    url: './assets/qjs_snapshot.temen',
    mode: 'io',
    desc: 'Bellard\'s unmodified QuickJS 2024-01-13 — a full JavaScript engine (NaN-boxing, a bytecode ' +
      'VM with computed-goto dispatch, BigInt, regex, Unicode) compiled through the LLVM on-ramp. Edit ' +
      'the JS on the left and click Run: it evaluates in a fresh runtime (each Run starts clean), and ' +
      'prints anything you print()/console.log() plus the value of the last expression. Real QuickJS, ' +
      'running client-side in the sandbox — no ambient authority. By default it uses a warm-runtime ' +
      'snapshot: the first Run initializes the QuickJS runtime (~once), and every Run after restores ' +
      'that warm image and evaluates only your code — so a trivial program runs in milliseconds instead ' +
      'of rebuilding the whole engine each time. Tick "wasm-JIT" to evaluate on emitted wasm over that ' +
      'same warm image (warm+JIT — near-native eval, init still paid once); "Prove interp ≡ JIT" checks ' +
      'the stdout is byte-identical on both tiers.',
    src: `// Write JavaScript here, then click Run. Each Run is a fresh QuickJS runtime.
function fib(n) { return n < 2 ? n : fib(n - 1) + fib(n - 2); }
console.log("fib(0..10):", Array.from({length: 11}, (_, i) => fib(i)).join(" "));

const xs = [5, 3, 8, 1, 9, 2, 7];
console.log("sorted:", xs.slice().sort((a, b) => a - b).join(","));

console.log("json:", JSON.stringify({ ok: true, nums: [1, 2, 3], nested: { pi: Math.PI } }));

// the completion value of the last expression is printed too:
"0.1 + 0.2 = " + (0.1 + 0.2);
`,
  },
  // Tcl — the reference Tcl 8.6 interpreter with FULL Tcl_Init: the standard script library (init.tcl,
  // clock, msgcat, …) is embedded and served through an in-guest Tcl_Filesystem VFS, so clock/file/
  // glob/auto_load/package all work with no filesystem capability. The `tcl_snapshot.temen` asset is built
  // by `build-onramp-assets.mjs`; runs byte-identical to native (`demo_tcl_init_stdin`).
  'Tcl (8.6 — write & run)': {
    kind: 'module',
    warm: true, // issue #805 follow-on: the two-phase `tcl_snapshot` driver (warmup = full Tcl_Init,
    // eval_run = eval-only). Runs on the snapshot worker (pre-warmed off the main thread), so the whole
    // Tcl_Init (sourcing init.tcl + the standard library) is paid once, not per Run.
    jit: true, // #865: warm+JIT drives the emitted `eval_run` (near-native eval over the restored warm
    // image) — tick "wasm-JIT" for it; init stays paid-once via the snapshot. (Previously declined: the
    // driver drove the cold `_start` export, whose Tcl_Init re-run trapped in encoding init — now fixed.)
    editable: true,
    lang: 'tcl',
    url: './assets/tcl_snapshot.temen',
    mode: 'io',
    desc: 'The reference Tcl 8.6.14 interpreter with the full standard library — its bytecode compiler ' +
      '+ execution engine, expr, string/list/dict, Henry Spencer regex, libtommath bignums, plus the ' +
      'script-library commands (clock, file, glob, auto_load, package) served from an embedded ' +
      'in-guest VFS. Edit the Tcl on the left and click Run: your script is piped to the guest as ' +
      'stdin, evaluated, and its output appears below. Real Tcl, running client-side in the sandbox. ' +
      'It uses a warm-runtime snapshot (pre-warmed on a worker at page load): Tcl_Init runs once, then ' +
      'every Run restores that warm image and evaluates only your script (each Run starts clean).',
    src: `# Write Tcl here, then click Run. The full standard library is available.
proc fib {n} { expr {$n < 2 ? $n : [fib [expr {$n-1}]] + [fib [expr {$n-2}]]} }
puts "fib(1..10): [lmap i {1 2 3 4 5 6 7 8 9 10} {fib $i}]"
puts "sorted:     [lsort -integer {5 3 8 1 9 2 7}]"

# clock, file, glob — the script library, from the embedded VFS (no real filesystem):
puts "clock:      [clock format 1000000000 -gmt 1 -format {%Y-%m-%d %H:%M:%S} ] UTC"
puts "file:       [file join /a b c]  ext=[file extension archive.tar.gz]"
puts [format "pi ~ %.4f, 255 = 0x%X, sqrt2 = %.6f" 3.14159265 255 [expr {sqrt(2)}]]

dict set d a 1; dict set d b 2
puts "dict:       $d"
puts "regexp:     [regexp -inline {(\\w+)@(\\w+)} user@host]"
puts [string toupper "tcl on temen"]
`,
  },
  'MicroPython (1.24.1 — write & run)': {
    kind: 'module',
    warm: true, // slice B (#1327): the two-phase `micropython_snapshot` driver (warmup = mp_embed_init,
    // eval_run = exec-only). Runs on the snapshot worker (pre-warmed off the main thread), so the
    // interpreter bring-up is paid once, not per Run. warm+JIT declines (eval_run reaches
    // mp_embed_exec_str's nlr setjmp ⇒ InterpDriven, like Tcl), so this is warm-interpreter only.
    editable: true,
    lang: 'python',
    url: './assets/micropython_snapshot.temen',
    mode: 'io',
    desc: 'MicroPython 1.24.1 — its compiler (lexer, parser, bytecode emitter), VM, object model, GC, ' +
      'and int/float/str/list/dict/comprehensions/closures/exceptions, compiled through the LLVM ' +
      'on-ramp. Edit the Python on the left and click Run: your code is piped to the guest as stdin, ' +
      'compiled and executed, and its output appears below. Real Python, running client-side in the ' +
      'sandbox — byte-identical to a native MicroPython build (crates/temen-run/demos/micropython). ' +
      'It uses a warm-runtime snapshot (pre-warmed on a worker at page load): the interpreter is ' +
      'initialized once, then every Run restores that warm image and executes only your code (each ' +
      'Run starts clean).',
    src: `# Write Python here, then click Run.
print('hello, temen!')

# list & dict comprehensions
print([x * x for x in range(6)])
d = {'a': 1, 'b': 2, 'c': 3}
print('sum of values:', sum(d.values()))

# recursion + closures
def fib(n):
    return n if n < 2 else fib(n - 1) + fib(n - 2)
print('fib(0..9):', [fib(i) for i in range(10)])

# floats (guest openlibm)
print('float:', 3.0 / 2, round(2 ** 0.5, 6))

# exceptions
try:
    1 / 0
except Exception as e:
    print('caught', repr(e))
`,
  },
  'PostgreSQL (17.5 — write & run SQL)': {
    kind: 'pg',
    editable: true,
    lang: 'sql',
    url: './assets/postgres_resolved.temen',
    image: './assets/pgdata.img',
    mode: 'io',
    desc: 'A whole, unmodified PostgreSQL 17.5 --single backend — ~15,000 functions compiled LLVM → ' +
      'Temen IR, verified, and run on the bytecode interpreter inside wasm. Its data directory is an ' +
      'in-memory image mounted on a capability-scoped filesystem — no host filesystem, network, or ' +
      'ambient authority. It runs as a live **interactive session**: the first Run boots the backend ' +
      '(a few seconds), then each Run feeds your SQL to the *same* backend on its blocking stdin — so ' +
      'queries after the first are sub-second and state persists across them (a table you CREATE stays ' +
      'for the next query), exactly like psql. **Your database also survives a page reload:** after each ' +
      'query the data directory is snapshotted into your browser (IndexedDB), and the next visit boots ' +
      'from that snapshot — Postgres runs its own crash recovery over it. Run `\\reset` to wipe the ' +
      'saved database and start fresh; Stop just closes the live backend (Run reopens it). The two large ' +
      'artifacts (a ~20 MB module + a ~40 MB image) download once.',
    src: `-- Click Run to send this to the live backend. Run again with new SQL — the session persists
-- (the table below stays for later queries), and only the first Run pays the boot.
-- Your data survives a page reload too: reload, then Run to resume. Type \\reset + Run to wipe it.
CREATE TABLE t (x int, s text);
INSERT INTO t VALUES (1, 'one'), (2, 'two'), (3, 'three');
SELECT * FROM t WHERE x > 1 ORDER BY x DESC;
SELECT count(*), sum(x), avg(x) FROM t;
`,
  },
};

// The threaded runner's window, from the source's `memory N` declaration: at least 64 KiB (one wasm
// page). A module never runs over less than it declares (#2414: emitted code checks its accesses
// against the declaration, and the engine refuses a smaller window), so a declaration past 16 MiB, the
// most this page allocates (a typo shouldn't ask for the whole memory), is refused, not shrunk: `null`.
function winSizeOf(src) {
  const m = /^\s*memory\s+(\d+)/m.exec(src);
  const log2 = Math.max(m ? Number(m[1]) : 16, 16);
  return log2 <= 24 ? 1 << log2 : null;
}

// ---- per-card run machinery ----------------------------------------------------------------------
// Each demo renders as a self-contained card (its own editor + controls + output). The run functions
// take that card's context `c`, so state never leaks between cards, and only one run is ever active at
// a time (a fresh Run supersedes any running reactor). `eng` serves main-thread operations; parallel
// text runs own a separate `parEng` (`loadEngine(eng)`, ~0.5 ms) that rotates on any forced Worker
// teardown (#2246) so Chromium's ~2 s delayed `Worker.terminate()` can never wedge the page.
let eng, parEng = null, parRun = null, aborter = null, broken = false;
async function ensureParRunner() {
  if (!parEng || !parRun || parRun.isBroken?.()) {
    if (parRun) parRun.close();
    parEng = await loadEngine(eng);
    parRun = makeRunner(parEng);
  }
  return { eng: parEng, run: parRun };
}
function rotateParRunner() {
  if (parRun) parRun.close();
  parEng = null;
  parRun = null;
}
let snapshotClient = null; // the card worker client (#804/#3362): owns off-main-thread sessions
let engineReady = false; // set once the wasm engine loads; gates the per-card Debug/Run enablement
const cards = [];

const setState = (c, state, text) => { c.el.state.dataset.state = state; c.el.state.textContent = text; };
const logTo = (c, m) => { c.el.log.textContent += m + '\n'; };
const setEngineState = (state, text) => { const e = $('engine-state'); e.dataset.state = state; e.textContent = text; };

// Fetched `.temen` bytes, cached (a 6 MB SQLite module is worth not re-downloading on every Run).
const moduleCache = new Map();
async function fetchModule(url, onProgress) {
  if (moduleCache.has(url)) return moduleCache.get(url);
  // Resolve module URLs relative to this script (not the document), so they work under any base path
  // (origin root locally, `/<repo>/` on GitHub Pages).
  const resolved = new URL(url, import.meta.url);
  const r = await fetch(resolved);
  if (!r.ok) throw new Error(`fetch ${url}: ${r.status}`);
  // Stream the body so the big downloads (SQLite ~6 MB, Postgres ~20 MB module + ~40 MB image) show
  // progress instead of a silent stall. Falls back to a one-shot read when there's no reader (or no
  // caller watching): Content-Length gives the percent, absent ⇒ a running byte count.
  if (onProgress && r.body && r.body.getReader) {
    const total = Number(r.headers.get('content-length')) || 0;
    const reader = r.body.getReader();
    const chunks = [];
    let received = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      received += value.length;
      onProgress(received, total);
    }
    const bytes = new Uint8Array(received);
    let off = 0;
    for (const ch of chunks) { bytes.set(ch, off); off += ch.length; }
    moduleCache.set(url, bytes);
    return bytes;
  }
  const bytes = new Uint8Array(await r.arrayBuffer());
  moduleCache.set(url, bytes);
  return bytes;
}

// A download-progress callback that reports into a card's status line. `label` is the file being
// fetched; `total` of 0 (no Content-Length) shows a running byte count instead of a percentage.
const fmtMB = (n) => (n / (1 << 20)).toFixed(1);
const onFetchProgress = (c, label) => (received, total) => {
  const pct = total ? ` ${Math.floor((received / total) * 100)}%` : '';
  const of = total ? ` (${fmtMB(received)}/${fmtMB(total)} MB)` : ` (${fmtMB(received)} MB)`;
  setState(c, 'running', `downloading ${label}…${pct}${of}`);
};
const baseName = (url) => url.split('/').pop();

// ---- run instrumentation: structured dev-console logging + stage timing ---------------------------
// Every Run threads a small *recorder* (`runStart` → `fetchTimed`/`runStage`/`runNote`/`runTier` →
// `runEnd`). It feeds two audiences: the human-facing status line + in-page log pane (unchanged), and a
// rich record in the browser dev console — a `▶ start` line naming the demo, its kind, and the tier it
// begins on (interpreter vs wasm-JIT), then a grouped summary with the per-stage split (fetch / compile
// / encode / run), byte sizes, what came from cache, the tier actually used (with any wasm-JIT →
// interpreter fallback called out), status, and result. This is pure UI — it touches no authority and no
// sandbox surface — so it stays well outside the TCB the verifier guards.
const clockNow = () => performance.now();
const runHistory = createRunHistory(10);

function mapStageKey(stage) {
  const s = String(stage || '').toLowerCase();
  if (s.startsWith('fetch') || s.includes('download')) return 'fetch';
  if (s.includes('decode') || s.includes('parse') || s.includes('gunzip')) return 'decode';
  if (s.includes('verify') || s.includes('validate')) return 'verify';
  if (s.includes('compile') || s.includes('bytecode')) return 'compile_bc';
  if (s.includes('emit') || s.includes('jit')) return 'emit_jit';
  return 'exec';
}

function extractDomainSources(c, report, planDoc) {
  const out = {};
  const domains = Array.isArray(report?.domains) && report.domains.length
    ? report.domains
    : [{ id: 0, name: c.name }];
  const editorText = c.editor ? c.editor.getValue() : '';
  const lang = c.ex.lang || (c.ex.kind === 'plan' ? 'json' : 'temen');

  if (c.ex.kind === 'plan' && planDoc && Array.isArray(planDoc.nodes)) {
    out[0] = { title: 'Plan v1 graph manifest', lang: 'json', code: editorText };
    const mods = Array.isArray(c.ex.modules) ? c.ex.modules : [];
    for (const d of domains) {
      if (d.id < 1 || d.id - 1 >= planDoc.nodes.length) continue;
      const node = planDoc.nodes[d.id - 1];
      const modIdx = Number(node.module);
      const rawMod = Number.isInteger(modIdx) ? mods[modIdx] : null;
      if (typeof rawMod === 'string') {
        out[d.id] = {
          title: `${d.name || `node-${d.id - 1}`} (module #${modIdx})`,
          lang: 'temen',
          code: rawMod,
        };
      } else if (rawMod && typeof rawMod === 'object' && typeof rawMod.url === 'string') {
        out[d.id] = {
          title: `${d.name || `node-${d.id - 1}`} (compiled asset)`,
          lang: 'binary',
          code: JSON.stringify(
            { module: rawMod.url, argv: node.argv || [], grants: node.grants || [], budget: node.budget || null },
            null,
            2,
          ),
          note: `Pre-compiled binary module (${rawMod.url}).`,
        };
      } else {
        out[d.id] = {
          title: `${d.name || `node-${d.id - 1}`} spec`,
          lang: 'json',
          code: JSON.stringify(node, null, 2),
        };
      }
    }
    return out;
  }

  if (editorText) {
    const split = splitChildren(editorText);
    if (split.children.length > 0) {
      out[0] = { title: 'Parent source', lang, code: split.parent };
      for (const d of domains) {
        if (d.id === 0) continue;
        const byName = split.children.find((ch) => ch.name && d.name && d.name.includes(ch.name));
        const picked = byName || split.children[d.id - 1] || split.children[0];
        if (picked) {
          out[d.id] = {
            title: `Child source (${picked.name || `domain-${d.id}`})`,
            lang,
            code: picked.src,
          };
        }
      }
      return out;
    }

    out[0] = { title: c.ex.kind === 'jspb' ? 'Guest Temen source' : 'Source', lang, code: editorText };
    for (const d of domains) {
      if (d.id === 0) continue;
      out[d.id] = {
        title: `Shared module source (spawned from #0)`,
        lang,
        code: editorText,
      };
    }
    return out;
  }

  if (c.ex.url) {
    out[0] = {
      title: 'Pre-built module',
      lang: 'binary',
      code: '',
      note: `Compiled binary (${c.ex.url}). Use Disassemble / Debug to inspect Temen IR.`,
    };
  }
  return out;
}

function updateCardWorkbench(c, { report, telemetry, delta, dapTimeTravel = null }) {
  if (!c || !c.workbench) return;
  let planDoc = null;
  if (c.ex.kind === 'plan' && c.editor) {
    try {
      const parsed = JSON.parse(c.editor.getValue());
      if (parsed && parsed.version === 1 && Array.isArray(parsed.nodes)) planDoc = parsed;
    } catch { /* user is mid-edit */ }
  }
  const hasCanvas = !!(c.el.canvas && !c.el.canvas.hidden) || !!(c.el.gpucanvas && !c.el.gpucanvas.hidden) || c.ex.kind === 'session';
  const canvasDims = c.el.canvas && !c.el.canvas.hidden && c.el.canvas.width
    ? `${c.el.canvas.width}×${c.el.canvas.height} framebuffer`
    : (c.el.gpucanvas && !c.el.gpucanvas.hidden && c.el.gpucanvas.width
      ? `${c.el.gpucanvas.width}×${c.el.gpucanvas.height} WebGPU`
      : null);
  const scrubInfo = c.el.scrub && !c.el.scrub.wrap.hidden
    ? c.el.scrub.label.textContent
    : (c.el.save ? c.el.save.label.textContent : null);
  const domainSources = extractDomainSources(c, report, planDoc);

  c.workbench.update({
    report,
    telemetry,
    delta,
    ctx: {
      hasVisual: hasCanvas,
      canvasDims,
      visualHost: {
        canvas: c.el.canvas,
        gpucanvas: c.el.gpucanvas,
        dpad: c.el.dpad || null,
        fallbackParent: c.el.out,
      },
      sessionDock: (c.el.scrub || c.el.save) ? {
        scrubWrap: c.el.scrub ? c.el.scrub.wrap : null,
        saveWrap: c.el.save ? c.el.save.wrap : null,
        fallbackParent: c.el.section,
      } : null,
      domainSources,
      hasEditor: !!c.editor,
      canTimeTravel: !!(dapTimeTravel?.active || c.el.debug || c.el.scrub || c.el.save),
      dapTimeTravel,
      scrubInfo,
      rootStdout: c.el.stdout ? c.el.stdout.textContent : '',
      planDoc,
      onPlanMutate: planDoc ? (action) => {
        const res = mutatePlanJson(c.editor.getValue(), action);
        if (!res.ok) {
          logTo(c, `plan quick-edit refused: ${res.error}`);
          return;
        }
        c.editor.setValue(res.json);
        logTo(c, `plan quick-edit (${action.type}) updated Plan JSON`);
        if (engineReady) runDemo(c);
      } : null,
      onFocusEditor: () => {
        c.el.section.querySelector('.CodeMirror')?.scrollIntoView({ behavior: 'smooth', block: 'center' });
      },
      onOpenDebug: c.el.debug ? () => c.el.debug.click() : null,
      onFocusScrub: c.el.scrub ? () => c.el.scrub.wrap.scrollIntoView({ behavior: 'smooth', block: 'center' }) : null,
      onSaveSnap: c.el.save ? () => { if (!c.el.save.save.disabled) c.el.save.save.click(); } : null,
      onExportSnap: c.el.save ? () => saveStateExport(c) : null,
      onImportSnap: c.el.save?.importInput ? () => c.el.save.importInput.click() : null,
    },
  });
}

// Begin a run record. `fields` carries whatever is known up front (`tier`, `mode`). Logs the start line
// (so the console shows a run *beginning* even if it later hangs) and returns the recorder to thread on.
function runStart(c, fields = {}) {
  const tier = fields.tier || 'interpreter';
  const telemetry = createRunTelemetry({
    demoId: c.name,
    mode: fields.mode || c.ex.kind || 'temen-text',
    executor: tier.includes('parallel') || tier.includes('x2') ? 'x2' : 'x1',
    backend: tier.includes('JIT') || tier.includes('jit') ? 'wasm-jit' : 'bytecode',
  });
  const rec = {
    card: c,
    demo: c.name,
    kind: c.ex.kind || 'temen-text',
    t0: clockNow(),
    last: clockNow(),
    stages: [],   // [{ stage, ms }] — the split we print so "where the time went" is visible
    assets: [],   // [{ name, bytes, cached }] — every fetched .temen + whether it was a cache hit
    notes: {},    // free-form extras merged into the summary (workers, frames, sizes, …)
    telemetry,
    ...fields,
  };
  console.info(
    `▶ [Temen playground] ${rec.demo} — start · ${rec.kind}` +
    `${rec.mode ? ` · ${rec.mode}` : ''} · ${rec.tier || 'interpreter'}`);
  return rec;
}

// Record a stage: the ms since the previous mark, or an explicit duration when the caller already timed
// it. Returns the ms so callers can still fold it into the status line.
function runStage(rec, stage, ms) {
  if (!rec) return ms;
  const dur = ms == null ? clockNow() - rec.last : ms;
  rec.last = clockNow();
  rec.stages.push({ stage, ms: +Number(dur).toFixed(1) });
  rec.telemetry?.addStage(mapStageKey(stage), dur);
  return dur;
}

// Attach free-form key/values (result, worker count, frames, …) to the summary.
function runNote(rec, obj) { if (rec) Object.assign(rec.notes, obj); return rec; }

// Note the tier actually used; if it differs from the requested tier, record the fallback for the summary.
function runTier(rec, tier) {
  if (!rec) return rec;
  if (rec.tier && rec.tier !== tier) rec.notes.fallback = `${rec.tier} → ${tier}`;
  rec.tier = tier;
  if (rec.telemetry) {
    if (String(tier).includes('parallel') || String(tier).includes('x2')) rec.telemetry.setExecutor('x2');
    if (String(tier).includes('JIT') || String(tier).includes('jit')) rec.telemetry.setBackend('wasm-jit');
    else rec.telemetry.setBackend('bytecode');
  }
  return rec;
}

// Finish a run: emit the grouped console summary in one place — total time, the per-stage split, cache
// hits, the tier (+ any fallback), asset sizes, status, and result. Also updates the card's
// Domain-Tree Workbench with the canonical `RunTelemetry` + `DomainTreeReport` (#3408).
function runEnd(rec, { ok = true, status, result, report } = {}) {
  if (!rec) return 0;
  const total = clockNow() - rec.t0;
  let domReport = report || rec.notes.report || null;
  if (!domReport && eng && eng.ex) {
    domReport = readRunReport(eng.ex, eng.memory);
  }
  let tel = null;
  let delta = null;
  if (rec.telemetry) {
    if (!rec.stages.length && total > 0) rec.telemetry.addStage('exec', total);
    if (domReport) rec.telemetry.setReport(domReport);
    tel = rec.telemetry.finish({ ok, status, result });
    delta = runHistory.push(tel);
    if (rec.card) {
      rec.card.lastTelemetry = tel;
      rec.card.lastReport = domReport;
      updateCardWorkbench(rec.card, { report: domReport, telemetry: tel, delta });
    }
  }
  const label =
    `${ok ? '✓' : '✗'} [Temen playground] ${rec.demo} — ${ok ? 'done' : 'FAILED'}` +
    ` · ${rec.tier || 'interpreter'}${rec.notes.fallback ? ' (fallback)' : ''} · ${total.toFixed(1)}ms` +
    (tel ? ` · ${formatTelemetrySummary(tel)}` : '');
  (ok ? console.groupCollapsed : console.group).call(console, label);
  console.log('demo:', rec.demo, '· kind:', rec.kind, rec.mode ? `· mode: ${rec.mode}` : '');
  console.log('tier:', rec.tier || 'interpreter', rec.notes.fallback ? `· fallback: ${rec.notes.fallback}` : '');
  if (status !== undefined) console.log('status:', status);
  if (result !== undefined) console.log('result:', result);
  if (rec.stages.length) { console.log(`stage split (total ${total.toFixed(1)}ms):`); console.table(rec.stages); }
  else console.log('total:', `${total.toFixed(1)}ms`);
  if (rec.assets.length) { console.log('assets:'); console.table(rec.assets); }
  const extra = { ...rec.notes }; delete extra.fallback; delete extra.report;
  if (Object.keys(extra).length) console.log('detail:', extra);
  console.groupEnd();
  return total;
}

// Fetch a module through the shared cache, timing the download and recording its size + whether it was
// already cached onto the recorder. Called inside each run's existing try/catch (it throws on a fetch
// failure, which the caller already surfaces). Centralizes the "what was from cache" logging the console
// summary reports.
async function fetchTimed(rec, c, url) {
  const cached = moduleCache.has(url);
  const t = clockNow();
  const bytes = await fetchModule(url, onFetchProgress(c, baseName(url)));
  if (rec) {
    runStage(rec, `fetch:${baseName(url)}`, clockNow() - t);
    rec.assets.push({ name: baseName(url), bytes: bytes.length, cached });
  }
  return bytes;
}

// Blit the framebuffer the last run presented (via the `display` capability) to this card's canvas.
// w/h of 0 ⇒ no frame: hide the canvas. Copies the RGBA out of wasm memory into a fresh
// Uint8ClampedArray (putImageData rejects a SharedArrayBuffer-backed view, and a later alloc could
// detach the buffer). The canvas' intrinsic size is the frame's; CSS scales it up (pixelated).
function presentFrame(c, w, h) {
  if (!w || !h) { c.el.canvas.hidden = true; return; }
  const sp = eng.ex.temen_framebuffer_ptr();
  const sl = eng.ex.temen_framebuffer_len();
  presentFrameData(c, w, h, new Uint8Array(eng.memory.buffer).slice(sp, sp + sl));
}

// Blit a frame from RGBA bytes the caller already holds (e.g. returned by the streaming worker, whose
// framebuffer lives in ITS memory, not `eng`'s). w/h of 0 ⇒ no frame: hide the canvas.
function presentFrameData(c, w, h, rgba) {
  const canvas = c.el.canvas;
  if (!w || !h) { canvas.hidden = true; return; }
  canvas.width = w;
  canvas.height = h;
  canvas.getContext('2d').putImageData(new ImageData(new Uint8ClampedArray(rgba), w, h), 0, 0);
  canvas.hidden = false;
}

// Read the captured stdout stash (a stable region, independent of the module buffer — safe to read
// after the module has been deallocated). Shared by the interpreter and wasm-JIT module paths.
const readModuleStdout = () =>
  new TextDecoder().decode(new Uint8Array(eng.memory.buffer).slice(
    eng.ex.temen_stdout_ptr(), eng.ex.temen_stdout_ptr() + eng.ex.temen_stdout_len()));
const readModuleStdoutBytes = () =>
  new Uint8Array(eng.memory.buffer).slice(
    eng.ex.temen_stdout_ptr(), eng.ex.temen_stdout_ptr() + eng.ex.temen_stdout_len());
const readModuleStderr = () =>
  new TextDecoder().decode(new Uint8Array(eng.memory.buffer).slice(
    eng.ex.temen_stderr_ptr(), eng.ex.temen_stderr_ptr() + eng.ex.temen_stderr_len()));
// Why the last link entry failed (#2297): the reason it leaves on the stderr slot ("multiple definition
// of `strlen`"), else its status.
const linkFailure = () => readModuleStderr().trim() || `status ${eng.ex.temen_status()}`;
// What the host noted about the last run (#2219), one per line: a spawn refused for the import nothing
// satisfied. `temen_notes_len` stashes them for `temen_notes_ptr`, so it goes first.
const readRunNotes = () => {
  if (!eng.ex.temen_notes_len) return '';
  const len = eng.ex.temen_notes_len();
  const p = eng.ex.temen_notes_ptr();
  return new TextDecoder().decode(new Uint8Array(eng.memory.buffer).slice(p, p + len));
};

// Inflate a gzip'd asset to a Uint8Array via the browser's built-in DecompressionStream (no library).
// Used by the nim card, whose toolchain ships gzipped (`nimony.blob.gz`).
async function gunzip(bytes) {
  const ds = new DecompressionStream('gzip');
  const buf = await new Response(new Blob([bytes]).stream().pipeThrough(ds)).arrayBuffer();
  return new Uint8Array(buf);
}

// Run a pre-built on-ramp module single-shot on the interpreter: alloc a buffer, copy the module in
// (plus optional stdin), `temen_run_onramp` (the fixed §3e powerbox — stdout/stdin/exit/memory), read
// the captured stdout, free. Returns { rv, status, stdout }. No Workers (these guests are
// single-threaded), so it never touches the par.js shared-window path.
function moduleInterp(bytes, stdinBytes) {
  // Alloc both buffers *before* filling: temen_alloc may grow (detach) the linear memory, so take one
  // fresh view after all allocations and write into it.
  const p = eng.ex.temen_alloc(bytes.length);
  let stdinP = 0;
  const stdinLen = stdinBytes ? stdinBytes.length : 0;
  if (stdinLen) stdinP = eng.ex.temen_alloc(stdinLen);
  const view = new Uint8Array(eng.memory.buffer);
  view.set(bytes, p);
  if (stdinP) view.set(stdinBytes, stdinP);
  const rv = eng.ex.temen_run_onramp(p, bytes.length, stdinP, stdinLen);
  const status = eng.ex.temen_status();
  const stdout = readModuleStdout();
  eng.ex.temen_dealloc(p, bytes.length);
  if (stdinP) eng.ex.temen_dealloc(stdinP, stdinLen);
  return { rv, status, stdout };
}

// ---- warm-runtime snapshot (WASM_AOT.md): init once, restore-per-Run for a two-phase on-ramp guest ----
// The engine holds ONE warm session (a Rust static: temen_warm_open/eval/close). `warmSessionUrl` tracks
// which module it's warmed for; a new temen_warm_open replaces any prior session, so we (re)open lazily
// only when the module URL changes. Fresh-per-Run isolation is enforced in the engine (each eval restores
// the same post-`warmup` image), so a `var` in one Run can't leak into the next — the card's
// "each Run starts clean" promise holds.
let warmSessionUrl = null;

// Ensure the warm session is open for `url`'s module `bytes` (runs the guest's `warmup` once and
// snapshots the post-init image). Returns true on success; false if the module isn't a warm-snapshot
// driver (no `warmup`/`eval_run` exports) or open traps — the caller then falls back to the cold path.
function ensureWarmSession(bytes, url) {
  if (warmSessionUrl === url) return true;
  const p = eng.ex.temen_alloc(bytes.length);
  new Uint8Array(eng.memory.buffer).set(bytes, p);
  const live = Number(eng.ex.temen_warm_open(p, bytes.length));
  eng.ex.temen_dealloc(p, bytes.length);
  if (live < 0 || eng.ex.temen_status() !== 0) {
    warmSessionUrl = null;
    return false;
  }
  warmSessionUrl = url;
  return true;
}

// Evaluate the user's source over the warm session — restore the snapshot + eval only, no runtime
// rebuild. Returns { rv, status, stdout }. Assumes ensureWarmSession succeeded for this module.
function warmEval(stdinBytes) {
  let stdinP = 0;
  const stdinLen = stdinBytes ? stdinBytes.length : 0;
  if (stdinLen) {
    stdinP = eng.ex.temen_alloc(stdinLen);
    new Uint8Array(eng.memory.buffer).set(stdinBytes, stdinP);
  }
  const rv = Number(eng.ex.temen_warm_eval(stdinP, stdinLen));
  const status = eng.ex.temen_status();
  const stdout = readModuleStdout();
  if (stdinP) eng.ex.temen_dealloc(stdinP, stdinLen);
  return { rv, status, stdout };
}

// Run the `temen-posix` **shell** single-shot on the bytecode cooperative engine, through the
// `temen_run_shell` entry (STAGE1.md) — it grants the POSIX personality and (when `cmdsBlob` is given)
// the shell's PATH registry: the `__stage` ring-filter runner and any external commands. The editor
// text feeds the shell's stdin as the script. With `__stage` registered, `cat f | sort | uniq`-style
// pipelines take the concurrent ring path (detached §14 children + SharedRegion + futex); external
// commands (`primes`) spawn as detached §14 children (op 17). Returns { rv, status, stdout }.
function shellInterp(bytes, stdinBytes, cmdsBlob) {
  const p = eng.ex.temen_alloc(bytes.length);
  let stdinP = 0;
  const stdinLen = stdinBytes ? stdinBytes.length : 0;
  if (stdinLen) stdinP = eng.ex.temen_alloc(stdinLen);
  let cmdsP = 0;
  const cmdsLen = cmdsBlob ? cmdsBlob.length : 0;
  if (cmdsLen) cmdsP = eng.ex.temen_alloc(cmdsLen);
  const view = new Uint8Array(eng.memory.buffer);
  view.set(bytes, p);
  if (stdinP) view.set(stdinBytes, stdinP);
  if (cmdsP) view.set(cmdsBlob, cmdsP);
  const rv = eng.ex.temen_run_shell(p, bytes.length, stdinP, stdinLen, cmdsP, cmdsLen);
  const status = eng.ex.temen_status();
  const stdout = readModuleStdout();
  eng.ex.temen_dealloc(p, bytes.length);
  if (stdinP) eng.ex.temen_dealloc(stdinP, stdinLen);
  if (cmdsP) eng.ex.temen_dealloc(cmdsP, cmdsLen);
  return { rv, status, stdout };
}

function bashInterp(bytes, cmdBytes, binsBlob) {
  const p = eng.ex.temen_alloc(bytes.length);
  const cmdP = cmdBytes.length ? eng.ex.temen_alloc(cmdBytes.length) : 0;
  let binsP = 0;
  const binsLen = binsBlob ? binsBlob.length : 0;
  if (binsLen) binsP = eng.ex.temen_alloc(binsLen);
  const view = new Uint8Array(eng.memory.buffer);
  view.set(bytes, p);
  if (cmdP) view.set(cmdBytes, cmdP);
  if (binsP) view.set(binsBlob, binsP);
  const rv = eng.ex.temen_run_bash(p, bytes.length, cmdP, cmdBytes.length, 0, 0, binsP, binsLen);
  const status = eng.ex.temen_status();
  const stdout = readModuleStdout();
  eng.ex.temen_dealloc(p, bytes.length);
  if (cmdP) eng.ex.temen_dealloc(cmdP, cmdBytes.length);
  if (binsP) eng.ex.temen_dealloc(binsP, binsLen);
  return { rv, status, stdout };
}

// Unified batch command-shell driver (`shell` and `bash`, INVARIANTS #15 / #3364): fetches the
// shell module + its companion command registry, runs across Executor 2 parallel Workers when
// enabled (falling back to the cooperative interpreter), and renders stdout/exit status.
async function runCommandShell(c) {
  const ex = c.ex;
  const isBash = ex.kind === 'bash';
  const label = isBash ? 'bash' : 'shell';
  const rec = runStart(c, { tier: 'interpreter' });
  setState(c, 'running', `fetching ${label}…`);
  c.el.result.textContent = '';
  c.el.stdout.textContent = '';
  c.el.canvas.hidden = true;
  let bytes;
  try {
    bytes = await fetchTimed(rec, c, ex.url);
  } catch (e) {
    const hint = isBash
      ? 'bash.temen is built at deploy (GPLv3, never committed): run `node build-bash-assets.mjs`'
      : 'run `node build-onramp-assets.mjs` to generate it';
    setState(c, 'error', `${e.message} — ${hint}`);
    logTo(c, `fetch failed: ${e.message}`);
    runNote(rec, { fetchError: e.message });
    runEnd(rec, { ok: false });
    return;
  }
  logTo(c, `fetched ${ex.url}: ${bytes.length}B ${label}`);
  const cmds = [];
  for (const cmd of ex.cmds || []) {
    try {
      const cb = await fetchTimed(rec, c, cmd.url);
      cmds.push({ name: cmd.name, bytes: cb });
      if (!isBash) logTo(c, `fetched ${cmd.url}: ${cb.length}B (${cmd.name})`);
    } catch (e) {
      logTo(c, `command '${cmd.name}' unavailable (${e.message})`);
    }
  }
  if (isBash) logTo(c, `fetched /bin: ${cmds.map((x) => x.name.slice(5)).join(' ')}`);
  const cmdsBlob = packBlob(cmds);
  let script = c.editor.getValue();
  if (!isBash && !script.endsWith('\n')) script += '\n';
  const scriptBytes = new TextEncoder().encode(script);
  runNote(rec, isBash
    ? { bins: cmds.length, scriptBytes: scriptBytes.length }
    : { commands: cmds.map((x) => x.name), scriptBytes: scriptBytes.length });

  const runCoop = () => {
    const r = isBash ? bashInterp(bytes, scriptBytes, cmdsBlob) : shellInterp(bytes, scriptBytes, cmdsBlob);
    return { ...r, exitCode: isBash ? eng.ex.temen_exit_code() : r.rv };
  };
  const useParallel = !!(ex.parallel && c.el.parallel && c.el.parallel.checked && eng);
  setState(c, 'running', useParallel ? 'running (parallel Workers)…' : 'running…');
  const t0 = performance.now();
  let rv = 0, status = 0, stdout = '', exitCode = 0, tier = 'interpreter', tierups = 0;
  if (useParallel) {
    let curPar;
    try {
      curPar = await ensureParRunner();
      const opts = isBash
        ? { posix: true, argv: ['bash', '-c', script], bins: cmds.map((x) => [x.name, x.bytes]), tierup: true }
        : { shell: true, stdin: scriptBytes, bins: cmds.map((x) => [x.name, x.bytes]), tierup: true };
      const r = await curPar.run(bytes, opts);
      stdout = readParStdout(curPar.eng);
      exitCode = r.exit ?? Number(r.value ?? 0);
      rv = exitCode;
      status = r.exit !== null && r.exit !== undefined ? 5 : 0;
      tierups = r.tierups || 0;
      tier = tierups > 0 ? 'parallel+JIT' : 'parallel';
    } catch (e) {
      if (e.broken || curPar?.run?.isBroken?.()) rotateParRunner();
      logTo(c, `parallel ${label} unavailable (${e.message}); falling back to the interpreter`);
      ({ rv, status, stdout, exitCode } = runCoop());
    } finally {
      if (curPar?.run?.isBroken?.()) rotateParRunner();
    }
  } else {
    ({ rv, status, stdout, exitCode } = runCoop());
  }
  const ms = runStage(rec, `run:${tier}`, performance.now() - t0).toFixed(0);
  runTier(rec, tier);
  c.el.stdout.textContent = stdout;
  c.el.result.textContent = `${isBash ? exitCode : rv}`;
  runNote(rec, { stdoutBytes: stdout.length, ...(isBash ? { exitCode } : {}), tierups });
  if (status === 0 || status === 5) {
    const summary = isBash ? `exit ${exitCode}` : `status ${status}`;
    setState(c, 'done', `done (${tier}) · ${summary} · ${ms}ms`);
    logTo(c, `${label} run (${tier}) → ${isBash ? `exit ${exitCode}` : rv} (status ${status}) in ${ms}ms`);
    runEnd(rec, { ok: true, status, result: rv });
  } else {
    setState(c, 'error', `run failed: status ${status} (1=decode 2=unsupported 3=trap)`);
    logTo(c, `${label} run status ${status}`);
    runEnd(rec, { ok: false, status, result: rv });
  }
}

// Declarative `version: 1` Plan document card (#1717 Option C, #1807, #1721, #3364): validates
// the edited JSON plan into a verified Temen IR root guest and runs all §14 child nodes + edges.
async function runPlanCard(c) {
  const rec = runStart(c, { tier: 'interpreter', mode: 'plan-v1' });
  setState(c, 'running', 'validating plan…');
  c.el.result.textContent = '';
  c.el.stdout.textContent = '';
  c.el.canvas.hidden = true;
  const docText = c.editor.getValue();
  const check = validatePlan(eng, docText);
  if (!check.ok) {
    const msg = check.error || 'plan validation failed';
    setState(c, 'error', `plan refused: ${msg}`);
    logTo(c, `plan refused: ${msg}`);
    runNote(rec, { planError: msg });
    runEnd(rec, { ok: false });
    return;
  }
  logTo(c, `validated version-1 plan → generated ${check.rootIr.length}B verified root IR`);
  const resolvedMods = [];
  for (const mod of c.ex.modules || []) {
    if (mod && typeof mod === 'object' && typeof mod.url === 'string') {
      setState(c, 'running', `fetching ${mod.url}…`);
      try {
        resolvedMods.push(await fetchTimed(rec, c, mod.url));
      } catch (e) {
        setState(c, 'error', `fetch ${mod.url} failed: ${e.message}`);
        logTo(c, `fetch ${mod.url} failed: ${e.message}`);
        runEnd(rec, { ok: false });
        return;
      }
    } else {
      resolvedMods.push(mod);
    }
  }
  setState(c, 'running', 'running plan…');
  const t0 = performance.now();
  const out = runPlan(eng, resolvedMods, docText, null);
  const ms = runStage(rec, 'run:plan', performance.now() - t0).toFixed(0);
  c.el.stdout.textContent = out.stdout;
  c.el.result.textContent = `${out.value}`;
  if (out.status === 0 || out.status === 5) {
    setState(c, 'done', `done (plan v1) · ${ms}ms`);
    logTo(c, `plan run → ${out.value} (${out.stdout.length}B stdout) in ${ms}ms`);
    runEnd(rec, { ok: true, status: out.status, result: out.value, report: out.report });
  } else {
    const msg = out.stderr.trim() || `plan failed: status ${out.status}`;
    setState(c, 'error', msg);
    logTo(c, msg);
    runNote(rec, { planError: msg });
    runEnd(rec, { ok: false, status: out.status, report: out.report });
  }
}

// #1122 / #3362 — the **interactive bash cards**: a live `bash -i` session over the #797
// controlling terminal, running on a dedicated private-memory `card-worker.js` Worker
// (`temen_bash_coop_*`). No shared-memory allocator coupling (#2246), no 40 ms control poll
// (#2765), and real `setTimeout` timers (#2575).
async function runBashInteractive(c) {
  const ex = c.ex;
  const rec = runStart(c, { tier: 'interpreter' });
  setState(c, 'running', 'fetching bash…');
  c.el.result.textContent = '';
  c.el.stdout.textContent = '';
  c.el.canvas.hidden = true;
  if (!snapshotClient) {
    setState(c, 'error', 'card worker unavailable');
    runEnd(rec, { ok: false });
    return;
  }
  let bytes;
  try {
    bytes = await fetchTimed(rec, c, ex.url);
  } catch (e) {
    setState(c, 'error', `${e.message} — bash.temen is built at deploy (GPLv3, never committed): run \`node build-bash-assets.mjs\``);
    logTo(c, `fetch failed: ${e.message}`);
    runEnd(rec, { ok: false });
    return;
  }
  const bins = [];
  for (const cmd of ex.cmds || []) {
    try {
      bins.push({ name: cmd.name, bytes: await fetchTimed(rec, c, cmd.url) });
    } catch (e) {
      logTo(c, `command '${cmd.name}' unavailable (${e.message})`);
    }
  }
  const binsBlob = packBlob(bins);
  // A minimal TERMINAL model for the output pane (readline rung, #1496): the session's bytes are a
  // terminal stream, not plain text.
  const term = { rows: [''], row: 0, col: 0, esc: '' };
  const render = () => { c.el.stdout.textContent = term.rows.join('\n'); };
  const append = (text) => {
    for (const ch of text) {
      if (term.esc) {
        term.esc += ch;
        if (term.esc.length === 2 && ch !== '[') term.esc = '';
        else if (term.esc.length > 2 && /[@-~]/.test(ch)) {
          const n = parseInt(term.esc.slice(2, -1), 10) || 1;
          const line = term.rows[term.row];
          if (ch === 'K') term.rows[term.row] = line.slice(0, term.col);
          else if (ch === 'C') term.col = Math.min(line.length, term.col + n);
          else if (ch === 'D') term.col = Math.max(0, term.col - n);
          else if (ch === 'A') term.row = Math.max(0, term.row - n);
          else if (ch === 'B') term.row = Math.min(term.rows.length - 1, term.row + n);
          term.esc = '';
        }
        continue;
      }
      if (ch === '\x1b') term.esc = ch;
      else if (ch === '\n') {
        term.row += 1;
        term.col = 0;
        if (term.row === term.rows.length) term.rows.push('');
      } else if (ch === '\r') term.col = 0;
      else if (ch === '\b') term.col = Math.max(0, term.col - 1);
      else if (ch >= ' ' || ch === '\t') {
        const line = term.rows[term.row].padEnd(term.col);
        term.rows[term.row] = line.slice(0, term.col) + ch + line.slice(term.col + 1);
        term.col += 1;
      }
    }
    render();
  };
  const finish = (why) => {
    if (!c.bashSession) return;
    c.bashSession.close();
    c.bashSession = null;
    c.el.term.disabled = true;
    c.el.run.disabled = broken;
    c.el.stop.disabled = true;
    runEnd(rec, { ok: !why });
  };
  const workerKey = `__bash__:${c.name}`;
  const session = snapshotClient.openBash(workerKey, bytes, binsBlob.length ? binsBlob : null, {
    onOut: (text) => append(text),
    onDone: (rc) => {
      c.el.result.textContent = `${rc}`;
      setState(c, 'done', `session ended · exit ${rc}`);
      logTo(c, `bash -i session ended with exit ${rc}`);
      finish(null);
    },
    onFail: (why) => {
      setState(c, 'error', `session failed: ${why}`);
      logTo(c, `session worker: ${why}`);
      finish(why);
    },
  });
  c.bashSession = session;
  // Keystrokes reach the terminal ONE KEY AT A TIME, as bytes (readline raw mode + #797 line
  // discipline). Anything placed in the input box without key events (a test's `fill`) is flushed
  // ahead of the next key.
  const send = (arr) => session.sendKeys(Uint8Array.from(arr));
  const enc = new TextEncoder();
  const SEQ = {
    ArrowUp: '\x1b[A', ArrowDown: '\x1b[B', ArrowRight: '\x1b[C', ArrowLeft: '\x1b[D',
    Home: '\x1b[H', End: '\x1b[F', Delete: '\x1b[3~',
  };
  c.el.term.disabled = false;
  c.el.term.value = '';
  c.el.term.focus();
  c.el.term.onkeydown = (ev) => {
    const flush = () => {
      if (c.el.term.value) { send([...enc.encode(c.el.term.value)]); c.el.term.value = ''; }
    };
    const plain = !ev.ctrlKey && !ev.altKey && !ev.metaKey;
    let bytes = null;
    if (ev.key === 'Enter') bytes = [10];
    else if (ev.key === 'Backspace') bytes = [127];
    else if (ev.key === 'Tab') bytes = [9];
    else if (ev.key === 'Escape') bytes = [27];
    else if (SEQ[ev.key]) bytes = [...enc.encode(SEQ[ev.key])];
    else if (ev.ctrlKey && !ev.altKey && !ev.metaKey && /^[a-zA-Z]$/.test(ev.key)) {
      bytes = [ev.key.toLowerCase().charCodeAt(0) & 0x1f];
    } else if (plain && ev.key.length === 1) bytes = [...enc.encode(ev.key)];
    if (bytes) {
      flush();
      send(bytes);
      ev.preventDefault();
    }
  };
  c.el.run.disabled = true;
  c.el.stop.disabled = false;
  setState(c, 'running', 'session live — type at the prompt below');
  logTo(c, `bash -i session started (${bytes.length}B bash, ${bins.length} /bin commands)`);
}

// A card's Run for an on-ramp module. The "wasm-JIT" toggle (offered on the emittable guests —
// hello_c/Lua/SQLite) emits the whole `_start` and runs it on wasm near-natively, servicing the ~7%
// cross-tier helpers through the interpreter; it falls back to the interpreter if the module isn't
// emittable (runJitModule throws). Both tiers share the fixed powerbox, so the stdout is identical.
async function runModule(c) {
  const ex = c.ex;
  setState(c, 'running', 'fetching module…');
  c.el.result.textContent = '';
  c.el.stdout.textContent = '';
  c.el.canvas.hidden = true;
  const useJit = !!(ex.jit && c.el.jit && c.el.jit.checked);
  // The interpreter tier streams off the main thread by default (a worker + `runStream`); name that as
  // the expected tier so a real fall-through to the synchronous path reads as the fallback, not this.
  const interpTier = !ex.warm && snapshotClient ? 'interpreter (streamed)' : 'interpreter';
  const jitTier = snapshotClient ? 'wasm-JIT (streamed)' : 'wasm-JIT';
  const rec = runStart(c, { tier: useJit ? jitTier : interpTier });
  let bytes;
  if (!ex.url) {
    // A text-source module card (#1509, the attenuation demo): the editor holds the Temen program
    // itself, parsed like a text card and then run through this path's on-ramp powerbox (stdout /
    // stdin / exit / memory / addrspace + a named `instantiator`) on the bytecode engine — the
    // recipe a `.temen` asset gets, minus the fetch.
    setState(c, 'running', 'parsing…');
    bytes = parseGuest(c, rec, c.editor.getValue());
    if (!bytes) return;
  } else {
    try {
      bytes = await fetchTimed(rec, c, ex.url);
    } catch (e) {
      setState(c, 'error', `${e.message} — run \`node build-onramp-assets.mjs\` to generate it`);
      logTo(c, `fetch failed: ${e.message}`);
      runNote(rec, { fetchError: e.message });
      runEnd(rec, { ok: false });
      return;
    }
    logTo(c, `fetched ${ex.url}: ${bytes.length}B module`);
  }
  // An editable module reads the editor text as **stdin** (the guest evaluates it — e.g. Lua); a
  // text-source module's editor *is* the program, so it feeds no stdin.
  let stdinBytes = null;
  if (ex.editable && ex.url) {
    const enc = new TextEncoder().encode(c.editor.getValue());
    if (enc.length > 0) stdinBytes = enc;
  }
  runNote(rec, { moduleBytes: bytes.length, stdinBytes: stdinBytes ? stdinBytes.length : 0 });
  setState(c, 'running', `running…${useJit ? ' [wasm-JIT]' : ''}`);
  const t0 = performance.now();
  let rv = 0, status, tier = 'interpreter', stdout = '';
  // Warm cards run their snapshot on the dedicated **snapshot worker** (issue #804): the ~one-time warmup
  // and the eval happen off the main thread, so the UI never blocks. The worker was (usually) pre-warmed
  // on page load, so this is just an eval round-trip. A worker miss (not available, or the module isn't a
  // warm driver) leaves `status` undefined and falls through to the main-thread warm/JIT/interpreter path.
  if (ex.warm && snapshotClient) {
    try {
      const source = ex.editable ? c.editor.getValue() : '';
      if (!snapshotClient.isWarming(ex.url)) setState(c, 'running', 'warming up runtime (first Run)…');
      // Live-stream the eval's stdout to the pane as it runs (#1142); the final `stdout` still overwrites.
      c.el.stdout.textContent = '';
      const wdec = new TextDecoder();
      const r = await snapshotClient.evalWarm(ex.url, () => Promise.resolve(bytes), source, useJit,
        (chunk) => { c.el.stdout.textContent += wdec.decode(chunk, { stream: true }); });
      if (r.ok) {
        rv = r.value; status = r.status; stdout = r.stdout; tier = r.tier;
        // Observability hook (harmless): lets the browser test confirm the run actually went through the
        // worker rather than silently falling back to the main thread.
        globalThis.__snapshotWorkerRuns = (globalThis.__snapshotWorkerRuns || 0) + 1;
      } else {
        logTo(c, `snapshot worker: ${r.error}; falling back to the main thread`);
      }
    } catch (e) {
      logTo(c, `snapshot worker unavailable (${e.message}); falling back to the main thread`);
    }
  }
  if (status === undefined && useJit && ex.warm) {
    try {
      // Warm+JIT (WASM_AOT.md): evaluate the user's code on emitted wasm **over the restored warm image**
      // — the runtime init stays paid-once (the snapshot), and the eval runs on the pump: whole as a leaf
      // when the emitter takes `eval_run`, else with its eligible regions emitted (#1414 S4-3c). A
      // decline/trap throws → we fall back to the interpreter warm path below. The compiled Module is
      // cached under a key distinct from the cold `_start` module (a different emit rooted at `eval_run`).
      const needOpen = warmSessionUrl !== ex.url;
      if (needOpen) setState(c, 'running', 'warming up runtime (first Run)…');
      if (!ensureWarmSession(bytes, ex.url)) throw new Error('warm session unavailable for this module');
      status = await runWarmCoop(eng.ex, eng.memory, stdinBytes, `${ex.url}#coop`);
      rv = Number(eng.ex.temen_run_value());
      stdout = readModuleStdout();
      tier = 'warm+JIT';
    } catch (e) {
      logTo(c, `warm+JIT unavailable (${e.message}); falling back to the warm interpreter`);
      runNote(rec, { jitFallbackReason: e.message });
      status = undefined;
    }
  } else if (status === undefined && useJit) {
    // Prefer the worker (#1141): emit + run `_start` on the wasm-JIT tier off the main thread, streaming
    // stdout live. A JIT decline / worker miss falls through to the synchronous main-thread `runJitModule`.
    if (snapshotClient) {
      try {
        c.el.stdout.textContent = '';
        const jdec = new TextDecoder();
        const r = await snapshotClient.runJitStream(bytes, stdinBytes, ex.url,
          (chunk) => { c.el.stdout.textContent += jdec.decode(chunk, { stream: true }); });
        if (r.ok) {
          rv = r.value; status = r.status; stdout = r.stdout; tier = 'wasm-JIT (streamed)';
          if (r.report) runNote(rec, { report: r.report });
        } else {
          logTo(c, `wasm-JIT worker: ${r.error}; falling back`);
        }
      } catch (e) {
        logTo(c, `wasm-JIT worker unavailable (${e.message}); falling back`);
      }
    }
    if (status === undefined) {
      try {
        // Run on the emitted tier (the pump: the root whole as a leaf, else its regions); the run's end leaves
        // stdout/exit/value in the shared slots (read back via the usual accessors, exactly like the interpreter path). `temen_run_value`
        // is the guest's returned result — the same value `temen_run_onramp` returns on the interpreter, so the
        // result matches on both tiers (a trap throws → we fall back to the interpreter below).
        // Cache the compiled Module across Runs keyed by the module's content-addressed URL — the
        // emitted `_start` depends only on the module, not the editor `stdinBytes` (slice 1, WASM_AOT.md).
        status = await runJitModule(eng.ex, eng.memory, bytes, stdinBytes, ex.url);
        rv = Number(eng.ex.temen_run_value());
        stdout = readModuleStdout();
        tier = 'wasm-JIT';
      } catch (e) {
        logTo(c, `wasm-JIT module unavailable (${e.message}); falling back to the interpreter`);
        runNote(rec, { jitFallbackReason: e.message });
        status = undefined;
      }
    }
  }
  if (status === undefined && ex.warm) {
    // Warm-runtime snapshot: open the session once (the first Run pays the ~one-time runtime init), then
    // every Run restores the warm image and evaluates only. The unaccelerated fallback (checkbox off, or
    // both JIT tiers declined) — always correct, just the interpreter over the warm image.
    const needOpen = warmSessionUrl !== ex.url;
    if (needOpen) setState(c, 'running', 'warming up runtime (first Run)…');
    if (ensureWarmSession(bytes, ex.url)) {
      const r = warmEval(stdinBytes);
      rv = r.rv; status = r.status; stdout = r.stdout;
      tier = 'warm-snapshot';
    } else {
      logTo(c, 'warm-snapshot unavailable for this module; falling back to the interpreter');
      const r = moduleInterp(bytes, stdinBytes);
      rv = r.rv; status = r.status; stdout = r.stdout;
    }
  }
  // The interpreter tier streams **by default**: run off the main thread and paint each stdout chunk as
  // the guest writes it, instead of one dump at the end. A `display`-cap guest's frame comes back too, so
  // this is feature-equivalent to the main-thread path. Falls back to the synchronous `moduleInterp` when
  // there's no worker (e.g. the page lacks cross-origin isolation).
  if (status === undefined && snapshotClient && !useJit) {
    try {
      c.el.stdout.textContent = '';
      const dec = new TextDecoder();
      const r = await snapshotClient.runStream(bytes, stdinBytes, (chunk) => {
        c.el.stdout.textContent += dec.decode(chunk, { stream: true });
      });
      if (r.ok) {
        rv = r.value; status = r.status; stdout = r.stdout; tier = 'interpreter (streamed)';
        if (r.fb) presentFrameData(c, r.fb.w, r.fb.h, r.fb.rgba);
        if (r.report) runNote(rec, { report: r.report });
      } else {
        logTo(c, `stream worker: ${r.error}; falling back to the main thread`);
      }
    } catch (e) {
      logTo(c, `stream worker unavailable (${e.message}); falling back to the main thread`);
    }
  }
  if (status === undefined) {
    const r = moduleInterp(bytes, stdinBytes);
    rv = r.rv; status = r.status; stdout = r.stdout;
    // A framebuffer guest (gradient) presents through the interpreter path; the emittable JIT guests
    // above are stdout-only, so only the interpreter path blits a frame.
    presentFrame(c, eng.ex.temen_framebuffer_width(), eng.ex.temen_framebuffer_height());
  }
  runStage(rec, `run:${tier}`, performance.now() - t0);
  runTier(rec, tier);
  const ms = (performance.now() - t0).toFixed(0);
  c.el.stdout.textContent = stdout;
  c.el.result.textContent = `${rv}`;
  runNote(rec, { stdoutBytes: stdout.length });
  // 0 = OK, 5 = clean Exit; anything else is a decode error / trap / unsupported.
  if (status === 0 || status === 5) {
    setState(c, 'done', `done (${tier}) · status ${status} · ${ms}ms`);
    logTo(c, `module run (${tier}) → ${rv} (status ${status}) in ${ms}ms`);
    runEnd(rec, { ok: true, status, result: rv });
  } else {
    setState(c, 'error', `run failed: status ${status} (1=decode 2=unsupported 3=trap)`);
    logTo(c, `module run (${tier}) status ${status}`);
    runEnd(rec, { ok: false, status, result: rv });
  }
}

// The **prebuilt C units** every C card program links, resident for the life of the page: the libc
// (`pg_libc.temeno`, #1392 — the seeded headers' bodies, compiled once at build time by
// `browser/src/genlibc.rs`, where they used to be re-compiled into every program on every Run: a `printf`
// program took ~9 s) and the heap (`pg_heap.temeno`, #2172 — dlmalloc built by clang from
// `browser/playground-heap/pg_heap.c`). The user's C is compiled *decls-only* against the headers'
// prototypes (`CHIBICC_PROGRAM_UNIT` = flags bit 1) and linked against both, in this order.
//
// A program cannot run without them (the heap is defined nowhere else), so an absent or stale asset —
// wire drift: `temen_link_lib_open` declines it — fails the run and names the fix.
const PG_UNIT_URLS = ['./assets/pg_libc.temeno', './assets/pg_heap.temeno'];
let pgUnits = null; // the resident handles, in link order, once every unit is open
async function openPgUnits(rec, c) {
  if (pgUnits) return pgUnits;
  const handles = [];
  try {
    for (const url of PG_UNIT_URLS) {
      const bytes = await fetchTimed(rec, c, url);
      const p = eng.ex.temen_alloc(bytes.length);
      new Uint8Array(eng.memory.buffer).set(bytes, p);
      const h = eng.ex.temen_link_lib_open(p, bytes.length);
      eng.ex.temen_dealloc(p, bytes.length);
      if (h < 0) throw new Error(`${baseName(url)} declined: ${linkFailure()}`);
      handles.push(h);
    }
  } catch (e) {
    handles.forEach((h) => eng.ex.temen_link_lib_close(h));
    throw new Error(`prebuilt C units unavailable: ${e.message} — stale assets? ` +
      'rebuild them with scripts/rebuild-assets.sh');
  }
  pgUnits = handles;
  return handles;
}

// Link a program unit (`unit`, chibicc's emitted IR text as bytes) against the resident C units, entering
// at `main`, with one of the multi-library entries: `temen_link_encode_libs` (module bytes, for the
// wasm-JIT) or `temen_link_text_libs` (IR text, to debug), which return their status (0 = linked) and
// leave the result on the stdout stash; or `temen_link_run_libs`, which runs the program on the
// interpreter with no stdin (its last two params; the other entries take six) and returns `main`'s value.
function linkPgProgram(link, handles, unit) {
  const entry = new TextEncoder().encode('main');
  const hp = eng.ex.temen_alloc(4 * handles.length);
  const up = eng.ex.temen_alloc(unit.length);
  const ep = eng.ex.temen_alloc(entry.length);
  const dv = new DataView(eng.memory.buffer);
  handles.forEach((h, i) => dv.setInt32(hp + 4 * i, h, true));
  const view = new Uint8Array(eng.memory.buffer);
  view.set(unit, up);
  view.set(entry, ep);
  const r = link(hp, handles.length, up, unit.length, ep, entry.length, 0, 0);
  eng.ex.temen_dealloc(hp, 4 * handles.length);
  eng.ex.temen_dealloc(up, unit.length);
  eng.ex.temen_dealloc(ep, entry.length);
  return r;
}

// A `//// child: NAME.c` line (#2219) starts a program of its own: everything below it, up to the next
// such line, is NAME.c, with its own `//// file:` siblings. The page compiles each child as its own
// program and grants it to the card's run as a `Module` named NAME (without the `.c`), which the program
// above the first marker spawns. Returns that program's text and the children.
function splitChildren(text) {
  const parts = text.split(/^[ \t]*\/\/\/\/[ \t]*child:[ \t]*(\S+?)[ \t]*$/im);
  const children = [];
  for (let i = 1; i < parts.length; i += 2) {
    children.push({ name: parts[i].replace(/\.c$/i, ''), src: parts[i + 1].replace(/^\r?\n/, '') });
  }
  return { parent: parts[0], children };
}

// Pass 1 for one program: run chibicc over `srcBytes` — on the wasm-JIT when `useJit` (`runJitCompiler`:
// the cdylib seeds the memfs + argv and emits `_start`), else, or when that emit is unavailable, on the
// bytecode interpreter. Both leave the emitted IR text on the stdout stash, read here. `flags` selects
// `-g` and the program-unit mode.
async function compileC(c, rec, compiler, srcBytes, flags, useJit) {
  let status, tier = 'interpreter';
  if (useJit) {
    try {
      // chibicc's emitted `_start` is independent of the source and the flags (both are fed via the memfs
      // and argv, not baked into the code), so cache it under a stable key — every compile reuses it.
      status = await runJitCompiler(eng.ex, eng.memory, compiler, srcBytes, flags, 'chibicc-compiler');
      tier = 'wasm-JIT';
    } catch (e) {
      logTo(c, `wasm-JIT compile unavailable (${e.message}); falling back to the interpreter`);
      runNote(rec, { compileJitFallbackReason: e.message });
    }
  }
  if (status === undefined) {
    // Alloc both buffers before writing (temen_alloc may detach linear memory), pass an empty header
    // image (0,0), and run chibicc on the interpreter.
    const p = eng.ex.temen_alloc(compiler.length);
    const sp = eng.ex.temen_alloc(srcBytes.length);
    const view = new Uint8Array(eng.memory.buffer);
    view.set(compiler, p);
    view.set(srcBytes, sp);
    eng.ex.temen_run_onramp_fs(p, compiler.length, 0, 0, sp, srcBytes.length, flags);
    status = eng.ex.temen_status();
    eng.ex.temen_dealloc(p, compiler.length);
    eng.ex.temen_dealloc(sp, srcBytes.length);
  }
  return { status, tier, ir: readModuleStdout(), stderr: readModuleStderr() };
}

// A child's compiled IR by its flags and source, for the page: a Run recompiles only the children that
// changed. A few entries are plenty for the cards; the oldest goes first.
const childIrCache = new Map();
const CHILD_IR_CACHE_MAX = 16;

// Link a child program unit against the resident C units as a §14 child and stage it under `name` for
// the next run (`temen_link_child_libs`). Returns 0, else a negative status.
function linkPgChild(handles, name, unit) {
  const nameBytes = new TextEncoder().encode(name);
  const hp = eng.ex.temen_alloc(4 * handles.length);
  const up = eng.ex.temen_alloc(unit.length);
  const np = eng.ex.temen_alloc(nameBytes.length);
  const dv = new DataView(eng.memory.buffer);
  handles.forEach((h, i) => dv.setInt32(hp + 4 * i, h, true));
  const view = new Uint8Array(eng.memory.buffer);
  view.set(unit, up);
  view.set(nameBytes, np);
  const r = eng.ex.temen_link_child_libs(hp, handles.length, up, unit.length, np, nameBytes.length);
  eng.ex.temen_dealloc(hp, 4 * handles.length);
  eng.ex.temen_dealloc(up, unit.length);
  eng.ex.temen_dealloc(np, nameBytes.length);
  return r;
}

// Stage every child for the run about to start, which takes them (`grant_onramp_caps`), so each run
// attempt stages them again. Returns an error message, or null.
function stageChildren(handles, kids) {
  eng.ex.temen_onramp_stage_clear();
  for (const k of kids) {
    if (linkPgChild(handles, k.name, k.unit) !== 0) {
      eng.ex.temen_onramp_stage_clear();
      return `link of child ${k.name}.c failed: ${linkFailure()}`;
    }
  }
  return null;
}

// The in-browser C compiler (SELFHOST_C.md §7 step 5) — two Temen passes in the sandbox:
//   1. compile: run `chibicc.temen` over the editor's C, seeded on an `fs` cap at `/in.c`
//      (`temen_run_onramp_fs`), and capture the emitted TEMEN-IR *text* on stdout;
//   2. link + run: the emitted program unit links against the resident prebuilt C units and runs — on
//      the wasm-JIT as module bytes (`temen_link_encode_libs`), on the interpreter in one call
//      (`temen_link_run_libs`) — and the result is `main`'s return value.
// Pass 1 (running chibicc) is the slow part, so it takes the "wasm-JIT" toggle: chibicc's whole
// `_start` emits to wasm (333 funcs; the cap-call/float helpers bounce cross-tier), running the compile
// several× faster than the bytecode interpreter — with a fallback to `temen_run_onramp_fs` if the emit is
// ever unavailable. Both tiers share the fixed powerbox + the same seeded memfs, so the emitted IR is
// byte-identical (gated by `coop_open_fs_compiles_c_with_chibicc_as_a_root_leaf`). Header-free sources
// compile with an empty header image; the demo corpus is return-value programs whose result is the
// value shown.
async function runChibicc(c) {
  const ex = c.ex;
  setState(c, 'running', 'fetching compiler…');
  c.el.result.textContent = '';
  c.el.stdout.textContent = '';
  c.el.canvas.hidden = true;
  const useJit = !!(ex.jit && c.el.jit && c.el.jit.checked);
  const rec = runStart(c, { tier: useJit ? 'wasm-JIT' : 'interpreter' });
  let compiler;
  try {
    compiler = await fetchTimed(rec, c, ex.url);
  } catch (e) {
    setState(c, 'error', `${e.message} — run \`node build-onramp-assets.mjs\` to generate it`);
    logTo(c, `fetch failed: ${e.message}`);
    runNote(rec, { fetchError: e.message });
    runEnd(rec, { ok: false });
    return;
  }
  // `//// child: NAME.c` markers (#2219) split off the programs the card's program spawns.
  const { parent, children } = splitChildren(c.editor.getValue());
  const srcBytes = new TextEncoder().encode(parent);
  if (srcBytes.length === 0) { setState(c, 'error', 'empty source'); runEnd(rec, { ok: false }); return; }

  // Pass 1 — compile (`compileC`): on the wasm-JIT when its toggle is on, else on the bytecode
  // interpreter. Both leave the emitted IR text on the stdout stash.
  setState(c, 'running', `compiling…${useJit ? ' [wasm-JIT]' : ''}`);
  // `-g` iff the card's "debug info" checkbox is ticked (else clean, fast IR — see `temen_run_onramp_fs`).
  const gOn = c.el.gflag && c.el.gflag.checked ? 1 : 0;
  // Separate compilation (#1392): compile the user's TU as a *program unit* against libc declarations
  // only, and link it against the resident prebuilt C units.
  let units;
  try {
    units = await openPgUnits(rec, c);
  } catch (e) {
    setState(c, 'error', e.message);
    logTo(c, e.message);
    runEnd(rec, { ok: false });
    return;
  }
  const flags = gOn | 2 /* CHIBICC_PROGRAM_UNIT */;
  runNote(rec, { srcBytes: srcBytes.length, debugInfo: !!gOn });
  const tCompile = performance.now();
  const compiled = await compileC(c, rec, compiler, srcBytes, flags, useJit);
  const { status: cstatus, tier: compileTier, ir, stderr: cstderr } = compiled;
  const compileMs = runStage(rec, `compile:${compileTier}`, performance.now() - tCompile);
  // The headline tier is where the *compiler* ran (the wasm-JIT showcase); a wasm-JIT→interpreter note
  // here means the compile emit was unavailable. The compiled program always runs on the interpreter
  // oracle (pass 3), shown separately in the stage split.
  runTier(rec, compileTier);
  c.el.stdout.textContent = ir; // show the emitted Temen IR
  runNote(rec, { compileTier, irBytes: ir.length });
  logTo(c, `compiled (${compileTier}): ${srcBytes.length}B C → ${ir.length}B Temen IR` +
    ` (program unit) in ${compileMs.toFixed(0)}ms (status ${cstatus})`);
  if ((cstatus !== 0 && cstatus !== 5) || ir.length === 0) {
    setState(c, 'error', `compile failed: status ${cstatus}${cstderr ? ` — ${cstderr.trim()}` : ''}`);
    runEnd(rec, { ok: false, status: cstatus });
    return;
  }
  // The children: each its own program, compiled once per page while its source is unchanged.
  const kids = [];
  for (const ch of children) {
    const key = `${flags}\0${ch.src}`;
    let kir = childIrCache.get(key);
    if (kir === undefined) {
      const tChild = performance.now();
      const k = await compileC(c, rec, compiler, new TextEncoder().encode(ch.src), flags, useJit);
      if ((k.status !== 0 && k.status !== 5) || k.ir.length === 0) {
        setState(c, 'error', `compile of child ${ch.name}.c failed: status ${k.status}` +
          `${k.stderr ? ` — ${k.stderr.trim()}` : ''}`);
        runEnd(rec, { ok: false, status: k.status });
        return;
      }
      kir = k.ir;
      childIrCache.set(key, kir);
      if (childIrCache.size > CHILD_IR_CACHE_MAX) childIrCache.delete(childIrCache.keys().next().value);
      const ms = runStage(rec, `compile-child:${k.tier}`, performance.now() - tChild);
      logTo(c, `compiled child ${ch.name}.c (${k.tier}): ${kir.length}B Temen IR in ${ms.toFixed(0)}ms`);
    } else {
      logTo(c, `child ${ch.name}.c is unchanged: its compile is reused`);
    }
    kids.push({ name: ch.name, unit: new TextEncoder().encode(kir) });
  }
  // The run about to start takes the children, so each attempt stages them.
  const stage = () => {
    const err = stageChildren(units, kids);
    if (err) {
      setState(c, 'error', err);
      runEnd(rec, { ok: false });
    }
    return !err;
  };

  // Pass 2 — for the wasm-JIT, **link** the emitted program unit against the resident units into a
  // runnable module (`temen_link_encode_libs`: `_start` synthesized, verified, encoded). It stays binary
  // throughout — no text round trip for the linked libc.
  const unit = new TextEncoder().encode(ir);
  let parsed = null;
  if (useJit) {
    const tEncode = performance.now();
    if (linkPgProgram(eng.ex.temen_link_encode_libs, units, unit) !== 0) {
      setState(c, 'error', `link failed: ${linkFailure()}`);
      runEnd(rec, { ok: false });
      return;
    }
    parsed = readModuleStdoutBytes();
    runStage(rec, 'link', performance.now() - tEncode);
    runNote(rec, { moduleBytes: parsed.length });
  }

  // Pass 3 — run the compiled .temen artifact. It rides the wasm-JIT too (not just the compiler): the
  // runner now reports the guest's returned value (`temen_run_value`, matching the interpreter oracle) and
  // reports a trap as a trap — so `runJitModule` throws on a trap and we fall back to the interpreter,
  // which runs it correctly. A clean JIT run is byte-identical to the oracle (INVARIANT 9). The
  // interpreter links and runs in one call (`temen_link_run_libs`, so its stage includes the link): the
  // engine keeps the resident units laid out and their compiled functions for the page (#2168).
  const tRun = performance.now();
  let r, runTierName = 'interpreter';
  if (parsed) {
    if (!stage()) return;
    try {
      const status = await runJitModule(eng.ex, eng.memory, parsed, null);
      r = { rv: Number(eng.ex.temen_run_value()), status, stdout: readModuleStdout() };
      runTierName = 'wasm-JIT';
    } catch (e) {
      logTo(c, `wasm-JIT run of compiled program declined (${e.message}); running it on the interpreter`);
      runNote(rec, { runJitDeclined: e.message });
    }
  }
  if (!r) {
    if (!stage()) return;
    const rv = linkPgProgram(eng.ex.temen_link_run_libs, units, unit);
    // On a failure the stderr slot says why: the run's own stderr, or the link's reason (#2297).
    r = { rv, status: eng.ex.temen_status(), stdout: readModuleStdout(), stderr: readModuleStderr() };
  }
  eng.ex.temen_onramp_stage_clear(); // what a run that never started left staged
  // What the host noted about the run (#2219): a spawn refused for the import nothing satisfied.
  const notes = readRunNotes();
  if (notes) logTo(c, `host notes:\n${notes}`);
  const runMs = runStage(rec, `run:${runTierName}`, performance.now() - tRun);
  runNote(rec, { runTier: runTierName, compileMs: +compileMs.toFixed(1), runMs: +runMs.toFixed(1), progStdoutBytes: (r.stdout || '').length });
  c.el.result.textContent = `${r.rv}`;
  // The stdout pane shows the compiled program's OUTPUT (what a `printf` writes through the
  // powerbox's ambient `write`), with the emitted Temen IR below it as a divider-separated section —
  // so both the payoff and "look, real IR" are visible. A pure return-value program shows just IR.
  const progOut = r.stdout || '';
  const irLabel = `compiled to ${ir.length} B of Temen IR (a program unit — the libc and heap are prebuilt and linked)`;
  const irSection = `${'─'.repeat(18)} ${irLabel} ${'─'.repeat(18)}\n${ir}`;
  const notesSection = notes ? `${'─'.repeat(18)} host notes ${'─'.repeat(18)}\n${notes}\n` : '';
  c.el.stdout.textContent = (progOut ? `${progOut}\n` : '') + notesSection + irSection;
  // Status line now shows the compile/run split by tier, so "where the time went" is visible on-page.
  const split = `compile ${compileMs.toFixed(0)}ms (${compileTier}) · run ${runMs.toFixed(0)}ms (${runTierName})`;
  if (r.status === 0 || r.status === 5) {
    setState(c, 'done', `compiled & ran · returned ${r.rv} · ${split}`);
    logTo(c, `ran compiled program (${runTierName}) → ${r.rv} (status ${r.status}) in ${runMs.toFixed(0)}ms`);
    runEnd(rec, { ok: true, status: r.status, result: r.rv });
  } else {
    const why = (r.stderr || '').trim();
    setState(c, 'error', `compiled program failed: status ${r.status} (1=decode 2=unsupported 3=trap)` +
      (why ? ` — ${why}` : ''));
    logTo(c, `compiled program status ${r.status}`);
    runEnd(rec, { ok: false, status: r.status, result: r.rv });
  }
}

// The **self-host** card (SELFHOST_C.md §7 step 5 — the capstone): chibicc compiles its *own* source in
// the browser. Fetch `chibicc.temen` + the committed closure image (its cc1 TU sources + the ~96-file
// glibc header closure `chibicc.h` pulls, + the self-host prelude), then run `chibicc.temen
// --emit-object <selected TU>` over that memfs — chibicc compiling its own tokenizer / parser / codegen
// into a linkable TEMEN-IR object, client-side. On the wasm-JIT every TU (giants included) compiles in a
// few hundred ms; a bytecode fallback covers a missing emit. The emitted object IR shows in the pane.
async function runSelfhost(c) {
  const ex = c.ex;
  setState(c, 'running', 'fetching compiler + sources…');
  c.el.result.textContent = '';
  c.el.stdout.textContent = '';
  c.el.canvas.hidden = true;
  const useJit = !!(ex.jit && c.el.jit && c.el.jit.checked);
  const rec = runStart(c, { tier: useJit ? 'wasm-JIT' : 'interpreter' });
  let compiler, image;
  try {
    compiler = await fetchTimed(rec, c, ex.url);
    image = await fetchTimed(rec, c, ex.image);
  } catch (e) {
    setState(c, 'error', `${e.message} — run \`node build-selfhost-assets.mjs\` to generate the closure image`);
    logTo(c, `fetch failed: ${e.message}`);
    runNote(rec, { fetchError: e.message });
    runEnd(rec, { ok: false });
    return;
  }
  // The chosen TU (its memfs-relative path) — the dropdown, or the first TU if the control is absent.
  const tu = c.el.tu ? c.el.tu.value : `frontend/chibicc/${ex.tus[0]}`;
  const tuBytes = new TextEncoder().encode(tu);
  const short = tu.split('/').pop();
  setState(c, 'running', `compiling ${short}…${useJit ? ' [wasm-JIT]' : ''}`);
  const gOn = c.el.gflag && c.el.gflag.checked ? 1 : 0;
  runNote(rec, { tu: short, debugInfo: !!gOn });
  const tCompile = performance.now();
  let cstatus, tier = 'interpreter';
  if (useJit) {
    try {
      cstatus = await runJitSelfhost(eng.ex, eng.memory, compiler, image, tuBytes, gOn, 'chibicc-selfhost');
      tier = 'wasm-JIT';
    } catch (e) {
      logTo(c, `wasm-JIT self-host unavailable (${e.message}); falling back to the interpreter`);
      runNote(rec, { jitFallbackReason: e.message });
      cstatus = undefined;
    }
  }
  if (cstatus === undefined) {
    // Alloc all three buffers before writing (temen_alloc may detach linear memory), then run on bytecode.
    const p = eng.ex.temen_alloc(compiler.length);
    const ip = eng.ex.temen_alloc(image.length);
    const tp = eng.ex.temen_alloc(tuBytes.length);
    const view = new Uint8Array(eng.memory.buffer);
    view.set(compiler, p);
    view.set(image, ip);
    view.set(tuBytes, tp);
    eng.ex.temen_selfhost_emit_object_fs(p, compiler.length, ip, image.length, tp, tuBytes.length, gOn);
    cstatus = eng.ex.temen_status();
    eng.ex.temen_dealloc(p, compiler.length);
    eng.ex.temen_dealloc(ip, image.length);
    eng.ex.temen_dealloc(tp, tuBytes.length);
  }
  const compileMs = runStage(rec, `compile:${tier}`, performance.now() - tCompile);
  runTier(rec, tier);
  const obj = readModuleStdout();
  const cstderr = readModuleStderr();
  const ms = compileMs.toFixed(0);
  runNote(rec, { objectBytes: obj.length });
  logTo(c, `self-host (${tier}): ${short} → ${obj.length}B object IR in ${ms}ms (status ${cstatus})`);
  if ((cstatus !== 0 && cstatus !== 5) || obj.length === 0) {
    c.el.stdout.textContent = obj;
    setState(c, 'error', `compile failed: status ${cstatus}${cstderr ? ` — ${cstderr.trim()}` : ''}`);
    runEnd(rec, { ok: false, status: cstatus });
    return;
  }
  const bar = '─'.repeat(12);
  c.el.stdout.textContent =
    `${bar} chibicc compiled its own ${short} → ${obj.length} B linkable TEMEN-IR object (${tier}) ${bar}\n${obj}`;
  c.el.result.textContent = `${obj.length} B`;
  setState(c, 'done', `compiled ${short} (${tier}) · ${obj.length} B object · ${ms}ms`);
  runEnd(rec, { ok: true, status: cstatus, result: `${obj.length} B object` });
}

// Compile a **whole Nim program** in the browser with nimony's own driver, and run it (#958, #763). The
// card's one asset is nimony's toolchain (`nimony.blob.gz`, `nimToolchain`); `nimCompileRun` runs
// `nimony t -r --novalidate --isMain prog.nim` over it, one POSIX process tree: the tree on the
// interpreter, each leaf process (nifler2, shoggoth, the program) on emitted wasm, and temen-link natively. It runs on the
// nim worker, so a build (or a program that never returns) stalls only that worker; a page without one
// runs it on the main thread.
let nimMainToolchain = null; // the main thread's `nimToolchain`, when there is no nim worker
async function runNimc(c) {
  const ex = c.ex;
  setState(c, 'running', 'fetching toolchain…');
  c.el.result.textContent = '';
  c.el.stdout.textContent = '';
  c.el.canvas.hidden = true;
  const rec = runStart(c, { tier: 'interpreter' });
  // Fetched and inflated once: the worker keeps the toolchain, so later Runs ship only the source.
  const getAssets = async () => {
    const gz = await fetchTimed(rec, c, ex.url);
    const bundle = await gunzip(gz);
    logTo(c, `nimony.blob.gz: ${gz.length}B → ${bundle.length}B toolchain (inflated)`);
    return { bundle };
  };
  const source = c.editor.getValue();
  const useParallel = !!(ex.parallel && c.el.parallel && c.el.parallel.checked && eng);
  nimPrewarmed = true; // a Run warms the toolchain itself: a pre-warm not yet started would only queue
  setState(c, 'running', useParallel
    ? 'compiling & running Nim on parallel Workers (nifler2 → nimsem → hexer → temen-link)…'
    : 'compiling Nim with nimony (nifler2 → nimsem → hexer → temen-link), then running it…');
  const t0 = performance.now();
  let r;
  let ranParallel = false;
  try {
    if (useParallel) {
      let curPar;
      try {
        curPar = await ensureParRunner();
        nimMainToolchain ??= nimToolchain((await getAssets()).bundle);
        r = await nimCompileRunParallel(curPar.eng, curPar.run, nimMainToolchain, source);
        ranParallel = true;
      } catch (e) {
        if (e.broken || curPar?.run?.isBroken?.()) rotateParRunner();
        logTo(c, `parallel Nim build unavailable (${e.message}); falling back to the cooperative pump`);
        r = null;
      } finally {
        if (curPar?.run?.isBroken?.()) rotateParRunner();
      }
    }
    if (!r) {
      if (snapshotClient) {
        // A fresh Run first cancels a still-running one (terminating its worker), so a program that
        // never returns cannot wedge the card.
        snapshotClient.cancelNim();
        r = await snapshotClient.nimCompile(getAssets, source);
        if (!r.ok) throw new Error(r.error || 'nim worker unavailable');
      } else {
        nimMainToolchain ??= nimToolchain((await getAssets()).bundle);
        r = await nimCompileRun(eng.ex, eng.memory, nimMainToolchain, source);
      }
    }
  } catch (e) {
    setState(c, 'error', `${e.message} — run \`ONLY=nim_card bash scripts/rebuild-assets.sh\` to build the toolchain`);
    logTo(c, `compile failed: ${e.message}`);
    runNote(rec, { fetchError: e.message });
    runEnd(rec, { ok: false });
    return;
  }
  const ms = runStage(rec, 'compile+run', performance.now() - t0).toFixed(0);
  const tier = ranParallel ? (r.leaves > 0 ? 'parallel+JIT' : 'parallel') : (r.leaves > 0 ? 'wasm-jit' : 'interpreter');
  runTier(rec, tier);
  runNote(rec, { leaves: r.leaves, resumes: r.resumes, parallel: ranParallel });
  logTo(c, `compile+run (${tier}) → status ${r.status}, exit ${r.exit}, ${r.stdout.length}B stdout in ${ms}ms; ` +
    `${r.leaves} processes ran on emitted wasm (${r.resumes} parked calls resumed)`);
  if (!r.built) {
    // Nothing was linked: what the build printed is nimony's diagnostics.
    const diag = `${r.stdout}${r.stderr}`;
    c.el.stdout.textContent = diag;
    setState(c, 'error', `compile failed${diag ? ` — ${diag.trim().split('\n')[0]}` : ''}`);
    runEnd(rec, { ok: false, status: r.status });
    return;
  }
  const bar = '─'.repeat(10);
  c.el.stdout.textContent = `${bar} your Nim, compiled by nimony on the Temen and run — stdout ${bar}\n${r.stdout}` +
    (r.stderr ? `${bar} stderr ${bar}\n${r.stderr}` : '');
  c.el.result.textContent = `${r.stdout.length} B stdout`;
  const ok = r.exit === 0;
  setState(c, ok ? 'done' : 'error', ok
    ? `compiled + ran your Nim (${tier}) · ${r.stdout.length} B stdout · ${ms}ms`
    : `compiled your Nim; the program exited ${r.exit}`);
  runEnd(rec, { ok, status: r.status, result: `${r.stdout.length} B stdout` });
}

// The Postgres session's stdout, with `postgres --single`'s raw debug-tuple result blocks reformatted
// into psql-style aligned tables (`pg-format.js`). Prompts/banner/notices pass through untouched.
function readPgStdout() {
  return formatPgOutput(readModuleStdout());
}

// ---- IndexedDB: one byte-blob store, two features -------------------------------------------------
// Two things on this page outlive a reload — the Postgres data dir and a reactor save-state — and both
// want the same three operations over the same kind of value: get / put / delete a byte blob under a
// string key. So this is one helper parameterized by (database, store) rather than a copy per feature
// (INVARIANTS #15). Reads are best-effort (no IndexedDB in private mode ⇒ `null`, i.e. "nothing saved");
// writes surface their error, because a save the user asked for silently not happening is a lie.
function idbOpen(dbName, store) {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(dbName, 1);
    req.onupgradeneeded = () => req.result.createObjectStore(store);
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
  });
}
async function idbGet(dbName, store, key) {
  try {
    const db = await idbOpen(dbName, store);
    return await new Promise((resolve, reject) => {
      const r = db.transaction(store, 'readonly').objectStore(store).get(key);
      r.onsuccess = () => resolve(r.result || null);
      r.onerror = () => reject(r.error);
    });
  } catch {
    return null;
  }
}
async function idbPut(dbName, store, key, bytes) {
  const db = await idbOpen(dbName, store);
  return new Promise((resolve, reject) => {
    const tx = db.transaction(store, 'readwrite');
    tx.objectStore(store).put(bytes, key);
    tx.oncomplete = () => resolve();
    tx.onerror = () => reject(tx.error);
  });
}
async function idbDel(dbName, store, key) {
  try {
    const db = await idbOpen(dbName, store);
    await new Promise((resolve) => {
      const tx = db.transaction(store, 'readwrite');
      tx.objectStore(store).delete(key);
      tx.oncomplete = resolve;
      tx.onerror = resolve;
    });
  } catch {
    /* nothing to clear */
  }
}

// ---- persistent Postgres storage (IndexedDB) -----------------------------------------------------
// The live backend's data dir is an in-memory `mem_fs`; on its own it evaporates when the page unloads.
// After each query we snapshot that fs (`temen_pg_snapshot` → an `temen_fs` data image) and stash the image
// in IndexedDB; the next session boots from the saved image instead of the pristine one — so a table you
// CREATE (and its rows) survive a full page reload, recovered by Postgres' own startup recovery over the
// snapshot. Keyed per module URL so distinct builds don't collide. All best-effort: any storage failure
// just logs and the session keeps running in memory.
const PG_DB = 'temen-pg';
const PG_STORE = 'sessions';
const pgKey = (c) => c.ex.url;
const pgWorkerKey = (c) => `__pg__:${c.ex.url}`;
const pgLoad = (key) => idbGet(PG_DB, PG_STORE, key);
const pgSave = (key, bytes) => idbPut(PG_DB, PG_STORE, key, bytes);
const pgClear = (key) => idbDel(PG_DB, PG_STORE, key);
// Snapshot the live session's data dir and persist it, **coalescing** concurrent saves: at most one IDB
// write is in flight; a query that lands mid-write just marks the card dirty and re-saves once it drains.
function persistPg(c) {
  if (!c.pgSession) return;
  if (c.pgSaving) {
    c.pgDirty = true;
    return;
  }
  c.pgSaving = true;
  const epoch = c.pgEpoch || 0;
  c.pgSavePromise = (async () => {
    let bytes;
    try {
      if (c.pgWorkerKey && snapshotClient) {
        const snap = await snapshotClient.pgSnapshot(c.pgWorkerKey);
        if (!snap.ok || !snap.bytes || (c.pgEpoch || 0) !== epoch) return;
        bytes = snap.bytes;
      } else {
        if (eng.ex.temen_pg_snapshot() !== 0) return;
        const p = eng.ex.temen_pg_snapshot_ptr();
        const l = eng.ex.temen_pg_snapshot_len();
        if (!p || !l) return;
        bytes = new Uint8Array(eng.memory.buffer, p, l).slice();
      }
    } catch (e) {
      logTo(c, `snapshot failed: ${e.message}`);
      return;
    }
    if ((c.pgEpoch || 0) !== epoch) return;
    try {
      await pgSave(pgKey(c), bytes);
    } catch (e) {
      logTo(c, `session save failed: ${e.message}`);
    }
  })().finally(() => {
    c.pgSaving = false;
    c.pgSavePromise = null;
    if (c.pgDirty && (c.pgEpoch || 0) === epoch) {
      c.pgDirty = false;
      persistPg(c);
    }
  });
}

// PostgreSQL as a **live interactive session** (the `temen_pg_open`/`_query`/`_close` path), running
// inside a dedicated private-memory `card-worker.js` (#3362, #2575) so the multi-second boot and
// queries never freeze the UI and timed waits honor real wall-clock time.
async function runPg(c) {
  const ex = c.ex;
  const rec = runStart(c, { tier: 'interpreter' });
  c.el.result.textContent = '';
  c.el.canvas.hidden = true;
  // `\reset` (a bare meta-command in the editor): drop the saved database and close any live session, so
  // the next Run boots from the pristine image. The way back to a clean slate once a session persists.
  if (c.editor.getValue().trim() === '\\reset') {
    setState(c, 'running', 'clearing saved database…');
    c.pgEpoch = (c.pgEpoch || 0) + 1;
    c.pgDirty = false;
    if (c.pgSession) {
      if (c.pgWorkerKey && snapshotClient) {
        await snapshotClient.pgClose(c.pgWorkerKey);
        c.pgWorkerKey = null;
      } else {
        eng.ex.temen_pg_close();
      }
      c.pgSession = false;
      c.el.stop.disabled = true;
    }
    if (c.pgSavePromise) await c.pgSavePromise;
    await pgClear(pgKey(c));
    setState(c, 'done', 'saved database cleared — the next Run boots a fresh cluster');
    logTo(c, 'reset: cleared the saved session');
    c.el.run.disabled = broken;
    runNote(rec, { action: 'reset' });
    runEnd(rec, { ok: true });
    return;
  }
  // 1) Open the session on the first Run. Prefer a **saved** snapshot (a prior session's data dir,
  //    persisted in IndexedDB) over the pristine image, so a page reload resumes where you left off.
  if (!c.pgSession) {
    setState(c, 'running', 'fetching module + image…');
    c.el.stdout.textContent = '';
    let modBytes, imgBytes, restored = false;
    try {
      modBytes = await fetchTimed(rec, c, ex.url);
      const saved = await pgLoad(pgKey(c));
      if (saved) {
        imgBytes = saved instanceof Uint8Array ? saved : new Uint8Array(saved);
        restored = true;
        rec.assets.push({ name: 'saved-image (IndexedDB)', bytes: imgBytes.length, cached: true });
      } else {
        imgBytes = await fetchTimed(rec, c, ex.image);
      }
    } catch (e) {
      setState(c, 'error', `${e.message} — run \`node build-pg-assets.mjs\` to stage the Postgres artifacts`);
      logTo(c, `fetch failed: ${e.message}`);
      runNote(rec, { fetchError: e.message });
      runEnd(rec, { ok: false });
      return;
    }
    runNote(rec, { restored });
    setState(c, 'running', restored
      ? 'restoring your saved database… (first Run only — a few seconds)'
      : 'booting postgres… (first Run only — a few seconds; later queries are instant)');
    c.el.run.disabled = true;
    try {
      let rc, status, stdout, bootMs;
      if (snapshotClient) {
        const wKey = pgWorkerKey(c);
        const r = await snapshotClient.pgOpen(wKey, modBytes, imgBytes);
        if (!r.ok) throw new Error(r.error || 'pgOpen failed');
        rc = r.rc;
        status = r.status;
        stdout = formatPgOutput(r.stdout || '');
        bootMs = r.ms;
        if (rc === 0) c.pgWorkerKey = wKey;
        else snapshotClient.terminate(wKey);
      } else {
        await new Promise((r) => setTimeout(r, 30));
        const modP = eng.ex.temen_alloc(modBytes.length);
        const imgP = eng.ex.temen_alloc(imgBytes.length);
        const view = new Uint8Array(eng.memory.buffer);
        view.set(modBytes, modP);
        view.set(imgBytes, imgP);
        const t0 = performance.now();
        rc = eng.ex.temen_pg_open(modP, modBytes.length, imgP, imgBytes.length);
        bootMs = performance.now() - t0;
        eng.ex.temen_dealloc(modP, modBytes.length);
        eng.ex.temen_dealloc(imgP, imgBytes.length);
        status = eng.ex.temen_status();
        stdout = readPgStdout();
      }
      const ms = runStage(rec, restored ? 'restore' : 'boot', bootMs).toFixed(0);
      c.el.stdout.textContent += stdout; // the banner + first prompt
      if (rc !== 0) {
        if (restored) {
          await pgClear(pgKey(c));
          logTo(c, 'saved session failed to boot — cleared it; Run again for a fresh database');
        }
        setState(c, 'error', `boot failed: status ${status} (1=decode 3=trap 6=verify)`);
        c.el.run.disabled = broken;
        runNote(rec, { bootStatus: status });
        runEnd(rec, { ok: false });
        return;
      }
      c.pgSession = true;
      c.el.stop.disabled = false;
      logTo(c, restored ? `temen_pg_open: restored saved session in ${ms}ms` : `temen_pg_open: backend booted in ${ms}ms`);
    } catch (e) {
      setState(c, 'error', `boot error: ${e.message}`);
      c.el.run.disabled = broken;
      runNote(rec, { bootError: e.message });
      runEnd(rec, { ok: false });
      return;
    }
  }
  // 2) Send the editor's SQL to the live backend as one query.
  const sql = c.editor.getValue();
  if (!sql.trim()) {
    setState(c, 'done', 'session live — type SQL and Run (state persists across reloads · `\\reset` clears it)');
    c.el.run.disabled = broken;
    runNote(rec, { action: 'open-only (no query)' });
    runEnd(rec, { ok: true });
    return;
  }
  setState(c, 'running', 'running query…');
  c.el.run.disabled = true;
  try {
    let rc, status, stdout, queryMs, sqlBytes;
    if (c.pgWorkerKey && snapshotClient) {
      const r = await snapshotClient.pgQuery(c.pgWorkerKey, sql);
      if (!r.ok) throw new Error(r.error || 'pgQuery failed');
      rc = r.rc;
      status = r.status;
      stdout = formatPgOutput(r.stdout || '');
      queryMs = r.ms;
      sqlBytes = r.sqlBytes;
    } else {
      const text = sql.endsWith('\n') ? sql : sql + '\n';
      const b = new TextEncoder().encode(text);
      sqlBytes = b.length;
      const p = eng.ex.temen_alloc(b.length);
      new Uint8Array(eng.memory.buffer).set(b, p);
      const t0 = performance.now();
      rc = eng.ex.temen_pg_query(p, b.length);
      queryMs = performance.now() - t0;
      eng.ex.temen_dealloc(p, b.length);
      stdout = readPgStdout();
      status = eng.ex.temen_status();
    }
    const ms = runStage(rec, 'query', queryMs).toFixed(0);
    // Append this query's output delta to the running transcript (result blocks → psql-style tables).
    c.el.stdout.textContent += stdout;
    c.el.stdout.scrollTop = c.el.stdout.scrollHeight;
    runNote(rec, { sqlBytes });
    if (rc === 0) {
      setState(c, 'done', `query ran in ${ms}ms · session live · saved (reload to resume)`);
      logTo(c, `temen_pg_query in ${ms}ms`);
      persistPg(c); // snapshot the (possibly mutated) data dir so it survives a reload
      runEnd(rec, { ok: true, status });
    } else if (status === 5) {
      // The backend exited (e.g. the SQL issued a shutdown) — persist its final state first.
      persistPg(c);
      c.pgSession = false;
      c.el.stop.disabled = true;
      setState(c, 'done', 'backend exited — Run reopens your saved database');
      runNote(rec, { backendExited: true });
      runEnd(rec, { ok: true, status });
    } else {
      setState(c, 'error', `query failed: status ${status}`);
      logTo(c, `temen_pg_query status ${status}`);
      runEnd(rec, { ok: false, status });
    }
  } catch (e) {
    setState(c, 'error', `query error: ${e.message}`);
    logTo(c, `query error: ${e.message}`);
    runNote(rec, { queryError: e.message });
    runEnd(rec, { ok: false });
  } finally {
    c.el.run.disabled = broken;
  }
}

// ---- the reactor run model (interactive per-frame guests: bounce, life, Doom) --------------------
// Open a reactor module once, then drive it one `tick` per requestAnimationFrame. Only one reactor
// runs at a time; `activeReactorCard` is the card it belongs to (for teardown + the GPU canvas).
let reactorRAF = null; // the pending requestAnimationFrame id while a reactor loop runs (else null)
// The open reactor (`openSession`) and its tier: whether its frames offer `tick` to the emitted tier.
let reactor = null;
let reactorJit = false;
let activeReactorCard = null;
// Reactor work, one piece at a time (#1414 S4-4). A frame is a run the engine pumps across `await`s,
// so an open, a close, a seek or a save that landed between them would find the reactor's window lent
// to the run. Each goes through `reactorDo`, after whatever is already in hand.
let reactorQueue = Promise.resolve();
function reactorDo(fn) {
  const p = reactorQueue.then(fn);
  reactorQueue = p.catch(() => {});
  return p;
}
// Bumped whenever the run the loop serves ends, so a frame that was in flight then does not go on to
// schedule the next one.
let reactorGen = 0;
// Instrumentation for the live reactor loop: the run recorder plus a live frame count / start time, so a
// user Stop (which cancels the loop out-of-band) can still emit the console summary the loop's own
// terminal path would. `finalizeReactor` is the single close-out; it no-ops once consumed.
let reactorRun = null; // { rec, t0, frames } while a reactor is live (else null)
// The live loop body, so a run paused for scrubbing can be resumed (`resumeReactorLoop`). Null when no
// reactor is open; the loop itself re-arms `reactorRAF` each frame.
let reactorLoop = null;

// Re-arm a reactor loop that `scrubPause` stopped. A no-op when nothing is paused (or already running),
// so a double-click on Resume cannot schedule the loop twice.
function resumeReactorLoop() {
  if (reactorLoop && reactorRAF === null) reactorRAF = requestAnimationFrame(reactorLoop);
  scrubRender();
}
function finalizeReactor(how) {
  if (!reactorRun) return;
  const { rec, t0, frames } = reactorRun;
  reactorRun = null;
  const secs = (clockNow() - t0) / 1000;
  const fps = secs > 0 ? frames / secs : 0;
  runStage(rec, `run:${rec.tier || 'interpreter'}`, clockNow() - t0);
  runNote(rec, { frames, seconds: +secs.toFixed(2), avgFps: +fps.toFixed(1), ...how });
  runEnd(rec, { ok: how.ok !== false, status: how.status });
}

// ---- time travel: the scrub bar over the engine's timeline (#1457) ------------------------------
//
// The keyframe ladder and the input tape live in the **engine** (`temen_interp::moment`), not here.
// They used to live here, because when the save-state FFI landed the engine shipped only
// take/restore/free — but items 3-4 put a ladder in the engine for every reactor there is (including
// native, which this file can never serve), and two ladders is two things to keep correct. They had
// already drifted on eviction policy. One ladder, parameterized (INVARIANTS #15, #13).
//
// What is left here is what is genuinely the page's: the frame loop, the DOM, and a cached picture
// beside each keyframe. That last one is not guest state — the presented frame is *output*, no guest
// reads it back, so it is deliberately not in a moment — but a scrub that lands exactly on a keyframe
// re-runs zero frames, so nothing repaints the canvas and the viewer would be left looking at a frame
// from the timeline they just left. One copy per keyframe, beside a window image orders of magnitude
// bigger.
//
// The engine exports only the **split** tick: `begin_tick` (take a keyframe if due, hand the guest its
// input), then this page's frame, then `end_tick`. That is not a concession: a frame is a run the page
// pumps, on the emitted tier as well, so only the page can say when one has ended.
const SCRUB_STRIDE = 30; // frames between keyframes
const SCRUB_KEYFRAMES = 8; // ring size
// …and a byte ceiling, because a keyframe's cost is the guest's window: a bounce keyframe is a few KiB,
// a Doom one is 16 MiB. Holding eight of *those* is 128 MiB of engine memory for a scroll bar, so the
// ring shortens itself on a heavy guest instead of the count alone deciding.
const SCRUB_BUDGET_BYTES = 96 * 1024 * 1024;
let scrub = null; // the page half of a live recording (see `scrubOpen`), else null

// Run one frame of the open reactor on its tier, resolving to its status. Called only from inside
// `reactorDo` work, so it is the one frame in flight.
function reactorFrame(counts = {}) {
  return reactor ? reactor.frame(reactorJit, counts) : Promise.resolve(2 /* STATUS_UNSUPPORTED */);
}

// Start recording a freshly opened reactor. `tick` counts frames the guest has completed, so the state
// at tick 0 is "opened, before the first frame" — which is the first keyframe, and the engine takes it
// when the first tick opens.
function scrubOpen(c) {
  eng.ex.temen_onramp_timeline_open(SCRUB_STRIDE, SCRUB_KEYFRAMES, SCRUB_BUDGET_BYTES);
  // `stale` guards the picture cache: the presented framebuffer is *output* and deliberately not part
  // of a moment, so immediately after a restore it still holds a frame from the timeline we just left.
  // Caching that as a rung's picture would poison the rung a later seek lands on.
  scrub = { card: c, viewing: null, pics: new Map(), stale: false };
  scrubRender();
}

// Drop the recording and every held image. Moments belong to the window they were taken from, so a
// closing reactor's are worthless to the next one.
function scrubClose() {
  if (!scrub) return;
  eng.ex.temen_onramp_timeline_close();
  scrub = null;
  scrubRender();
}

// Where the run stands and how far the recording goes, straight from the engine — the page keeps no
// copy of either, so there is nothing to leave stale when a branch truncates the tape.
function scrubTick() { return eng.ex.temen_onramp_timeline_tick(); }
function scrubLen() { return eng.ex.temen_onramp_timeline_len(); }

// The ticks the engine currently holds keyframes at, ascending.
function scrubKeyframes() {
  const n = eng.ex.temen_onramp_timeline_keyframe_count();
  return Array.from({ length: n }, (_, i) => eng.ex.temen_onramp_timeline_keyframe_at(i));
}

// The framebuffer as it stands right now — `{w, h, rgba}`, copied out of the engine's capture slots
// (a live view would alias memory the next frame overwrites). `null` before the guest presents anything.
function scrubPicture() {
  const w = eng.ex.temen_framebuffer_width();
  const h = eng.ex.temen_framebuffer_height();
  if (!w || !h) return null;
  const p = eng.ex.temen_framebuffer_ptr();
  const n = eng.ex.temen_framebuffer_len();
  return { w, h, rgba: new Uint8Array(eng.memory.buffer).slice(p, p + n) };
}

// Open the tick the loop (or a seek) is about to run: the engine takes a keyframe if one is due and
// hands the guest this tick's input — the input pushed since the last frame at the live end, or the
// input it recorded for this tick when replaying.
//
// The picture cache is maintained *here*, and it has to be: the engine takes its keyframe for tick `t`
// inside this call, and the framebuffer at this instant holds frame `t-1` — which is exactly the
// picture to show when a scrub lands on that rung. (Caching it after the tick instead looks equivalent
// and is not: the ladder has not been updated yet, so the prune below would drop the entry it had just
// made, and every zero-replay landing would then draw whatever frame happened to be on the canvas.)
function scrubBeginTick() {
  if (!scrub) return;
  const at = scrubTick();
  eng.ex.temen_onramp_timeline_begin_tick();
  if (at % SCRUB_STRIDE === 0 && !scrub.stale) {
    const pic = scrubPicture();
    if (pic) scrub.pics.set(at, pic);
    // The engine's ladder is current now, so drop pictures for rungs its ring has evicted.
    const held = new Set(scrubKeyframes());
    for (const t of [...scrub.pics.keys()]) if (!held.has(t)) scrub.pics.delete(t);
  }
}

// Close the tick that just ran. A tick has now presented into the framebuffer, so it describes *this*
// timeline again and the picture cache can trust it.
function scrubEndTick() {
  if (!scrub) return;
  eng.ex.temen_onramp_timeline_end_tick();
  scrub.stale = false;
}

// Called after every frame the live loop runs: close the tick and repaint the row — the range's upper
// bound *is* the live frame count, so it has to track it or a drag can only reach as far as the run had
// got when the row was last painted.
function scrubAfterFrame() {
  if (!scrub) return;
  scrubEndTick();
  scrubRender();
}

// The oldest frame the scrub bar can reach. The engine pins tick 0 in its ring, so this is always 0 and
// the whole run stays draggable — a ring that could evict the start would leave a stretch of the track
// the viewer can see and cannot reach.
function scrubOldest() {
  return 0;
}

// Seek to frame `target`: the engine restores the nearest keyframe at or before it, then this page
// re-runs forward to `target` — feeding each tick through `begin_tick`, which replays the taped input.
// Returns the frame landed on, or `null` if there is nothing to seek in. The guest presents a frame per
// re-run tick; only the last is drawn, so a scrub shows the frame the user asked for rather than
// flickering through the ones before it.
async function scrubSeek(target) {
  if (!scrub) return null;
  target = Math.max(0, Math.min(target, scrubLen()));
  if (eng.ex.temen_onramp_timeline_seek_begin(target) !== 0) return null;
  scrub.stale = true; // whatever is in the framebuffer belongs to the timeline we just left
  let ran = 0;
  while (scrubTick() < target) {
    scrubBeginTick();
    if (await reactorFrame() !== 0) break; // the guest exited/trapped here on the recorded run too
    scrubEndTick();
    ran++;
  }
  scrub.viewing = target;
  const pic = scrub.pics.get(target);
  const live = () => {
    const fw = eng.ex.temen_framebuffer_width();
    const fh = eng.ex.temen_framebuffer_height();
    if (fw > 0 && fh > 0) presentFrame(scrub.card, fw, fh);
  };
  if (ran > 0) {
    live(); // the frames just re-run left frame `target - 1` in the framebuffer, which is this one
  } else if (pic) {
    // Landed exactly on a keyframe, so no frame ran and the framebuffer still holds a picture from the
    // timeline we just left — draw the one cached with that rung instead.
    presentFrameData(scrub.card, pic.w, pic.h, pic.rgba);
  } else if (target > 0) {
    // A rung with no cached picture (its entry was evicted). Regenerate the frame rather than leaving a
    // stale one on screen, by backing up one tick and running it: a canvas showing the frame the viewer
    // did *not* ask for is the kind of fiction INVARIANTS #9c refuses.
    if (eng.ex.temen_onramp_timeline_seek_begin(target - 1) === 0) {
      scrub.stale = true;
      while (scrubTick() < target) {
        scrubBeginTick();
        if (await reactorFrame() !== 0) break;
        scrubEndTick();
      }
      live();
    }
  }
  // target 0 with no picture: the guest has presented nothing yet, so there is nothing to draw.
  scrubRender();
  if (scrub && scrub.card && reactorRun?.rec?.telemetry) {
    const rep = readRunReport(eng.ex, eng.memory) || scrub.card.lastReport || null;
    updateCardWorkbench(scrub.card, {
      report: rep,
      telemetry: reactorRun.rec.telemetry.snapshot(),
      delta: null,
    });
  }
  return target;
}

// Resume live play from the frame currently being viewed. The recorded future is **abandoned** — the
// button says so — which the engine does on `truncate`: tape and keyframes past this point go, because
// the user is about to play differently. (New input would do it by itself; asking outright is what
// makes Resume mean what its label says even if the user then touches nothing.)
function scrubResumeFrom(tick) {
  if (!scrub) return;
  eng.ex.temen_onramp_timeline_truncate();
  scrub.viewing = null;
  for (const t of [...scrub.pics.keys()]) if (t > tick) scrub.pics.delete(t);
  scrubRender();
}

// Test/telemetry hook (harmless): the live recording, so a headless driver can assert on the frame
// count, what the ring still holds, and what the guest was fed — none of which is visible in the DOM.
// Every field is read from the engine, which is the only place any of it lives.
globalThis.__scrubState = () => scrub && {
  tick: scrubTick(),
  viewing: scrub.viewing,
  keyframes: scrubKeyframes(),
  taped: Array.from(
    { length: eng.ex.temen_onramp_timeline_taped_count() },
    (_, i) => eng.ex.temen_onramp_timeline_taped_at(i),
  ),
};
// …and a promise that settles once the reactor work queued so far has run: a seek, say, whose frames
// are runs the page pumps, so it lands after the event that asked for it has returned.
globalThis.__sessionIdle = () => reactorQueue;

// Paint the scrub row from the live state: range bounds, the frame label, and which controls apply.
function scrubRender() {
  const c = scrub && scrub.card;
  for (const card of cards) {
    const row = card.el.scrub;
    if (!row) continue;
    const live = card === c;
    row.wrap.hidden = !live;
    if (!live) continue;
    const oldest = scrubOldest();
    // The engine's `tick` is the *position* (a seek moves it) and `len` the high-water, so the range's
    // upper bound is the recording's length rather than wherever the guest currently stands.
    const len = scrubLen();
    row.range.min = String(oldest);
    row.range.max = String(len);
    const at = scrub.viewing == null ? scrubTick() : scrub.viewing;
    row.range.value = String(at);
    row.label.textContent = scrub.viewing == null
      ? `frame ${len} · live`
      : `frame ${at} / ${len} · paused (${oldest}–${len} held)`;
    row.resume.disabled = scrub.viewing == null;
  }
}

// Pause the live loop so the user can scrub. Cancels the pending rAF but keeps the reactor open.
function scrubPause() {
  if (reactorRAF !== null) {
    cancelAnimationFrame(reactorRAF);
    reactorRAF = null;
  }
  if (scrub && scrub.viewing == null) scrub.viewing = scrubTick();
  scrubRender();
}

// Feed one key event to the running reactor guest through the `keyboard` capability (JS keyCode +
// pressed flag). Shared by the physical-keyboard handler and the on-screen touch dpad; a no-op when no
// reactor loop is running, and routed to whichever tier (interpreter / wasm-JIT) is live.
//
// Also **taped**: the guest drains the queue on its next frame, so the event belongs to `tick + 1`.
// That tape is what makes a scrub faithful — re-running from a keyframe with no input would replay a
// guest nobody was steering.
function sendReactorKey(keyCode, pressed) {
  if (reactorRAF === null) return;
  // Offered to the timeline, which tapes it and hands it to the guest when the next tick opens —
  // the same instant the direct call would have, since the guest polls its queue inside the tick.
  // Routed direct only when nothing is recording, so it is never delivered twice.
  if (scrub) eng.ex.temen_onramp_timeline_key(keyCode, pressed);
  else eng.ex.temen_onramp_key(keyCode, pressed);
}

// Feed one mouse event to the running reactor guest through the `mouse` capability: `kind` 0 = pointer
// (payload `(buttons << 24) | (x << 12) | y`, Varvara button bits: 1 left, 2 middle, 4 right), 1 = wheel
// (payload `((dx & 0xffff) << 16) | (dy & 0xffff)`). A no-op when no reactor loop is running.
function sendReactorMouse(kind, payload) {
  if (reactorRAF === null) return;
  if (scrub) eng.ex.temen_onramp_timeline_mouse(kind, payload | 0);
  else eng.ex.temen_onramp_mouse(kind, payload | 0);
}

// ---- save-states: the same instant, written down (#1458) ------------------------------------------
//
// A scrub keyframe and a save-state are the same instant of the same guest, read two ways. A keyframe
// never leaves the engine, so it stays there as a raw window image; a save-state has to *leave* — into
// IndexedDB, and back after a reload — so it crosses the FFI as a §12 artifact, the container the
// durability codec already speaks.
//
// Two properties make this cheap, and both come from *where* a reactor is frozen rather than from any
// new machinery: at a frame boundary there is no guest stack to serialize, and the image is already
// post-`_start`, so loading skips the boot the guest would otherwise redo (for Doom, seconds of WAD
// parsing). The capabilities are re-granted **by name** on the way back in — the artifact names `fs`,
// this host decides what `fs` is (INVARIANTS #3) — so the saved bytes are data, never authority.
const SAVE_DB = 'temen-savestate';
const SAVE_STORE = 'reactors';
// Keyed per module URL, like the Postgres image: a save belongs to the guest it was taken from, and the
// artifact's module digest enforces that anyway (a mismatched thaw refuses rather than restoring a
// fiction). One slot per demo — a Doom save-state is tens of MiB, so a ladder of them is a later call.
const saveKey = (c) => c.ex.url;

// Freeze the live reactor over `bytes` (the module it was opened over — the artifact binds its digest).
// Returns the artifact, or null if the engine refused. The bytes are copied straight out of the
// cdylib-managed buffer; a view would alias memory the next freeze reclaims. Called inside `reactorDo`
// work, between frames.
function freezeReactor(bytes) {
  const p = eng.ex.temen_alloc(bytes.length);
  new Uint8Array(eng.memory.buffer).set(bytes, p);
  const n = eng.ex.temen_onramp_freeze(p, bytes.length);
  eng.ex.temen_dealloc(p, bytes.length);
  if (!n) return null;
  const a = eng.ex.temen_onramp_artifact_ptr();
  return new Uint8Array(eng.memory.buffer).slice(a, a + n);
}

// Freeze whatever this card's reactor is right now — live or paused mid-scrub, both are frame
// boundaries — and persist it. The module bytes come from the run itself (`c.reactorBytes`), so a save
// cannot be taken against a module the guest wasn't opened over.
async function saveStateWrite(c) {
  if (c !== activeReactorCard) return;
  const tier = reactorJit ? 'wasm-JIT' : 'interpreter';
  const artifact = await reactorDo(() => c.reactorBytes && freezeReactor(c.reactorBytes));
  if (!artifact) {
    // The engine stashes *why* it refused (the `FreezeError`) where a stdout delta would go.
    const n = eng.ex.temen_stdout_len();
    const why = n > 0
      ? new TextDecoder().decode(new Uint8Array(eng.memory.buffer).slice(eng.ex.temen_stdout_ptr(), eng.ex.temen_stdout_ptr() + n))
      : `status ${eng.ex.temen_status()}`;
    logTo(c, `save-state: freeze refused (${why})`);
    saveStateRender(c);
    return;
  }
  // The frame the artifact *is* — which is where the scrub is looking when one is paused mid-ladder,
  // not how far the run had got before it was paused.
  const at = scrub ? (scrub.viewing ?? scrubTick()) : 0;
  // The tier rides along so that Load resumes on the tier the save was taken on. The artifact itself
  // serves either: both tiers run the one reactor over the one window (#1414 S4-4).
  const record = { artifact, tier, at };
  try {
    await idbPut(SAVE_DB, SAVE_STORE, saveKey(c), record);
    c.saveState = { bytes: artifact.length, at, tier };
    logTo(c, `save-state written: ${formatBytes(artifact.length)} artifact (frame ${at}, ${tier})`);
  } catch (e) {
    logTo(c, `save-state: could not persist (${e && e.message}) — the artifact was frozen but not stored`);
  }
  saveStateRender(c);
}

// Load this card's saved state: stop whatever is running and re-open the reactor from the artifact
// rather than from `_start`. The run path is the same one Run takes — same fetch, same `fs` file, same
// frame loop, same scrub ladder — parameterized by where the first window comes from.
async function saveStateLoad(c) {
  const rec = await idbGet(SAVE_DB, SAVE_STORE, saveKey(c));
  if (!rec) {
    logTo(c, 'save-state: nothing saved for this demo');
    saveStateRender(c);
    return;
  }
  await runSession(c, { thaw: new Uint8Array(rec.artifact), tier: rec.tier });
}

// Forget this card's save-state.
async function saveStateClear(c) {
  await idbDel(SAVE_DB, SAVE_STORE, saveKey(c));
  c.saveState = null;
  logTo(c, 'save-state cleared');
  saveStateRender(c);
}

// Ask IndexedDB whether this card has a save-state, so Load is offered on a cold page too — the whole
// point of persisting it is that it survives the reload.
async function saveStateProbe(c) {
  const rec = await idbGet(SAVE_DB, SAVE_STORE, saveKey(c));
  c.saveState = rec && rec.artifact
    ? { bytes: rec.artifact.byteLength ?? rec.artifact.length, at: rec.at ?? null, tier: rec.tier }
    : null;
  saveStateRender(c);
}

// Export a canonical v61 snapshot artifact as a downloadable `.temen-snap` file (#3424) that can
// be imported into another tab or thawed natively via `temen-run --thaw`.
async function saveStateExport(c) {
  let artifact = null;
  if (c === activeReactorCard && c.reactorBytes) {
    artifact = await reactorDo(() => c.reactorBytes && freezeReactor(c.reactorBytes));
  } else {
    const rec = await idbGet(SAVE_DB, SAVE_STORE, saveKey(c));
    if (rec && rec.artifact) artifact = new Uint8Array(rec.artifact);
  }
  if (!artifact || !artifact.length) {
    logTo(c, 'export snapshot: no live session or saved snapshot available (or freeze refused)');
    return null;
  }
  const blob = new Blob([artifact], { type: 'application/octet-stream' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `${c.id || 'snapshot'}.temen-snap`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
  logTo(c, `exported portable v61 snapshot: ${a.download} (${formatBytes(artifact.length)})`);
  return artifact;
}

// Import a canonical v61 `.temen-snap` artifact file and immediately thaw the session (#3424).
async function saveStateImport(c, file) {
  if (!file) return;
  const bytes = new Uint8Array(await file.arrayBuffer());
  if (!bytes.length) {
    logTo(c, 'import snapshot: file is empty');
    return;
  }
  const tier = c.el.jit && c.el.jit.checked ? 'wasm-JIT' : 'interpreter';
  logTo(c, `importing portable v61 snapshot: ${file.name} (${formatBytes(bytes.length)})…`);
  await runSession(c, { thaw: bytes, tier });
}

// Paint the save row: Save applies to a live interpreter reactor on this card, Load/Clear to a stored
// artifact, Export to either live or stored, and Import on any ready page (#3424).
function saveStateRender(c) {
  const row = c && c.el.save;
  if (!row) return;
  const isLive = c === activeReactorCard && !!c.reactorBytes;
  row.save.disabled = !isLive;
  row.load.disabled = !c.saveState;
  row.clear.disabled = !c.saveState;
  if (row.exportBtn) row.exportBtn.disabled = !isLive && !c.saveState;
  if (row.importBtn) row.importBtn.disabled = broken || !engineReady;
  row.label.textContent = c.saveState
    ? `saved: ${formatBytes(c.saveState.bytes)}${c.saveState.at == null ? '' : ` · frame ${c.saveState.at}`}`
      + `${c.saveState.tier ? ` · ${c.saveState.tier}` : ''}`
    : 'no saved state';
}

// Cancel any running reactor loop and free the guest instance. Safe to call when none is running.
// "Running" is not the same as "open": a reactor **paused for scrubbing** has no pending rAF but is
// very much still open, so what to tear down is keyed on `activeReactorCard`, not on the loop. The
// reactor closes once the frame in flight, if any, has ended; the returned promise resolves then.
function stopReactor() {
  teardownWebGPU(); // drop any GPU device + the executor (no-op for non-webgpu reactors)
  if (activeReactorCard) activeReactorCard.el.gpucanvas.hidden = true;
  if (reactorRAF !== null) {
    cancelAnimationFrame(reactorRAF);
    reactorRAF = null;
  }
  reactorLoop = null;
  reactorGen++; // a frame in flight ends without scheduling the next
  finalizeReactor({ ended: 'stopped', ok: true }); // a live loop was cancelled by the user / a superseding Run
  closeReactorCard();
  return reactorDo(() => {
    scrubClose(); // hand every held keyframe back before the window they image goes away
    if (reactor) {
      reactor.close();
      reactor = null;
    }
  });
}

// Let go of the card the reactor belonged to. The module bytes go with it: they exist only to freeze a
// save-state against, and with no reactor open there is nothing to freeze.
function closeReactorCard() {
  const c = activeReactorCard;
  activeReactorCard = null;
  if (!c) return;
  c.reactorBytes = null;
  c.reactorFs = null;
  saveStateRender(c);
}

// Run this card's reactor. `opts.thaw` is a save-state artifact: the guest is rebuilt from it instead
// of from `_start`, and everything else about the run — the fetch, the served file, the frame loop, the
// scrub ladder — is identical. One run path with the first window as its parameter, not a second one
// (INVARIANTS #15). `opts.tier` ('interpreter' | 'wasm-JIT') is the tier a thaw comes back on, the one
// its save was taken on, in place of the toggle.
async function runSession(c, opts = {}) {
  const ex = c.ex;
  const thaw = opts.thaw || null;
  await stopReactor();
  activeReactorCard = c;
  setState(c, 'running', 'fetching module…');
  c.el.result.textContent = '';
  c.el.stdout.textContent = '';
  c.el.canvas.hidden = true;
  // The "wasm-JIT" toggle offers the reactor's whole tick() to the emitted tier (near-native) rather
  // than the interpreter; a tick the engine cannot emit runs interpreted. Only offered for JIT-capable
  // examples (Doom). A thaw comes back on the tier its save was taken on — see `opts.tier`.
  const useJit = thaw ? opts.tier === 'wasm-JIT' : !!(ex.jit && c.el.jit && c.el.jit.checked);
  const rec = runStart(c, { tier: useJit ? 'wasm-JIT' : 'interpreter' });
  let bytes;
  try {
    bytes = await fetchTimed(rec, c, ex.url);
  } catch (e) {
    setState(c, 'error', `${e.message} — run \`node build-onramp-assets.mjs\` to generate it`);
    runNote(rec, { fetchError: e.message });
    runEnd(rec, { ok: false });
    return;
  }
  // A GPU demo: bring up a `navigator.gpu` device + the WebGPU canvas and install the executor BEFORE
  // the guest's `main`, which reads the surface's size and format and builds its pipeline.
  if (ex.webgpu) {
    if (!webgpuAvailable()) {
      setState(c, 'error', 'no WebGPU in this browser — the GPU demo needs it (try Chrome/Edge)');
      runNote(rec, { webgpu: 'unavailable' });
      runEnd(rec, { ok: false });
      return;
    }
    try {
      c.el.gpucanvas.hidden = false;
      // The guest renders at the surface's size: the canvas's own, set before the device sees it.
      c.el.gpucanvas.width = 640;
      c.el.gpucanvas.height = 480;
      await initWebGPU(c.el.gpucanvas);
      logTo(c, 'WebGPU device ready — the guest builds one pipeline; the GPU renders every frame');
    } catch (e) {
      setState(c, 'error', `WebGPU init failed: ${e.message}`);
      c.el.gpucanvas.hidden = true;
      runNote(rec, { webgpuError: e.message });
      runEnd(rec, { ok: false });
      return;
    }
  }
  // Open the reactor: alloc, copy the module in, run _start (decode + grant powerbox). A guest that
  // needs a served file (Doom reads its WAD at _start) is opened with temen_onramp_open_fs, which grants
  // the `fs` capability over the fetched blob; every other reactor guest uses plain temen_onramp_open.
  let file = null; // { name, data } served to the guest through the `fs` capability, if the card has one
  if (ex.editable) {
    // An editable reactor (the Uxntal card) serves the editor text as its file — the guest assembles it.
    file = { name: ex.fileName, data: new TextEncoder().encode(c.editor.getValue()) };
  } else if (c.userFile) {
    file = c.userFile; // a .rom the user picked / dropped (`pickFile` cards) — served under the card's name
    logTo(c, `serving your ${c.userFileLabel} (${file.data.length}B) as ${file.name}`);
  } else if (ex.file) {
    try {
      file = { name: ex.fileName, data: await fetchTimed(rec, c, ex.file) };
    } catch (e) {
      setState(c, 'error', `${e.message} — run \`node build-onramp-assets.mjs\` to generate the file`);
      runNote(rec, { fetchError: e.message });
      runEnd(rec, { ok: false });
      return;
    }
    logTo(c, `fetched ${ex.file}: ${file.data.length}B file (served through the fs capability as ${file.name})`);
  }
  setState(c, 'running',
    thaw ? 'loading save-state… (_start is skipped — the guest is already booted)'
      : ex.file ? `booting… (${file.name} read through fs at _start — Doom builds its renderer here, a few seconds)${useJit ? ' [wasm-JIT]' : ''}`
        : 'running…');
  const tOpen = performance.now();
  const opened = await reactorDo(() => {
    reactor = openSession(eng.ex, eng.memory, bytes, file, thaw);
    return reactor !== null;
  });
  if (!opened) {
    setState(c, 'error', `reactor ${thaw ? 'thaw' : 'open'} failed: status ${eng.ex.temen_status()} (2=unsupported 3=trap)`);
    logTo(c, `temen_onramp_${thaw ? 'thaw' : 'open'} failed: status ${eng.ex.temen_status()}`);
    closeReactorCard();
    runNote(rec, { openStatus: eng.ex.temen_status(), thawed: !!thaw });
    runEnd(rec, { ok: false });
    return;
  }
  reactorJit = useJit;
  const which = useJit ? 'wasm-JIT session' : 'session';
  logTo(c, thaw
    ? `${which} thawed from a ${formatBytes(thaw.length)} save-state: ${ex.url} — resuming where it was frozen`
    : `${which} opened: ${ex.url} (${bytes.length}B) — arrow keys steer, Stop ends`);
  // Hold the module (and its served file) beside the run: a save-state freezes against exactly the
  // module the guest was opened over, and this is where that is known.
  c.reactorBytes = bytes;
  c.reactorFs = file;
  saveStateRender(c);
  let tier = reactorJit ? 'wasm-JIT' : 'interpreter';
  runStage(rec, `open:${tier}`, performance.now() - tOpen);
  runTier(rec, tier);
  setState(c, 'running', `running (${tier}) — arrow keys to steer, Stop to end`);
  c.el.run.disabled = true;
  c.el.stop.disabled = false;
  let frames = 0;
  const t0 = performance.now();
  let fpsFrames = 0;
  let fpsT0 = t0;
  // Publish the live loop's stats so a user Stop (out-of-band cancel) can still emit the console summary.
  reactorRun = { rec, t0, frames: 0 };
  // Start the keyframe ladder + input tape, so the run can be scrubbed back through (#1457).
  scrubOpen(c);
  const gen = reactorGen;
  // One frame per animation frame, as `reactorDo` work: nothing else touches the reactor while its
  // frame's run is in flight, and a Stop or a pause on the scrub bar that lands meanwhile takes effect
  // when it has ended.
  const paused = () => scrub !== null && scrub.viewing != null;
  const loop = () => reactorDo(async () => {
    if (gen !== reactorGen || paused()) return; // stopped or paused before this frame began
    const frameT0 = performance.now();
    scrubBeginTick(); // the engine takes a keyframe if one is due and feeds this tick's input
    const counts = {};
    const status = await reactorFrame(counts);
    scrubAfterFrame();
    if (gen !== reactorGen) return; // stopped while it ran: nothing more to show or schedule
    // A tick the engine could not emit runs interpreted: say so once, on the first frame.
    if (frames === 0 && reactorJit && counts.leaves === 0) {
      tier = 'interpreter';
      logTo(c, 'wasm-JIT: the engine could not emit tick(), so it runs interpreted');
      runNote(rec, { jitFallbackReason: 'tick not emittable' });
      runTier(rec, tier);
    }
    const fw = eng.ex.temen_framebuffer_width();
    const fh = eng.ex.temen_framebuffer_height();
    // Retained-mode / event-driven guests (e.g. Uxntal paint.tal) only present when dirty; keep the
    // last presented frame visible on idle ticks rather than hiding the canvas (#3422).
    if (fw > 0 && fh > 0) presentFrame(c, fw, fh);
    // The tick's stdout (a guest's console output; the Uxntal card's assembly error) — appended live.
    const outLen = eng.ex.temen_stdout_len();
    if (outLen > 0) {
      const p = eng.ex.temen_stdout_ptr();
      c.el.stdout.textContent += new TextDecoder().decode(new Uint8Array(eng.memory.buffer).slice(p, p + outLen));
    }
    const shouldSyncWb = frames === 0;
    frames++;
    if (reactorRun) reactorRun.frames = frames;
    fpsFrames++;
    const now = performance.now();
    rec.telemetry?.recordFrame(now - frameT0);
    if (shouldSyncWb || now - fpsT0 >= 1000) {
      if (now - fpsT0 >= 1000) {
        const fps = (fpsFrames * 1000 / (now - fpsT0)).toFixed(1);
        setState(c, 'running', `running (${tier}) — ${fps} fps · arrow keys to steer, Stop to end`);
        fpsFrames = 0;
        fpsT0 = now;
      }
      const rep = readRunReport(eng.ex, eng.memory) || c.lastReport || null;
      if (rep) rec.telemetry?.setReport(rep);
      updateCardWorkbench(c, {
        report: rep,
        telemetry: rec.telemetry?.snapshot() || null,
        delta: null,
      });
    }
    if (status === 0) {
      if (!paused()) reactorRAF = requestAnimationFrame(loop); // a pause holds until Resume re-arms it
      return;
    }
    reactorRAF = null;
    let trapDetail = '';
    if (status !== 0 && status !== 5) {
      const n = eng.ex.temen_onramp_trap_len();
      if (n > 0) {
        trapDetail = new TextDecoder().decode(
          new Uint8Array(eng.memory.buffer).slice(eng.ex.temen_stdout_ptr(), eng.ex.temen_stdout_ptr() + n));
      }
    }
    reactorLoop = null;
    reactorGen++;
    scrubClose(); // the guest is gone; its keyframes image a window that no longer exists
    reactor.close();
    reactor = null;
    closeReactorCard();
    c.el.run.disabled = broken;
    c.el.stop.disabled = true;
    const secs = ((performance.now() - t0) / 1000).toFixed(1);
    setState(c, status === 5 ? 'done' : 'error',
      status === 5 ? `guest exited after ${frames} frames · ${secs}s`
        : `reactor trapped: status ${status}${trapDetail ? ` (${trapDetail})` : ''}`);
    logTo(c, `reactor stopped (${tier}): status ${status}${trapDetail ? ` ${trapDetail}` : ''} after ${frames} frames in ${secs}s`);
    finalizeReactor({ ended: status === 5 ? 'exit' : 'trap', ok: status === 5, status, trap: trapDetail || undefined });
  });
  reactorLoop = loop;
  reactorRAF = requestAnimationFrame(loop);
}

// ---- "prove it": the interpreter ≡ wasm-JIT differential, in the page --------------------------------
// The project's core claim is "verified ⇒ the same result on both tiers." For a JIT-emittable reactor,
// prove it live: open the SAME guest on the interpreter and on the wasm-JIT tier, run N frames on each,
// and compare the presented framebuffer byte-for-byte. (This is exactly what browser-jit-reactor-test.mjs
// asserts in CI — surfaced here as a button.)

// FNV-1a over the presented framebuffer, tagged with its dimensions (so a size divergence also shows).
// Copied out of shared memory — a plain view would be a live alias.
function hashFB() {
  const w = eng.ex.temen_framebuffer_width();
  const h = eng.ex.temen_framebuffer_height();
  const p = Number(eng.ex.temen_framebuffer_ptr());
  const px = new Uint8Array(eng.memory.buffer).slice(p, p + w * h * 4);
  let hsh = 0x811c9dc5;
  for (let i = 0; i < px.length; i++) { hsh ^= px[i]; hsh = Math.imul(hsh, 0x01000193) >>> 0; }
  return `${w}x${h}:${(hsh >>> 0).toString(16)}`;
}

// Open a reactor over `bytes` (serving `file` if given), run up to `n` frames on one tier — `tick`
// offered to the emitted tier when `jit` — hashing each presented frame, then close it. Throws when
// the open is refused, or when `jit` and the engine could not emit `tick`: a parity run that compared
// the interpreter with itself would prove nothing.
async function framesOn(bytes, file, n, jit) {
  const r = await reactorDo(() => openSession(eng.ex, eng.memory, bytes, file));
  if (!r) throw new Error(`reactor open failed: status ${eng.ex.temen_status()}`);
  const hs = [];
  try {
    for (let i = 0; i < n; i++) {
      const counts = {};
      const status = await reactorDo(() => r.frame(jit, counts));
      if (jit && i === 0 && counts.leaves === 0) throw new Error('the engine could not emit tick()');
      if (status !== 0) break;
      hs.push(hashFB());
    }
  } finally {
    await reactorDo(() => r.close());
  }
  return hs;
}

async function proveParity(c) {
  if (broken) return;
  await stopReactor(); // a parity run supersedes any running reactor loop
  const ex = c.ex;
  setState(c, 'running', 'proving interpreter ≡ wasm-JIT…');
  c.el.run.disabled = true;
  c.el.prove.disabled = true;
  let bytes, file = null;
  try {
    bytes = await fetchModule(ex.url);
    if (ex.editable) file = { name: ex.fileName, data: new TextEncoder().encode(c.editor.getValue()) };
    else if (c.userFile) file = c.userFile;
    else if (ex.file) file = { name: ex.fileName, data: await fetchModule(ex.file) };
  } catch (e) {
    setState(c, 'error', `${e.message}`);
    c.el.run.disabled = broken;
    c.el.prove.disabled = false;
    return;
  }
  const N = 30;
  try {
    // Yield a paint so "proving…" lands before the synchronous interpreter frames block the thread.
    await new Promise((r) => setTimeout(r, 30));
    const interpH = await framesOn(bytes, file, N, false);
    const jitH = await framesOn(bytes, file, N, true);
    const n = Math.min(interpH.length, jitH.length);
    let mismatch = -1;
    for (let i = 0; i < n; i++) if (interpH[i] !== jitH[i]) { mismatch = i; break; }
    const identical = mismatch === -1 && interpH.length === jitH.length && n > 0;
    if (identical) {
      setState(c, 'done', `✓ interpreter ≡ wasm-JIT — byte-identical framebuffer across ${n} frames`);
      logTo(c, `parity: ${n} frames byte-identical on both tiers`);
    } else {
      setState(c, 'error', `✗ tiers diverged at frame ${mismatch} (interp ${interpH.length} / jit ${jitH.length} frames)`);
      logTo(c, `parity: diverged at frame ${mismatch}`);
    }
  } catch (e) {
    setState(c, 'error', `parity run failed: ${e.message}`);
    logTo(c, `parity run failed: ${e.message}`);
  } finally {
    c.el.run.disabled = broken;
    c.el.prove.disabled = false;
  }
}

// The module twin of proveParity: run the SAME on-ramp module (with the same editor stdin) on the
// interpreter and on the wasm-JIT tier and assert the captured **stdout** is byte-identical — the
// "verified ⇒ same result on both tiers" claim for a run-to-completion guest (framebuffer demos prove
// it per-frame instead). This is exactly what browser-jit-module-test.mjs asserts in CI.
async function proveModuleParity(c) {
  if (broken) return;
  await stopReactor();
  const ex = c.ex;
  setState(c, 'running', 'proving interpreter ≡ wasm-JIT…');
  c.el.run.disabled = true;
  c.el.prove.disabled = true;
  let bytes;
  try {
    bytes = await fetchModule(ex.url);
  } catch (e) {
    setState(c, 'error', `${e.message}`);
    c.el.run.disabled = broken;
    c.el.prove.disabled = false;
    return;
  }
  let stdinBytes = null;
  if (ex.editable) {
    const enc = new TextEncoder().encode(c.editor.getValue());
    if (enc.length > 0) stdinBytes = enc;
  }
  try {
    // Yield a paint so "proving…" lands before the synchronous interpreter run blocks the thread.
    await new Promise((r) => setTimeout(r, 30));
    // A warm card runs the two **warm** tiers, so prove those agree: warm-interp (`temen_warm_eval`) ≡
    // warm+JIT (`runWarmCoop`: `eval_run` on the pump, whole or in regions), both evaluating over the same
    // restored snapshot.
    if (ex.warm) {
      if (!ensureWarmSession(bytes, ex.url)) throw new Error('warm session unavailable for this module');
      const interpOut = warmEval(stdinBytes).stdout;
      let warmJitOut;
      try {
        await runWarmCoop(eng.ex, eng.memory, stdinBytes, `${ex.url}#coop`);
        warmJitOut = readModuleStdout();
      } catch (e) {
        // A guest with nothing for the emitted tier (status 2) has only one warm tier — the warm
        // interpreter, which already ran above. That's the documented fallback, not a failure: report
        // the single-tier result rather than erroring the card.
        if (eng.ex.temen_status() === 2) {
          setState(c, 'done', `✓ warm-interp only — nothing for the emitted tier in this guest (${interpOut.length}B stdout)`);
          logTo(c, `parity: warm+JIT declined; the warm interpreter carries this guest`);
          return;
        }
        setState(c, 'error', `✗ warm+JIT unavailable: ${e.message}`);
        logTo(c, `parity: warm+JIT failed: ${e.message}`);
        return;
      }
      if (interpOut === warmJitOut) {
        setState(c, 'done', `✓ warm-interp ≡ warm+JIT — byte-identical stdout (${warmJitOut.length}B)`);
        logTo(c, `parity: ${warmJitOut.length}B stdout byte-identical on both warm tiers`);
      } else {
        setState(c, 'error', `✗ warm tiers diverged (interp ${interpOut.length}B / jit ${warmJitOut.length}B stdout)`);
        logTo(c, `parity: warm stdout diverged (interp ${interpOut.length}B vs jit ${warmJitOut.length}B)`);
      }
      return;
    }
    const interp = moduleInterp(bytes, stdinBytes);
    let jitOut;
    try {
      await runJitModule(eng.ex, eng.memory, bytes, stdinBytes);
      jitOut = readModuleStdout();
    } catch (e) {
      // A **declared** decline (#1233: e.g. the Forth kernel's thread words reached from its emitted
      // outer loop) is the documented fallback, not a failure — the interpreter carries the program;
      // report the single-tier result, as the warm path does above.
      if (/declined to the interpreter/.test(e.message)) {
        setState(c, 'done', `✓ interpreter only — wasm-JIT declined this program (${interp.stdout.length}B stdout)`);
        logTo(c, `parity: wasm-JIT declined (${e.message}); the interpreter carries this program`);
        return;
      }
      setState(c, 'error', `✗ wasm-JIT unavailable: ${e.message}`);
      logTo(c, `parity: JIT emit failed: ${e.message}`);
      return;
    }
    if (interp.stdout === jitOut) {
      setState(c, 'done', `✓ interpreter ≡ wasm-JIT — byte-identical stdout (${jitOut.length}B)`);
      logTo(c, `parity: ${jitOut.length}B stdout byte-identical on both tiers`);
    } else {
      setState(c, 'error', `✗ tiers diverged (interp ${interp.stdout.length}B / jit ${jitOut.length}B stdout)`);
      logTo(c, `parity: stdout diverged (interp ${interp.stdout.length}B vs jit ${jitOut.length}B)`);
    }
  } catch (e) {
    setState(c, 'error', `parity run failed: ${e.message}`);
    logTo(c, `parity run failed: ${e.message}`);
  } finally {
    c.el.run.disabled = broken;
    c.el.prove.disabled = false;
  }
}

// The chibicc-card twin of `proveModuleParity`: run **pass 1** (chibicc compiling the editor's C) on both
// tiers and assert the emitted TEMEN-IR text is byte-identical — the compiler is the run-to-completion
// guest, its stdout is the IR. This is what `coop_open_fs_compiles_c_with_chibicc_as_a_root_leaf` asserts
// natively.
async function proveChibiccParity(c) {
  if (broken) return;
  await stopReactor();
  const ex = c.ex;
  setState(c, 'running', 'proving interpreter ≡ wasm-JIT…');
  c.el.run.disabled = true;
  c.el.prove.disabled = true;
  let compiler;
  try {
    compiler = await fetchModule(ex.url);
  } catch (e) {
    setState(c, 'error', `${e.message}`);
    c.el.run.disabled = broken;
    c.el.prove.disabled = false;
    return;
  }
  // The card's own program: a `//// child:` program below it compiles on its own (#2219).
  const srcBytes = new TextEncoder().encode(splitChildren(c.editor.getValue()).parent);
  if (srcBytes.length === 0) {
    setState(c, 'error', 'empty source');
    c.el.run.disabled = broken;
    c.el.prove.disabled = false;
    return;
  }
  // Both tiers must compile with the same `-g` setting for the IR to match (it's a byte differential).
  const gOn = c.el.gflag && c.el.gflag.checked ? 1 : 0;
  try {
    // Yield a paint so "proving…" lands before the synchronous interpreter compile blocks the thread.
    await new Promise((r) => setTimeout(r, 30));
    // Interpreter pass 1.
    const p = eng.ex.temen_alloc(compiler.length);
    const sp = eng.ex.temen_alloc(srcBytes.length);
    const view = new Uint8Array(eng.memory.buffer);
    view.set(compiler, p);
    view.set(srcBytes, sp);
    eng.ex.temen_run_onramp_fs(p, compiler.length, 0, 0, sp, srcBytes.length, gOn);
    eng.ex.temen_dealloc(p, compiler.length);
    eng.ex.temen_dealloc(sp, srcBytes.length);
    const interpIr = readModuleStdout();
    // wasm-JIT pass 1.
    let jitIr;
    try {
      await runJitCompiler(eng.ex, eng.memory, compiler, srcBytes, gOn);
      jitIr = readModuleStdout();
    } catch (e) {
      setState(c, 'error', `✗ wasm-JIT unavailable: ${e.message}`);
      logTo(c, `parity: JIT compile failed: ${e.message}`);
      return;
    }
    if (interpIr === jitIr) {
      setState(c, 'done', `✓ interpreter ≡ wasm-JIT — byte-identical Temen IR (${jitIr.length}B)`);
      logTo(c, `parity: ${jitIr.length}B emitted IR byte-identical on both tiers`);
    } else {
      setState(c, 'error', `✗ tiers diverged (interp ${interpIr.length}B / jit ${jitIr.length}B IR)`);
      logTo(c, `parity: emitted IR diverged (interp ${interpIr.length}B vs jit ${jitIr.length}B)`);
    }
  } catch (e) {
    setState(c, 'error', `parity run failed: ${e.message}`);
    logTo(c, `parity run failed: ${e.message}`);
  } finally {
    c.el.run.disabled = broken;
    c.el.prove.disabled = false;
  }
}

// The self-host twin of `proveChibiccParity`: compile the selected chibicc TU to an object on both the
// bytecode interpreter and the wasm-JIT and assert the emitted object IR is byte-identical — the same
// interp≡JIT guarantee `coop_open_fs_compiles_c_with_chibicc_as_a_root_leaf` proves natively, now over
// chibicc's own source.
async function proveSelfhostParity(c) {
  if (broken) return;
  await stopReactor();
  const ex = c.ex;
  setState(c, 'running', 'proving interpreter ≡ wasm-JIT…');
  c.el.run.disabled = true;
  c.el.prove.disabled = true;
  let compiler, image;
  try {
    compiler = await fetchModule(ex.url);
    image = await fetchModule(ex.image);
  } catch (e) {
    setState(c, 'error', `${e.message}`);
    c.el.run.disabled = broken;
    c.el.prove.disabled = false;
    return;
  }
  const tu = c.el.tu ? c.el.tu.value : `frontend/chibicc/${ex.tus[0]}`;
  const short = tu.split('/').pop();
  const tuBytes = new TextEncoder().encode(tu);
  const gOn = c.el.gflag && c.el.gflag.checked ? 1 : 0;
  try {
    // Yield a paint so "proving…" lands before the synchronous interpreter compile blocks the thread.
    await new Promise((r) => setTimeout(r, 30));
    // Interpreter emit-object.
    const p = eng.ex.temen_alloc(compiler.length);
    const ip = eng.ex.temen_alloc(image.length);
    const tp = eng.ex.temen_alloc(tuBytes.length);
    const view = new Uint8Array(eng.memory.buffer);
    view.set(compiler, p);
    view.set(image, ip);
    view.set(tuBytes, tp);
    eng.ex.temen_selfhost_emit_object_fs(p, compiler.length, ip, image.length, tp, tuBytes.length, gOn);
    eng.ex.temen_dealloc(p, compiler.length);
    eng.ex.temen_dealloc(ip, image.length);
    eng.ex.temen_dealloc(tp, tuBytes.length);
    const interpObj = readModuleStdout();
    // wasm-JIT emit-object.
    let jitObj;
    try {
      await runJitSelfhost(eng.ex, eng.memory, compiler, image, tuBytes, gOn);
      jitObj = readModuleStdout();
    } catch (e) {
      setState(c, 'error', `✗ wasm-JIT unavailable: ${e.message}`);
      logTo(c, `parity: JIT self-host failed: ${e.message}`);
      return;
    }
    if (interpObj === jitObj && interpObj.length > 0) {
      setState(c, 'done', `✓ interpreter ≡ wasm-JIT — byte-identical object for ${short} (${jitObj.length}B)`);
      logTo(c, `parity: ${short} → ${jitObj.length}B object byte-identical on both tiers`);
    } else {
      setState(c, 'error', `✗ tiers diverged (interp ${interpObj.length}B / jit ${jitObj.length}B)`);
      logTo(c, `parity: ${short} object diverged (interp ${interpObj.length}B vs jit ${jitObj.length}B)`);
    }
  } catch (e) {
    setState(c, 'error', `parity run failed: ${e.message}`);
    logTo(c, `parity run failed: ${e.message}`);
  } finally {
    c.el.run.disabled = broken;
    c.el.prove.disabled = false;
  }
}

// ---- the DAP debugger (DEBUGGING.md, #3363): worker-hosted, batched, Coarse ↔ Fine time-travel ---
// One debug session at a time. Runs `temen-dap` inside a private-memory `card-worker.js` Worker
// (falling back to main-thread `eng` if Workers are unavailable), using batched JSON arrays so long
// `continue` / `reverseContinue` / `seek` never freeze the UI. Supports:
//   - Source-level debugging (Temen text, chibicc `-g` C)
//   - Stripped binary `.temen` module debugging with automatic on-demand Temen IR disassembly
//   - Coarse Boundary Timeline ↔ Fine DAP Debugger bridge (`inspectReactorInDebugger` ↔ `debugResumeFast`)
let dapClient = null; // the active DAP client while a session runs (else null)
let dapCard = null; // the card the session belongs to
let dapWatch = new Set(); // source-variable names armed as data breakpoints (watchpoints) this session
let dapScopeRef = 0; // the paused frame's Locals `variablesReference` (what `dataBreakpointInfo` scopes to)
let dapStopped = 1; // the DAP threadId that hit the current stop (stepping always drives this thread)
let dapThread = 1; // the DAP threadId currently being inspected (select a thread to view its stack)
let dapFrameIdx = 0; // selected stack frame index in the focused thread
let dapSource = 'source.temt'; // editor breakpoint target path (debug.file or auto source.temt)
let dapDisasmCache = new Map(); // sourceReference -> IR disassembly string
let dapDisasmBps = new Map(); // sourceReference -> Set<1-based line>
let dapResumeTier = null; // non-null ('wasm-JIT' | 'interpreter') when attached from a live reactor
let dapTurn = 0; // current seekable turn coordinate reported by temen/domainTree
let dapMaxTurn = 0; // high-water turn observed during this debug session
let dapOp = Promise.resolve(); // FIFO queue serializing async worker DAP operations

function queueDapOp(fn) {
  const p = dapOp.then(fn, fn);
  dapOp = p.catch(() => {});
  return p;
}

const escHtml = (s) => String(s)
  .replace(/&/g, '&amp;')
  .replace(/</g, '&lt;')
  .replace(/>/g, '&gt;')
  .replace(/"/g, '&quot;');

// The DAP source a breakpoint request targets — the program's own `debug.file 0 "…"` if it declares
// one, else the name the engine's auto debug info uses (temen-text's AUTO_DEBUG_FILE = "source.temt"), so
// breakpoints bind for a hand-written program with no explicit `debug` section. For chibicc this reads
// the *compiled IR*'s `debug.file` (`/in.c`) — the C editor lines still map through chibicc's debug.loc.
function dapSourceName(src, prefer) {
  if (prefer && new RegExp(`debug\\.file\\s+\\d+\\s+"${prefer.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}"`).test(src)) {
    return prefer;
  }
  const m = /debug\.file\s+0\s+"([^"]+)"/.exec(src);
  return m ? m[1] : 'source.temt';
}

// Push the card's current editor breakpoint lines (editor 0-based → DAP 1-based) to the server.
async function dapSyncBreakpoints(c) {
  if (!dapClient || dapCard !== c || !c.editor || !dapSource) return;
  const breakpoints = c.editor.breakpointLines().map((l) => ({ line: l + 1 }));
  await dapClient.send('setBreakpoints', {
    source: { path: dapSource },
    breakpoints,
  });
}

// Toggle a virtual IR disassembly breakpoint on `temen-ir://func/{N}` and push the updated set.
function dapToggleDisasmBp(c, sref, path, line) {
  if (!dapClient || dapCard !== c) return;
  let set = dapDisasmBps.get(sref);
  if (!set) { set = new Set(); dapDisasmBps.set(sref, set); }
  if (set.has(line)) set.delete(line);
  else set.add(line);
  return queueDapOp(async () => {
    if (!dapClient || dapCard !== c) return;
    const bps = [...set].sort((a, b) => a - b).map((l) => ({ line: l }));
    const r = await dapClient.send('setBreakpoints', {
      source: { path, sourceReference: sref },
      breakpoints: bps,
    });
    if (!dapClient || dapCard !== c) return;
    const verified = new Set();
    for (const bp of r.response?.body?.breakpoints || []) {
      if (bp.verified && bp.line > 0) verified.add(bp.line);
    }
    dapDisasmBps.set(sref, verified);
    await dapShowStop(c, dapFrameIdx);
  });
}

// Render on-demand Temen IR disassembly into `.dbg-source` when stopped in a stripped binary module.
async function dapRenderDisasm(c, frame) {
  const el = c.el.dbgSource;
  if (!el) return;
  const sref = frame?.source?.sourceReference || 0;
  if (!sref) {
    el.innerHTML = '';
    return;
  }
  let text = dapDisasmCache.get(sref);
  if (text == null) {
    const r = await dapClient.send('source', { sourceReference: sref });
    if (!dapClient || dapCard !== c) return;
    text = r.response?.body?.content || '';
    dapDisasmCache.set(sref, text);
  }
  const path = frame.source.path || `temen-ir://func/${sref - 1}`;
  const bps = dapDisasmBps.get(sref) || new Set();
  const lines = text.replace(/\n$/, '').split('\n');
  el.innerHTML = lines
    .map((ln, idx) => {
      const n = idx + 1;
      const cur = n === frame.line ? ' cur' : '';
      const bp = bps.has(n) ? ' bp' : '';
      return `<div class="ir-line${cur}${bp}" data-sref="${sref}" data-path="${escHtml(path)}" data-line="${n}" title="Click to toggle IR breakpoint"><span class="ir-ln">${bps.has(n) ? '● ' : ''}${n}</span><span>${escHtml(ln)}</span></div>`;
    })
    .join('');
  const curEl = el.querySelector('.ir-line.cur');
  if (curEl) curEl.scrollIntoView({ block: 'nearest' });
}

// Render the inspected thread's paused frame, call stack, optional IR disassembly, and named locals
// (or live SSA registers for stripped binaries) using batched worker DAP calls.
async function dapShowStop(c, wantedFrameIdx = 0) {
  if (!dapClient || dapCard !== c) return;
  const thResp = await dapClient.send('threads', {});
  if (!dapClient || dapCard !== c) return;
  const threads = thResp.response?.body?.threads || [];
  if (!threads.some((t) => t.id === dapThread)) dapThread = dapStopped;
  const stResp = await dapClient.send('stackTrace', { threadId: dapThread, levels: 24 });
  if (!dapClient || dapCard !== c) return;
  const frames = stResp.response?.body?.stackFrames || [];
  if (!frames.length) return;
  dapFrameIdx = Math.max(0, Math.min(wantedFrameIdx, frames.length - 1));
  const frame = frames[dapFrameIdx];

  if (c.el.dbgStack) {
    c.el.dbgStack.innerHTML = frames.length > 1
      ? frames
          .map((f, idx) => {
            const sel = idx === dapFrameIdx ? ' sel' : '';
            return `<button class="frm${sel}" data-frame="${idx}" title="Inspect frame ${escHtml(f.name)}">${escHtml(f.name)}:${f.line}</button>`;
          })
          .join('')
      : '';
  }

  if (frame.source?.sourceReference > 0) {
    if (c.editor) c.editor.clearStopLine();
    await dapRenderDisasm(c, frame);
    if (!dapClient || dapCard !== c) return;
  } else {
    if (c.el.dbgSource) c.el.dbgSource.innerHTML = '';
    if (c.editor) {
      if (frame.line > 0) c.editor.setStopLine(frame.line - 1);
      else c.editor.clearStopLine();
    }
  }

  const scResp = await dapClient.send('scopes', { frameId: frame.id });
  if (!dapClient || dapCard !== c) return;
  const scope = scResp.response?.body?.scopes?.[0];
  if (!scope) {
    c.el.dbgVars.innerHTML = `<div>${escHtml(frame.name)} · line ${frame.line}</div>`;
    return;
  }
  dapScopeRef = scope.variablesReference;
  const varResp = await dapClient.send('variables', { variablesReference: dapScopeRef });
  if (!dapClient || dapCard !== c) return;
  const vars = varResp.response?.body?.variables || [];

  // Query dataBreakpointInfo for every variable in ONE batched worker crossing instead of N.
  let dataIds = [];
  if (vars.length > 0) {
    const batch = await dapClient.sendBatch(
      vars.map((v) => ['dataBreakpointInfo', { variablesReference: dapScopeRef, name: v.name }]),
    );
    if (!dapClient || dapCard !== c) return;
    dataIds = batch.responses.map((r) => r?.body?.dataId ?? null);
  }
  const rows = vars
    .map((v, idx) => {
      const dataId = dataIds[idx];
      const on = dapWatch.has(v.name);
      const cls = `wp${dataId == null ? ' off' : ''}${on ? ' on' : ''}`;
      const title = dataId == null ? 'no watchable address here'
        : (on ? 'Remove this data breakpoint' : 'Break when this value changes');
      const toggle = `<button class="${cls}" data-watch="${escHtml(v.name)}"${dataId == null ? ' disabled' : ''} title="${title}">●</button>`;
      return `<div>${toggle} <span class="bpname">${escHtml(v.name)}</span> = ${escHtml(v.value)}${v.type ? ` <em>${escHtml(v.type)}</em>` : ''}</div>`;
    })
    .join('');
  const bar = threads.length > 1
    ? `<div class="dbg-threads">${threads
        .map((t) => {
          const sel = t.id === dapThread ? ' sel' : '';
          const mark = t.id === dapStopped ? ' ●' : '';
          return `<button class="thr${sel}" data-thread="${t.id}" title="Inspect ${escHtml(t.name)} (● = stopped here)">${escHtml(t.name)}${mark}</button>`;
        })
        .join('')}</div>`
    : '';
  c.el.dbgVars.innerHTML = `${bar}<div>${escHtml(frame.name)} · line ${frame.line}</div>${rows}`;
  await dapArmWatches();
  await dapSyncDomainTree(c);
}

// Fetch the live point-in-time `DomainTreeReport` + seekable `turn` from `temen-dap` and sync
// the Domain Tree strip and every DomainCard tab (I/O, Visual, Authority, Time Travel, Perf) (#3409).
async function dapSyncDomainTree(c) {
  if (!dapClient || dapCard !== c) return;
  try {
    const dt = await dapClient.send('temen/domainTree', {});
    if (!dapClient || dapCard !== c || !dt.response?.success) return;
    const report = dt.response.body;
    if (!report || !Array.isArray(report.domains)) return;
    const turn = Number(report.turn ?? dapTurn);
    if (Number.isFinite(turn) && turn >= 0) {
      dapTurn = turn;
      if (turn > dapMaxTurn) dapMaxTurn = turn;
    }
    const tel = createRunTelemetry({
      demoId: c.name,
      mode: 'dap-time-travel',
      executor: 'dap',
      backend: 'bytecode',
    });
    tel.setReport(report);
    const snap = tel.snapshot({ turn: dapTurn, maxTurn: dapMaxTurn });
    c.lastReport = report;
    c.lastTelemetry = snap;
    updateCardWorkbench(c, {
      report,
      telemetry: snap,
      delta: null,
      dapTimeTravel: {
        active: true,
        turn: dapTurn,
        maxTurn: dapMaxTurn,
        onStepBack: () => debugStep(c, 'stepBack'),
        onStepIn: () => debugStep(c, 'stepIn'),
        onReverseContinue: () => debugStep(c, 'reverseContinue'),
        onContinue: () => debugStep(c, 'continue'),
        onSeek: (t) => dapSeek(c, t),
        onResumeFast: dapResumeTier ? () => debugResumeFast(c) : null,
      },
    });
  } catch { /* best-effort; never interrupt stepping if custom request unavailable */ }
}

// Focus a different thread's stack (multithreaded sessions) and re-render — no resume.
function dapSelectThread(c, id) {
  if (dapCard !== c || !dapClient) return;
  dapThread = id;
  // Reflect the selection immediately in the DOM before the worker round-trip completes.
  for (const b of c.el.dbgVars.querySelectorAll('.dbg-threads .thr')) {
    b.classList.toggle('sel', Number(b.dataset.thread) === id);
  }
  return queueDapOp(() => dapShowStop(c, 0));
}

// Arm the current watch set as DAP data breakpoints in one batch + one setDataBreakpoints.
async function dapArmWatches() {
  if (!dapClient) return;
  const names = [...dapWatch];
  const breakpoints = [];
  if (names.length > 0) {
    const batch = await dapClient.sendBatch(
      names.map((name) => ['dataBreakpointInfo', { variablesReference: dapScopeRef, name }]),
    );
    if (!dapClient) return;
    for (const r of batch.responses) {
      const dataId = r?.body?.dataId;
      if (dataId != null) breakpoints.push({ dataId, accessType: 'write' });
    }
  }
  if (!dapClient) return;
  await dapClient.send('setDataBreakpoints', { breakpoints });
}

// Toggle a data breakpoint on a source variable, then re-render.
function dapToggleWatch(c, name) {
  if (dapCard !== c || !dapClient) return;
  const nowOn = !dapWatch.has(name);
  if (nowOn) dapWatch.add(name);
  else dapWatch.delete(name);
  // Reflect the armed toggle immediately in the DOM; the queued worker op commits setDataBreakpoints
  // strictly before any subsequent Continue/Step click runs.
  for (const b of c.el.dbgVars.querySelectorAll('button[data-watch]')) {
    if (b.dataset.watch === name) b.classList.toggle('on', nowOn);
  }
  return queueDapOp(() => dapShowStop(c, dapFrameIdx));
}

// Handle a resume reply: present any `display` framebuffer, update stdout, and pause or end.
async function dapHandle(c, reply) {
  if (!dapClient || dapCard !== c) return;
  if (reply.fb && c.el.canvas) {
    c.el.canvas.hidden = false;
    presentFrameData(c, reply.fb.w, reply.fb.h, reply.fb.rgba);
  }
  const output = reply.events.filter((e) => e.event === 'output').pop();
  if (output) c.el.stdout.textContent = output.body.output;
  if (reply.events.some((e) => e.event === 'terminated')) {
    await endDebug(c, 'program finished');
    return;
  }
  const stopped = reply.events.find((e) => e.event === 'stopped');
  if (stopped) {
    dapStopped = stopped.body.threadId || 1;
    dapThread = dapStopped;
    await dapShowStop(c, 0);
    if (!dapClient || dapCard !== c) return;
    const th = await dapClient.send('threads', {});
    if (!dapClient || dapCard !== c) return;
    const nThreads = th.response?.body?.threads?.length || 1;
    const where = nThreads > 1
      ? `paused (${stopped.body.reason}) in thread-${dapStopped - 1} — Step / Continue, Stop to end`
      : `paused (${stopped.body.reason}) — Step / Continue, Stop to end`;
    setState(c, 'running', where);
  }
}

// Fetch chibicc and compile the card's current C source to TEMEN-IR text with `-g` (the debug waist:
// source lines + variable names), for a source-level debug session. Returns `{ ir, status, stderr }`;
// the caller reports a failed compile. Mirrors `runChibicc`'s pass 1, always debug-on.
async function chibiccCompileIR(c) {
  const compiler = await fetchModule(c.ex.url, onFetchProgress(c, baseName(c.ex.url)));
  const srcBytes = new TextEncoder().encode(splitChildren(c.editor.getValue()).parent);
  if (srcBytes.length === 0) return { ir: '', status: -1, stderr: 'empty source' };
  let units;
  try {
    units = await openPgUnits(null, c);
  } catch (e) {
    return { ir: '', status: -1, stderr: e.message };
  }
  const p = eng.ex.temen_alloc(compiler.length);
  const sp = eng.ex.temen_alloc(srcBytes.length);
  const view = new Uint8Array(eng.memory.buffer);
  view.set(compiler, p);
  view.set(srcBytes, sp);
  // flags: bit 0 = `-g` (always, this is the debug path); bit 1 = a program unit to be linked.
  eng.ex.temen_run_onramp_fs(p, compiler.length, 0, 0, sp, srcBytes.length, 3);
  let status = eng.ex.temen_status();
  let ir = readModuleStdout();
  const stderr = readModuleStderr();
  eng.ex.temen_dealloc(p, compiler.length);
  eng.ex.temen_dealloc(sp, srcBytes.length);
  if ((status === 0 || status === 5) && ir.length > 0) {
    if (linkPgProgram(eng.ex.temen_link_text_libs, units, new TextEncoder().encode(ir)) !== 0) {
      return { ir: '', status: eng.ex.temen_status(), stderr: `link against the prebuilt C units failed: ${linkFailure()}` };
    }
    ir = readModuleStdout();
  }
  return { ir, status, stderr };
}

// Coarse Boundary Timeline → Fine DAP Debugger bridge (#3363): freeze the live/scrubbed reactor
// into a canonical `v61` artifact and live-attach `temen-dap` to `tick` with automatic Temen IR
// disassembly and full `display`/`keyboard`/`mouse`/`fs` overlay support.
async function inspectReactorInDebugger(c) {
  if (broken || c !== activeReactorCard || !c.reactorBytes) return;
  scrubPause();
  const modBytes = c.reactorBytes;
  const fsFile = c.reactorFs;
  const tier = reactorJit ? 'wasm-JIT' : 'interpreter';
  const artifact = await reactorDo(() => freezeReactor(modBytes));
  if (!artifact) {
    const n = eng.ex.temen_stdout_len();
    const why = n > 0
      ? new TextDecoder().decode(new Uint8Array(eng.memory.buffer).slice(eng.ex.temen_stdout_ptr(), eng.ex.temen_stdout_ptr() + n))
      : `status ${eng.ex.temen_status()}`;
    setState(c, 'error', `inspect refused: ${why}`);
    logTo(c, `inspect in debugger refused: ${why}`);
    return;
  }
  await stopReactor();
  await startDebug(c, {
    binaryModule: modBytes,
    artifact,
    fsFile,
    functionName: 'tick',
    reactorEntrySp: true,
    resumeTier: tier,
  });
}

// Fine DAP Debugger → Coarse 60 fps `wasm-JIT` bridge (#3363): export an idle canonical `v61`
// artifact from the debugged reactor (finishing the current `tick` if mid-frame) and thaw it right
// back into `runSession`.
function debugResumeFast(c) {
  if (!dapClient || dapCard !== c || !dapResumeTier) return;
  const tier = dapResumeTier;
  setState(c, 'running', `freezing v61 artifact to resume on ${tier}…`);
  return queueDapOp(async () => {
    if (!dapClient || dapCard !== c) return;
    try {
      const artifact = await dapClient.freezeArtifact(true);
      await endDebug(c, null);
      await runSession(c, { thaw: artifact, tier });
    } catch (e) {
      setState(c, 'error', `resume fast failed: ${e.message}`);
      logTo(c, `resume fast failed: ${e.message}`);
    }
  });
}

// Start a debug session on the bytecode engine (hosted in `card-worker.js`, #3363).
// Supports Temen text, chibicc `-g` C, binary `.temen` modules, and frozen reactor `v61` artifacts.
async function startDebug(c, opts = null) {
  if (broken) return;
  if (!opts?.artifact) await stopReactor();
  if (dapCard) await endDebug(dapCard, null);

  let programText = null;
  let binaryModule = opts?.binaryModule || null;
  const artifact = opts?.artifact || null;
  const fsFile = opts?.fsFile || null;

  if (binaryModule) {
    setState(c, 'running', artifact ? 'attaching debugger to frozen v61 artifact…' : 'loading binary module in debugger…');
  } else if (c.ex.kind === 'module') {
    setState(c, 'running', 'fetching binary module for debugger…');
    try {
      binaryModule = await fetchModule(c.ex.url, onFetchProgress(c, baseName(c.ex.url)));
    } catch (e) {
      setState(c, 'error', `${e.message}`);
      return;
    }
  } else if (c.ex.kind === 'chibicc') {
    setState(c, 'running', 'compiling with -g…');
    let compiled;
    try {
      compiled = await chibiccCompileIR(c);
    } catch (e) {
      setState(c, 'error', `${e.message} — run \`node build-onramp-assets.mjs\` to generate the compiler`);
      return;
    }
    if ((compiled.status !== 0 && compiled.status !== 5) || compiled.ir.length === 0) {
      setState(c, 'error', `compile failed: status ${compiled.status}${compiled.stderr ? ` — ${compiled.stderr.trim()}` : ''}`);
      return;
    }
    programText = compiled.ir;
    logTo(c, `compiled with -g: ${compiled.ir.length}B debuggable Temen IR`);
  } else if (c.editor) {
    programText = c.editor.getValue();
  } else {
    return;
  }

  dapClient = snapshotClient
    ? await createWorkerDapClient(snapshotClient)
    : createDapClient(eng.ex, eng.memory);
  dapCard = c;
  dapWatch = new Set();
  dapDisasmCache = new Map();
  dapDisasmBps = new Map();
  dapStopped = 1;
  dapThread = 1;
  dapFrameIdx = 0;
  dapResumeTier = opts?.resumeTier || null;
  dapOp = Promise.resolve();
  dapSource = programText
    ? dapSourceName(programText, c.ex.kind === 'chibicc' ? '/in.c' : null)
    : null;

  c.el.result.textContent = '';
  c.el.dbgVars.innerHTML = '';
  if (c.el.dbgStack) c.el.dbgStack.innerHTML = '';
  if (c.el.dbgSource) c.el.dbgSource.innerHTML = '';
  if (c.el.dbgResumeFast) c.el.dbgResumeFast.hidden = !dapResumeTier;
  if (c.ex.kind === 'chibicc' || c.ex.kind === 'module') c.el.stdout.textContent = '';

  try {
    if (binaryModule || artifact || fsFile) {
      await dapClient.stage({
        module: binaryModule,
        artifact,
        fsName: fsFile?.name || null,
        fsData: fsFile?.data || null,
      });
    }
    await dapClient.send('initialize', {});
    const isAttach = !!artifact;
    const launchArgs = { engine: 'bytecode' };
    if (programText) launchArgs.programText = programText;
    if (opts?.functionName) launchArgs.functionName = opts.functionName;
    else launchArgs.function = 0;
    if (opts?.reactorEntrySp) launchArgs.reactorEntrySp = true;
    else if (!isAttach) launchArgs.args = [];
    if (binaryModule) launchArgs.stopOnEntry = true;
    if (c.ex.kind === 'chibicc' || c.ex.mode === 'onramp' || binaryModule) {
      launchArgs.powerbox = 'onramp';
    }
    if (c.ex.kind === 'module' && c.editor) {
      launchArgs.stdin = c.editor.getValue();
    }
    const launch = await dapClient.send(isAttach ? 'attach' : 'launch', launchArgs);
    if (!launch.response?.success) {
      await endDebug(c, null);
      setState(c, 'error', isAttach ? 'debug attach failed — artifact/module mismatch?' : 'debug launch failed — does the program parse and verify?');
      return;
    }
    await dapSyncBreakpoints(c);
    if (c.editor) c.editor.setReadOnly(true);
    c.el.dbg.classList.add('active');
    c.el.run.disabled = true;
    logTo(c, isAttach
      ? `attached debugger to frozen v61 artifact (${formatBytes(artifact.length)}) in worker`
      : 'debug session started (bytecode engine in worker) — running to the first breakpoint');
    const done = await dapClient.send('configurationDone', {});
    await dapHandle(c, done);
  } catch (e) {
    await endDebug(c, null);
    setState(c, 'error', `debug error: ${e.message}`);
    logTo(c, `debug error: ${e.message}`);
  }
}

// A step verb (continue / next / stepIn / stepOut / stepBack / reverseContinue) on the active session.
function debugStep(c, command) {
  if (dapCard !== c || !dapClient) return;
  if (c.editor) c.editor.clearStopLine();
  // Immediately clear the previous `paused` banner so UI & automation wait for the new stop.
  const verb = (command === 'stepBack' || command === 'reverseContinue') ? 'rewinding…' : 'stepping…';
  setState(c, 'running', verb);
  return queueDapOp(async () => {
    if (dapCard !== c || !dapClient) return;
    try {
      const reply = await dapClient.send(command, {});
      await dapHandle(c, reply);
    } catch (e) {
      setState(c, 'error', `debug step failed: ${e.message}`);
      logTo(c, `debug step failed: ${e.message}`);
    }
  });
}

// Seek the live time-travel DAP session to an arbitrary deterministic turn `targetTurn` (#3409),
// updating the Domain Tree, source stop line, variables, Visual, Authority, and Perf in lockstep.
function dapSeek(c, targetTurn) {
  if (dapCard !== c || !dapClient) return;
  const t = Math.max(0, Math.floor(Number(targetTurn) || 0));
  if (c.editor) c.editor.clearStopLine();
  setState(c, 'running', `seeking to turn ${t}…`);
  return queueDapOp(async () => {
    if (dapCard !== c || !dapClient) return;
    try {
      const reply = await dapClient.send('seek', { t });
      await dapHandle(c, reply);
    } catch (e) {
      setState(c, 'error', `debug seek failed: ${e.message}`);
      logTo(c, `debug seek failed: ${e.message}`);
    }
  });
}

// End the session: clear the stop highlight and restore the editor synchronously, then disconnect.
async function endDebug(c, message) {
  if (!dapClient || dapCard !== c) {
    if (message && c) setState(c, 'done', message);
    return;
  }
  const client = dapClient;
  dapClient = null;
  dapCard = null;
  dapWatch = new Set();
  dapDisasmCache = new Map();
  dapDisasmBps = new Map();
  dapResumeTier = null;
  dapTurn = 0;
  dapMaxTurn = 0;
  if (c.editor) {
    c.editor.clearStopLine();
    c.editor.setReadOnly(false);
  }
  if (c.el.dbgStack) c.el.dbgStack.innerHTML = '';
  if (c.el.dbgSource) c.el.dbgSource.innerHTML = '';
  if (c.el.dbgResumeFast) c.el.dbgResumeFast.hidden = true;
  c.el.dbg.classList.remove('active');
  c.el.run.disabled = broken;
  if (c.lastReport || c.lastTelemetry) {
    updateCardWorkbench(c, { report: c.lastReport, telemetry: c.lastTelemetry, delta: null, dapTimeTravel: null });
  }
  if (message) setState(c, 'done', message);
  try {
    await client.send('disconnect', {});
  } catch { /* worker already closed */ }
  client.close();
}

// Parse + verify a card's Temen text **inside the sandbox** (`temen_parse`) and return the encoded
// module bytes, or `null` after putting the card into its error state (the message is pinned on the
// offending line). Shared by the Worker-driven text runner and the JS-powerbox one below.
function parseGuest(c, rec, src) {
  const srcBytes = new TextEncoder().encode(src);
  if (srcBytes.length === 0) {
    setState(c, 'error', 'parse error: empty source');
    runEnd(rec, { ok: false });
    return null;
  }
  const u8 = () => new Uint8Array(eng.memory.buffer);
  const tParse = performance.now();
  const p = eng.ex.temen_alloc(srcBytes.length);
  u8().set(srcBytes, p);
  const ok = eng.ex.temen_parse(p, srcBytes.length);
  eng.ex.temen_dealloc(p, srcBytes.length);
  const out = u8().slice(eng.ex.temen_parse_ptr(), eng.ex.temen_parse_ptr() + eng.ex.temen_parse_len());
  if (ok !== 1) {
    const msg = new TextDecoder().decode(out);
    setState(c, 'error', msg);
    c.editor.markError(msg); // pin the offending line in the editor when we can locate it
    runNote(rec, { parseError: msg });
    runEnd(rec, { ok: false });
    return null;
  }
  runStage(rec, 'parse', performance.now() - tParse);
  logTo(c, `parsed: ${srcBytes.length}B text → ${out.length}B module`);
  runNote(rec, { srcBytes: srcBytes.length, moduleBytes: out.length });
  return out;
}

// A powerbox defined **in the page** (`web/powerbox.js`): the JS pane is the host. The guest still
// parses, verifies and runs inside the sandbox, as an ordinary on-ramp run; what is new is where its
// capabilities come from — the page names them, the module's import manifest binds them, and each
// call is serviced by the JS function of that name, here on the main thread where it lives.
async function runJsPowerbox(c) {
  const rec = runStart(c, { tier: 'interpreter', mode: 'js-powerbox' });
  setState(c, 'running', 'parsing…');
  c.el.result.textContent = '';
  c.el.stdout.textContent = '';
  const guest = parseGuest(c, rec, c.editor.getValue());
  if (!guest) return;

  // The pane evaluates to `{ name: handler }` — the whole powerbox, one function per capability.
  // `print` is the only thing the page lends it: this card's output pane.
  let caps;
  try {
    const print = (text) => { c.el.stdout.textContent += text; };
    caps = new Function('print', `"use strict"; return (${c.jsEditor.getValue()});`)(print);
    if (!caps || typeof caps !== 'object') throw new Error('the powerbox must be an object of capabilities');
  } catch (e) {
    setState(c, 'error', `powerbox error: ${e.message}`);
    logTo(c, `powerbox error: ${e.message}`);
    runNote(rec, { powerboxError: e.message });
    runEnd(rec, { ok: false });
    return;
  }
  const names = Object.keys(caps);
  logTo(c, `powerbox: [${names.join(', ')}]`);

  c.el.run.disabled = true;
  setState(c, 'running', 'running…');
  const t0 = performance.now();
  let out;
  try {
    out = definePowerbox(eng, caps).run(guest);
  } catch (e) {
    setState(c, 'error', `run error: ${e.message}`);
    logTo(c, `run error: ${e.message}`);
    runEnd(rec, { ok: false });
    return;
  } finally {
    c.el.run.disabled = broken;
  }
  const ms = runStage(rec, 'run:interpreter', performance.now() - t0).toFixed(0);
  if (out.status !== 0) {
    // A refusal (an import no handler defines) and a trap both land here, with the engine's message.
    const msg = out.error || `run failed: status ${out.status}`;
    setState(c, 'error', msg);
    logTo(c, msg);
    runNote(rec, { runError: msg });
    runEnd(rec, { ok: false, status: out.status });
    return;
  }
  c.el.result.textContent = `${out.value}`;
  setState(c, 'done', `done: ${names.length} JS capabilit${names.length === 1 ? 'y' : 'ies'} · ${ms}ms`);
  logTo(c, `run → ${out.value} in ${ms}ms`);
  runEnd(rec, { ok: true, status: out.status, result: `${out.value}` });
}

// Temen **text** guests: parse+verify inside the sandbox (`temen_parse`), then run across Workers under the
// card's selected powerbox recipe.
async function runText(c) {
  const mode = c.el.mode.value;
  // The `jit` powerbox recipe runs the guest on the §22 guest-JIT (host-compiled units in the shared
  // Domain) — the wasm-JIT tier for TEMEN-text demos; every other recipe runs on the bytecode engine.
  const rec = runStart(c, { tier: mode === 'jit' ? 'wasm-JIT' : 'interpreter', mode });
  setState(c, 'running', 'parsing…');
  const src = c.editor.getValue();
  c.el.result.textContent = '';
  c.el.stdout.textContent = '';
  c.el.canvas.hidden = true;

  const guest = parseGuest(c, rec, src);
  if (!guest) return;

  // The `onramp` recipe: the same single-threaded host the pre-built C/C++ cards run on
  // (`temen_run_onramp`) — a `_start` that resolves its powerbox **by name** (`self.resolve`), the
  // named `instantiator`/`budget`/`child` grants a detached spawn needs, and a stdout pane. No
  // Workers: a pre-mapped SharedRegion aliases the parent's pages into the child's window, which
  // has no analogue across separate `WebAssembly.Memory`s (the par driver refuses it, by design).
  if (mode === 'onramp') {
    setState(c, 'running', 'running…');
    const t0 = performance.now();
    const { rv, status, stdout } = moduleInterp(guest, null);
    const ms = runStage(rec, 'run:interpreter', performance.now() - t0).toFixed(0);
    c.el.result.textContent = `${rv}`;
    c.el.stdout.textContent = stdout;
    if (status === 0 || status === 5) {
      setState(c, 'done', `done · ${ms}ms`);
      logTo(c, `run → ${rv} in ${ms}ms`);
      runEnd(rec, { ok: true, status, result: `${rv}` });
    } else {
      setState(c, 'error', `run failed: status ${status} (1=decode 2=unsupported 3=trap)`);
      runEnd(rec, { ok: false, status });
    }
    return;
  }

  const winSize = winSizeOf(src);
  if (winSize === null) {
    const msg = 'run refused: the threaded runner allocates at most 16 MiB (memory 24)';
    setState(c, 'error', msg);
    logTo(c, msg);
    runEnd(rec, { ok: false });
    return;
  }
  aborter = new AbortController();
  c.el.run.disabled = true;
  c.el.stop.disabled = false;
  setState(c, 'running', 'running…');
  const opts = {
    jit: mode === 'jit',
    inst: mode === 'inst',
    // The §14 recipe's budget: the root's detached children are paid from it (1 MiB).
    minter: mode === 'inst' ? 1 << 20 : 0,
    io: mode === 'io',
    // Slice 2 (WASM_AOT.md): the compute-only recipe defaults to the wasm-JIT tier-up path — the
    // interpreter drives, hot in-subset functions run on emitted wasm over the same live window
    // (fail-closed per-function; validated interp≡tier-up in `browser-tierup-mainline-test.mjs`). The
    // §22-`jit`/§14-`inst` recipes have their own JIT; `io` stays on the interpreter for now.
    tierup: mode === 'plain',
    winSize,
    signal: aborter.signal,
  };
  // An I/O card's output shows as its threads write it.
  if (mode === 'io') {
    const dec = new TextDecoder();
    c.el.stdout.textContent = '';
    opts.onOutput = (out) => { c.el.stdout.textContent += dec.decode(out, { stream: true }); };
  }
  const t0 = performance.now();
  let curPar;
  try {
    curPar = await ensureParRunner();
    const { value, started, tierups } = await curPar.run(guest, opts);
    const tiered = opts.tierup && tierups > 0;
    const label = tiered ? 'interpreter+wasm-JIT' : mode === 'jit' ? 'wasm-JIT' : 'interpreter';
    const ms = runStage(rec, `run:${label}`, performance.now() - t0).toFixed(0);
    c.el.result.textContent = `${value}`;
    if (mode === 'io') c.el.stdout.textContent = readParStdout(curPar.eng);
    const tierNote = tiered ? ` · ${tierups} region${tierups === 1 ? '' : 's'} on emitted wasm` : '';
    setState(c, 'done', `done: ${started} Worker${started === 1 ? '' : 's'} · ${ms}ms${tierNote}`);
    logTo(c, `run → ${value} across ${started} Workers in ${ms}ms${tierNote}`);
    runNote(rec, { workers: started, tierups });
    runEnd(rec, { ok: true, result: value });
  } catch (e) {
    // #2246: if any Worker was forcibly terminated mid-engine, discard this parallel engine's
    // memory and rotate to a fresh one on the next Run — the page itself stays completely usable.
    if (e.broken || curPar?.run?.isBroken?.()) rotateParRunner();
    if (e.message === 'stopped') {
      setState(c, 'stopped', 'stopped');
      logTo(c, 'stopped by user');
      runNote(rec, { stopped: true });
      runEnd(rec, { ok: false });
    } else {
      setState(c, 'error', `run error: ${e.message}`);
      logTo(c, `run error: ${e.message}`);
      runNote(rec, { runError: e.message });
      runEnd(rec, { ok: false });
    }
  } finally {
    if (curPar?.run?.isBroken?.()) rotateParRunner();
    aborter = null;
    c.el.run.disabled = broken;
    c.el.stop.disabled = true;
  }
}

// A card's Run: supersede any running reactor, then dispatch by kind.
async function runDemo(c) {
  if (broken) return;
  if (c.editor) c.editor.clearError();
  if (dapCard) await endDebug(dapCard, null); // a fresh Run supersedes any debug session
  await stopReactor(); // a fresh Run supersedes any running reactor loop
  const ex = c.ex;
  if (ex.kind === 'session') return runSession(c);
  if (ex.kind === 'pg') return runPg(c);
  if (ex.kind === 'chibicc') return runChibicc(c);
  if (ex.kind === 'selfhost') return runSelfhost(c);
  if (ex.kind === 'nimc') return runNimc(c);
  if (ex.kind === 'plan') return runPlanCard(c);
  if (ex.kind === 'shell' || ex.kind === 'bash') return runCommandShell(c);
  if (ex.kind === 'bash-i' || ex.kind === 'bash-i-coop') return runBashInteractive(c);
  if (ex.kind === 'module') return runModule(c);
  if (ex.kind === 'jspb') return runJsPowerbox(c);
  return runText(c);
}

// A card's Stop: close a live Postgres/bash session, end a running reactor, or abort a threaded run.
function stopDemo(c) {
  if (c.bashSession) {
    // Private-memory card worker (#2246/#3362): terminating it frees its isolated memory cleanly,
    // so the user can click Run again immediately with zero page reload.
    c.bashSession.close();
    c.bashSession = null;
    if (c.el.term) c.el.term.disabled = true;
    c.el.run.disabled = broken;
    c.el.stop.disabled = true;
    setState(c, 'stopped', 'stopped');
    return;
  }
  if (c.pgSession) {
    if (c.pgWorkerKey && snapshotClient) {
      snapshotClient.pgClose(c.pgWorkerKey);
      c.pgWorkerKey = null;
    } else {
      eng.ex.temen_pg_close();
    }
    c.pgSession = false;
    c.el.run.disabled = broken;
    c.el.stop.disabled = true;
    // Stop closes the *live* backend but keeps the saved snapshot, so Run reopens the same database.
    setState(c, 'stopped', 'session closed — Run reopens your saved database (`\\reset` for a clean one)');
    return;
  }
  // A reactor is this card's to stop whenever one is **open** — which is not the same as "a frame
  // callback is pending": a run paused for scrubbing has no rAF and is still very much open.
  if (activeReactorCard !== null || reactorRAF !== null) {
    stopReactor();
    c.el.run.disabled = broken;
    c.el.stop.disabled = true;
    setState(c, 'stopped', 'stopped');
  } else {
    aborter?.abort();
  }
}

// ---- DOM: build one card per demo + the sidebar --------------------------------------------------
const slug = (name) => name.toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-+|-+$/g, '');
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

// ---- editor state: persistence + shareable permalinks --------------------------------------------
// Each editable card's source is persisted under its slug so edits survive a reload; "Reset" restores
// the demo's default and drops the saved copy. localStorage is best-effort — a private-mode/quota
// error must never break the page, so every access is guarded.
const STORE_PREFIX = 'temen-play:src:';
const loadSaved = (id) => { try { return localStorage.getItem(STORE_PREFIX + id); } catch { return null; } };
const saveSrc = (id, value, dflt) => {
  try {
    if (value === dflt) localStorage.removeItem(STORE_PREFIX + id); // back to default ⇒ forget it
    else localStorage.setItem(STORE_PREFIX + id, value);
  } catch { /* private mode / quota — persistence is best-effort */ }
};
const clearSaved = (id) => { try { localStorage.removeItem(STORE_PREFIX + id); } catch { /* ignore */ } };

// URL-safe base64 of a UTF-8 string (for the `#src=` permalink payload). Byte-by-byte, not a spread,
// so a large source can't blow the call stack.
function toB64Url(str) {
  const bytes = new TextEncoder().encode(str);
  let bin = '';
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}
function fromB64Url(b64) {
  const bin = atob(b64.replace(/-/g, '+').replace(/_/g, '/'));
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new TextDecoder().decode(bytes);
}

// Build a link that reproduces a card's current editor contents: `…/play.html#demo=<slug>&src=<b64url>`.
const buildShareURL = (id, src) =>
  `${location.origin}${location.pathname}#${new URLSearchParams({ demo: id, src: toB64Url(src) }).toString()}`;

// Copy a permalink for this card to the clipboard (falling back to the address bar if the clipboard is
// blocked — e.g. an insecure context or a denied permission).
async function shareCard(c) {
  const url = buildShareURL(c.id, c.editor.getValue());
  try {
    await navigator.clipboard.writeText(url);
    setState(c, 'done', 'link copied to clipboard');
  } catch {
    location.hash = url.slice(url.indexOf('#') + 1);
    setState(c, 'done', 'link in the address bar — copy it');
  }
  logTo(c, url);
}

// Apply a shared editor state from the URL hash (`#demo=<slug>&src=<b64url>`) once at startup: seed the
// target card's editor and open it in focused Workbench view.
function applyHash() {
  if (!location.hash) return;
  let params;
  try { params = new URLSearchParams(location.hash.slice(1)); } catch { return; }
  const id = params.get('demo');
  if (!id) return;
  const c = cards.find((card) => card.id === id);
  if (!c) return;
  const src = params.get('src');
  if (src != null && c.editor) {
    try { c.editor.setValue(fromB64Url(src)); } catch { /* malformed payload — leave the default */ }
  }
  selectWorkbenchDemo(c, { focus: true, updateHash: false });
}

const POWERBOX_MODES = [
  ['plain', 'none (compute only)'],
  ['io', 'host I/O (stdout)'],
  ['jit', 'guest JIT (§22)'],
  ['inst', 'instantiator + budget (§14)'],
  ['onramp', 'on-ramp host (named powerbox, one thread)'],
];

function buildCard(name, ex) {
  const id = slug(name);
  const section = el('section', 'demo');
  section.id = 'demo-' + id;
  section.dataset.demo = name; // stable hook for tests
  section.append(el('h2', 'demo-title', name));
  section.append(el('p', 'desc', ex.desc || ''));

  // Temen text (no `kind`) and editable modules (Lua/SQL/Postgres) get an editor; a fixed C guest or a
  // reactor gets a lightweight read-only note (its "source" is a pre-built binary).
  const editable = !ex.kind || !!ex.editable;
  // A card with a dropdown of programs (`ex.programs`, the Nim card's): the picked program is the
  // editor's default source, so Reset restores it, and the pick persists as an edit does.
  const programs = ex.programs || null;
  let program = programs && (programs.find((p) => p.name === loadSaved(id + ':program')) || programs[0]);
  let dflt = program ? program.src : (ex.src || '');
  let editor = null;
  if (editable) {
    const ta = el('textarea');
    ta.value = dflt;
    const wrap = el('div', 'editor');
    wrap.appendChild(ta);
    section.appendChild(wrap);
    editor = createEditor(ta, ex.lang || 'temen');
    // Restore a previously edited source, then persist every edit under this card's slug.
    const saved = loadSaved(id);
    if (saved != null && saved !== dflt) editor.setValue(saved);
    editor.onChange(() => saveSrc(id, editor.getValue(), dflt));
    // Debug-capable cards: a gutter click toggles a breakpoint (live-synced to an active session), and
    // the demo may pre-place one. (`c` is referenced by the click closure, which only fires post-build.)
    if (ex.debug) {
      if (ex.bp != null) editor.toggleBreakpoint(ex.bp);
      editor.onGutterClick((line) => {
        editor.toggleBreakpoint(line);
        if (dapCard === c) queueDapOp(() => dapSyncBreakpoints(c));
      });
    }
  }
  // A card that defines its powerbox in JS (`kind: 'jspb'`) gets a second editor: the guest above, the
  // JavaScript that implements the capabilities it imports here. Both are editable and both persist.
  let jsEditor = null;
  if (ex.js) {
    section.appendChild(el('p', 'desc', 'the powerbox — one JavaScript function per capability the guest imports:'));
    const ta = el('textarea');
    ta.value = ex.js;
    const wrap = el('div', 'editor');
    wrap.appendChild(ta);
    section.appendChild(wrap);
    jsEditor = createEditor(ta, 'js');
    const saved = loadSaved(id + ':js');
    if (saved != null && saved !== ex.js) jsEditor.setValue(saved);
    jsEditor.onChange(() => saveSrc(id + ':js', jsEditor.getValue(), ex.js));
  }
  if (!editable) {
    section.appendChild(el('pre', 'note',
      ex.kind === 'bash-i' || ex.kind === 'bash-i-coop'
        ? `Real GNU bash, interactive (${ex.url}). Click Run to start the session, then type at the prompt in the input below — every key goes to the terminal (readline line editing, arrows, Ctrl+C / Ctrl+D / Ctrl+Z). Stop tears the session down.`
        : ex.kind === 'session'
        ? `Pre-built on-ramp reactor module (${ex.url}). Click Run — the page calls tick() once per animation frame; the arrow keys steer it through the keyboard capability.`
        : ex.kind === 'selfhost'
        ? `chibicc compiling its own source. Pick one of chibicc’s cc1 translation units and click Run — chibicc.temen compiles that file to a linkable TEMEN-IR object, reading its ~96-file glibc header closure from the seeded in-memory filesystem, entirely in your browser. The emitted object appears below; "Prove interp ≡ JIT" recompiles it on both engines and checks they’re byte-identical.`
        : `Pre-built on-ramp module (${ex.url}). Click Run — it executes as a real C/C++ guest via temen_run_onramp; its stdout appears below.`));
  }

  const controls = el('div', 'controls');
  let modeSel = null;
  if (!ex.kind) {
    modeSel = el('select');
    for (const [v, label] of POWERBOX_MODES) {
      const o = el('option', null, label);
      o.value = v;
      modeSel.appendChild(o);
    }
    modeSel.value = ex.mode;
    const l = el('label', null, 'powerbox ');
    l.appendChild(modeSel);
    controls.appendChild(l);
  }
  // The self-host card picks which of chibicc's own cc1 TUs to compile; the option value is the TU's
  // memfs-relative path (its key in the seeded closure image), read by `runSelfhost`.
  let tuSel = null;
  if (ex.kind === 'selfhost') {
    tuSel = el('select');
    for (const tu of ex.tus || []) {
      const o = el('option', null, tu);
      o.value = `frontend/chibicc/${tu}`;
      tuSel.appendChild(o);
    }
    const l = el('label', null, 'translation unit ');
    l.appendChild(tuSel);
    controls.appendChild(l);
  }
  let progSel = null;
  if (programs) {
    progSel = el('select', 'program');
    for (const p of programs) progSel.appendChild(el('option', null, p.name));
    progSel.value = program.name;
    const l = el('label', null, 'program ');
    l.appendChild(progSel);
    controls.appendChild(l);
  }
  const runBtn = el('button', 'run', 'Run');
  runBtn.disabled = true;
  const stopBtn = el('button', 'stop', 'Stop');
  stopBtn.disabled = true;
  controls.append(runBtn, stopBtn);
  // Editable cards get Reset (restore the demo's default source) + Share (copy a permalink of the
  // current editor contents). A fixed/reactor card has no editable source, so neither applies.
  let resetBtn = null, shareBtn = null;
  if (editable) {
    resetBtn = el('button', 'reset', 'Reset');
    resetBtn.title = 'Restore this demo’s original source';
    shareBtn = el('button', 'share', 'Share');
    shareBtn.title = 'Copy a link that reproduces the current editor contents';
    controls.append(resetBtn, shareBtn);
  }
  // The chibicc C card gets a "debug info (-g)" checkbox: off by default (chibicc then compiles clean,
  // fast IR — the `debug.*` waist is ~a third of the output). Ticking it makes chibicc emit the source
  // waist (so Run shows the `debug.*` sections) and enables source-level C debugging via the Debug
  // button below. Default-on for a card that carries `gOn` (the ready-to-debug demo).
  let gflag = null;
  if (ex.kind === 'chibicc') {
    const l = el('label', 'jit-label');
    l.title = 'Emit chibicc’s debug info (source lines + variable names). Off = clean, fast IR; on = debuggable.';
    gflag = el('input');
    gflag.type = 'checkbox';
    gflag.checked = !!ex.gOn;
    l.append(gflag, ' debug info (-g)');
    controls.appendChild(l);
  }
  // A debug-capable card gets a Debug button (starts a worker-hosted DAP session on the bytecode
  // engine — source-level for Temen/-g C, automatic on-demand IR disassembly for binary `.temen`).
  const hasDbgPanel = !!(ex.debug || ex.kind === 'session' || (ex.kind === 'module' && ex.url));
  let debugBtn = null;
  if (ex.debug || (ex.kind === 'module' && ex.url)) {
    debugBtn = el('button', 'debug', 'Debug');
    debugBtn.title = ex.kind === 'chibicc'
      ? 'Compile with -g and debug the C at source level — breakpoints on C lines, C locals by name (tick "debug info (-g)" first)'
      : ex.kind === 'module'
        ? 'Debug this binary .temen module on the bytecode engine — on-demand IR disassembly, stepping, SSA registers'
        : 'Debug this Temen program on the bytecode engine — breakpoints, stepping, variables';
    debugBtn.disabled = true;
    controls.appendChild(debugBtn);
  }
  let jit = null;
  let proveBtn = null;
  if (ex.jit) {
    // A reactor emits its per-frame tick(); a module (and the chibicc compiler) emits the whole _start.
    // The parity check compares the framebuffer (reactor, per frame) or the stdout / emitted IR
    // (module / chibicc, run-to-completion) accordingly.
    const isModule = ex.kind === 'module' || ex.kind === 'chibicc' || ex.kind === 'selfhost';
    const l = el('label', 'jit-label');
    l.title = isModule
      ? 'Run the whole guest (_start) on emitted wasm (wasm-JIT tier) instead of the interpreter'
      : 'Run the reactor’s tick() on emitted wasm (wasm-JIT tier) instead of the interpreter';
    jit = el('input', 'jit-toggle');
    jit.type = 'checkbox';
    // Default the wasm-JIT tier ON for every jit card — including warm-snapshot cards (QuickJS/Tcl),
    // which now default to the accelerated warm cascade warm+JIT → warm-coop → warm-interp (#816): init
    // stays paid-once via the snapshot, and the eval runs ~10x faster on emitted wasm than the warm
    // interpreter (bench_warm_coop.mjs), even cold. Unticking forces the plain warm interpreter (a tier
    // comparison / the "Prove interp ≡ JIT" baseline).
    jit.checked = true;
    l.append(jit, ' wasm-JIT');
    controls.appendChild(l);
    // "Prove it": run the guest on both tiers and assert the result is byte-identical.
    proveBtn = el('button', 'prove', 'Prove interp ≡ JIT');
    proveBtn.title = isModule
      ? 'Run the guest on the interpreter and the wasm-JIT tier and check stdout is byte-identical'
      : 'Run 30 frames on the interpreter and the wasm-JIT tier and check the framebuffer is byte-identical';
    proveBtn.disabled = true;
    controls.appendChild(proveBtn);
  }
  let parallel = null;
  if (ex.parallel) {
    const l = el('label', 'jit-label');
    const canPar = !!self.crossOriginIsolated;
    l.title = canPar
      ? 'Run across real Web Workers (Executor 2) with emitted leaves; untick to run on the single-Worker cooperative pump'
      : 'Requires cross-origin isolation (SharedArrayBuffer); falling back to the single-Worker cooperative pump';
    parallel = el('input', 'parallel-toggle');
    parallel.type = 'checkbox';
    parallel.checked = canPar;
    parallel.disabled = !canPar;
    l.append(parallel, ' parallel (Workers)');
    controls.appendChild(l);
  }
  const state = el('span', 'state', 'ready');
  state.dataset.state = 'ready';
  controls.appendChild(state);
  section.appendChild(controls);

  // #1122 — the interactive bash card's terminal input line: Enter sends the line (+ '\n') into
  // the session's line discipline; Ctrl+C / Ctrl+D send the raw control bytes. Wired by
  // `runBashInteractive` (disabled until a session is live).
  let term = null;
  if (ex.kind === 'bash-i' || ex.kind === 'bash-i-coop') {
    term = el('input', 'term-input');
    term.type = 'text';
    term.placeholder = 'type a command and press Enter (Ctrl+C / Ctrl+D work) — Run starts the session';
    term.disabled = true;
    term.style.width = '100%';
    term.style.boxSizing = 'border-box';
    term.style.fontFamily = 'monospace';
    section.appendChild(term);
  }

  // Reactor cards get a **scrub bar**: the run's keyframe ladder made steerable (#1457). Hidden until
  // this card's reactor is the live one. Dragging the range pauses the loop and seeks — restore the
  // newest keyframe at or before the target, then re-run forward over the taped input; Resume plays on
  // from wherever you stopped, abandoning the future you scrubbed past.
  let scrubRow = null;
  if (ex.kind === 'session') {
    const wrap = el('div', 'scrub');
    wrap.hidden = true;
    const back = el('button', 'scrub-step scrub-back', '◀');
    back.title = 'Step back one frame';
    const fwd = el('button', 'scrub-step scrub-fwd', '▶');
    fwd.title = 'Step forward one frame';
    const range = el('input', 'scrub-range');
    range.type = 'range';
    range.min = '0';
    range.max = '0';
    range.value = '0';
    range.title = 'Scrub through the frames the ladder still holds';
    const label = el('span', 'scrub-label', 'frame 0');
    const resume = el('button', 'scrub-resume', 'Resume');
    resume.title = 'Play on from this frame (the frames after it are abandoned)';
    resume.disabled = true;
    const inspect = el('button', 'scrub-inspect', 'Inspect in Debugger');
    inspect.title = 'Freeze this frame as a v61 artifact and open it in the time-travel DAP debugger (IR disassembly + stepping + Resume fast)';
    wrap.append(back, range, fwd, label, resume, inspect);
    section.appendChild(wrap);
    scrubRow = { wrap, range, label, resume, inspect, back, fwd };
    // A seek is reactor work: it runs the frames it crosses, so it waits for a frame in flight. A drag
    // fires faster than frames replay, so a seek waiting its turn takes the latest target instead of
    // queueing another. The bar shows the target at once, so a step taken before the seek lands counts
    // from where it is going.
    let seekWanted = null;
    const seekTo = (t) => {
      if (!scrub) return;
      scrubPause();
      scrub.viewing = Math.max(0, Math.min(t, scrubLen()));
      scrubRender();
      const waiting = seekWanted !== null;
      seekWanted = t;
      if (waiting) return;
      reactorDo(async () => {
        const target = seekWanted;
        seekWanted = null;
        await scrubSeek(target);
      });
    };
    range.addEventListener('input', () => seekTo(Number(range.value)));
    back.addEventListener('click', () => seekTo((scrub ? (scrub.viewing ?? scrubTick()) : 0) - 1));
    fwd.addEventListener('click', () => seekTo((scrub ? (scrub.viewing ?? scrubTick()) : 0) + 1));
    resume.addEventListener('click', () => reactorDo(() => {
      if (!scrub || scrub.viewing == null) return;
      scrubResumeFrom(scrub.viewing);
      resumeReactorLoop();
    }));
    inspect.addEventListener('click', () => inspectReactorInDebugger(c));
  }

  // …and a **save-state** row (#1458): freeze this guest to a §12 artifact in IndexedDB and come back
  // to it later — after a Stop, after a reload, after closing the tab. Unlike the scrub row this one is
  // always visible, because Load is exactly what you want on a cold page where nothing is running.
  let saveRow = null;
  if (ex.kind === 'session') {
    const wrap = el('div', 'savestate');
    const save = el('button', 'save-btn save-write', 'Save state');
    save.title = 'Freeze this guest where it stands (works while scrubbed back, too)';
    save.disabled = true;
    const load = el('button', 'save-btn save-load', 'Load state');
    load.title = 'Resume from the saved state — _start is skipped, the guest is already booted';
    load.disabled = true;
    const clear = el('button', 'save-btn save-clear', 'Clear');
    clear.title = 'Forget the saved state';
    clear.disabled = true;
    const exportBtn = el('button', 'save-btn save-export', 'Export');
    exportBtn.title = 'Download a portable canonical v61 .temen-snap artifact (thawable in another tab or temen-run --thaw)';
    exportBtn.disabled = true;
    const importBtn = el('button', 'save-btn save-import', 'Import');
    importBtn.title = 'Load and thaw a portable canonical v61 .temen-snap file';
    importBtn.disabled = true;
    const importInput = el('input', 'save-import-input');
    importInput.type = 'file';
    importInput.accept = '.temen-snap,.snap,.bin,application/octet-stream';
    importInput.hidden = true;
    const label = el('span', 'save-label', 'no saved state');
    wrap.append(save, load, clear, exportBtn, importBtn, importInput, label);
    section.appendChild(wrap);
    saveRow = { wrap, save, load, clear, exportBtn, importBtn, importInput, label };
    save.addEventListener('click', () => saveStateWrite(c));
    load.addEventListener('click', () => saveStateLoad(c));
    clear.addEventListener('click', () => saveStateClear(c));
    exportBtn.addEventListener('click', () => saveStateExport(c));
    importBtn.addEventListener('click', () => importInput.click());
    importInput.addEventListener('change', () => {
      const f = importInput.files && importInput.files[0];
      importInput.value = '';
      if (f) saveStateImport(c, f);
    });
  }

  const workbenchEl = el('div', 'workbench');
  workbenchEl.hidden = true;
  section.appendChild(workbenchEl);

  const out = el('div', 'output');
  const canvas = el('canvas', 'canvas');
  canvas.hidden = true;
  const gpucanvas = el('canvas', 'gpucanvas');
  gpucanvas.hidden = true;
  const legacyDetails = document.createElement('details');
  legacyDetails.className = 'legacy-out';
  legacyDetails.open = true;
  const legacySummary = document.createElement('summary');
  legacySummary.textContent = 'Raw result & run log';
  const result = el('pre', 'result');
  const stdout = el('pre', 'stdout');
  const logEl = el('pre', 'log');
  legacyDetails.append(legacySummary, el('strong', null, 'result'), result,
    el('strong', null, 'stdout'), stdout, el('strong', null, 'log'), logEl);
  out.append(canvas, gpucanvas, legacyDetails);
  section.appendChild(out);

  // On-screen dpad for the interactive reactors: arrows steer, plus the action keys Doom's menus/play
  // use. Only rendered for reactor cards; CSS shows it on touch / narrow screens. Each button dispatches
  // the same keyboard-cap event as the physical key (pressed on pointerdown, released on up/leave).
  let dpad = null;
  if (ex.kind === 'session') {
    dpad = el('div', 'dpad');
    // [label, JS keyCode] — arrows (37/38/40/39), fire (Ctrl 17), use (Space 32), enter (13), esc (27).
    for (const [label, code] of [['←', 37], ['↑', 38], ['↓', 40], ['→', 39], ['fire', 17], ['use', 32], ['↵', 13], ['esc', 27]]) {
      const b = el('button', 'dkey', label);
      b.type = 'button';
      b.dataset.key = String(code);
      const press = (down) => (ev) => { ev.preventDefault(); sendReactorKey(code, down ? 1 : 0); };
      b.addEventListener('pointerdown', press(true));
      b.addEventListener('pointerup', press(false));
      b.addEventListener('pointerleave', press(false));
      b.addEventListener('pointercancel', press(false));
      dpad.appendChild(b);
    }
    section.appendChild(dpad);
  }
  // Pointer + wheel over the canvas → the `mouse` capability, for cards that declare `mouse` (the Uxn
  // card's Varvara Mouse device). Coordinates map from the CSS-scaled canvas to frame pixels; JS
  // `buttons` (1 left, 2 right, 4 middle) are remapped to Varvara's (1 left, 2 middle, 4 right). Only
  // while this card's loop runs, so an idle canvas never queues events.
  if (ex.kind === 'session' && ex.mouse) {
    const pointer = (e) => {
      if (reactorRAF === null || activeReactorCard !== c) return;
      const r = canvas.getBoundingClientRect();
      const x = Math.max(0, Math.min(canvas.width - 1, Math.floor((e.clientX - r.left) * canvas.width / r.width)));
      const y = Math.max(0, Math.min(canvas.height - 1, Math.floor((e.clientY - r.top) * canvas.height / r.height)));
      const b = (e.buttons & 1) | (e.buttons & 4 ? 2 : 0) | (e.buttons & 2 ? 4 : 0);
      sendReactorMouse(0, (b << 24) | (x << 12) | y);
    };
    canvas.addEventListener('pointermove', pointer);
    canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); pointer(e); });
    canvas.addEventListener('pointerup', pointer);
    canvas.addEventListener('contextmenu', (e) => e.preventDefault());
    canvas.addEventListener('wheel', (e) => {
      if (reactorRAF === null || activeReactorCard !== c) return;
      e.preventDefault();
      const dx = Math.sign(e.deltaX), dy = Math.sign(e.deltaY);
      sendReactorMouse(1, ((dx & 0xffff) << 16) | (dy & 0xffff));
    }, { passive: false });
    canvas.style.touchAction = 'none';
  }

  // Debugger panel (worker-hosted DAP over the bytecode engine, #3363): step controls, call stack,
  // automatic Temen IR disassembly viewer for stripped binaries/reactors, and live Variables pane.
  let dbg = null, dbgVars = null, dbgStack = null, dbgSource = null, dbgResumeFast = null;
  if (hasDbgPanel) {
    dbg = el('div', 'dbg');
    const dc = el('div', 'dbg-controls');
    const mk = (label, title, cmd) => {
      const b = el('button', null, label);
      b.title = title;
      b.dataset.cmd = cmd || 'stop';
      b.addEventListener('click', () => (cmd ? debugStep(c, cmd) : endDebug(c, 'debug session ended')));
      return b;
    };
    dbgResumeFast = el('button', null, '⚡ Resume fast');
    dbgResumeFast.dataset.cmd = 'resumeFast';
    dbgResumeFast.title = 'Freeze current state to canonical v61 and resume 60 fps wasm-JIT playback';
    dbgResumeFast.hidden = true;
    dbgResumeFast.addEventListener('click', () => debugResumeFast(c));
    dc.append(
      mk('▶ Continue', 'Run to the next breakpoint', 'continue'),
      mk('⤼ Step Over', 'Step over the next source line', 'next'),
      mk('↳ Step In', 'Step into a call', 'stepIn'),
      mk('↰ Step Out', 'Run to the caller', 'stepOut'),
      // Reverse debugging (bytecode backend, deterministic replay): step one op back, or run backward
      // to the previous breakpoint.
      mk('⤺ Step Back', 'Re-execute to one step earlier', 'stepBack'),
      mk('◀◀ Reverse', 'Run backward to the previous breakpoint', 'reverseContinue'),
      dbgResumeFast,
      mk('■ Stop', 'End the debug session', null),
    );
    dbgStack = el('div', 'dbg-stack');
    dbgSource = el('div', 'dbg-source');
    dbgVars = el('pre', 'dbg-vars');
    dbg.append(dc, dbgStack, dbgSource, dbgVars);
    section.appendChild(dbg);
  }

  const workbench = createWorkbenchController(workbenchEl);
  const c = {
    name, ex, editor, jsEditor, id, workbench,
    el: { section, out, legacyDetails, dpad, state, result, stdout, log: logEl, canvas, gpucanvas, workbench: workbenchEl, scrub: scrubRow, save: saveRow, run: runBtn, stop: stopBtn, mode: modeSel, tu: tuSel, jit, parallel, gflag, prove: proveBtn, reset: resetBtn, share: shareBtn, debug: debugBtn, dbg, dbgVars, dbgStack, dbgSource, dbgResumeFast, term },
  };
  // `pickFile` cards: a file input + the canvas as a drop target. The picked file replaces the card's
  // served file (`c.userFile`, under the same guest-visible name) for every later Run; a running loop
  // restarts on it right away. Pick nothing to keep the card's own file.
  if (ex.pickFile) {
    const row = el('div', 'pick');
    const input = el('input');
    input.type = 'file';
    input.accept = '.rom';
    const label = el('label', null, `${ex.pickFile}: `);
    label.appendChild(input);
    row.appendChild(label);
    section.appendChild(row);
    const take = async (f) => {
      if (!f) return;
      c.userFile = { name: ex.fileName, data: new Uint8Array(await f.arrayBuffer()) };
      c.userFileLabel = f.name;
      logTo(c, `picked ${f.name} (${c.userFile.data.length}B) — it runs as ${ex.fileName}; reload the page to go back to the demo`);
      if (activeReactorCard === c) runDemo(c);
    };
    input.addEventListener('change', () => take(input.files[0]));
    canvas.addEventListener('dragover', (e) => { e.preventDefault(); });
    canvas.addEventListener('drop', (e) => { e.preventDefault(); take(e.dataTransfer.files[0]); });
  }
  runBtn.addEventListener('click', () => runDemo(c));
  if (debugBtn) debugBtn.addEventListener('click', () => startDebug(c));
  // chibicc: the Debug button needs debug info, so it tracks the "-g" checkbox (source-level C debugging
  // is only possible with the emitted `debug.*` waist). Non-chibicc debug cards leave it engine-gated.
  if (gflag && debugBtn) {
    const syncDbg = () => { debugBtn.disabled = broken || !engineReady || !gflag.checked; };
    gflag.addEventListener('change', syncDbg);
    c._syncDbgBtn = syncDbg;
  }
  // Clicking a variable's ● toggle arms/clears a data breakpoint; clicking a thread button focuses that
  // thread's stack; clicking a stack frame or IR disassembly line inspects / toggles IR breakpoints.
  if (dbgVars) dbgVars.addEventListener('click', (ev) => {
    const w = ev.target.closest('button[data-watch]');
    if (w && !w.disabled) { dapToggleWatch(c, w.dataset.watch); return; }
    const t = ev.target.closest('button[data-thread]');
    if (t) dapSelectThread(c, Number(t.dataset.thread));
  });
  if (dbgStack) dbgStack.addEventListener('click', (ev) => {
    const f = ev.target.closest('button[data-frame]');
    if (f) queueDapOp(() => dapShowStop(c, Number(f.dataset.frame)));
  });
  if (dbgSource) dbgSource.addEventListener('click', (ev) => {
    const row = ev.target.closest('.ir-line');
    if (row) dapToggleDisasmBp(c, Number(row.dataset.sref), row.dataset.path, Number(row.dataset.line));
  });
  stopBtn.addEventListener('click', () => stopDemo(c));
  if (proveBtn) {
    const prove = c.ex.kind === 'chibicc' ? proveChibiccParity : c.ex.kind === 'selfhost' ? proveSelfhostParity : c.ex.kind === 'module' ? proveModuleParity : proveParity;
    proveBtn.addEventListener('click', () => prove(c));
  }
  // Picking a program replaces the editor's contents with it, as Reset would.
  if (progSel) progSel.addEventListener('change', () => {
    program = programs.find((p) => p.name === progSel.value);
    dflt = program.src;
    editor.setValue(dflt);
    clearSaved(id);
    saveSrc(id + ':program', program.name, programs[0].name);
    editor.clearError();
    setState(c, 'ready', `loaded the ${program.name} program`);
  });
  if (resetBtn) resetBtn.addEventListener('click', () => {
    editor.setValue(dflt);
    clearSaved(id);
    editor.clearError();
    if (jsEditor) { jsEditor.setValue(ex.js); clearSaved(id + ':js'); }
    setState(c, 'ready', 'reset to the original source');
  });
  if (shareBtn) shareBtn.addEventListener('click', () => shareCard(c));
  // Offer Load on a cold page: whether this demo has a save-state is a question for IndexedDB, and the
  // answer is what the row shows before anything has run.
  if (saveRow) saveStateProbe(c);
  return c;
}

function demoCategory(c) {
  const k = c.ex.kind || '';
  if (k === 'plan') return 'Plans';
  if (k === 'session') return 'Interactive';
  if (k === 'chibicc' || k === 'selfhost' || k === 'nimc') return 'Compilers';
  if (k === 'shell' || k === 'bash' || k === 'bash-i' || k === 'bash-i-coop') return 'Shell';
  if (k === 'pg' || (k === 'module' && /Lua|SQLite|JavaScript|Tcl|MicroPython/i.test(c.name))) return 'Languages';
  return 'Temen';
}

let activeWorkbenchCard = null;

function setWorkbenchFocusMode(on, focusCard = null) {
  document.body.classList.toggle('workbench-focus', !!on);
  const toggle = $('workbench-focus');
  if (toggle) toggle.checked = !!on;
  if (on) {
    const target = focusCard || activeWorkbenchCard || cards[0] || null;
    if (target) {
      activeWorkbenchCard = target;
      for (const card of cards) {
        card.el.section.classList.toggle('workbench-active', card === target);
      }
      const lbl = $('workbench-banner-label');
      if (lbl) lbl.textContent = `Workbench · ${target.name}`;
      const nav = $('nav-list');
      if (nav) {
        for (const a of nav.querySelectorAll('.nav-link')) {
          a.classList.toggle('active', a.dataset.target === target.el.section.id);
        }
      }
      refreshAll();
    }
  } else {
    for (const card of cards) card.el.section.classList.remove('workbench-active');
    refreshAll();
  }
}

function selectWorkbenchDemo(c, { focus = true, updateHash = true } = {}) {
  if (!c) return;
  activeWorkbenchCard = c;
  if (focus) {
    setWorkbenchFocusMode(true, c);
  } else {
    c.el.section.scrollIntoView({ block: 'start' });
  }
  if (updateHash) {
    try {
      history.replaceState(null, '', `#demo=${encodeURIComponent(c.id)}`);
    } catch { /* best-effort */ }
  }
}

// The sidebar: searchable demo picker with category chips, Workbench focus mode (choice 3a),
// scroll-spy in all-demos mode, and global Vim / theme toggles.
function buildSidebar() {
  const nav = $('nav-list');
  const searchEl = $('demo-search');
  const catsEl = $('demo-cats');
  const focusToggle = $('workbench-focus');
  const showAllBtn = $('workbench-show-all');

  const navItems = [];
  for (const c of cards) {
    const cat = demoCategory(c);
    const a = el('a', 'nav-link', c.name);
    a.href = `#demo=${encodeURIComponent(c.id)}`;
    a.dataset.target = c.el.section.id;
    a.dataset.demo = c.name;
    a.dataset.category = cat;
    a.addEventListener('click', (ev) => {
      ev.preventDefault();
      selectWorkbenchDemo(c, { focus: true, updateHash: true });
    });
    nav.appendChild(a);
    navItems.push({ c, a, cat, hay: `${c.name} ${c.ex.desc || ''} ${cat}`.toLowerCase() });
  }

  let activeCat = 'All';
  const applyFilter = () => {
    const q = (searchEl ? searchEl.value : '').trim().toLowerCase();
    for (const item of navItems) {
      const catOk = activeCat === 'All' || item.cat === activeCat;
      const qOk = !q || item.hay.includes(q);
      item.a.classList.toggle('filtered-out', !(catOk && qOk));
    }
  };

  if (catsEl) {
    const order = ['All', 'Plans', 'Temen', 'Compilers', 'Languages', 'Interactive', 'Shell'];
    const present = new Set(navItems.map((i) => i.cat));
    for (const cat of order) {
      if (cat !== 'All' && !present.has(cat)) continue;
      const chip = el('button', `demo-cat${cat === 'All' ? ' active' : ''}`, cat);
      chip.type = 'button';
      chip.dataset.cat = cat;
      chip.addEventListener('click', () => {
        activeCat = cat;
        for (const b of catsEl.querySelectorAll('.demo-cat')) {
          b.classList.toggle('active', b.dataset.cat === cat);
        }
        applyFilter();
      });
      catsEl.appendChild(chip);
    }
  }
  if (searchEl) {
    searchEl.addEventListener('input', applyFilter);
  }
  if (focusToggle) {
    focusToggle.addEventListener('change', () => setWorkbenchFocusMode(focusToggle.checked));
  }
  if (showAllBtn) {
    showAllBtn.addEventListener('click', () => {
      setWorkbenchFocusMode(false);
      try { history.replaceState(null, '', location.pathname + location.search); } catch {}
    });
  }

  // Scroll-spy (when browsing all demos): highlight the link whose card is nearest the viewport center.
  const links = new Map(navItems.map(({ a }) => [a.dataset.target, a]));
  const observer = new IntersectionObserver((entries) => {
    if (document.body.classList.contains('workbench-focus')) return;
    for (const entry of entries) {
      const a = links.get(entry.target.id);
      if (a) a.classList.toggle('active', entry.isIntersecting);
    }
  }, { rootMargin: '-45% 0px -45% 0px' }); // a thin band across the vertical middle
  for (const c of cards) observer.observe(c.el.section);
}

// Theme picker: the head script already resolved the initial `data-theme` from the stored preference;
// here we seed the sidebar select and keep it live — persisting the choice and re-resolving `auto`
// against the OS as it changes.
function setupTheme() {
  const sel = $('theme');
  let stored = 'auto';
  try { stored = localStorage.getItem('temen-play:theme') || 'auto'; } catch { /* private mode */ }
  sel.value = stored;
  const mq = matchMedia('(prefers-color-scheme: dark)');
  const apply = (pref) => {
    const dark = pref === 'dark' || (pref === 'auto' && mq.matches);
    document.documentElement.dataset.theme = dark ? 'dark' : 'light';
  };
  sel.addEventListener('change', () => {
    try { localStorage.setItem('temen-play:theme', sel.value); } catch { /* best-effort */ }
    apply(sel.value);
  });
  mq.addEventListener('change', () => { if (sel.value === 'auto') apply('auto'); }); // follow the OS live
}

// #1375: pre-warm the nim card off the main thread: fetch and inflate its toolchain, hand it to the nim
// worker, and compile and run a trivial program there, so the user's first Run pays neither the download
// nor the engine's first, unoptimized pass over a build. Best-effort and at most once: a real Run started
// mid-pre-warm just `cancelNim`s it (no worse than a cold first Run); a completed one makes the Run fast.
let nimPrewarmed = false;
async function nimPrewarm(c) {
  const ex = c.ex;
  if (nimPrewarmed || !snapshotClient || !ex.url) return;
  nimPrewarmed = true;
  try {
    // Reuse `fetchModule`'s cache so the user's real Run re-downloads nothing; the worker keeps the
    // inflated toolchain after this, so the real Run re-uploads nothing either.
    const getAssets = async () => ({ bundle: await gunzip(await fetchModule(ex.url)) });
    setState(c, 'warming', 'warming up the Nim toolchain…');
    await snapshotClient.nimCompile(getAssets, 'echo ""\n');
    setState(c, 'ready', 'toolchain warm — compile is fast');
    globalThis.__nimPrewarmDone = true; // test/telemetry hook (harmless)
  } catch (e) { globalThis.__nimPrewarmErr = String(e && e.message || e); /* best-effort; a real Run warms it anyway */ }
}

// Pre-warm the nim toolchain in the background on its OWN worker (NIMC_KEY) so the user's first Run is the
// fast (~3 s) warm path, not the ~10 s cold one. The cold→warm gap is V8 tiering up (Liftoff→TurboFan) the
// emitted nimsem/hexer guest code inside the worker's isolate — it lives only as long as the worker does
// (the idle-worker reuse fix, #1386, keeps that alive across Runs) and can't be persisted, so warming early
// is the only lever. Two triggers, both idempotent via `nimPrewarmed`:
//   • EAGER, on load (requestIdleCallback, 4 s timeout guarantee) — pays the ~10 s in the background before
//     the user reaches the card. SKIPPED under automation (`navigator.webdriver`): the prewarm is a full
//     compile that allocates the toolchain's large foreign memories (~512 MiB nimsem window etc.), and a
//     browser test that drives its own compile right after load would run two at once and thrash memory
//     (a real CI 30-min-timeout hang, #1386). Real users are unaffected — and if one hits Run before the
//     eager prewarm finishes, runNimc's cancelNim() terminates the in-flight (busy) worker, so no double
//     compile. Deferred to idle so it yields to first paint and the warm cards' prewarm.
//   • SCROLL-into-view (300 px) — always on: the fallback for backgrounded tabs (idle callbacks throttled
//     there) and the "about to use it" signal browser tests exercise explicitly.
function setupNimPrewarm() {
  const nimCard = cards.find((c) => c.ex.kind === 'nimc');
  if (!nimCard) return;
  const automated = typeof navigator !== 'undefined' && navigator.webdriver;
  if (!automated) {
    const fire = () => { if (snapshotClient) nimPrewarm(nimCard); };
    if (typeof requestIdleCallback === 'function') requestIdleCallback(fire, { timeout: 4000 });
    else setTimeout(fire, 1500);
  }
  if (typeof IntersectionObserver === 'function') {
    const obs = new IntersectionObserver((entries) => {
      if (!snapshotClient) return; // not ready yet — a later intersection (or the first Run) covers it
      if (entries.some((e) => e.isIntersecting)) { obs.disconnect(); nimPrewarm(nimCard); }
    }, { rootMargin: '300px' });
    obs.observe(nimCard.el.section);
  }
}

async function main() {
  const demosEl = $('demos');
  for (const [name, ex] of Object.entries(EXAMPLES)) {
    const c = buildCard(name, ex);
    cards.push(c);
    demosEl.appendChild(c.el.section);
  }
  buildSidebar();
  refreshAll(); // lay the editors out now they're in the DOM
  applyHash();  // seed a card's editor from a shared #demo=…&src=… permalink, if present
  setupTheme();
  $('vim').addEventListener('change', (e) => setVimAll(e.target.checked));

  // Forward keys to the running reactor guest through the `keyboard` capability (as JS keyCodes — the
  // guest maps them: bounce steers on the arrows; Doom adds Ctrl fire / Space use / Enter·Esc·Tab
  // menus / Shift run / the letter keys). Only while a loop is running. `preventDefault` is limited to
  // the keys whose default would disrupt play (arrows/Space/Tab scroll or move focus), and never fires
  // for a browser shortcut (Ctrl/Meta + a letter — e.g. Ctrl+R), so reload etc. still work.
  const REACTOR_KEYS = new Set([37, 38, 39, 40, 17, 32, 13, 27, 9, 16, 18, 36, 8]);
  for (let k = 65; k <= 90; k++) REACTOR_KEYS.add(k); // letters
  for (let k = 48; k <= 57; k++) REACTOR_KEYS.add(k); // digits
  for (const k of [186, 187, 188, 189, 190, 191, 192, 219, 220, 221, 222]) REACTOR_KEYS.add(k); // punctuation
  const SWALLOW = new Set([37, 38, 39, 40, 32, 9]);
  const forward = (pressed) => (e) => {
    if (reactorRAF === null || !REACTOR_KEYS.has(e.keyCode)) return;
    sendReactorKey(e.keyCode, pressed);
    const shortcut = (e.ctrlKey || e.metaKey) && e.keyCode !== 17;
    if (SWALLOW.has(e.keyCode) && !shortcut) e.preventDefault();
  };
  window.addEventListener('keydown', forward(1));
  window.addEventListener('keyup', forward(0));

  if (!self.crossOriginIsolated) {
    setEngineState('error', 'no cross-origin isolation (SharedArrayBuffer unavailable) — serve via serve.mjs');
    return;
  }
  try {
    eng = await loadEngine();
    eng.ex.temen_set_observe_domains?.(1);
  } catch (e) {
    setEngineState('error', `engine load failed: ${e.message}`);
    return;
  }
  engineReady = true;
  for (const c of cards) {
    c.el.run.disabled = false;
    if (c.el.prove) c.el.prove.disabled = false;
    // chibicc's Debug tracks its "-g" checkbox (source-level debugging needs the emitted debug info);
    // every other debug card enables unconditionally now the engine is up.
    if (c._syncDbgBtn) c._syncDbgBtn();
    else if (c.el.debug) c.el.debug.disabled = false;
    if (c.el.save) saveStateRender(c);
  }
  setEngineState('ready', 'engine ready');

  // Spin up the snapshot worker (issue #804) and pre-warm every warm card off the main thread, so the
  // ~one-time QuickJS warmup is done before the user's first Run and never blocks the UI. Best-effort: if
  // the worker fails to start, warm cards silently fall back to the main-thread warm path on Run. Deferred
  // to idle so it doesn't compete with initial page setup, and the 4 MiB snapshot fetch stays off the
  // critical path. Each pre-warming card shows a "warming up…" indicator until its session is ready.
  try {
    snapshotClient = new SnapshotClient(eng.module, eng.maxPages);
    globalThis.__snapshotClient = snapshotClient; // test/telemetry hook (harmless): inspect prewarm state
    const warmCards = cards.filter((c) => c.ex.warm);
    if (warmCards.length) {
      const prewarmAll = () => {
        for (const c of warmCards) {
          setState(c, 'warming', 'warming up runtime…');
          snapshotClient
            // `primeJit` (the card's `jit` flag) pre-compiles the warm+JIT tier during pre-warm — but only
            // for cards that actually use it (QuickJS/Lua); Tcl's warm+JIT declines, so we skip it there.
            .prewarm(c.ex.url, () => fetchModule(c.ex.url), !!c.ex.jit)
            .then((r) => setState(c, 'ready', r.ok ? 'runtime warm — Run is instant' : 'ready'))
            .catch(() => setState(c, 'ready', 'ready'));
        }
      };
      if (typeof requestIdleCallback === 'function') requestIdleCallback(prewarmAll, { timeout: 3000 });
      else setTimeout(prewarmAll, 0);
    }
    setupNimPrewarm(); // #1375/#1386: warm the nim toolchain in the background (eager on load; scroll fallback)
  } catch (e) {
    snapshotClient = null;
    console.warn('[Temen playground] snapshot worker unavailable; warm cards use the main thread:', e.message);
  }
}

main().catch((e) => setEngineState('error', `fatal: ${e.message}`));
