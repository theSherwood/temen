// Real-browser (V8) test for #1414 slice 5a: what a run on the parallel driver (executor 2) gives its
// page that a run on the pump does, on the threads build.
//
// - **Output as it is written.** Eight threads, each on its own Worker, write their digit ten times
//   to one stdout. `onOutput` hands it on as the Workers post it, in the order the run's buffer holds
//   it: the bytes handed on are the run's stdout exactly, and some arrive while the run still runs.
//   The pump's whole-program wasm-JIT run (`runJitModule`, the root leaf) and its interpreted
//   one-shot stream too (#2523: the root leaf's open streamed nothing).
// - **The root as a leaf (#1414 5c).** With its emitted tier, a run on executor 2 takes an on-ramp
//   program's root whole, as the pump's root leaf does: its entry is the run's one tier-up, and it
//   prints what the pump's prints.
// - **A stop that needs no reload.** A run spinning forever, and one asleep in a 30 s wait, each end
//   promptly on their `AbortSignal` (`stopped`, not `broken`), and the same engine then runs the
//   output program again. A finished run's signal, aborted during a later run, leaves that run be.
// - **The run's files and frame.** A program's `vm_fs` writes are in `temen_coop_fs_image` after the
//   run, as the pump leaves them, and a `display` guest's frame is the pump's.
//
// `outputInOrder`, which orders the Workers' chunks, is checked on chunks that arrive out of order and
// one that arrives after the run's end.
import { startServer } from './serve.mjs';
import { benignAssetMiss } from './play-test-errors.mjs';
import { fileURLToPath } from 'node:url';
import { dirname } from 'node:path';
const ROOT = dirname(fileURLToPath(import.meta.url));

async function loadChromium() {
  for (const s of [process.env.PLAYWRIGHT_PACKAGE, 'playwright', '/opt/node22/lib/node_modules/playwright/index.js'].filter(Boolean)) {
    try { const m = await import(s); return m.chromium ?? m.default?.chromium; } catch {}
  }
  throw new Error('playwright not found');
}
const chromium = await loadChromium();
const { server, port } = await startServer(ROOT);
const browser = await chromium.launch({ args: process.env.CI ? ['--no-sandbox'] : [] });
const page = await browser.newPage();
const errors = [];
page.on('pageerror', (e) => errors.push(String(e)));
page.on('console', (m) => { if (m.type() === 'error' && !benignAssetMiss(m)) errors.push(m.text()); });
await page.goto(`http://127.0.0.1:${port}/web/play.html`);

// The I/O recipe hands the root its stdout handle. Thread i (packed into its arg above the handle)
// writes digit i ten times, a byte a call; the root joins all eight, then waits 200 ms, so the page
// hears the chunks before the run ends, and returns 80.
const OUTPUT_SRC = `memory 16
data 16384 "01234567"
func (i32) -> (i64) {
block 0 (vh: i32) {
  vhh = i64.extend_i32_u vh
  vz = i64.const 0
  br 1(vz, vhh)
}
block 1 (vi: i64, vh1: i64) {
  v8 = i64.const 8
  vmore = i64.lt_u vi v8
  br_if vmore 2(vi, vh1) 3()
}
block 2 (vi2: i64, vh2: i64) {
  vsh = i64.const 32
  vhi = i64.shl vi2 vsh
  varg = i64.or vhi vh2
  vsp = i64.const 0
  vt = thread.spawn 1 vsp varg
  v4 = i64.const 4
  voff = i64.mul vi2 v4
  vbase = i64.const 16400
  vslot = i64.add vbase voff
  i32.store vslot vt
  vone = i64.const 1
  vnext = i64.add vi2 vone
  br 1(vnext, vh2)
}
block 3 () {
  vz3 = i64.const 0
  br 4(vz3)
}
block 4 (vj: i64) {
  v8b = i64.const 8
  vmorej = i64.lt_u vj v8b
  br_if vmorej 5(vj) 6()
}
block 5 (vj2: i64) {
  v4b = i64.const 4
  voffj = i64.mul vj2 v4b
  vbasej = i64.const 16400
  vslotj = i64.add vbasej voffj
  vtj = i32.load vslotj
  vjoined_st, vjoined = thread.join vtj
  vonej = i64.const 1
  vnextj = i64.add vj2 vonej
  br 4(vnextj)
}
block 6 () {
  va = i64.const 16448
  vexp = i32.const 0
  vto = i64.const 200000000
  vst = i32.atomic.wait va vexp vto
  vr = i64.const 80
  return vr
  }
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vmask = i64.const 4294967295
  vh64 = i64.and varg vmask
  vh = i32.wrap_i64 vh64
  vsh = i64.const 32
  vidx = i64.shr_u varg vsh
  vbase = i64.const 16384
  vptr = i64.add vbase vidx
  vz = i64.const 0
  br 1(vz, vptr, vh)
}
block 1 (vk: i64, vp: i64, vhd: i32) {
  vten = i64.const 10
  vmore = i64.lt_u vk vten
  br_if vmore 2(vk, vp, vhd) 3()
}
block 2 (vk2: i64, vp2: i64, vhd2: i32) {
  vlen = i64.const 1
  vw = call.cap 0 1 (i64, i64) -> (i64) vhd2(vp2, vlen)
  vone = i64.const 1
  vk3 = i64.add vk2 vone
  br 1(vk3, vp2, vhd2)
}
block 3 () {
  vz3 = i64.const 0
  return vz3
  }
}
`;

// A root that never ends.
const SPIN_SRC = `memory 16
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  br 1(vz)
}
block 1 (vi: i64) {
  vone = i64.const 1
  vi2 = i64.add vi vone
  br 1(vi2)
  }
}
`;

// A root asleep in a 30 s futex wait nothing notifies.
const SLEEP_SRC = `memory 16
func () -> (i64) {
block 0 () {
  va = i64.const 16384
  vexp = i32.const 0
  vto = i64.const 30000000000
  vst = i32.atomic.wait va vexp vto
  vr = i64.extend_i32_u vst
  return vr
  }
}
`;

// An on-ramp program that writes "parallel\\n" to out.txt through Universal B `fs` + `fs.msg`
// (open with write|create|truncate, write, close) and returns the bytes written.
const FS_SRC = `memory 16
type 0 func (i64, i64, i64) -> (i64)
type 1 func (i64) -> (i64)
type 2 interface { open: 0, write: 0, close: 1 }
import 0 interface "fs" 2
data 34800 "fs.msg"
data 34816 "out.txt"
data 34832 "parallel\\n"
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  vmp = i64.const 34800
  vml = i64.const 6
  vmsg = self.resolve vmp vml
  vbase = i64.const 131072
  vrlen = i64.const 65536
  vprot = i32.const 3
  vmr = call.cap 4 0 (i64, i64, i64, i32) -> (i64) vmsg (vbase, vz, vrlen, vprot)
  vpath = i64.const 34816
  vplen = i64.const 7
  mem.copy vbase vpath vplen
  vwoff = i64.const 32
  vwbuf = i64.add vbase vwoff
  vbuf = i64.const 34832
  vn = i64.const 9
  mem.copy vwbuf vbuf vn
  vflags = i64.const 26
  vfd = call.import 0.open (vz, vplen, vflags)
  vw = call.import 0.write (vfd, vwoff, vn)
  vc = call.import 0.close (vfd)
  return vw
  }
}
export 0 func "_start" 0
`;

const res = await page.evaluate(async ({ outputSrc, spinSrc, sleepSrc, fsSrc }) => {
  const { loadEngine, makeRunner, readParStdoutBytes, outputInOrder } = await import('./par.js');
  const { runJitModule } = await import('./wasmjit-module.js');
  const { driveCoopTierupRun } = await import('./coop-driver.js');
  const eng = await loadEngine();
  const { ex, memory } = eng;
  const u8 = () => new Uint8Array(memory.buffer);
  const dec = (b) => new TextDecoder().decode(b);
  const parse = (src, asUnit = false) => {
    const b = new TextEncoder().encode(src);
    const p = ex.temen_alloc(b.length);
    u8().set(b, p);
    const ok = asUnit ? ex.temen_parse_unit(p, b.length) : ex.temen_parse(p, b.length);
    const out = u8().slice(ex.temen_parse_ptr(), ex.temen_parse_ptr() + ex.temen_parse_len());
    ex.temen_dealloc(p, b.length);
    if (ok !== 1) throw new Error(`parse${asUnit ? '_unit' : ''}: ` + dec(out));
    return out;
  };
  const asset = async (name) => new Uint8Array(await (await fetch(`./assets/${name}.temen`)).arrayBuffer());
  const stdoutSlot = () => dec(u8().slice(Number(ex.temen_stdout_ptr()), Number(ex.temen_stdout_ptr()) + ex.temen_stdout_len()));
  const frame = () => {
    const w = Number(ex.temen_framebuffer_width()), h = Number(ex.temen_framebuffer_height());
    const p = Number(ex.temen_framebuffer_ptr()), n = Number(ex.temen_framebuffer_len());
    return { w, h, px: Array.from(u8().slice(p, p + n)).join(',') };
  };
  const fsImage = () => {
    const n = Number(ex.temen_coop_fs_image());
    const p = Number(ex.temen_coop_fs_ptr());
    return u8().slice(p, p + n);
  };
  const run = makeRunner(eng);
  const out = {};

  // Chunks 1..5 of stdout ("a", "c", "e") and stderr ("B", "D") arrive as 3, 1, 5, 2; 4 is still on
  // its way when the run ends, and arrives after.
  {
    const got = [];
    const o = outputInOrder((a, b) => got.push(`${dec(a)}|${dec(b)}`));
    const enc = (s) => new TextEncoder().encode(s);
    for (const [seq, fd, s] of [[3, 1, 'c'], [1, 1, 'a'], [5, 1, 'e'], [2, 2, 'B']]) o.chunk(fd, seq, enc(s));
    o.end(enc('ace'), enc('BD'));
    o.chunk(2, 4, enc('D'));
    out.order = got;
  }

  // x2: output as it is written, in the run's order.
  const x2Output = async () => {
    let live = true, streamed = 0, text = '';
    const r = await run(parse(outputSrc), {
      io: true,
      onOutput: (o, e) => { text += dec(o) + dec(e); if (live) streamed++; },
    });
    live = false;
    return { value: r.value.toString(), text, final: dec(readParStdoutBytes(eng)), streamed };
  };
  out.output = await x2Output();

  // The pump: the root leaf (#2523) and the interpreted one-shot stream their stdout.
  const hello = await asset('hello_c');
  const sink = (chunks) => (fd, seq, bytes) => { if (fd === 1) chunks.push(dec(bytes)); };
  {
    const chunks = [];
    globalThis.__temen_stream_chunk = sink(chunks);
    const status = await runJitModule(ex, memory, hello, new Uint8Array(0));
    globalThis.__temen_stream_chunk = null;
    out.rootLeaf = { status, streamed: chunks.join(''), chunks: chunks.length, final: stdoutSlot() };
  }
  {
    const chunks = [];
    globalThis.__temen_stream_chunk = sink(chunks);
    const mp = Number(ex.temen_alloc(hello.length));
    u8().set(hello, mp);
    ex.temen_run_onramp(mp, hello.length, 0, 0);
    ex.temen_dealloc(mp, hello.length);
    globalThis.__temen_stream_chunk = null;
    out.oneShot = { streamed: chunks.join(''), chunks: chunks.length, final: stdoutSlot() };
  }

  // x2: the root as a leaf (#1414 5c, #2589 no root region emit, #2444 warm Worker reuse).
  try {
    const beforeEmits = ex.temen_coop_region_emits();
    const r = await run(hello, { onramp: true, tierup: true });
    const afterEmits = ex.temen_coop_region_emits();
    const leaf = ex.temen_x2_leaf_len(0) > 0;
    out.x2Leaf = {
      value: r.value.toString(),
      tierups: r.tierups,
      leaf,
      regionEmits: afterEmits - beforeEmits,
      reused: r.reused,
      final: dec(readParStdoutBytes(eng)),
    };
  } catch (e) {
    out.x2Leaf = { err: e.message };
  }

  // x2: a stop ends a spinning run and a sleeping one, and the engine runs on.
  const stopped = async (src, ms) => {
    const ac = new AbortController();
    const t0 = performance.now();
    setTimeout(() => ac.abort(), ms);
    try {
      const r = await run(parse(src), { signal: ac.signal });
      return { ran: r.value.toString() };
    } catch (e) {
      return { err: e.message, broken: !!e.broken, ms: Math.round(performance.now() - t0) };
    }
  };
  out.stopSpin = await stopped(spinSrc, 100);
  out.stopSleep = await stopped(sleepSrc, 100);
  out.afterStop = await x2Output();
  // A finished run's signal reaches no later run: aborted while the next run waits out its end, it
  // leaves that run to end as it would.
  {
    const old = new AbortController();
    await run(parse(outputSrc), { io: true, signal: old.signal });
    const t = setTimeout(() => old.abort(), 50);
    try {
      const r = await run(parse(outputSrc), { io: true });
      out.lateAbort = { value: r.value.toString() };
    } catch (e) {
      out.lateAbort = { err: e.message };
    } finally {
      clearTimeout(t);
    }
  }

  // x2: the run's files and its frame, as the pump's.
  {
    const fs = parse(fsSrc);
    const r = await run(fs, { onramp: true });
    const x2 = fsImage();
    const COOP_NO_REGIONS = 4;
    const mp = Number(ex.temen_alloc(fs.length));
    u8().set(fs, mp);
    const opened = ex.temen_coop_open(mp, fs.length, 0, 0, 1, 0, 0, COOP_NO_REGIONS);
    ex.temen_dealloc(mp, fs.length);
    const status = opened === 0 ? await driveCoopTierupRun(ex, memory, { trapDeclines: false }) : null;
    const pump = fsImage();
    out.fs = {
      value: r.value.toString(), opened, status, x2Len: x2.length, pumpLen: pump.length,
      same: x2.length === pump.length && x2.every((b, i) => b === pump[i]),
      hasFile: dec(x2).includes('out.txt') && dec(x2).includes('parallel'),
    };
  }
  {
    const gradient = await asset('gradient');
    await run(gradient, { onramp: true });
    const x2 = frame();
    const mp = Number(ex.temen_alloc(gradient.length));
    u8().set(gradient, mp);
    ex.temen_run_onramp(mp, gradient.length, 0, 0);
    ex.temen_dealloc(mp, gradient.length);
    const pump = frame();
    out.frame = { w: x2.w, h: x2.h, same: x2.w === pump.w && x2.h === pump.h && x2.px === pump.px, pumpW: pump.w };
  }
  // #1651: outlined fiber scheduler (cont.new + cont.resume + cont.resume.block + futex + thread)
  // runs emitted on Executor 2 and matches the bytecode result.
  try {
    const fiberSched = parse(`
memory 16
func () -> (i64) {
block 0 () {
  vx = i64.const 10
  vr = call 1 (vx)
  return vr
}
}
func (i64) -> (i64) {
block 0 (varg: i64) {
  vf = ref.func 2
  vsp = i64.const 0
  vk = cont.new vf vsp
  vs1, vv1 = cont.resume vk varg
  vs2, vv2 = cont.resume vk varg
  vz = i64.const 0
  vt = thread.spawn 3 vz vz
  vs3, vv3 = cont.resume.block vk vv1
  vj0, vj1 = thread.join vt
  vk1 = i64.const 100000
  vk2 = i64.const 10000
  vk3 = i64.const 1000
  vs1e = i64.extend_i32_s vs1
  vs2e = i64.extend_i32_s vs2
  vs3e = i64.extend_i32_s vs3
  va = i64.mul vs1e vk1
  vb = i64.mul vs2e vk2
  vc = i64.mul vs3e vk3
  vd = i64.add va vb
  ve = i64.add vd vc
  vf2 = i64.add ve vv1
  vg = i64.add vf2 vv3
  vh = i64.add vg vj1
  return vh
}
}
func (i64, i64) -> (i64) {
block 0 (vsp: i64, varg: i64) {
  vk3 = i64.const 3
  vp = i64.mul varg vk3
  vres = suspend vp
  vaddr = i64.const 16384
  vexp = i32.const 0
  vto = i64.const -1
  vst = i32.atomic.wait vaddr vexp vto
  vk7 = i64.const 7
  vr = i64.add vres vk7
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vaddr = i64.const 16384
  vone = i32.const 1
  i32.atomic.store vaddr vone
  vn = atomic.notify vaddr vone
  vret = i64.const 5
  return vret
}
}
`);
    const r = await run(fiberSched, { tierup: true });
    out.x2Fiber = { value: r.value.toString(), tierups: r.tierups };
  } catch (e) {
    out.x2Fiber = { err: e.message };
  }

  // #2317: warm session on Executor 2 (threaded eval_run + RO page + fresh-per-Run isolation).
  try {
    const warmMod = parse(`
memory 17
data ro 40960 "\\x2a\\x00\\x00\\x00\\x00\\x00\\x00\\x00"
func (i64) -> (i64) {
block 0 (vsp: i64) {
  va = i64.const 49152
  vv = i64.const 1000
  i64.store va vv
  vz = i64.const 0
  return vz
}
}
func (i64) -> (i64) {
block 0 (vsp: i64) {
  va = i64.const 49152
  vk7 = i64.const 7
  vcur = i64.load va
  vnxt = i64.add vcur vk7
  i64.store va vnxt
  vz = i64.const 0
  vt1 = thread.spawn 2 va vz
  vt2 = thread.spawn 2 va vz
  vs1, vr1 = thread.join vt1
  vs2, vr2 = thread.join vt2
  vfinal = i64.load va
  vro_addr = i64.const 40960
  vro = i64.load vro_addr
  vsum = i64.add vfinal vro
  return vsum
}
}
func (i64, i64) -> (i64) {
block 0 (vaddr: i64, vunused: i64) {
  vk = call 3 ()
  vold = i64.atomic.rmw.add vaddr vk
  return vold
}
}
func () -> (i64) {
block 0 () {
  vk = i64.const 100
  return vk
}
}
export 0 func "warmup" 0
export 1 func "eval_run" 1
`);
    const wp = Number(ex.temen_alloc(warmMod.length));
    u8().set(warmMod, wp);
    const live = ex.temen_warm_open(wp, warmMod.length);
    ex.temen_dealloc(wp, warmMod.length);
    const r1 = await run(null, { warm: true, tierup: true });
    const r2 = await run(null, { warm: true, tierup: true });
    ex.temen_warm_close();
    out.x2Warm = {
      live: live.toString(),
      v1: r1.value.toString(),
      v2: r2.value.toString(),
      tierups: r1.tierups,
    };
  } catch (e) {
    out.x2Warm = { err: e.message };
  }

  // #2376: POSIX process tree (pipe + fork + dup2 + execve + waitpid) on Executor 2.
  try {
    const posixChild = parse(`
memory 16
data ro 49152 "hi-x2\\n"
data ro 49168 "posix"
func () -> () {
block 0 () {
  vp = i64.const 49168
  vl = i64.const 5
  vpx = self.resolve vp vl
  vfd = i64.const 1
  vbuf = i64.const 49152
  vlen = i64.const 6
  vw = call.cap 268435456 0 (i64, i64, i64) -> (i64) vpx (vfd, vbuf, vlen)
  vcode = i64.const 0
  call.cap 268435456 4 (i64) -> () vpx (vcode)
  return
}
}
`);
    const posixParent = parse(`
memory 16
data ro 49152 "/bin/child\\x00"
data ro 49168 "done\\n"
import 0 "fork" () -> (i64)
import 1 "execve" (i64, i64, i64) -> (i64)
import 2 "write" (i64, i64, i64) -> (i64)
import 3 "waitpid" (i64, i64, i64) -> (i64)
import 4 "_exit" (i64) -> ()
export 0 func "_start" 0
func () -> () {
block 0 () {
  vpid = call.import 0 ()
  vz = i64.const 0
  vis_child = i64.eq vpid vz
  br_if vis_child 1 () 2 (vpid)
}
block 1 () {
  vpath = i64.const 49152
  vempty = i64.const 40960
  ve = call.import 1 (vpath, vempty, vempty)
  vfail = i64.const 99
  call.import 4 (vfail)
  return
}
block 2 (vpid: i64) {
  vst = i64.const 40960
  vz = i64.const 0
  vwp = call.import 3 (vpid, vst, vz)
  vone = i64.const 1
  vbuf = i64.const 49168
  vlen = i64.const 5
  vw = call.import 2 (vone, vbuf, vlen)
  call.import 4 (vz)
  return
}
}
`);
    const r = await run(posixParent, { posix: true, tierup: true, bins: { '/bin/child': posixChild } });
    out.x2Posix = {
      exit: r.exit,
      tierups: r.tierups,
      stdout: dec(readParStdoutBytes(eng)),
    };
  } catch (e) {
    out.x2Posix = { err: e.message };
  }

  // #2231: `i64.atomic.wait` compares all 64 bits on Executor 2 (matching low 32 bits, different
  // high 32 bits returns 1 immediately instead of hanging).
  try {
    const wait64 = parse(`
memory 16
func () -> (i64) {
block 0 () {
  va = i64.const 16384
  vval = i64.const 4294967338
  i64.atomic.store va vval
  vexp = i64.const 42
  vinf = i64.const -1
  vr = i64.atomic.wait va vexp vinf
  vout = i64.extend_i32_u vr
  return vout
}
}
`);
    const r = await run(wait64, { tierup: true });
    out.wait64 = { value: r.value.toString() };
  } catch (e) {
    out.wait64 = { err: e.message };
  }

  // #2396: `nativeTrap` classifies RangeError stack overflow (13) and unreachable (4), and emitted
  // `unreachable` traps with `Unreachable` (not generic fallback).
  try {
    const { nativeTrap } = await import('./coop-driver.js');
    out.nativeTrap = {
      v8Stack: nativeTrap(new RangeError('Maximum call stack size exceeded')),
      smStack: nativeTrap(new RangeError('too much recursion')),
      unreach: nativeTrap(new WebAssembly.RuntimeError('unreachable')),
    };
  } catch (e) {
    out.nativeTrap = { err: e.message };
  }

  // #2576: private-memory `card-worker.js` enables `temen_set_worker_wall_clock(1)` so a
  // run-to-completion 45 ms `i32.atomic.wait` sleeps real time (>= 30 ms) and returns 2, while
  // the browser main thread still completes instantaneously without blocking.
  try {
    const wait45 = parse(`
memory 16
func () -> (i64) {
block 0 () {
  va = i64.const 16384
  vexp = i32.const 0
  vto = i64.const 45000000
  vst = i32.atomic.wait va vexp vto
  vr = i64.extend_i32_u vst
  return vr
}
}
export 0 func "_start" 0
`);
    const tMain = performance.now();
    const mp = Number(ex.temen_alloc(wait45.length));
    u8().set(wait45, mp);
    const mainVal = Number(ex.temen_run_onramp(mp, wait45.length, 0, 0));
    ex.temen_dealloc(mp, wait45.length);
    const mainMs = performance.now() - tMain;

    const w = new Worker('./card-worker.js', { type: 'module' });
    const workerRes = await new Promise((resolve, reject) => {
      let t0 = 0;
      w.onerror = (err) => reject(new Error(err.message || 'card-worker error'));
      w.onmessage = (ev) => {
        const m = ev.data;
        if (m.type === 'ready') {
          t0 = performance.now();
          w.postMessage({ type: 'runStream', id: 1, bytes: wait45 });
        } else if (m.type === 'reply' && m.id === 1) {
          resolve({ ok: m.ok, status: m.status, value: m.value, ms: performance.now() - t0 });
        }
      };
      w.postMessage({ type: 'init', module: eng.module, maxPages: eng.maxPages });
    });
    w.terminate();
    out.workerWait = { mainVal, mainMs, ...workerRes };
  } catch (e) {
    out.workerWait = { err: e.message };
  }

  // #3557: Executor 2 scalar `slot_types` marshalling (`(i32, f64) -> (f64)` and negative `i32`
  // zero-extension) on a monolithic child module (`ModuleEmitPolicy::parallel`), plus Stage 4
  // compile-once PIC `.temeno` root & detached PIC children sharing one library with isolated data.
  try {
    const scalarChild = parse(`
memory 18
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  vz64 = i64.const 0
  vt = thread.spawn 3 vz64 vz64
  vts, vtr = thread.join vt
  vz = i32.const 0
  vn = i32.const 12
  vsum = f64.const 0.0
  br 1 (vz, vsum)
}
block 1 (vi: i32, vacc: f64) {
  vlt = i32.lt_s vi vn
  br_if vlt 2 (vi, vacc) 3 (vacc)
}
block 2 (vi2: i32, vacc2: f64) {
  vf = f64.const 2.5
  vr = call 1 (vi2, vf)
  vneg = call 2 (vi2)
  vnf = f64.convert_i32_s vneg
  vs1 = f64.add vr vnf
  vacc3 = f64.add vacc2 vs1
  vone = i32.const 1
  vi3 = i32.add vi2 vone
  br 1 (vi3, vacc3)
}
block 3 (vres: f64) {
  v10 = f64.const 10.0
  vscaled = f64.mul vres v10
  vi64 = i64.trunc_f64_s vscaled
  return vi64
}
}
func (i32, f64) -> (f64) {
block 0 (va: i32, vb: f64) {
  vaf = f64.convert_i32_s va
  v2 = f64.const 2.0
  vm = f64.mul vaf v2
  vr = f64.add vm vb
  return vr
}
}
func (i32) -> (i32) {
block 0 (vx: i32) {
  v10 = i32.const 10
  vr = i32.sub vx v10
  return vr
}
}
func (i64, i64) -> (i64) {
block 0 (va: i64, vb: i64) {
  vz = i64.add va vb
  return vz
}
}
`);
    const scalarParent = parse(`
memory 18
data 65536 "worker"
data 65600 "budget"
data 65632 "instantiator"
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  vp1 = i64.const 65632
  vn1 = i64.const 12
  vinst = self.resolve vp1 vn1
  vp2 = i64.const 65600
  vn2 = i64.const 6
  vbud = self.resolve vp2 vn2
  vp3 = i64.const 65536
  vn3 = i64.const 6
  vmod = self.resolve vp3 vn3
  vrec = i64.const 65792
  vz32 = i32.const 0
  vneg1 = i32.const -1
  vz64 = i64.const 0
  i32.store vrec vz32 offset=0
  i32.store vrec vneg1 offset=4
  i32.store vrec vmod offset=8
  i32.store vrec vbud offset=12
  i64.store vrec vz64 offset=16
  i64.store vrec vz64 offset=24
  i64.store vrec vz64 offset=32
  i64.store vrec vz64 offset=40
  i32.store vrec vneg1 offset=48
  i32.store vrec vz32 offset=52
  i64.store vrec vz64 offset=56
  vh = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vst, vret = call.cap 6 1 (i32) -> (i64, i64) vinst (vh)
  return vret
}
}
`);
    // Each iter i in 0..12: (2*i + 2.5) + (i - 10) = 3*i - 7.5.
    // Sum = 3 * (12*11/2) - 7.5 * 12 = 198 - 90 = 108.0 -> * 10 = 1080.
    const r = await run(scalarParent, { onramp: true, tierup: true, modules: { worker: scalarChild } });
    out.x2Scalar = { value: r.value.toString(), tierups: r.tierups };
  } catch (e) {
    out.x2Scalar = { err: e.message };
  }

  try {
    const picLib = parse(`
memory 18
data 65536 "\\x05\\x00\\x00\\x00\\x00\\x00\\x00\\x00"
export 0 func "bump_counter" 0
export 1 func "scalar_mix" 1
func (i64) -> (i64) {
block 0 (vdelta: i64) {
  vp = data.self 65536
  vold = i64.load vp
  vnew = i64.add vold vdelta
  i64.store vp vnew
  return vnew
}
}
func (i32, f64) -> (i32) {
block 0 (va: i32, vb: f64) {
  vbi = i32.trunc_f64_s vb
  vr = i32.add va vbi
  return vr
}
}
`, true);
    const picProg = (delta, iters) => parse(`
memory 18
type 0 func (i64) -> (i64)
type 1 func (i32, f64) -> (i32)
import 0 func "bump_counter" 0
import 1 func "scalar_mix" 1
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  vz = i64.const 0
  vn = i64.const ${iters}
  br 1 (vz, vz)
}
block 1 (vi: i64, vacc: i64) {
  vlt = i64.lt_s vi vn
  br_if vlt 2 (vi, vacc) 3 (vacc)
}
block 2 (vi2: i64, vacc2: i64) {
  vd = i32.const 0
  vdel = i64.const ${delta}
  vb = call.sym 0 vd (vdel)
  vneg = i32.const -3
  vf = f64.const 10.0
  vm = call.sym 1 vd (vneg, vf)
  vfn = ref.func 1
  vm2 = call.dyn (i32) -> (i32) vfn (vm)
  vm64 = i64.extend_i32_s vm2
  vsum = i64.add vb vm64
  vacc3 = i64.add vacc2 vsum
  vone = i64.const 1
  vi3 = i64.add vi2 vone
  br 1 (vi3, vacc3)
}
block 3 (vres: i64) {
  return vres
}
}
func (i32) -> (i32) {
block 0 (vx: i32) {
  v2 = i32.const 2
  vr = i32.mul vx v2
  return vr
}
}
`, true);
    const picParent = parse(`
memory 18
data 65536 "child_a"
data 65568 "child_b"
data 65600 "budget"
data 65632 "instantiator"
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  vinst_p = i64.const 65632
  vinst_n = i64.const 12
  vinst = self.resolve vinst_p vinst_n
  vb_p = i64.const 65600
  vb_n = i64.const 6
  vbud = self.resolve vb_p vb_n
  va_p = i64.const 65536
  va_n = i64.const 7
  vmoda = self.resolve va_p va_n
  vc_p = i64.const 65568
  vc_n = i64.const 7
  vmodb = self.resolve vc_p vc_n
  vrec = i64.const 65792
  vz32 = i32.const 0
  vneg1 = i32.const -1
  vz64 = i64.const 0
  i32.store vrec vz32 offset=0
  i32.store vrec vneg1 offset=4
  i32.store vrec vmoda offset=8
  i32.store vrec vbud offset=12
  i64.store vrec vz64 offset=16
  i64.store vrec vz64 offset=24
  i64.store vrec vz64 offset=32
  i64.store vrec vz64 offset=40
  i32.store vrec vneg1 offset=48
  i32.store vrec vz32 offset=52
  i64.store vrec vz64 offset=56
  vha = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  i32.store vrec vmodb offset=8
  vhb = call.cap 6 0 (i64) -> (i32) vinst (vrec)
  vsa, vra = call.cap 6 1 (i32) -> (i64, i64) vinst (vha)
  vsb, vrb = call.cap 6 1 (i32) -> (i64, i64) vinst (vhb)
  vk = i64.const 1000
  vt = i64.mul vra vk
  vsum = i64.add vt vrb
  return vsum
}
}
`);
    const rRoot = await run(picProg(10, 8), { onramp: true, tierup: true, picLibs: [picLib] });
    const rKids = await run(picParent, {
      onramp: true,
      tierup: true,
      picLibs: [picLib],
      modules: { child_a: picProg(10, 6), child_b: picProg(100, 6) },
      budget: [-1n, -1n, -1n],
      emitCache: true,
    });
    out.x2Pic = {
      rootVal: rRoot.value.toString(),
      rootTierups: rRoot.tierups,
      kidsVal: rKids.value.toString(),
      kidsTierups: rKids.tierups,
    };

    // #3589: flush emitted PIC libs to IndexedDB, then verify a brand-new engine (empty in-memory
    // caches) seeds the persisted PIC libs from IndexedDB and produces identical results.
    const { seedStagedFromEmitCache } = await import('./emit-cache.js');
    // Wait briefly for `par.js`'s finally-block `idbPutMany` transaction to commit.
    await new Promise((r) => setTimeout(r, 150));
    const eng2 = await loadEngine();
    const u8_2 = () => new Uint8Array(eng2.memory.buffer);
    const withTemp2 = (bytes, fn) => {
      const p = eng2.ex.temen_par_alloc(bytes.length);
      u8_2().set(bytes, p);
      try { return fn(p, bytes.length); } finally { eng2.ex.temen_par_dealloc(p, bytes.length); }
    };
    withTemp2(picLib, (p, n) => eng2.ex.temen_onramp_stage_pic_lib(p, n));
    for (const [nm, b] of [['child_a', picProg(10, 6)], ['child_b', picProg(100, 6)]]) {
      withTemp2(new TextEncoder().encode(nm), (np, nl) =>
        withTemp2(b, (mp, ml) => eng2.ex.temen_onramp_stage_module(np, nl, mp, ml)),
      );
    }
    const seedRes = await seedStagedFromEmitCache(eng2.ex, eng2.memory, {
      shared: true,
      parks: true,
      alloc: (n) => eng2.ex.temen_par_alloc(n),
      dealloc: (p, n) => eng2.ex.temen_par_dealloc(p, n),
      compileAsync: true,
    });
    const run2 = makeRunner(eng2);
    const rWarm = await run2(picParent, {
      onramp: true,
      tierup: true,
      budget: [-1n, -1n, -1n],
    });
    out.x2EmitCache = {
      seeded: seedRes.seeded,
      total: seedRes.total,
      compiled: seedRes.compiledMods.size,
      warmVal: rWarm.value.toString(),
      warmTierups: rWarm.tierups,
    };
  } catch (e) {
    out.x2Pic = { err: e.message };
  }

  // #3589: hybrid `capModule` + `onCap` fallback — `capModule` handles slot 0 inline inside the
  // Worker (zero main-thread hops) and returns `undefined` for slot 1, which falls back cleanly to
  // the main-thread `onCap` servicer.
  try {
    const hybridGuest = parse(`
memory 16
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  vz = i32.const 0
  va = call.sym "fast" () -> (i64) vz ()
  vb = call.sym "slow" () -> (i64) vz ()
  vs = i64.add va vb
  return vs
}
}
`);
    const stageJs = (name) => {
      const nb = new TextEncoder().encode(name);
      const np = ex.temen_par_alloc(nb.length);
      u8().set(nb, np);
      const rc = ex.temen_onramp_stage_js_cap(np, nb.length);
      ex.temen_par_dealloc(np, nb.length);
      return rc;
    };
    stageJs('fast');
    stageJs('slow');
    const modUrl = URL.createObjectURL(new Blob(
      ['export function onCap(slot) { if (slot === 0) return 40n; return undefined; }\n'],
      { type: 'text/javascript' },
    ));
    const mainSlots = [];
    try {
      const rHyb = await run(hybridGuest, {
        onramp: true,
        tierup: true,
        capModule: modUrl,
        onCap: (slot) => {
          mainSlots.push(slot);
          return slot === 1 ? 2n : -38n;
        },
      });
      out.x2HybridCap = { value: rHyb.value.toString(), mainSlots };
    } finally {
      URL.revokeObjectURL(modUrl);
    }
  } catch (e) {
    out.x2HybridCap = { err: e.message };
  }

  return out;
}, { outputSrc: OUTPUT_SRC, spinSrc: SPIN_SRC, sleepSrc: SLEEP_SRC, fsSrc: FS_SRC });

await browser.close();
await new Promise((r) => server.close(r));
console.log('RESULT', JSON.stringify(res));
if (errors.length) console.log('ERRORS', errors.slice(0, 5));

const digits = (s) => [...'01234567'].every((d) => s.split(d).length - 1 === 10);
const outputOk = (o) => o && o.value === '80' && o.final.length === 80 && digits(o.final) && o.text === o.final && o.streamed > 0;
const checks = {
  'chunks are handed on in order, the rest at the end': JSON.stringify(res.order) === JSON.stringify(['a|', '|B', 'c|', 'e|D']),
  'x2 output streams in the run\'s order': outputOk(res.output),
  'the pump\'s root leaf streams (#2523)': res.rootLeaf.status === 0 && res.rootLeaf.chunks > 0 && res.rootLeaf.streamed === res.rootLeaf.final,
  'the pump\'s one-shot streams': res.oneShot.chunks > 0 && res.oneShot.streamed === res.oneShot.final,
  'x2 runs the root whole as a leaf, as the pump does': res.x2Leaf.leaf && res.x2Leaf.tierups === 1 && res.x2Leaf.final === res.rootLeaf.final,
  'x2 leaf root skips root region emit (#2589)': res.x2Leaf.regionEmits === 0,
  'x2 reuses warm Workers across runs on the same engine (#2444)': res.x2Leaf.reused >= 1,
  'a stop ends a spinning run': res.stopSpin.err === 'stopped' && !res.stopSpin.broken && res.stopSpin.ms < 3000,
  'a stop ends a sleeping run': res.stopSleep.err === 'stopped' && !res.stopSleep.broken && res.stopSleep.ms < 3000,
  'the engine runs on after a stop': outputOk(res.afterStop),
  'a finished run\'s signal reaches no later run': res.lateAbort.value === '80',
  'x2 leaves the run\'s files as the pump does': res.fs.value === '9' && res.fs.status === 0 && res.fs.hasFile && res.fs.same,
  'x2 reports the frame the pump does': res.frame.w > 0 && res.frame.h > 0 && res.frame.same,
  'x2 emits outlined fiber scheduler with futex park and cont.resume.block (#1651)': res.x2Fiber && res.x2Fiber.value === '31052' && res.x2Fiber.tierups >= 1,
  'x2 runs warm sessions with threads and fresh-per-Run isolation (#2317)': res.x2Warm && BigInt(res.x2Warm.live) > 0n && res.x2Warm.v1 === '1249' && res.x2Warm.v2 === '1249' && res.x2Warm.tierups >= 1,
  'x2 runs POSIX fork/execve/waitpid with tier-up (#2376)': res.x2Posix && res.x2Posix.exit === 0 && res.x2Posix.stdout === 'hi-x2\ndone\n' && res.x2Posix.tierups >= 1,
  'x2 i64.atomic.wait compares all 64 bits (#2231)': res.wait64 && res.wait64.value === '1',
  'nativeTrap classifies stack overflow and unreachable (#2396)': res.nativeTrap && res.nativeTrap.v8Stack === 13 && res.nativeTrap.smStack === 13 && res.nativeTrap.unreach === 4,
  'card-worker honors real timed waits while main thread stays non-blocking (#2576)': res.workerWait && res.workerWait.ok && res.workerWait.status === 0 && res.workerWait.value === 2 && res.workerWait.ms >= 30 && res.workerWait.mainVal === 2,
  'x2 marshals scalar (i32, f64) -> f64 & negative i32 slot_types on child tier-up (#3557)': res.x2Scalar && res.x2Scalar.value === '1080' && res.x2Scalar.tierups >= 1,
  'x2 runs Stage 4 PIC root and detached PIC children with compile-once tier-up (#3557)': res.x2Pic && res.x2Pic.rootVal === '512' && res.x2Pic.rootTierups >= 1 && res.x2Pic.kidsVal === '326214' && res.x2Pic.kidsTierups >= 2,
  'x2 persists emitted PIC libs to IndexedDB and seeds a fresh engine (#3589)': res.x2EmitCache && res.x2EmitCache.seeded >= 2 && res.x2EmitCache.compiled >= 2 && res.x2EmitCache.warmVal === '326214' && res.x2EmitCache.warmTierups >= 2,
  'x2 hybrid capModule answers inline slots and falls back to main-thread onCap (#3589)': res.x2HybridCap && res.x2HybridCap.value === '42' && JSON.stringify(res.x2HybridCap.mainSlots) === '[1]',
};
for (const [name, ok] of Object.entries(checks)) console.log(`  ${ok ? 'ok  ' : 'FAIL'} ${name}`);
const ok = errors.length === 0 && Object.values(checks).every(Boolean);
console.log(ok ? 'PASS — executor 2 streams its output, stops without a reload, runs its root whole as a leaf, and reports its files and frame as the pump does' : 'FAIL');
process.exit(ok ? 0 : 1);
