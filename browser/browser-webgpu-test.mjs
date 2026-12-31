// Real-browser proof of the `webgpu` capability (#2665): the protocol temen serves natively over wgpu,
// served here by the engine against `navigator.gpu`, in headless Chromium.
//
// 1. `render.temen` — the exact-pixel program the native tests run (crates/temen-run/demos/webgpu/
//    render.c), built as a reactor. It renders one frame to a 64x64 canvas (instanced indexed quads with
//    additive blending, a scissored draw, a sampled texture), reads it back on a later tick, and checks
//    every pixel against its CPU model; it also checks that a malformed stream is refused whole and that
//    a WGSL error comes back as a value. So the same program, and the same oracle, pass on both hosts.
// 2. `gpu_shader.temen` — the playground's GPU card, for a dozen frames: every tick returns 0, and the
//    page reports no error.
//
// No adapter is a failure, not a skip (#2665): the lane runs with one.
import { startServer } from './serve.mjs';
import { fileURLToPath } from 'node:url';
import { dirname } from 'node:path';
const ROOT = dirname(fileURLToPath(import.meta.url));
async function loadChromium() {
  for (const s of ['playwright', '/opt/node22/lib/node_modules/playwright/index.js']) {
    try { const m = await import(s); return m.chromium ?? m.default?.chromium; } catch {}
  }
  throw new Error('no playwright');
}
const chromium = await loadChromium();
const { server, port } = await startServer(ROOT);
// Headless Chromium presents a WebGPU canvas only through ANGLE on Vulkan: without these flags every
// async completion after a pass on the canvas fails ("A valid external Instance reference no longer
// exists"). lavapipe (`mesa-vulkan-drivers`) is the Vulkan driver; WebGPU itself runs on SwiftShader.
const flags = ['--no-sandbox', '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-angle=vulkan',
  '--ignore-gpu-blocklist'];
const lavapipe = '/usr/share/vulkan/icd.d/lvp_icd.json';
const browser = await chromium.launch({ headless: true, args: flags,
  env: { ...process.env, VK_ICD_FILENAMES: process.env.VK_ICD_FILENAMES ?? lavapipe } });
const page = await browser.newPage();
const errors = [];
page.on('pageerror', (e) => errors.push(String(e)));
// A page asset that is absent here (a card built only at deploy) is the page's business,
// `check-play-assets.mjs`'s; one this test uses fails its own open.
page.on('console', (m) => {
  if (m.type() === 'error' && !m.text().startsWith('Failed to load resource')) errors.push(m.text());
});
await page.goto(`http://127.0.0.1:${port}/web/play.html`);
const res = await page.evaluate(async () => {
  const par = await import('./par.js');
  const wg = await import('./webgpu.js');
  const { openSession } = await import('./session.js');
  if (!wg.webgpuAvailable()) return { error: 'no navigator.gpu' };
  const eng = await par.loadEngine();
  const text = () => {
    const p = Number(eng.ex.temen_stdout_ptr()), n = Number(eng.ex.temen_stdout_len());
    return new TextDecoder().decode(new Uint8Array(eng.memory.buffer).slice(p, p + n));
  };
  const asset = async (name) => new Uint8Array(await (await fetch(`./assets/${name}`)).arrayBuffer());
  // What a trapped open or tick says: its text, where stdout's buffer is.
  const trap = () => {
    const p = Number(eng.ex.temen_stdout_ptr()), n = Number(eng.ex.temen_onramp_trap_len());
    return new TextDecoder().decode(new Uint8Array(eng.memory.buffer).slice(p, p + n));
  };
  const canvas = (w, h) => {
    const c = document.createElement('canvas');
    c.width = w;
    c.height = h;
    document.body.append(c);
    return c;
  };

  // 1. The exact-pixel program, a tick at a time: the readback and WebGPU's errors arrive between ticks.
  await wg.initWebGPU(canvas(64, 64));
  const r = openSession(eng.ex, eng.memory, await asset('render.temen'));
  if (!r) return { error: `render.temen did not open: status ${eng.ex.temen_status()}: ${trap()}` };
  let out = text();
  let ticks = 0;
  while (!out.includes('render: ') && ticks < 600) {
    await new Promise((k) => setTimeout(k, 5));
    const status = await r.frame(false);
    out += text();
    if (status !== 0) return { error: `render tick ${ticks} ended with status ${status}: ${trap()}`, out };
    ticks++;
  }
  r.close();
  wg.teardownWebGPU();

  // 2. The playground's card + live swapchain resize (#3515).
  const gCanvas = canvas(640, 480);
  await wg.initWebGPU(gCanvas);
  const g = openSession(eng.ex, eng.memory, await asset('gpu_shader.temen'));
  if (!g) return { error: `gpu_shader.temen did not open: status ${eng.ex.temen_status()}: ${trap()}`, out };
  const statuses = [];
  for (let i = 0; i < 12; i++) {
    if (i === 6) wg.resizeWebGPU(320, 240);
    statuses.push(await g.frame(false));
    await new Promise((k) => setTimeout(k, 5));
  }
  const resized = gCanvas.width === 320 && gCanvas.height === 240;
  g.close();
  wg.teardownWebGPU();

  // 3. Executor 2 off-main-thread `OffscreenCanvas` WebGPU Worker + `op::WAIT` readback wake +
  //    concurrent detached CPU vat + Worker-pinned JS cap (`pinnedCaps`) (#3558).
  const x2Offscreen = await (async () => {
    const { ex, memory } = eng;
    const u8 = () => new Uint8Array(memory.buffer);
    const parse = (src) => {
      const b = new TextEncoder().encode(src);
      const p = ex.temen_alloc(b.length);
      u8().set(b, p);
      const ok = ex.temen_parse(p, b.length);
      const bytes = u8().slice(ex.temen_parse_ptr(), ex.temen_parse_ptr() + ex.temen_parse_len());
      ex.temen_dealloc(p, b.length);
      if (ok !== 1) throw new Error('parse: ' + new TextDecoder().decode(bytes));
      return bytes;
    };

    // Main thread must hold NO WebGPU device before, during, or after the Executor 2 run.
    const mainGpuBefore = !!globalThis.__temen_webgpu;
    const offCanvas = canvas(64, 64);
    const wgWorker = await wg.createWebGPUWorker(offCanvas, eng);
    const mainGpuAfterInit = !!globalThis.__temen_webgpu;

    // Dedicated Worker-pinned stateful JS capability (`pinned_acc`) answering direct Worker-to-Worker
    // `MessagePort` RPCs without touching the main thread.
    const capWorkerSrc = `
      let mem = null;
      let acc = 100n;
      let calls = 0n;
      self.onmessage = (ev) => {
        const m = ev.data;
        if (m.kind === 'init') { mem = m.memory; return; }
        if (m.kind === 'attach' && m.port) {
          const port = m.port;
          port.onmessage = (e) => {
            const d = e.data;
            if (d?.kind === 'close') { port.close(); return; }
            let res = -38n;
            if (d.op === 0) {
              const args = new BigInt64Array(mem.buffer, d.argsPtr >>> 0, d.nArgs >>> 0);
              acc += args[0] ?? 0n;
              calls += 1n;
              res = acc;
            } else if (d.op === 1) {
              res = calls;
            }
            new BigInt64Array(mem.buffer, d.cell + 8, 1)[0] = res;
            const flag = new Int32Array(mem.buffer, d.cell, 1);
            Atomics.store(flag, 0, 1);
            Atomics.notify(flag, 0, 1);
          };
        }
      };
    `;
    const capUrl = URL.createObjectURL(new Blob([capWorkerSrc], { type: 'text/javascript' }));
    const capWorker = new Worker(capUrl);
    capWorker.postMessage({ kind: 'init', memory });

    const cpuKid = parse(`
memory 18
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  vi = i64.const 1
  vs = i64.const 0
  br 1 (vi, vs)
}
block 1 (vi: i64, vs: i64) {
  v100 = i64.const 100
  vle = i64.le_s vi v100
  br_if vle 2 (vi, vs) 3 (vs)
}
block 2 (vi2: i64, vs2: i64) {
  vs3 = i64.add vs2 vi2
  vone = i64.const 1
  vi3 = i64.add vi2 vone
  br 1 (vi3, vs3)
}
block 3 (vret: i64) {
  return vret
}
}
`);
    const gpuRoot = parse(`
memory 18
data 65536 "webgpu"
data 65552 "pinned_acc"
data 65568 "instantiator"
data 65584 "budget"
data 65600 "cpu_kid"
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  ; Resolve capabilities.
  vp_gpu = i64.const 65536
  vn_gpu = i64.const 6
  vgpu = self.resolve vp_gpu vn_gpu
  vp_acc = i64.const 65552
  vn_acc = i64.const 10
  vacc = self.resolve vp_acc vn_acc
  vp_inst = i64.const 65568
  vn_inst = i64.const 12
  vinst = self.resolve vp_inst vn_inst
  vp_bud = i64.const 65584
  vn_bud = i64.const 6
  vbud = self.resolve vp_bud vn_bud
  vp_kid = i64.const 65600
  vn_kid = i64.const 7
  vkid_mod = self.resolve vp_kid vn_kid

  ; Spawn cpu_kid concurrently on another Worker.
  vrec = i64.const 65792
  vz32 = i32.const 0
  vneg1 = i32.const -1
  vz64 = i64.const 0
  i32.store vrec vz32 offset=0
  i32.store vrec vneg1 offset=4
  i32.store vrec vkid_mod offset=8
  i32.store vrec vbud offset=12
  i64.store vrec vz64 offset=16
  i64.store vrec vz64 offset=24
  i64.store vrec vz64 offset=32
  i64.store vrec vz64 offset=40
  i32.store vrec vneg1 offset=48
  i32.store vrec vz32 offset=52
  i64.store vrec vz64 offset=56
  vh_kid = call.cap 6 0 (i64) -> (i32) vinst (vrec)

  ; 1. Query surface metadata (op 3 -> {u32 w, u32 h, u32 fmt, u32 0}).
  vsurf = i64.const 66048
  vsurf_rc = call.cap 268435456 3 (i64) -> (i64) vgpu (vsurf)
  vw = i32.load vsurf offset=0
  vh = i32.load vsurf offset=4
  vfmt = i32.load vsurf offset=8

  ; 2. Build 96-byte WebGPU stream at 66560: CREATE_BUFFER(1, 0xC, 16) + WRITE_BUFFER(1, 16, 0) + READBACK(1, 0, 16).
  vs = i64.const 66560
  vc1 = i32.const 1
  vc16 = i32.const 16
  vusage = i32.const 12
  vsz16 = i64.const 16
  i32.store vs vc1 offset=0
  i32.store vs vc16 offset=4
  i32.store vs vc1 offset=8
  i32.store vs vusage offset=12
  i64.store vs vsz16 offset=16

  vc10 = i32.const 10
  vc32 = i32.const 32
  vw0 = i64.const 287454020
  vw1 = i64.const 1432778632
  i32.store vs vc10 offset=24
  i32.store vs vc32 offset=28
  i32.store vs vc1 offset=32
  i32.store vs vc16 offset=36
  i64.store vs vz64 offset=40
  i64.store vs vw0 offset=48
  i64.store vs vw1 offset=56

  vc26 = i32.const 26
  vc24 = i32.const 24
  i32.store vs vc26 offset=64
  i32.store vs vc24 offset=68
  i32.store vs vc1 offset=72
  i32.store vs vz32 offset=76
  i64.store vs vz64 offset=80
  i64.store vs vsz16 offset=88

  vslen = i64.const 96
  vsub_rc = call.cap 268435456 0 (i64, i64) -> (i64) vgpu (vs, vslen)

  ; 3. Park in webgpu::op::WAIT (op 7) until webgpu-worker.js wakes us off-main-thread.
  vbuf1 = i64.const 1
  vwait_rc = call.cap 268435456 7 (i64) -> (i64) vgpu (vbuf1)

  ; 4. Read back the 16 bytes (op 1).
  vrdst = i64.const 67072
  vread_rc = call.cap 268435456 1 (i64, i64, i64) -> (i64) vgpu (vbuf1, vrdst, vsz16)
  vrb0 = i64.load vrdst offset=0
  vrb1 = i64.load vrdst offset=8

  ; 5. Invoke Worker-pinned JS cap directly across MessagePort.
  v23 = i64.const 23
  vp1 = call.cap 268435456 0 (i64) -> (i64) vacc (v23)
  v7 = i64.const 7
  vp2 = call.cap 268435456 0 (i64) -> (i64) vacc (v7)
  vpc = call.cap 268435456 1 () -> (i64) vacc ()

  ; 6. Join concurrent detached CPU child vat.
  vst_kid, vkid_val = call.cap 6 1 (i32) -> (i64, i64) vinst (vh_kid)

  ; Verify all checks: encode mismatch bitmask (0 = all OK).
  vok_surf = i64.eq vsurf_rc vz64
  v64 = i32.const 64
  vok_w = i32.eq vw v64
  vok_h = i32.eq vh v64
  v3 = i32.const 3
  v5 = i32.const 5
  vf3 = i32.eq vfmt v3
  vf5 = i32.eq vfmt v5
  vok_fmt = i32.or vf3 vf5
  vok_sub = i64.eq vsub_rc vz64
  vok_wait = i64.eq vwait_rc vz64
  vok_read = i64.eq vread_rc vsz16
  vok_rb0 = i64.eq vrb0 vw0
  vok_rb1 = i64.eq vrb1 vw1
  v123 = i64.const 123
  v130 = i64.const 130
  v2 = i64.const 2
  v5050 = i64.const 5050
  vok_p1 = i64.eq vp1 v123
  vok_p2 = i64.eq vp2 v130
  vok_pc = i64.eq vpc v2
  vok_kid = i64.eq vkid_val v5050

  va = i32.and vok_surf vok_w
  vb = i32.and vok_h vok_fmt
  vc = i32.and vok_sub vok_wait
  vd = i32.and vok_read vok_rb0
  ve = i32.and vok_rb1 vok_p1
  vf = i32.and vok_p2 vok_pc
  vg = i32.and va vb
  vh2 = i32.and vc vd
  vi = i32.and ve vf
  vj = i32.and vg vh2
  vk = i32.and vi vok_kid
  vall = i32.and vj vk
  vres = i64.extend_i32_u vall
  return vres
}
}
`);
    const surfProbe = parse(`
memory 18
data 65536 "webgpu"
export 0 func "_start" 0
func () -> (i64) {
block 0 () {
  vp = i64.const 65536
  vn = i64.const 6
  vgpu = self.resolve vp vn
  vout = i64.const 66048
  vrc = call.cap 268435456 3 (i64) -> (i64) vgpu (vout)
  vw = i32.load vout offset=0
  vh = i32.load vout offset=4
  vw64 = i64.extend_i32_u vw
  vh64 = i64.extend_i32_u vh
  v1000 = i64.const 1000
  vt = i64.mul vw64 v1000
  vr = i64.add vt vh64
  return vr
}
}
`);
    const run = par.makeRunner(eng);
    const enc = new TextEncoder();
    const capName = enc.encode('pinned_acc');
    const np = ex.temen_alloc(capName.length);
    u8().set(capName, np);
    const capSlot = ex.temen_onramp_stage_js_cap(np, capName.length);
    ex.temen_dealloc(np, capName.length);

    let mainCapHits = 0;
    const r1 = await run(gpuRoot, {
      onramp: true,
      tierup: true,
      webgpuWorker: wgWorker,
      pinnedCaps: { [capSlot]: (port) => capWorker.postMessage({ kind: 'attach', port }, [port]) },
      onCap: () => { mainCapHits++; return -1n; },
      modules: { cpu_kid: cpuKid },
      budget: [-1n, -1n, -1n],
    });
    const mainGpuAfterRun1 = !!globalThis.__temen_webgpu;

    wgWorker.resize(128, 96);
    const r2 = await run(surfProbe, { onramp: true, tierup: true, webgpuWorker: wgWorker });
    const mainGpuAfterRun2 = !!globalThis.__temen_webgpu;

    await wgWorker.destroy();
    capWorker.terminate();
    URL.revokeObjectURL(capUrl);
    return {
      val1: r1.value.toString(),
      val2: r2.value.toString(),
      mainCapHits,
      mainGpuCleared: !mainGpuBefore && !mainGpuAfterInit && !mainGpuAfterRun1 && !mainGpuAfterRun2,
    };
  })();

  return { out, ticks, statuses, resized, x2Offscreen };
});
await browser.close();
server.close();
console.log('RESULT', JSON.stringify(res));
if (errors.length) console.log('ERRORS', errors.slice(0, 5));
const out = res.out ?? '';
// The canvas's format is the browser's preferred one, RGBA or BGRA: either is a pass (3 or 5).
const want = [/surface: 64x64 format [35]: OK/, /refused: OK/, /frame: OK, 0 pixels differ/,
  /wgsl error reported: OK/, /render: OK/];
const x2Ok = res.x2Offscreen && res.x2Offscreen.val1 === '1' && res.x2Offscreen.val2 === '128096' &&
  res.x2Offscreen.mainCapHits === 0 && res.x2Offscreen.mainGpuCleared === true;
const ok = !res.error && res.resized && want.every((w) => w.test(out)) && res.statuses?.every((s) => s === 0) &&
  x2Ok && errors.length === 0;
console.log(ok ? 'PASS' : 'FAIL');
process.exit(ok ? 0 : 1);
