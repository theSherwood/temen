// Chromium smoke for the curated playground, Domain-Tree Workbench, and CodeMirror editor.
// Drives the real page: default Workbench Focus Mode, pre-run Plan v1 preview, grouped sidebar,
// presets, Temen text highlighting/execution, multi-domain plans, C/Nim/Uxntal studios, warm
// runtimes, time-travel DAP debugger, and parity matrix reference.
//
// Run: node browser-play-editor-test.mjs
import { startServer } from './serve.mjs';
import { benignAssetMiss } from './play-test-errors.mjs';
import { NIM_PROGRAMS } from './web/nim-programs.js';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';

const HERE = dirname(fileURLToPath(import.meta.url));
const luaBuilt = existsSync(join(HERE, 'web', 'assets', 'lua_snapshot.temen'));
const micropythonBuilt = existsSync(join(HERE, 'web', 'assets', 'micropython_snapshot.temen'));
const chibiccBuilt = existsSync(join(HERE, 'web', 'assets', 'chibicc.temen'));

const chromium = (await import('playwright')).chromium;
const { server, port } = await startServer(process.cwd());
const browser = await chromium.launch({ args: ['--no-sandbox'] });
let failed = false;
const ok = (m) => console.log(`  ok: ${m}`);
const fail = (m) => { failed = true; console.log(`  FAIL: ${m}`); };

const card = (name) => `[data-demo="${name}"]`;
const selectPreset = async (page, name, preset) => {
  await page.selectOption(`${card(name)} select.program`, preset);
};
const runCard = async (page, name, timeout = 20_000) => {
  await page.click(`${card(name)} .run`);
  await page.waitForFunction(
    (sel) => ['done', 'error', 'stopped'].includes(document.querySelector(sel).dataset.state),
    `${card(name)} .state`, { timeout },
  );
};

const PLAN_CARD = 'Multi-Domain Pipe & Offer Graph (Plan v1)';
const ATTN_CARD = 'Capability Attenuation & Isolation';
const JSPB_CARD = 'Custom JavaScript Powerbox';
const TEMEN_CARD = 'Temen IR & Concurrency';
const DBG_CARD = 'Time-Travel Debugger Studio';
const LIFE_CARD = "Conway's Life (Heap Snapshots)";
const QJS_CARD = 'JavaScript (QuickJS)';
const PY_CARD = 'Python (MicroPython)';
const LUA_CARD = 'Lua 5.4';
const C_CARD = 'C Studio (chibicc → Temen)';
const NIM_CARD = 'Nim Studio (Nimony)';
const UXN_CARD = 'Uxntal Studio (Uxn / Varvara)';
const SQL_CARD = 'SQLite (:memory:)';

try {
  const page = await browser.newPage();
  page.on('pageerror', (e) => fail(`pageerror: ${e.message}`));
  page.on('console', (m) => { if (m.type() === 'error' && !benignAssetMiss(m)) fail(`console.error: ${m.text()}`); });
  await page.goto(`http://127.0.0.1:${port}/web/play.html`, { waitUntil: 'load' });
  await page.waitForFunction(
    () => document.getElementById('engine-state').dataset.state === 'ready',
    { timeout: 30_000 },
  );

  // #3425: Default Workbench Focus Mode on initial load + pre-run Plan v1 Domain Tree preview.
  const initialFocus = await page.evaluate((heroName) => {
    const active = [...document.querySelectorAll('main#demos .demo.workbench-active')];
    const hero = document.querySelector(`[data-demo="${heroName}"]`);
    return {
      focusMode: document.body.classList.contains('workbench-focus'),
      activeCount: active.length,
      activeName: active[0]?.dataset.demo || '',
      previewVisible: !!hero?.querySelector('.workbench:not([hidden])'),
      previewNodes: hero?.querySelectorAll('.wb-node').length || 0,
      groupHeads: [...document.querySelectorAll('#nav-list .nav-group-head')].map((h) => h.textContent),
      demos: document.querySelectorAll('main#demos .demo').length,
      navLinks: document.querySelectorAll('#nav-list .nav-link').length,
      editors: document.querySelectorAll('.CodeMirror').length,
      vim: typeof window.CodeMirror?.keyMap?.vim,
    };
  }, PLAN_CARD);
  initialFocus.focusMode && initialFocus.activeCount === 1 && initialFocus.activeName === PLAN_CARD
    && initialFocus.previewVisible && initialFocus.previewNodes === 4
    ? ok(`default Workbench Focus Mode active on "${PLAN_CARD}" with pre-run ${initialFocus.previewNodes}-node preview`)
    : fail(`initial focus/preview: ${JSON.stringify(initialFocus)}`);

  initialFocus.demos === 20 && initialFocus.navLinks === 20 && initialFocus.groupHeads.length === 4
    && initialFocus.editors > 0 && initialFocus.vim === 'object'
    ? ok(`${initialFocus.demos} curated showcases in ${initialFocus.groupHeads.length} feature groups, ${initialFocus.editors} editors, vim keymap`)
    : fail(`layout: ${JSON.stringify(initialFocus)}`);

  // Exit focus mode via "Browse all" so the suite can exercise every showcase cleanly.
  await page.click('#workbench-show-all');
  const allShown = await page.evaluate(() => !document.body.classList.contains('workbench-focus'));
  allShown ? ok('Browse all button exits focus mode to show full curated catalog') : fail('Browse all did not exit focus mode');

  // Temen IR & Concurrency: syntax highlighting + Hello World preset -> 14.
  await selectPreset(page, TEMEN_CARD, 'Hello World (Host I/O)');
  const tok = await page.evaluate((sel) => ({
    kw: !!document.querySelector(`${sel} .cm-keyword`),
    bi: !!document.querySelector(`${sel} .cm-builtin`),
    ty: !!document.querySelector(`${sel} .cm-type`),
  }), card(TEMEN_CARD));
  tok.kw && tok.bi && tok.ty ? ok('Temen syntax highlighting active') : fail(`Temen tokens: ${JSON.stringify(tok)}`);

  await runCard(page, TEMEN_CARD);
  const hello = await page.evaluate((sel) => ({
    state: document.querySelector(`${sel} .state`).dataset.state,
    result: document.querySelector(`${sel} .result`).textContent.trim(),
  }), card(TEMEN_CARD));
  hello.state === 'done' && hello.result === '14'
    ? ok('Temen IR & Concurrency ran Hello World → 14')
    : fail(`hello run: ${JSON.stringify(hello)}`);

  // Capability Attenuation & Isolation:
  // 1) §14 Attenuation preset -> 10 + per-domain stdout attribution (#1 granted, #2 empty).
  await selectPreset(page, ATTN_CARD, '§14 Attenuation: Two Children, Two Powerboxes');
  await runCard(page, ATTN_CARD, 30_000);
  const attn = await page.evaluate((sel) => ({
    state: document.querySelector(`${sel} .state`).dataset.state,
    result: document.querySelector(`${sel} .result`).textContent.trim(),
    out: document.querySelector(`${sel} .stdout`).textContent,
    c1Out: document.querySelector(`${sel} [data-domain-card="1"] .wb-dom-stdout`)?.textContent || '',
    c2Out: document.querySelector(`${sel} [data-domain-card="2"] .wb-dom-stdout`)?.textContent || '',
  }), card(ATTN_CARD));
  attn.state === 'done' && attn.result === '10' && attn.out === 'granted\n'
    && attn.c1Out.includes('granted') && attn.c2Out === ''
    ? ok('Capability Attenuation (Temen): result 10 + per-domain I/O attribution (#1 granted, #2 empty)')
    : fail(`attenuation (Temen): ${JSON.stringify(attn)}`);

  // 2) Detached Child over SharedRegion preset -> 42082 + live DAP causal time-travel rewind!
  await selectPreset(page, ATTN_CARD, 'Detached Child over SharedRegion (+ DAP Time Travel)');
  await runCard(page, ATTN_CARD, 30_000);
  const det = await page.evaluate((sel) => ({
    state: document.querySelector(`${sel} .state`).dataset.state,
    result: document.querySelector(`${sel} .result`).textContent.trim(),
  }), card(ATTN_CARD));
  det.state === 'done' && det.result === '42082'
    ? ok('Detached Child over SharedRegion (Temen) → 42082')
    : fail(`detached run: ${JSON.stringify(det)}`);

  await page.click(`${card(ATTN_CARD)} .debug`);
  await page.waitForFunction((sel) => document.querySelector(`${sel} .state`).textContent.includes('paused'),
    card(ATTN_CARD), { timeout: 30_000 });
  const detDbg = await page.evaluate((sel) => ({
    active: document.querySelector(`${sel} .dbg`).classList.contains('active'),
    stopLine: !!document.querySelector(`${sel} .cm-stop-line`),
    vars: document.querySelector(`${sel} .dbg-vars`).textContent,
  }), card(ATTN_CARD));
  detDbg.active && detDbg.stopLine && /vj\s*=\s*42\b/.test(detDbg.vars)
    ? ok('debugger stepped the detached spawn — paused past the join with vj = 42')
    : fail(`detached debug: ${JSON.stringify(detDbg)}`);

  await page.click(`${card(ATTN_CARD)} [data-domain-card="0"] .wb-tab[data-tab="timetravel"]`);
  const detTreeBefore = await page.evaluate((sel) => ({
    nodes: document.querySelectorAll(`${sel} .wb-node`).length,
    turnText: document.querySelector(`${sel} .wb-tt-turn`)?.textContent || '',
    hasRange: !!document.querySelector(`${sel} .wb-tt-range`),
    turnVal: Number(document.querySelector(`${sel} .wb-tt-range`)?.value || 0),
  }), card(ATTN_CARD));
  detTreeBefore.nodes >= 2 && detTreeBefore.hasRange && detTreeBefore.turnVal > 0
    ? ok(`live DAP domainTree: ${detTreeBefore.nodes} domains at ${detTreeBefore.turnText}`)
    : fail(`live DAP domainTree before rewind: ${JSON.stringify(detTreeBefore)}`);

  await page.evaluate((sel) => {
    const r = document.querySelector(`${sel} .wb-tt-range`);
    r.value = '0';
    r.dispatchEvent(new Event('change', { bubbles: true }));
  }, card(ATTN_CARD));
  await page.waitForFunction(
    (sel) => document.querySelector(`${sel} .state`).textContent.includes('paused')
      && Number(document.querySelector(`${sel} .wb-tt-range`)?.value ?? -1) === 0,
    card(ATTN_CARD), { timeout: 20_000 },
  );
  const detTreeAt0 = await page.evaluate((sel) => ({
    nodes: document.querySelectorAll(`${sel} .wb-node`).length,
    turnText: document.querySelector(`${sel} .wb-tt-turn`)?.textContent || '',
  }), card(ATTN_CARD));
  detTreeAt0.nodes === 1 && detTreeAt0.turnText.startsWith('turn 0 /')
    ? ok(`causal Time Travel rewind: seek(0) pruned future child → 1 domain (${detTreeAt0.turnText})`)
    : fail(`causal Time Travel rewind at 0: ${JSON.stringify(detTreeAt0)}`);

  await page.click(`${card(ATTN_CARD)} .dbg-controls button[data-cmd="continue"]`);
  await page.waitForFunction(
    (sel) => document.querySelector(`${sel} .state`).textContent.includes('paused')
      && Number(document.querySelector(`${sel} .wb-tt-range`)?.value ?? 0) > 0,
    card(ATTN_CARD), { timeout: 20_000 },
  );
  await page.click(`${card(ATTN_CARD)} .dbg-controls button[data-cmd="continue"]`);
  await page.waitForFunction((sel) => !document.querySelector(`${sel} .dbg`).classList.contains('active'),
    card(ATTN_CARD), { timeout: 20_000 });
  const detDone = await page.evaluate((sel) => document.querySelector(`${sel} .state`).textContent, card(ATTN_CARD));
  /finished/.test(detDone)
    ? ok('debugged detached run ran to completion')
    : fail(`detached debug finish: ${detDone}`);

  // Custom JavaScript Powerbox: dual editor + read/write/clock + fail-closed unbound import.
  const panes = await page.evaluate((sel) => {
    const cms = [...document.querySelectorAll(`${sel} .CodeMirror`)].map((e) => e.CodeMirror);
    return { n: cms.length, modes: cms.map((cm) => cm.getOption('mode')) };
  }, card(JSPB_CARD));
  panes.n === 2 && panes.modes[0] === 'temen' && panes.modes[1] === 'text/javascript'
    ? ok('JS-powerbox card: guest + JavaScript panes')
    : fail(`JS-powerbox panes: ${JSON.stringify(panes)}`);

  await runCard(page, JSPB_CARD);
  const jspb = await page.evaluate((sel) => ({
    state: document.querySelector(`${sel} .state`).dataset.state,
    result: document.querySelector(`${sel} .result`).textContent.trim(),
    stdout: document.querySelector(`${sel} .stdout`).textContent,
  }), card(JSPB_CARD));
  jspb.state === 'done' && jspb.stdout.includes('hello from the guest') &&
    jspb.stdout.includes('THE HOST IS JAVASCRIPT') && Number(jspb.result) > 1_600_000_000_000
    ? ok('JS-powerbox card ran: window read + host write-back + host clock, all from JS')
    : fail(`JS-powerbox run: ${JSON.stringify(jspb)}`);

  await page.evaluate((sel) => {
    const cm = [...document.querySelectorAll(`${sel} .CodeMirror`)][1].CodeMirror;
    cm.setValue(cm.getValue().replace("'js.now'", "'js.later'"));
  }, card(JSPB_CARD));
  await runCard(page, JSPB_CARD);
  const refused = await page.evaluate((sel) => ({
    state: document.querySelector(`${sel} .state`).dataset.state,
    text: document.querySelector(`${sel} .state`).textContent,
  }), card(JSPB_CARD));
  refused.state === 'error' && refused.text.includes('js.now')
    ? ok('JS-powerbox card: an unbound import refuses the run, naming itself')
    : fail(`JS-powerbox unbound import: ${JSON.stringify(refused)}`);

  // Multi-Domain Pipe & Offer Graph (Plan v1):
  // Preset 1: 3-stage pipe graph -> HELLO FROM DECLARATIVE PLAN! + bad version fail-closed.
  await selectPreset(page, PLAN_CARD, '3-Stage Pipe Graph (echo | upper | cat)');
  await runCard(page, PLAN_CARD);
  const pl = await page.evaluate((sel) => ({
    state: document.querySelector(`${sel} .state`).dataset.state,
    result: document.querySelector(`${sel} .result`).textContent.trim(),
    stdout: document.querySelector(`${sel} .stdout`).textContent,
  }), card(PLAN_CARD));
  pl.state === 'done' && pl.result === '29' && pl.stdout === 'HELLO FROM DECLARATIVE PLAN!\n'
    ? ok('Plan v1 3-stage §14 Pipe graph ran end-to-end → HELLO FROM DECLARATIVE PLAN!')
    : fail(`declarative Plan run: ${JSON.stringify(pl)}`);

  await page.evaluate((sel) => {
    const cm = document.querySelector(`${sel} .CodeMirror`).CodeMirror;
    cm.setValue(cm.getValue().replace('"version": 1', '"version": 2'));
  }, card(PLAN_CARD));
  await runCard(page, PLAN_CARD);
  const planRefused = await page.evaluate((sel) => ({
    state: document.querySelector(`${sel} .state`).dataset.state,
    text: document.querySelector(`${sel} .state`).textContent,
  }), card(PLAN_CARD));
  planRefused.state === 'error' && planRefused.text.includes('version')
    ? ok('Plan v1: unsupported plan version fails closed')
    : fail(`declarative Plan bad version: ${JSON.stringify(planRefused)}`);

  // Preset 2: Compiled C + Workspace FS (hello_c | fs + upper) + Workbench tree/pipe tap/Authority quick-edit/Code/Perf.
  const planSel = card(PLAN_CARD);
  await selectPreset(page, PLAN_CARD, 'Compiled C + Workspace FS (hello_c | fs + upper)');
  await runCard(page, PLAN_CARD, 30_000);
  const wb1 = await page.evaluate((sel) => {
    const wb = document.querySelector(`${sel} .workbench`);
    const nodes = [...document.querySelectorAll(`${sel} .wb-node`)];
    const cards = [...document.querySelectorAll(`${sel} .wb-card`)];
    const pipeEdge = document.querySelector(`${sel} .wb-edge-pipe`)?.textContent || '';
    const previews = [...document.querySelectorAll(`${sel} .wb-pipe-preview`)].map((p) => p.textContent);
    const stdout = document.querySelector(`${sel} .stdout`).textContent;
    return {
      visible: !!wb && !wb.hidden,
      nodes: nodes.length,
      cards: cards.length,
      pipeEdge,
      stdout,
      hasTapPreview: previews.some((t) => t.includes('hello, sandbox!')),
    };
  }, planSel);
  wb1.visible && wb1.nodes === 3 && wb1.cards === 3 && wb1.pipeEdge.includes('16 B')
    && wb1.hasTapPreview && wb1.stdout === 'workspace: HELLO, SANDBOX!\n'
    ? ok(`Plan v1 Compiled C Workspace: 3-domain tree + DomainCards + tapped Pipe preview (${wb1.pipeEdge})`)
    : fail(`workbench plan run: ${JSON.stringify(wb1)}`);

  await page.click(`${planSel} [data-domain-card="2"] .wb-tab[data-tab="authority"]`);
  const authBefore = await page.evaluate((sel) => ({
    grants: [...document.querySelectorAll(`${sel} [data-domain-card="2"] .wb-grant-name`)].map((e) => e.textContent),
    budgets: document.querySelectorAll(`${sel} [data-domain-card="2"] .wb-budget-row`).length,
    hasRevokeFs: !!document.querySelector(`${sel} [data-domain-card="2"] button[data-revoke-grant="fs"]`),
  }), planSel);
  authBefore.grants.includes('fs') && authBefore.budgets >= 2 && authBefore.hasRevokeFs
    ? ok(`workbench Authority tab: grants [${authBefore.grants.join(', ')}], ${authBefore.budgets} budget bars, quick-edit buttons`)
    : fail(`workbench Authority tab: ${JSON.stringify(authBefore)}`);

  await page.click(`${planSel} [data-domain-card="2"] button[data-revoke-grant="fs"]`);
  await page.waitForFunction((sel) => {
    const cm = document.querySelector(`${sel} .CodeMirror`)?.CodeMirror;
    if (!cm) return false;
    try {
      const doc = JSON.parse(cm.getValue());
      const st = document.querySelector(`${sel} .state`)?.dataset.state;
      return !doc.nodes[1]?.grants?.includes('fs') && ['done', 'error', 'stopped'].includes(st);
    } catch { return false; }
  }, planSel, { timeout: 20_000 });
  const mutatedPlan = await page.evaluate((sel) => {
    const doc = JSON.parse(document.querySelector(`${sel} .CodeMirror`).CodeMirror.getValue());
    return { node1Grants: doc.nodes[1]?.grants || [] };
  }, planSel);
  !mutatedPlan.node1Grants.includes('fs')
    ? ok('workbench quick-edit: Revoke mutated canonical Plan JSON cleanly (removed "fs")')
    : fail(`workbench quick-edit: ${JSON.stringify(mutatedPlan)}`);

  await page.click(`${planSel} [data-domain-card="0"] .wb-tab[data-tab="perf"]`);
  const perfTab = await page.evaluate((sel) => ({
    stageSegs: document.querySelectorAll(`${sel} [data-domain-card="0"] .wb-stage-seg`).length,
    stats: document.querySelectorAll(`${sel} [data-domain-card="0"] .wb-stat`).length,
    delta: document.querySelector(`${sel} [data-domain-card="0"] .wb-delta-row`)?.textContent || '',
  }), planSel);
  perfTab.stageSegs >= 1 && perfTab.stats >= 6 && perfTab.delta.includes('vs previous run')
    ? ok(`workbench Perf tab: stage bar + ${perfTab.stats} counters + ${perfTab.delta}`)
    : fail(`workbench Perf tab: ${JSON.stringify(perfTab)}`);

  await page.click(`${planSel} [data-domain-card="2"] .wb-tab[data-tab="code"]`);
  const childCode = await page.evaluate((sel) => ({
    codeText: document.querySelector(`${sel} [data-domain-card="2"] .wb-code-view`)?.textContent || '',
    legacyClosed: !document.querySelector(`${sel} .legacy-out`)?.open,
  }), planSel);
  childCode.codeText.includes('note.txt') && childCode.legacyClosed
    ? ok('child DomainCard Code tab shows that child’s own source + legacy output collapsed')
    : fail(`child DomainCard Code tab: ${JSON.stringify(childCode)}`);

  // Lua 5.4 + MicroPython + QuickJS warm-snapshot runtimes.
  const lua = await page.evaluate((sel) => {
    const cm = document.querySelector(`${sel} .CodeMirror`)?.CodeMirror;
    return { mode: cm?.getOption('mode'), hasPrint: (cm?.getValue() || '').includes('print(') };
  }, card(LUA_CARD));
  lua.mode === 'lua' && lua.hasPrint ? ok('Lua card → lua mode') : fail(`Lua card: ${JSON.stringify(lua)}`);
  if (luaBuilt) {
    await runCard(page, LUA_CARD, 30_000);
    const luaOut = await page.evaluate((sel) => document.querySelector(`${sel} .stdout`).textContent, card(LUA_CARD));
    luaOut.includes('Hello from Lua') ? ok('Lua 5.4 runs editor source via warm snapshot') : fail(`Lua stdout: ${luaOut.slice(0, 80)}`);
  }

  if (micropythonBuilt) {
    await runCard(page, PY_CARD, 30_000);
    const mpOut = await page.evaluate((sel) => document.querySelector(`${sel} .stdout`).textContent, card(PY_CARD));
    mpOut.includes('hello, temen!') && mpOut.includes('[0, 1, 1, 2, 3, 5, 8, 13, 21, 34]') &&
      mpOut.includes("caught ZeroDivisionError('divide by zero',)")
      ? ok('Python (MicroPython) runs real Python (comprehensions, recursion, floats, exceptions)')
      : fail(`MicroPython stdout: ${mpOut.slice(0, 120)}`);
  }

  // Nim Studio (Nimony): dropdown, compile & run, off-main-thread responsiveness, edit recompile.
  const nimcSrc = await page.evaluate(
    (sel) => document.querySelector(`${sel} .CodeMirror`).CodeMirror.getValue(),
    card(NIM_CARD),
  );
  nimcSrc.includes('import std/[syncio, strutils]') && nimcSrc.includes('proc greet')
    ? ok('Nim Studio → editor holds a whole Nim program')
    : fail(`nim compiler editor: ${nimcSrc.slice(0, 80)}`);
  const pickNim = (name) => selectPreset(page, NIM_CARD, name);
  const editorSrcNim = () => page.evaluate(
    (sel) => document.querySelector(`${sel} .CodeMirror`).CodeMirror.getValue(), card(NIM_CARD));
  const listed = await page.$$eval(`${card(NIM_CARD)} select.program option`, (os) => os.map((o) => o.value));
  await pickNim('Threads');
  const threadsSrc = await editorSrcNim();
  await pickNim('Hello');
  const helloSrc = await editorSrcNim();
  JSON.stringify(listed) === JSON.stringify(NIM_PROGRAMS.map((p) => p.name)) &&
    threadsSrc === NIM_PROGRAMS.find((p) => p.name === 'Threads').src && helloSrc === NIM_PROGRAMS[0].src
    ? ok(`Nim Studio → dropdown lists ${listed.length} programs and loads the picked one`)
    : fail(`nim dropdown: listed=${JSON.stringify(listed)}`);
  await runCard(page, NIM_CARD, 180_000);
  const nimc = await page.evaluate((sel) => ({
    state: document.querySelector(`${sel} .state`).dataset.state,
    result: document.querySelector(`${sel} .result`).textContent.trim(),
    stdout: document.querySelector(`${sel} .stdout`).textContent,
  }), card(NIM_CARD));
  nimc.state === 'done' && nimc.result.endsWith('B stdout') &&
    nimc.stdout.includes('hello, Nim\nwords: 9\nTEMEN\n')
    ? ok('Nim Studio: nimony built + ran a Nim program in-browser')
    : fail(`nimc run: state=${nimc.state} result=${nimc.result} stdout=${nimc.stdout.slice(0, 120)}`);

  const nimOffloaded = await page.evaluate((sel) => {
    const st = document.querySelector(`${sel} .state`)?.textContent || '';
    return st.includes('(parallel') ||
      !!(globalThis.__snapshotClient && globalThis.__snapshotClient._workers.has('__nimc__'));
  }, card(NIM_CARD));
  nimOffloaded
    ? ok('Nim Studio: compile ran on Web Worker(s) (page not blocked)')
    : fail('nimc offload: neither parallel Workers nor __nimc__ worker ran');

  await page.evaluate((sel) => document.querySelector(`${sel} .CodeMirror`).CodeMirror.setValue(
    'import std/syncio\nwrite(stdout, "edited: recompiled in the browser\\n")\n'), card(NIM_CARD));
  await page.click(`${card(NIM_CARD)} .run`);
  await page.waitForFunction(
    (sel) => document.querySelector(sel).dataset.state === 'running',
    `${card(NIM_CARD)} .state`, { timeout: 30_000 });
  const probeStart = Date.now();
  await page.evaluate(() => 1 + 1);
  const probeMs = Date.now() - probeStart;
  probeMs < 5_000
    ? ok(`Nim Studio: main thread responsive during compile (${probeMs}ms round-trip)`)
    : fail(`nimc responsiveness: ${probeMs}ms`);
  await page.waitForFunction(
    (sel) => ['done', 'error', 'stopped'].includes(document.querySelector(sel).dataset.state),
    `${card(NIM_CARD)} .state`, { timeout: 180_000 });
  const nimc2 = await page.evaluate((sel) => ({
    state: document.querySelector(`${sel} .state`).dataset.state,
    stdout: document.querySelector(`${sel} .stdout`).textContent,
  }), card(NIM_CARD));
  nimc2.state === 'done' && nimc2.stdout.includes('edited: recompiled in the browser')
    ? ok('Nim Studio: editing Nim recompiles + reruns it')
    : fail(`nimc edit re-run: ${JSON.stringify(nimc2)}`);

  // QuickJS: warm+JIT, warm reuse, fresh-per-Run isolation, Prove interp ≡ JIT.
  {
    const readQ = () => page.evaluate((sel) => ({
      state: document.querySelector(`${sel} .state`).dataset.state,
      msg: document.querySelector(`${sel} .state`).textContent,
      stdout: document.querySelector(`${sel} .stdout`).textContent,
    }), card(QJS_CARD));
    const setQ = (src) => page.evaluate(({ sel, src }) =>
      document.querySelector(`${sel} .CodeMirror`).CodeMirror.setValue(src), { sel: card(QJS_CARD), src });
    await runCard(page, QJS_CARD, 30_000);
    const q1 = await readQ();
    q1.state === 'done' && (q1.msg.includes('warm+JIT') || q1.msg.includes('warm-coop'))
      && q1.stdout.includes('fib(0..10): 0 1 1 2 3 5 8 13 21 34 55') && q1.stdout.includes('sorted: 1,2,3,5,7,8,9')
      ? ok('JavaScript (QuickJS) defaults to accelerated warm tier → correct output')
      : fail(`qjs first run: ${JSON.stringify({ state: q1.state, msg: q1.msg })}`);
    await runCard(page, QJS_CARD, 30_000);
    const q2 = await readQ();
    q2.state === 'done' && q2.stdout === q1.stdout
      ? ok('QuickJS warm reuse: byte-identical across Runs')
      : fail('qjs warm reuse mismatch');
    await setQ('var leaked = 42; typeof leaked;\n');
    await runCard(page, QJS_CARD, 30_000);
    const qd = (await readQ()).stdout;
    await setQ('typeof leaked;\n');
    await runCard(page, QJS_CARD, 30_000);
    const qa = (await readQ()).stdout;
    qd.trim().endsWith('number') && qa.trim().endsWith('undefined')
      ? ok('QuickJS fresh-per-Run isolation: globals do not leak across Runs')
      : fail(`qjs isolation: define=${JSON.stringify(qd.slice(-20))} after=${JSON.stringify(qa.slice(-20))}`);
  }

  // C Studio (chibicc → Temen): all 4 presets + libc + multifile + memstream + Prove parity + C debugging.
  const cc = await page.evaluate((sel) => document.querySelector(`${sel} .CodeMirror`)?.CodeMirror?.getOption('mode'),
    card(C_CARD));
  cc === 'text/x-csrc' ? ok('C Studio → C mode') : fail(`chibicc mode: ${cc}`);

  if (chibiccBuilt) {
    await selectPreset(page, C_CARD, 'C Compiler & Libc (printf, math, multi-file)');
    await page.evaluate((sel) => document.querySelector(`${sel} .CodeMirror`).CodeMirror.setValue(
      'int main(void){ int x = 7 * 6; return x; }'), card(C_CARD));
    await runCard(page, C_CARD, 30_000);
    const cco = await page.evaluate((sel) => ({
      state: document.querySelector(`${sel} .state`).dataset.state,
      msg: document.querySelector(`${sel} .state`).textContent,
      result: document.querySelector(`${sel} .result`).textContent,
      ir: document.querySelector(`${sel} .stdout`).textContent,
    }), card(C_CARD));
    cco.state === 'done' && cco.result === '42' && cco.ir.includes('func') && cco.ir.includes('_start')
      && cco.msg.includes('wasm-JIT')
      ? ok('C Studio compiled C → Temen IR → ran it → 42 (in-browser, wasm-JIT)')
      : fail(`chibicc run: ${JSON.stringify({ state: cco.state, msg: cco.msg, result: cco.result })}`);

    await page.click(`${card(C_CARD)} button.prove`);
    await page.waitForFunction(
      (sel) => ['done', 'error'].includes(document.querySelector(sel).dataset.state),
      `${card(C_CARD)} .state`, { timeout: 60_000 },
    );
    const ccp = await page.evaluate((sel) => ({
      state: document.querySelector(`${sel} .state`).dataset.state,
      msg: document.querySelector(`${sel} .state`).textContent,
    }), card(C_CARD));
    ccp.state === 'done' && ccp.msg.includes('byte-identical')
      ? ok(`C Studio interpreter ≡ wasm-JIT — ${ccp.msg}`)
      : fail(`chibicc parity: ${JSON.stringify(ccp)}`);

    await page.evaluate((sel) => document.querySelector(`${sel} .CodeMirror`).CodeMirror.setValue(
      '#include <stdio.h>\nint main(void){ for(int i=1;i<=3;i++) printf("i=%d\\n", i); printf("pi=%.2f e=%g\\n", 3.14159, 2.5); return 0; }'),
      card(C_CARD));
    await runCard(page, C_CARD, 30_000);
    const pf = await page.evaluate((sel) => ({
      state: document.querySelector(`${sel} .state`).dataset.state,
      out: document.querySelector(`${sel} .stdout`).textContent,
    }), card(C_CARD));
    pf.state === 'done' && pf.out.startsWith('i=1\ni=2\ni=3\npi=3.14 e=2.5\n') && pf.out.includes('Temen IR')
      ? ok('C Studio #include <stdio.h> + printf (incl. %f/%g floats) → real output')
      : fail(`chibicc printf: ${JSON.stringify({ state: pf.state, out: pf.out.slice(0, 90) })}`);

    await page.evaluate((sel) => document.querySelector(`${sel} .CodeMirror`).CodeMirror.setValue(
      '#include <stdio.h>\n#include <math.h>\n#include <string.h>\n#include <assert.h>\n' +
      'int main(void){ assert(sizeof(int)==4); char*d=strdup("libc");\n' +
      'printf("%s sqrt=%g pow=%g\\n", d, sqrt(169.0), pow(2.0,10.0)); return 0; }'),
      card(C_CARD));
    await runCard(page, C_CARD, 30_000);
    const lc = await page.evaluate((sel) => ({
      state: document.querySelector(`${sel} .state`).dataset.state,
      out: document.querySelector(`${sel} .stdout`).textContent,
    }), card(C_CARD));
    lc.state === 'done' && lc.out.startsWith('libc sqrt=13 pow=1024\n')
      ? ok('C Studio expanded libc (<math.h> + <assert.h> + strdup) → real output')
      : fail(`chibicc libc: ${JSON.stringify({ state: lc.state, out: lc.out.slice(0, 90) })}`);

    await page.evaluate((sel) => document.querySelector(`${sel} .CodeMirror`).CodeMirror.setValue(
      '#include <stdio.h>\n#include "mathx.h"\n#include "mathx.c"\n' +
      'int main(void){ printf("gcd=%d\\n", gcd(48, 36)); return 0; }\n' +
      '//// file: mathx.h\nint gcd(int, int);\n' +
      '//// file: mathx.c\nint gcd(int a, int b){ while(b){ int t=a%b; a=b; b=t; } return a; }\n'),
      card(C_CARD));
    await runCard(page, C_CARD, 30_000);
    const mf = await page.evaluate((sel) => ({
      state: document.querySelector(`${sel} .state`).dataset.state,
      out: document.querySelector(`${sel} .stdout`).textContent,
    }), card(C_CARD));
    mf.state === 'done' && mf.out.startsWith('gcd=12\n')
      ? ok('C Studio multi-file project (//// file: markers) → ran in-browser')
      : fail(`chibicc multifile: ${JSON.stringify({ state: mf.state, out: mf.out.slice(0, 90) })}`);

    await page.evaluate((sel) => document.querySelector(`${sel} .CodeMirror`).CodeMirror.setValue(
      '#include <stdio.h>\nint main(void){ char*b; size_t n; FILE*m=open_memstream(&b,&n);\n' +
      'for(int i=0;i<3;i++) fprintf(m,"[%d]", i*i); fclose(m);\n' +
      'printf("%s len=%lu\\n", b, (unsigned long)n); return 0; }'),
      card(C_CARD));
    await runCard(page, C_CARD, 30_000);
    const ms = await page.evaluate((sel) => ({
      state: document.querySelector(`${sel} .state`).dataset.state,
      out: document.querySelector(`${sel} .stdout`).textContent,
    }), card(C_CARD));
    ms.state === 'done' && ms.out.startsWith('[0][1][4] len=9\n')
      ? ok('C Studio open_memstream + buffered FILE* → ran in-browser')
      : fail(`chibicc memstream: ${JSON.stringify({ state: ms.state, out: ms.out.slice(0, 90) })}`);

    // Preset 2: §14 Attenuation from C (<temen/spawn.h>).
    await selectPreset(page, C_CARD, '§14 Attenuation from C (<temen/spawn.h>)');
    await runCard(page, C_CARD, 60_000);
    const ac = await page.evaluate((sel) => ({
      state: document.querySelector(`${sel} .state`).dataset.state,
      result: document.querySelector(`${sel} .result`).textContent.trim(),
      out: document.querySelector(`${sel} .stdout`).textContent,
    }), card(C_CARD));
    ac.state === 'done' && ac.result === '10'
      && ac.out.startsWith('granted\nchild A (granted stdout) returned 1\nchild B (no grants)      returned 0\n')
      ? ok('C Studio preset: §14 Attenuation from C → 10')
      : fail(`attenuation (C): ${JSON.stringify({ state: ac.state, result: ac.result, out: ac.out.slice(0, 120) })}`);

    // Preset 3: Detached Child over SharedRegion (C).
    await selectPreset(page, C_CARD, 'Detached Child over SharedRegion (C)');
    await runCard(page, C_CARD, 60_000);
    const dc = await page.evaluate((sel) => ({
      state: document.querySelector(`${sel} .state`).dataset.state,
      result: document.querySelector(`${sel} .result`).textContent.trim(),
      out: document.querySelector(`${sel} .stdout`).textContent,
    }), card(C_CARD));
    dc.state === 'done' && dc.result === '0'
      && dc.out.includes('child returned 8; the region now holds: 1 4 9 16 25 36 49 64')
      ? ok('C Studio preset: Detached Child over SharedRegion (C) → squares')
      : fail(`detached C run: ${JSON.stringify({ state: dc.state, result: dc.result, out: dc.out.slice(0, 120) })}`);

    // Preset 4: Source-Level C Time-Travel Debugging (-g).
    const ccDbg = card(C_CARD);
    await selectPreset(page, C_CARD, 'Source-Level C Time-Travel Debugging (-g)');
    const ccDbg0 = await page.evaluate((sel) => ({
      debugEnabled: !!document.querySelector(`${sel} .debug:not([disabled])`),
      gChecked: document.querySelector(`${sel} input[type=checkbox]`)?.checked === true,
      bpDots: document.querySelectorAll(`${sel} .cm-bp-marker`).length,
    }), ccDbg);
    ccDbg0.debugEnabled && ccDbg0.gChecked && ccDbg0.bpDots === 1
      ? ok('C Studio debug preset: -g auto-enabled, Debug enabled, breakpoint pre-placed')
      : fail(`chibicc debug card: ${JSON.stringify(ccDbg0)}`);

    await page.click(`${ccDbg} .debug`);
    await page.waitForFunction((sel) => document.querySelector(`${sel} .state`).textContent.includes('paused'),
      ccDbg, { timeout: 30_000 });
    const ccPaused = await page.evaluate((sel) => ({
      vars: document.querySelector(`${sel} .dbg-vars`).textContent,
      stopLine: !!document.querySelector(`${sel} .cm-stop-line`),
    }), ccDbg);
    /\bi\b/.test(ccPaused.vars) && /\bacc\b/.test(ccPaused.vars) && ccPaused.stopLine
      ? ok('C Studio: debugged C at source level — stopped on C line, locals i/acc named')
      : fail(`chibicc debug paused: ${JSON.stringify(ccPaused)}`);

    await page.click(`${ccDbg} .dbg-controls button[data-cmd="next"]`);
    await page.waitForFunction((sel) => document.querySelector(`${sel} .state`).textContent.includes('paused'),
      ccDbg, { timeout: 15_000 });
    /\bmain\b/.test(await page.evaluate((sel) => document.querySelector(`${sel} .dbg-vars`).textContent, ccDbg))
      ? ok('C Studio: Step Over advanced a source line, staying in main')
      : fail('chibicc Step Over: frame left main');

    await page.click(`${ccDbg} .dbg-controls button[data-cmd="continue"]`);
    await page.waitForFunction((sel) => /i=3, acc=3/.test(document.querySelector(`${sel} .stdout`).textContent),
      ccDbg, { timeout: 15_000 });
    ok('C Studio: printf output captured under powerbox while debugging');

    await page.click(`${ccDbg} .dbg-controls button[data-cmd="reverseContinue"]`);
    await page.waitForFunction((sel) => !/i=3/.test(document.querySelector(`${sel} .stdout`).textContent),
      ccDbg, { timeout: 15_000 });
    ok('C Studio: reverse debugging rewound captured output');

    await page.click(`${ccDbg} .dbg-controls button[data-cmd="stepBack"]`);
    await page.waitForFunction((sel) => /main/.test(document.querySelector(`${sel} .dbg-vars`).textContent),
      ccDbg, { timeout: 15_000 });
    ok('C Studio: Step Back stayed in main (not libc printf internals)');
    await page.click(`${ccDbg} .dbg-controls button[data-cmd="stop"]`);
  }

  // SQLite SQL mode.
  const sqlMode = await page.evaluate((sel) => document.querySelector(`${sel} .CodeMirror`)?.CodeMirror?.getOption('mode'),
    card(SQL_CARD));
  sqlMode === 'text/x-sql' ? ok('SQLite card → sql mode') : fail(`SQL mode: ${sqlMode}`);

  // Parse error line pin + clear on edit.
  const temenSel = card(TEMEN_CARD);
  await selectPreset(page, TEMEN_CARD, 'Hello World (Host I/O)');
  await page.evaluate((sel) => document.querySelector(`${sel} .CodeMirror`).CodeMirror.setValue(
    'func () -> (i64) {\nblock 0 () {\n  v0 = i64.notanopcode 1\n  return v0\n  }\n}'), temenSel);
  await runCard(page, TEMEN_CARD);
  const mark = await page.evaluate((sel) => {
    const cm = document.querySelector(`${sel} .CodeMirror`).CodeMirror;
    const info = cm.lineInfo(2);
    return {
      gutter: !!(info.gutterMarkers && info.gutterMarkers['temen-error-gutter']),
      lineClass: (info.bgClass || '').includes('cm-error-line'),
      widget: !!document.querySelector(`${sel} .cm-error-widget`),
    };
  }, temenSel);
  (mark.gutter && mark.lineClass && mark.widget)
    ? ok('parse error pinned to the right line (gutter + line + inline message)')
    : fail(`error decoration: ${JSON.stringify(mark)}`);
  await page.evaluate((sel) => document.querySelector(`${sel} .CodeMirror`).CodeMirror.setValue(
    'func () -> (i64) {\nblock 0 () {\n  v0 = i64.const 1\n  return v0\n  }\n}'), temenSel);
  const cleared = await page.evaluate((sel) => !document.querySelector(`${sel} .cm-error-widget`), temenSel);
  cleared ? ok('error decoration clears on edit') : fail('error decoration not cleared on edit');

  // wasm-JIT toggle & Prove interp ≡ JIT on Conway's Life (fast committed reactor) + touch dpad.
  const jitCards = await page.evaluate(() =>
    [...document.querySelectorAll('.demo')].filter((d) => d.querySelector('.jit-label')).map((d) => d.dataset.demo));
  jitCards.includes(LIFE_CARD) && jitCards.includes(SQL_CARD) && jitCards.includes(C_CARD)
    ? ok(`wasm-JIT toggle on ${jitCards.length} showcases`)
    : fail(`jit cards: ${JSON.stringify(jitCards)}`);

  await page.click(`${card(LIFE_CARD)} .prove`);
  await page.waitForFunction(
    (sel) => ['done', 'error'].includes(document.querySelector(sel).dataset.state),
    `${card(LIFE_CARD)} .state`, { timeout: 30_000 });
  const parity = await page.evaluate((sel) => document.querySelector(sel).textContent,
    `${card(LIFE_CARD)} .state`);
  parity.includes('interpreter ≡ wasm-JIT') && parity.includes('byte-identical')
    ? ok(`reactor parity proven in-page: ${parity}`)
    : fail(`parity: ${parity}`);

  const dpad = await page.evaluate((sel) => {
    const d = document.querySelector(`${sel} .dpad`);
    return { present: !!d, keys: d ? d.querySelectorAll('.dkey').length : 0 };
  }, card(LIFE_CARD));
  dpad.present && dpad.keys === 8
    ? ok(`touch dpad on reactor cards (${dpad.keys} keys)`) : fail(`dpad: ${JSON.stringify(dpad)}`);

  // Vim mode + persistence + Reset + Share permalink round-trip.
  await page.check('#vim');
  const vim = await page.evaluate((sel) => {
    const cm = document.querySelector(`${sel} .CodeMirror`)?.CodeMirror;
    return { opt: cm?.getOption('keyMap'), state: !!cm?.state?.vim };
  }, temenSel);
  vim.opt === 'vim' && vim.state ? ok('vim mode engaged') : fail(`vim: ${JSON.stringify(vim)}`);

  const setCM = (s, v) => page.evaluate(([s, v]) => document.querySelector(`${s} .CodeMirror`).CodeMirror.setValue(v), [s, v]);
  const getCM = (s) => page.evaluate((s) => document.querySelector(`${s} .CodeMirror`).CodeMirror.getValue(), s);
  const waitReady = () => page.waitForFunction(
    () => document.getElementById('engine-state').dataset.state === 'ready', { timeout: 30_000 });

  await setCM(temenSel, 'PERSIST_SENTINEL');
  const temenSlug = 'temen-ir-concurrency';
  const saved = await page.evaluate((k) => localStorage.getItem(`temen-play:src:${k}`), temenSlug);
  saved === 'PERSIST_SENTINEL' ? ok('edit persisted to localStorage') : fail(`persist: ${saved}`);
  await page.reload({ waitUntil: 'load' });
  await waitReady();
  await page.click('#workbench-show-all');
  (await getCM(temenSel)) === 'PERSIST_SENTINEL'
    ? ok('editor restored from localStorage after reload') : fail('editor not restored after reload');
  await page.click(`${temenSel} .reset`);
  const afterReset = await page.evaluate(([s, k]) => ({
    val: document.querySelector(`${s} .CodeMirror`).CodeMirror.getValue(),
    stored: localStorage.getItem(`temen-play:src:${k}`),
  }), [temenSel, temenSlug]);
  (afterReset.val !== 'PERSIST_SENTINEL' && afterReset.val.includes('call.cap') && afterReset.stored === null)
    ? ok('Reset restores the default source and clears storage')
    : fail(`reset: ${JSON.stringify({ v: afterReset.val.slice(0, 30), s: afterReset.stored })}`);

  await setCM(temenSel, 'SHARED_ROUNDTRIP_42');
  await page.click(`${temenSel} .share`);
  await page.waitForFunction((s) => /#demo=/.test(document.querySelector(`${s} .log`).textContent), temenSel, { timeout: 5_000 });
  const shareURL = await page.evaluate((s) => {
    const m = document.querySelector(`${s} .log`).textContent.match(/https?:\/\/\S+#demo=\S+/);
    return m ? m[0] : null;
  }, temenSel);
  if (shareURL && shareURL.includes(`demo=${temenSlug}`)) {
    await page.evaluate((k) => localStorage.removeItem(`temen-play:src:${k}`), temenSlug);
    await page.goto(shareURL, { waitUntil: 'load' });
    await waitReady();
    (await getCM(temenSel)) === 'SHARED_ROUNDTRIP_42'
      ? ok('share permalink round-trips the editor via the URL hash (and focuses the demo)')
      : fail('share permalink did not restore');
    await page.click('#workbench-show-all');
  } else {
    fail(`share URL not emitted: ${shareURL}`);
  }

  // Time-Travel Debugger Studio: exercise all 6 consolidated DAP presets!
  const dbgSel = card(DBG_CARD);
  // 1) Breakpoints, Step & Reverse
  await selectPreset(page, DBG_CARD, 'Breakpoints, Step & Reverse');
  const dbg0 = await page.evaluate((sel) => ({
    hasDebugBtn: !!document.querySelector(`${sel} .debug`),
    bpDots: document.querySelectorAll(`${sel} .cm-bp-marker`).length,
  }), dbgSel);
  dbg0.hasDebugBtn && dbg0.bpDots === 1
    ? ok(`Debugger Studio: Debug button + ${dbg0.bpDots} pre-placed breakpoint`)
    : fail(`debug card: ${JSON.stringify(dbg0)}`);

  await page.click(`${dbgSel} .debug`);
  await page.waitForFunction((sel) => document.querySelector(`${sel} .state`).textContent.includes('paused'),
    dbgSel, { timeout: 20_000 });
  const paused = await page.evaluate((sel) => ({
    active: document.querySelector(`${sel} .dbg`).classList.contains('active'),
    stopLine: !!document.querySelector(`${sel} .cm-stop-line`),
    vars: document.querySelector(`${sel} .dbg-vars`).textContent,
    readonly: document.querySelector(`${sel} .CodeMirror`).CodeMirror.getOption('readOnly'),
  }), dbgSel);
  paused.active && paused.stopLine && /i\s*=\s*5/.test(paused.vars) && /acc\s*=\s*0/.test(paused.vars) && paused.readonly
    ? ok('Debugger Studio [Breakpoints]: paused at breakpoint — i=5, acc=0')
    : fail(`debug paused: ${JSON.stringify(paused)}`);

  await page.click(`${dbgSel} .dbg-controls button[data-cmd="continue"]`);
  await page.waitForFunction((sel) => /acc\s*=\s*5/.test(document.querySelector(`${sel} .dbg-vars`).textContent),
    dbgSel, { timeout: 10_000 });
  const stepped = await page.evaluate((sel) => document.querySelector(`${sel} .dbg-vars`).textContent, dbgSel);
  /i\s*=\s*4/.test(stepped) && /acc\s*=\s*5/.test(stepped)
    ? ok('Debugger Studio [Breakpoints]: Continue advanced loop — i=4, acc=5')
    : fail(`debug continue: ${stepped}`);

  await page.click(`${dbgSel} .dbg-controls button[data-cmd="reverseContinue"]`);
  await page.waitForFunction((sel) => /i\s*=\s*5/.test(document.querySelector(`${sel} .dbg-vars`).textContent),
    dbgSel, { timeout: 10_000 });
  const reversed = await page.evaluate((sel) => document.querySelector(`${sel} .dbg-vars`).textContent, dbgSel);
  /i\s*=\s*5/.test(reversed) && /acc\s*=\s*0/.test(reversed)
    ? ok('Debugger Studio [Breakpoints]: Reverse rewound to i=5, acc=0')
    : fail(`reverse: ${reversed}`);

  await page.click(`${dbgSel} .dbg-controls button[data-cmd="stop"]`);
  const ended = await page.evaluate((sel) => ({
    active: document.querySelector(`${sel} .dbg`).classList.contains('active'),
    stopLine: !!document.querySelector(`${sel} .cm-stop-line`),
    readonly: document.querySelector(`${sel} .CodeMirror`).CodeMirror.getOption('readOnly'),
  }), dbgSel);
  !ended.active && !ended.stopLine && !ended.readonly
    ? ok('Debugger Studio: Stop ended session cleanly')
    : fail(`debug stop: ${JSON.stringify(ended)}`);

  // 2) Watchpoints
  await selectPreset(page, DBG_CARD, 'Watchpoints (Data Breakpoints)');
  await page.click(`${dbgSel} .debug`);
  await page.waitForFunction((sel) => document.querySelector(`${sel} .state`).textContent.includes('paused'),
    dbgSel, { timeout: 20_000 });
  const wpPaused = await page.evaluate((sel) => ({
    vars: document.querySelector(`${sel} .dbg-vars`).textContent,
    toggleEnabled: !!document.querySelector(`${sel} .dbg-vars button[data-watch="count"]:not([disabled])`),
  }), dbgSel);
  wpPaused.toggleEnabled && /count\s*=\s*0/.test(wpPaused.vars)
    ? ok('Debugger Studio [Watchpoints]: paused — count=0, ● toggle armable')
    : fail(`watchpoint paused: ${JSON.stringify(wpPaused)}`);
  await page.click(`${dbgSel} .dbg-vars button[data-watch="count"]`);
  await page.click(`${dbgSel} .dbg-controls button[data-cmd="continue"]`);
  await page.waitForFunction((sel) => /data breakpoint/.test(document.querySelector(`${sel} .state`).textContent),
    dbgSel, { timeout: 10_000 });
  ok('Debugger Studio [Watchpoints]: data breakpoint tripped on write');
  await page.click(`${dbgSel} .dbg-controls button[data-cmd="stop"]`);

  // 3) Multithreaded Reverse Replay
  await selectPreset(page, DBG_CARD, 'Multithreaded Reverse Replay');
  await page.click(`${dbgSel} .debug`);
  await page.waitForFunction((sel) => /paused .*thread-/.test(document.querySelector(`${sel} .state`).textContent),
    dbgSel, { timeout: 20_000 });
  const thPaused = await page.evaluate((sel) => {
    const chips = [...document.querySelectorAll(`${sel} .dbg-threads .thr`)];
    return {
      count: chips.length,
      selected: chips.filter((b) => b.classList.contains('sel')).map((b) => b.dataset.thread),
      marked: chips.filter((b) => b.textContent.includes('●')).map((b) => b.dataset.thread),
    };
  }, dbgSel);
  thPaused.count >= 3 && thPaused.selected.length === 1 && thPaused.selected[0] === thPaused.marked[0]
    ? ok(`Debugger Studio [Threads]: paused in worker (${thPaused.count} chips)`)
    : fail(`threads paused: ${JSON.stringify(thPaused)}`);
  await page.click(`${dbgSel} .dbg-controls button[data-cmd="continue"]`);
  await page.waitForFunction((sel) => /paused .*thread-/.test(document.querySelector(`${sel} .state`).textContent),
    dbgSel, { timeout: 10_000 });
  const secondThread = await page.evaluate((sel) =>
    document.querySelector(`${sel} .dbg-threads .thr.sel`)?.dataset.thread, dbgSel);
  await page.click(`${dbgSel} .dbg-controls button[data-cmd="reverseContinue"]`);
  await page.waitForFunction((sel) => /paused .*thread-/.test(document.querySelector(`${sel} .state`).textContent),
    dbgSel, { timeout: 10_000 });
  const reversedThread = await page.evaluate((sel) =>
    document.querySelector(`${sel} .dbg-threads .thr.sel`)?.dataset.thread, dbgSel);
  reversedThread && reversedThread !== secondThread
    ? ok(`Debugger Studio [Threads]: Reverse walked back to earlier worker (thread ${reversedThread})`)
    : fail(`threads reverse: ${reversedThread} vs ${secondThread}`);
  await page.click(`${dbgSel} .dbg-controls button[data-cmd="stop"]`);

  // 4) Futex Wait / Notify
  await selectPreset(page, DBG_CARD, 'Futex Wait / Notify');
  await page.click(`${dbgSel} .debug`);
  await page.waitForFunction((sel) => /paused .*thread-/.test(document.querySelector(`${sel} .state`).textContent),
    dbgSel, { timeout: 20_000 });
  const wnStopped = await page.evaluate((sel) =>
    document.querySelector(`${sel} .dbg-threads .thr.sel`)?.dataset.thread, dbgSel);
  wnStopped && wnStopped !== '1'
    ? ok(`Debugger Studio [Wait/Notify]: worker woke and stopped (thread ${wnStopped})`)
    : fail(`wait/notify paused: ${wnStopped}`);
  await page.click(`${dbgSel} .dbg-controls button[data-cmd="continue"]`);
  await page.waitForFunction((sel) => /finished/.test(document.querySelector(`${sel} .state`).textContent),
    dbgSel, { timeout: 10_000 });

  // 5) First-Class Fibers / Generators
  await selectPreset(page, DBG_CARD, 'First-Class Fibers / Generators');
  await page.click(`${dbgSel} .debug`);
  await page.waitForFunction((sel) => document.querySelector(`${sel} .state`).textContent.includes('paused'),
    dbgSel, { timeout: 20_000 });
  const fbPaused = await page.evaluate((sel) => ({
    stopLine: !!document.querySelector(`${sel} .cm-stop-line`),
    vars: document.querySelector(`${sel} .dbg-vars`).textContent,
  }), dbgSel);
  fbPaused.stopLine && /line 19\b/.test(fbPaused.vars)
    ? ok('Debugger Studio [Fibers]: cont.resume stepped into fiber (line 19)')
    : fail(`fibers paused: ${JSON.stringify(fbPaused)}`);
  await page.click(`${dbgSel} .dbg-controls button[data-cmd="continue"]`);
  await page.waitForFunction((sel) => /finished/.test(document.querySelector(`${sel} .state`).textContent),
    dbgSel, { timeout: 10_000 });

  // 6) Fibers + Threads Combined
  await selectPreset(page, DBG_CARD, 'Fibers + Threads Combined');
  await page.click(`${dbgSel} .debug`);
  await page.waitForFunction((sel) => /paused .*thread-/.test(document.querySelector(`${sel} .state`).textContent),
    dbgSel, { timeout: 20_000 });
  const ftPaused = await page.evaluate((sel) => {
    const chips = [...document.querySelectorAll(`${sel} .dbg-threads .thr`)];
    const stopped = chips.find((b) => b.classList.contains('sel'))?.dataset.thread;
    return { count: chips.length, stopped, stopLine: !!document.querySelector(`${sel} .cm-stop-line`), vars: document.querySelector(`${sel} .dbg-vars`).textContent };
  }, dbgSel);
  ftPaused.count >= 3 && ftPaused.stopLine && /line 37\b/.test(ftPaused.vars) && ftPaused.stopped !== '1'
    ? ok(`Debugger Studio [Fibers+Threads]: worker ${ftPaused.stopped} stopped inside fiber (line 37)`)
    : fail(`fibers+threads paused: ${JSON.stringify(ftPaused)}`);
  await page.click(`${dbgSel} .dbg-controls button[data-cmd="continue"]`);
  await page.waitForFunction((sel) => /paused .*thread-/.test(document.querySelector(`${sel} .state`).textContent),
    dbgSel, { timeout: 10_000 });
  await page.click(`${dbgSel} .dbg-controls button[data-cmd="continue"]`);
  await page.waitForFunction((sel) => /finished/.test(document.querySelector(`${sel} .state`).textContent),
    dbgSel, { timeout: 10_000 });
  ok('Debugger Studio: all 6 presets passed end-to-end');

  // Searchable demo picker + feature-grouped category chips + Workbench Focus Mode switch.
  await page.click('#demo-cats .demo-cat[data-cat="Capabilities"]');
  await page.fill('#demo-search', 'Pipe');
  const filtered = await page.evaluate(() => ({
    visibleLinks: [...document.querySelectorAll('#nav-list .nav-link:not(.filtered-out)')].map((a) => a.dataset.navDemo),
    visibleGroups: [...document.querySelectorAll('#nav-list .nav-group-head:not(.filtered-out)')].map((h) => h.dataset.category),
  }));
  filtered.visibleLinks.length === 1 && filtered.visibleLinks[0] === PLAN_CARD && filtered.visibleGroups.length === 1
    ? ok('searchable demo picker: category chip + search filters sidebar & hides empty groups')
    : fail(`demo picker filter: ${JSON.stringify(filtered)}`);
  await page.click(`#nav-list .nav-link[data-nav-demo="${PLAN_CARD}"]`);
  const focused = await page.evaluate(() => ({
    focusMode: document.body.classList.contains('workbench-focus'),
    activeCount: document.querySelectorAll('main#demos .demo.workbench-active').length,
    hash: location.hash,
  }));
  focused.focusMode && focused.activeCount === 1 && focused.hash.startsWith('#demo=')
    ? ok(`workbench focus mode: single active demo (${focused.hash})`)
    : fail(`workbench focus mode: ${JSON.stringify(focused)}`);
  await page.click('#workbench-show-all');
  await page.fill('#demo-search', '');
  await page.click('#demo-cats .demo-cat[data-cat="All"]');

  // Uxntal Studio: paint.tal retained-mode canvas mounted in Domain #0 Visual tab + session dock.
  const uxnSel = card(UXN_CARD);
  await selectPreset(page, UXN_CARD, 'Paint (paint.tal — mouse drawing)');
  await page.click(`${uxnSel} .run`);
  await page.waitForFunction(
    (sel) => document.querySelector(`${sel} .stdout`).textContent.includes('Uxntal, assembled in the sandbox.'),
    uxnSel, { timeout: 25_000 },
  );
  await page.waitForTimeout(350);
  const uxnState = await page.evaluate((sel) => {
    const cv = document.querySelector(`${sel} [data-domain-card="0"] .wb-visual-stage .canvas`);
    const dockScrub = !!document.querySelector(`${sel} [data-domain-card="0"] .wb-session-dock .scrub-range`);
    return { inCard: !!cv, hidden: cv?.hidden ?? true, w: cv?.width || 0, h: cv?.height || 0, dockScrub };
  }, uxnSel);
  uxnState.inCard && !uxnState.hidden && uxnState.w === 384 && uxnState.h === 240 && uxnState.dockScrub
    ? ok(`Uxntal Studio canvas mounted inside Domain #0 Visual tab (${uxnState.w}×${uxnState.h}) + session dock`)
    : fail(`Uxntal DomainCard visual mount: ${JSON.stringify(uxnState)}`);
  await page.click(`${uxnSel} .stop`);
  await page.waitForFunction((sel) => document.querySelector(`${sel} .stop`).disabled, uxnSel, { timeout: 10_000 });

  // Parity matrix links distinct (?m=ops and ?m=compat).
  const xlinks = await page.evaluate(() => [...document.querySelectorAll('.xlinks a')].map((a) => a.getAttribute('href')));
  xlinks.length === 2 && xlinks[0] === 'parity.html?m=ops' && xlinks[1] === 'parity.html?m=compat'
    ? ok(`parity matrix links distinct: ${xlinks.join(', ')}`)
    : fail(`parity matrix links: ${JSON.stringify(xlinks)}`);

  // Theme picker persists across reload.
  await page.selectOption('#theme', 'dark');
  await page.reload({ waitUntil: 'load' });
  await waitReady();
  const themeAfter = await page.evaluate(() => ({
    attr: document.documentElement.dataset.theme,
    sel: document.getElementById('theme').value,
  }));
  themeAfter.attr === 'dark' && themeAfter.sel === 'dark'
    ? ok('theme preference survives a reload') : fail(`theme reload: ${JSON.stringify(themeAfter)}`);

  // parity.html?m=ops renders ISA Op reference with signatures & summaries.
  await page.goto(`http://127.0.0.1:${port}/web/parity.html?m=ops`, { waitUntil: 'load' });
  await page.waitForFunction(() => document.querySelectorAll('#rows tr td.sig').length > 100, null, { timeout: 15_000 });
  const opsPage = await page.evaluate(() => ({
    search: location.search,
    selected: document.getElementById('matrix')?.value || '',
    sigCount: document.querySelectorAll('#rows tr td.sig').length,
    summaryCount: document.querySelectorAll('#rows tr td.summary').length,
    firstSig: document.querySelector('#rows tr td.sig')?.textContent || '',
    firstSummary: document.querySelector('#rows tr td.summary')?.textContent || '',
  }));
  opsPage.search === '?m=ops' && opsPage.selected === 'ops'
    && opsPage.sigCount > 100 && opsPage.summaryCount === opsPage.sigCount
    && opsPage.firstSig.includes('->') && opsPage.firstSummary.length > 0
    ? ok(`parity.html?m=ops renders ${opsPage.sigCount} ISA ops with signatures & summaries`)
    : fail(`parity.html?m=ops: ${JSON.stringify(opsPage)}`);
} finally {
  await browser.close();
  server.close();
}

if (failed) {
  console.log('\nplay editor smoke FAILED');
  process.exit(1);
}
console.log('\nplay editor smoke passed');
