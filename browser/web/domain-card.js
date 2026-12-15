// Universal capability-driven tabbed DomainCard + Workbench controller (#3408).
//
// Zero external dependencies. Renders one DomainCard per visible domain in a
// `DomainTreeReport` (`version: 1`) with dynamic tabs driven by authority/data:
//   - I/O          (always: return/exit/trap, argv, connected Pipe tap previews, root stdout)
//   - Visual       (when domain holds display/webgpu or card has a live canvas)
//   - Code         (when card has source editor or domain exports interfaces)
//   - Authority    (always: grants table, exported/consumed offers, BudgetTree bars,
//                   and structured Plan JSON quick-edits for `version: 1` Plan cards)
//   - Time Travel  (when card supports DAP debug / session scrubbing / save-state)
//   - Perf         (always: stacked stage bar, regular counter grid, frame stats, vs-prev delta)

import {
  TELEMETRY_STAGES,
  STAGE_LABELS,
  STAGE_COLORS,
  formatBytes,
  formatCount,
  formatMs,
} from './telemetry.js';
import { domainStateMeta, renderDomainTree } from './domain-tree.js';

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}

const U64_MAX_STR = '18446744073709551615';
function isUnlimited(v) {
  return v == null || v === 0 || Number(v) >= 1e15 || String(v) === U64_MAX_STR;
}

/**
 * Pure helper implementing choice 1b:
 * - 1–4 domains in `grid` mode: all domains side-by-side in a grid.
 * - 5+ domains (or explicit `focus` mode): focused domain + pinned domains (in tree order).
 */
export function visibleDomainsForLayout(domains, focusedId, pinnedIds, layoutMode) {
  if (!Array.isArray(domains) || !domains.length) return [];
  const effectiveMode = layoutMode || (domains.length <= 4 ? 'grid' : 'focus');
  if (effectiveMode === 'grid') return domains;
  const want = new Set([focusedId, ...(pinnedIds || [])]);
  const out = domains.filter((d) => want.has(d.id));
  return out.length ? out : [domains[0]];
}

/**
 * Pure helper: determine which tabs a DomainCard shows based on its capabilities & host context.
 */
export function availableTabsForDomain(domain, ctx = {}) {
  const tabs = [{ id: 'io', label: 'I/O' }];
  if (domain?.has_visual || (domain?.id === 0 && ctx.hasVisual)) {
    tabs.push({ id: 'visual', label: 'Visual' });
  }
  const hasDomainSrc = !!(ctx.domainSources && ctx.domainSources[domain?.id]);
  if (hasDomainSrc || ctx.hasEditor || (domain?.exported_offers && domain.exported_offers.length > 0) || ctx.onOpenDebug) {
    tabs.push({ id: 'code', label: 'Code' });
  }
  tabs.push({ id: 'authority', label: 'Authority' });
  if (ctx.canTimeTravel) {
    tabs.push({ id: 'timetravel', label: 'Time Travel' });
  }
  tabs.push({ id: 'perf', label: 'Perf' });
  return tabs;
}

/**
 * Pure structured quick-edit mutator over canonical `version: 1` Plan JSON (choice 2a).
 * Returns `{ ok: true, json }` or `{ ok: false, error }`.
 */
export function mutatePlanJson(jsonText, action) {
  let doc;
  try {
    doc = JSON.parse(jsonText);
  } catch (e) {
    return { ok: false, error: `Invalid Plan JSON: ${e.message}` };
  }
  if (!doc || typeof doc !== 'object' || doc.version !== 1 || !Array.isArray(doc.nodes)) {
    return { ok: false, error: 'Document is not a canonical version: 1 Plan' };
  }
  if (!Array.isArray(doc.caps)) doc.caps = [];

  if (action.type === 'revokeGrant') {
    const node = doc.nodes[action.nodeIdx];
    if (!node) return { ok: false, error: `Unknown node index ${action.nodeIdx}` };
    const grants = Array.isArray(node.grants) ? node.grants : [];
    node.grants = grants.filter((g) => g !== action.grant);
  } else if (action.type === 'addGrant') {
    const node = doc.nodes[action.nodeIdx];
    if (!node) return { ok: false, error: `Unknown node index ${action.nodeIdx}` };
    const name = String(action.grant || '').trim();
    if (!name) return { ok: false, error: 'Grant name cannot be empty' };
    if (!doc.caps.includes(name)) doc.caps.push(name);
    if (!Array.isArray(node.grants)) node.grants = [];
    if (!node.grants.includes(name)) node.grants.push(name);
  } else if (action.type === 'setFuelLimit') {
    const node = doc.nodes[action.nodeIdx];
    if (!node) return { ok: false, error: `Unknown node index ${action.nodeIdx}` };
    const fuel = Number(action.fuel);
    if (!Number.isFinite(fuel) || fuel < 0) return { ok: false, error: 'Fuel limit must be a non-negative integer' };
    if (fuel === 0) {
      if (node.budget && typeof node.budget === 'object') {
        delete node.budget.fuel;
        if (!Object.keys(node.budget).length) delete node.budget;
      }
    } else {
      if (!node.budget || typeof node.budget !== 'object') node.budget = {};
      node.budget.fuel = Math.floor(fuel);
    }
  } else if (action.type === 'toggleRegionWritable') {
    const reg = Array.isArray(doc.regions) ? doc.regions[action.regionIdx] : null;
    if (!reg || !Array.isArray(reg.grants)) return { ok: false, error: `Unknown region ${action.regionIdx}` };
    const target = reg.grants.find((g) => g.node === action.nodeIdx && g.name === action.name);
    if (!target) return { ok: false, error: 'Region grant not found' };
    target.writable = !target.writable;
  } else {
    return { ok: false, error: `Unknown plan mutation: ${action.type}` };
  }

  return { ok: true, json: JSON.stringify(doc, null, 2) + '\n' };
}

function renderBudgetBar(label, used, limit, fmt) {
  const row = el('div', 'wb-budget-row');
  const head = el('div', 'wb-budget-head');
  head.appendChild(el('span', 'wb-budget-label', label));
  const unlimited = isUnlimited(limit);
  const valText = unlimited ? `${fmt(used)} / ∞` : `${fmt(used)} / ${fmt(limit)}`;
  head.appendChild(el('span', 'wb-budget-val', valText));
  row.appendChild(head);

  const track = el('div', 'wb-bar-track');
  const pct = unlimited
    ? (used > 0 ? 12 : 0)
    : Math.min(100, Math.max(used > 0 ? 3 : 0, (Number(used) / Math.max(1, Number(limit))) * 100));
  const fill = el('div', `wb-bar-fill${!unlimited && pct >= 90 ? ' high' : ''}`);
  fill.style.width = `${pct.toFixed(1)}%`;
  track.appendChild(fill);
  row.appendChild(track);
  return row;
}

function renderIoTab(domain, report, ctx) {
  const wrap = el('div', 'wb-pane wb-pane-io');
  const st = domainStateMeta(domain.state);

  // Lifecycle / return / trap summary.
  const statusLine = el('div', 'wb-kv-row');
  statusLine.append(
    el('span', 'wb-k', 'Outcome'),
    el('span', `wb-v wb-tone-${st.tone}`, st.label),
  );
  wrap.appendChild(statusLine);

  if (Array.isArray(domain.argv) && domain.argv.length) {
    const argvRow = el('div', 'wb-kv-row');
    argvRow.append(
      el('span', 'wb-k', 'argv'),
      el('code', 'wb-v', domain.argv.join(' ')),
    );
    wrap.appendChild(argvRow);
  }
  if (domain.env_count > 0) {
    const envRow = el('div', 'wb-kv-row');
    envRow.append(
      el('span', 'wb-k', 'env'),
      el('span', 'wb-v', `${domain.env_count} var${domain.env_count === 1 ? '' : 's'}`),
    );
    wrap.appendChild(envRow);
  }

  // Trap backtrace if trapped.
  if (domain.state?.kind === 'trapped') {
    if (domain.state.fault_addr != null) {
      const fa = el('div', 'wb-kv-row');
      fa.append(el('span', 'wb-k', 'Fault addr'), el('code', 'wb-v', `0x${Number(domain.state.fault_addr).toString(16)}`));
      wrap.appendChild(fa);
    }
    if (Array.isArray(domain.state.backtrace) && domain.state.backtrace.length) {
      const bt = el('pre', 'wb-pre wb-pre-err');
      bt.textContent = domain.state.backtrace
        .map((f, i) => `#${i} ${f.func || '<anon>'} (${f.file || '<ir>'}:${f.line}:${f.col})`)
        .join('\n');
      wrap.appendChild(bt);
    }
  }

  // Per-domain attributed stdout / stderr from DomainObserver (#3423).
  const domStdoutBytes = Number(domain.stdout_bytes || 0);
  const domStdout = typeof domain.stdout_preview === 'string' ? domain.stdout_preview : '';
  const domStderrBytes = Number(domain.stderr_bytes || 0);
  const domStderr = typeof domain.stderr_preview === 'string' ? domain.stderr_preview : '';

  if (domStdoutBytes > 0 || domStdout.length > 0) {
    const label = `stdout (${formatBytes(domStdoutBytes || domStdout.length)}${domain.stdout_truncated ? ', truncated' : ''})`;
    wrap.appendChild(el('div', 'wb-subhead', label));
    const pre = el('pre', 'wb-pre wb-dom-stdout');
    pre.textContent = domStdout;
    wrap.appendChild(pre);
  } else if (domain.id === 0 && ctx.rootStdout) {
    // Fallback for host-captured runners (POSIX/bash/nimc/chibicc) that write outside cap_id::STREAM.
    wrap.appendChild(el('div', 'wb-subhead', `stdout (${formatBytes(ctx.rootStdout.length)})`));
    const pre = el('pre', 'wb-pre wb-dom-stdout');
    pre.textContent = ctx.rootStdout.length > 6000
      ? `${ctx.rootStdout.slice(0, 6000)}\n… (${formatBytes(ctx.rootStdout.length)} total)`
      : ctx.rootStdout;
    wrap.appendChild(pre);
  }

  if (domStderrBytes > 0 || domStderr.length > 0) {
    const label = `stderr (${formatBytes(domStderrBytes || domStderr.length)}${domain.stderr_truncated ? ', truncated' : ''})`;
    wrap.appendChild(el('div', 'wb-subhead', label));
    const pre = el('pre', 'wb-pre wb-pre-err wb-dom-stderr');
    pre.textContent = domStderr;
    wrap.appendChild(pre);
  }

  // Connected Pipe tap previews (inbound & outbound).
  const pipes = Array.isArray(report?.pipes) ? report.pipes : [];
  const connected = [];
  for (const p of pipes) {
    const isWriter = (p.writers || []).some((w) => w.domain === domain.id);
    const isReader = (p.readers || []).some((r) => r.domain === domain.id);
    if (isWriter || isReader) {
      connected.push({ pipe: p, dir: isWriter && isReader ? 'rw' : isWriter ? 'out' : 'in' });
    }
  }

  if (connected.length) {
    wrap.appendChild(el('div', 'wb-subhead', 'Connected pipes (tapped)'));
    for (const { pipe, dir } of connected) {
      const box = el('div', 'wb-pipe-tap');
      const dirLabel = dir === 'out' ? '→ out' : dir === 'in' ? '← in' : '↔ rw';
      const wLabel = (pipe.writers || []).map((x) => `#${x.domain}.${x.name}`).join(', ');
      const rLabel = (pipe.readers || []).map((x) => `#${x.domain}.${x.name}`).join(', ');
      const header = el('div', 'wb-pipe-tap-head');
      header.append(
        el('span', 'wb-pipe-dir', dirLabel),
        el('span', 'wb-pipe-route', `${wLabel || '?'} → ${rLabel || '?'}`),
        el('span', 'wb-pipe-bytes', `${formatBytes(pipe.bytes_written || 0)}${pipe.tap_truncated ? ' (truncated)' : ''}`),
      );
      box.appendChild(header);
      const pre = el('pre', 'wb-pre wb-pipe-preview');
      pre.textContent = pipe.tap_preview || '(empty)';
      box.appendChild(pre);
      wrap.appendChild(box);
    }
  }

  return wrap;
}

function formatVisualMeta(ctx) {
  const parts = [];
  if (ctx.canvasDims) parts.push(ctx.canvasDims);
  if (ctx.telemetry?.frames && ctx.telemetry.frames.count > 0) {
    const f = ctx.telemetry.frames;
    parts.push(`${f.fps.toFixed(1)} fps · avg ${formatMs(f.avg_ms)} · p95 ${formatMs(f.p95_ms)}`);
  }
  return parts.join(' · ') || 'live display / WebGPU surface';
}

function renderVisualTab(domain, ctx) {
  const wrap = el('div', 'wb-pane wb-pane-visual');
  const meta = el('div', 'wb-kv-row wb-visual-meta-row');
  meta.append(
    el('span', 'wb-k', 'Surface'),
    el('span', 'wb-v wb-mono wb-visual-meta', formatVisualMeta(ctx)),
  );
  wrap.appendChild(meta);

  // Mount the live <canvas> / WebGPU <canvas> directly inside this domain's Visual tab (#3423).
  const vh = ctx.visualHost;
  if (vh && domain.id === 0) {
    const stage = el('div', 'wb-visual-stage');
    if (vh.canvas) stage.appendChild(vh.canvas);
    if (vh.gpucanvas) stage.appendChild(vh.gpucanvas);
    if (vh.dpad) stage.appendChild(vh.dpad);
    wrap.appendChild(stage);
  } else {
    wrap.appendChild(el('div', 'wb-empty', 'Display / WebGPU capability granted to this domain.'));
  }
  return wrap;
}

function renderCodeTab(domain, ctx) {
  const wrap = el('div', 'wb-pane wb-pane-code');
  const domSrc = ctx.domainSources ? ctx.domainSources[domain.id] : null;
  if (domSrc) {
    const head = el('div', 'wb-subhead-row');
    head.appendChild(el('span', 'wb-subhead', domSrc.title || `Domain #${domain.id} source`));
    if (domSrc.lang) head.appendChild(el('span', 'wb-pill wb-tone-muted', domSrc.lang));
    wrap.appendChild(head);
    if (domSrc.code) {
      const pre = el('pre', 'wb-pre wb-code-view');
      pre.textContent = domSrc.code.length > 16000
        ? `${domSrc.code.slice(0, 16000)}\n… (${formatBytes(domSrc.code.length)} total)`
        : domSrc.code;
      wrap.appendChild(pre);
    }
    if (domSrc.note) {
      wrap.appendChild(el('div', 'wb-empty', domSrc.note));
    }
  }

  const exported = Array.isArray(domain.exported_offers) ? domain.exported_offers : [];
  if (exported.length) {
    wrap.appendChild(el('div', 'wb-subhead', 'Exported interfaces'));
    for (const exp of exported) {
      const row = el('div', 'wb-kv-row');
      row.append(
        el('code', 'wb-k', `${exp.name} (#${exp.export_idx})`),
        el('span', 'wb-v', (exp.ops || []).join(', ') || '(no ops)'),
      );
      wrap.appendChild(row);
    }
  }

  const actions = el('div', 'wb-code-actions');
  if (ctx.hasEditor && typeof ctx.onFocusEditor === 'function') {
    const btn = el('button', 'wb-action', 'Edit source');
    btn.type = 'button';
    btn.addEventListener('click', () => ctx.onFocusEditor());
    actions.appendChild(btn);
  }
  if (typeof ctx.onOpenDebug === 'function') {
    const dbgBtn = el('button', 'wb-action', 'Disassemble / Debug');
    dbgBtn.type = 'button';
    dbgBtn.addEventListener('click', () => ctx.onOpenDebug());
    actions.appendChild(dbgBtn);
  }
  if (actions.childNodes.length) {
    wrap.appendChild(actions);
  } else if (!domSrc && !exported.length) {
    wrap.appendChild(el('div', 'wb-empty', 'Compiled binary module (no inline source attached).'));
  }
  return wrap;
}

function renderAuthorityTab(domain, report, ctx) {
  const wrap = el('div', 'wb-pane wb-pane-authority');
  const planDoc = ctx.planDoc;
  // In Plan v1 runs, domain #0 is the generated root and domain #1..#N correspond to plan.nodes[0..N-1].
  const planNodeIdx =
    planDoc && domain.id >= 1 && domain.id - 1 < (planDoc.nodes || []).length
      ? domain.id - 1
      : null;
  const planNode = planNodeIdx != null ? planDoc.nodes[planNodeIdx] : null;
  const canEditPlan = planNode != null && typeof ctx.onPlanMutate === 'function';

  // Grants table.
  const grants = Array.isArray(domain.grants) ? domain.grants : [];
  const gHead = el('div', 'wb-subhead-row');
  gHead.appendChild(el('span', 'wb-subhead', `Powerbox grants (${grants.length})`));
  if (canEditPlan) {
    const existing = new Set(planNode.grants || []);
    const candidates = (planDoc.caps || []).filter((c) => !existing.has(c));
    const addWrap = el('div', 'wb-quick-add');
    if (candidates.length) {
      const sel = el('select', 'wb-quick-select');
      for (const c of candidates) {
        const opt = el('option', null, c);
        opt.value = c;
        sel.appendChild(opt);
      }
      const addBtn = el('button', 'wb-action wb-quick-btn', '+ Grant');
      addBtn.type = 'button';
      addBtn.title = 'Add this root capability to the node in Plan JSON';
      addBtn.addEventListener('click', () => {
        ctx.onPlanMutate({ type: 'addGrant', nodeIdx: planNodeIdx, grant: sel.value });
      });
      addWrap.append(sel, addBtn);
    }
    const fuelBtn = el('button', 'wb-action wb-quick-btn', 'Fuel cap…');
    fuelBtn.type = 'button';
    fuelBtn.title = 'Edit this node’s per-domain fuel ceiling in Plan JSON (0 = inherit root)';
    fuelBtn.addEventListener('click', () => {
      const cur = planNode.budget?.fuel ?? 0;
      const ans = window.prompt(`Fuel limit for ${domain.name} (0 = inherit root):`, String(cur));
      if (ans == null) return;
      const parsed = Number(ans.trim());
      if (Number.isFinite(parsed) && parsed >= 0) {
        ctx.onPlanMutate({ type: 'setFuelLimit', nodeIdx: planNodeIdx, fuel: parsed });
      }
    });
    addWrap.appendChild(fuelBtn);
    gHead.appendChild(addWrap);
  }
  wrap.appendChild(gHead);

  if (grants.length) {
    const tbl = el('table', 'wb-table');
    const thead = el('thead');
    const hr = el('tr');
    for (const h of canEditPlan ? ['Slot', 'Name', 'Kind', 'Detail', ''] : ['Slot', 'Name', 'Kind', 'Detail']) {
      hr.appendChild(el('th', null, h));
    }
    thead.appendChild(hr);
    tbl.appendChild(thead);

    const tbody = el('tbody');
    for (const g of grants) {
      const tr = el('tr');
      tr.appendChild(el('td', 'wb-mono', `${g.slot}:${g.generation}`));
      tr.appendChild(el('td', 'wb-mono wb-grant-name', g.name || '(anon)'));
      tr.appendChild(el('td', null, g.kind || ''));
      tr.appendChild(el('td', 'wb-muted wb-mono', g.detail || ''));
      if (canEditPlan) {
        const actTd = el('td', 'wb-act-cell');
        if (Array.isArray(planNode.grants) && planNode.grants.includes(g.name)) {
          const revBtn = el('button', 'wb-mini-btn wb-mini-danger', 'Revoke');
          revBtn.type = 'button';
          revBtn.dataset.revokeGrant = g.name;
          revBtn.title = `Remove "${g.name}" from node ${planNodeIdx} in Plan JSON`;
          revBtn.addEventListener('click', () => {
            ctx.onPlanMutate({ type: 'revokeGrant', nodeIdx: planNodeIdx, grant: g.name });
          });
          actTd.appendChild(revBtn);
        } else if (g.kind === 'SharedRegion' && Array.isArray(planDoc.regions)) {
          const rIdx = planDoc.regions.findIndex(
            (r) => Array.isArray(r.grants) && r.grants.some((rg) => rg.node === planNodeIdx && rg.name === g.name),
          );
          if (rIdx >= 0) {
            const togBtn = el('button', 'wb-mini-btn', 'RW↔RO');
            togBtn.type = 'button';
            togBtn.title = 'Toggle writable vs read-only attenuation in Plan JSON';
            togBtn.addEventListener('click', () => {
              ctx.onPlanMutate({ type: 'toggleRegionWritable', regionIdx: rIdx, nodeIdx: planNodeIdx, name: g.name });
            });
            actTd.appendChild(togBtn);
          }
        }
        tr.appendChild(actTd);
      }
      tbody.appendChild(tr);
    }
    tbl.appendChild(tbody);
    wrap.appendChild(tbl);
  } else {
    wrap.appendChild(el('div', 'wb-empty', 'No capabilities granted (compute-only).'));
  }

  // Offers involving this domain.
  const offers = (report?.offers || []).filter(
    (o) => o.provider_domain === domain.id || o.consumer_domain === domain.id,
  );
  if (offers.length) {
    wrap.appendChild(el('div', 'wb-subhead', 'Offer edges'));
    for (const o of offers) {
      const role = o.provider_domain === domain.id ? 'provides' : 'consumes';
      const row = el('div', 'wb-kv-row');
      row.append(
        el('span', 'wb-k', `${role} "${o.grant_name || 'offer'}"`),
        el('span', 'wb-v', `#${o.provider_domain} → #${o.consumer_domain} · ${formatCount(o.calls || 0)} calls${o.revoked ? ' (revoked)' : ''}`),
      );
      wrap.appendChild(row);
    }
  }

  // BudgetTree ceilings & usage.
  if (domain.budget) {
    wrap.appendChild(el('div', 'wb-subhead', `Budget node #${domain.budget.id}`));
    const bWrap = el('div', 'wb-budgets');
    const used = domain.budget.used || {};
    const lim = domain.budget.limits || {};
    bWrap.appendChild(renderBudgetBar('Fuel', domain.fuel_burned || used.fuel || 0, lim.fuel, formatCount));
    bWrap.appendChild(renderBudgetBar('Memory', used.mem || domain.window_mapped || 0, lim.mem, formatBytes));
    bWrap.appendChild(renderBudgetBar('Tasks', used.tasks || 0, lim.tasks, formatCount));
    wrap.appendChild(bWrap);
  }

  return wrap;
}

function renderTimeTravelTab(domain, ctx) {
  const wrap = el('div', 'wb-pane wb-pane-tt');
  const dap = ctx.dapTimeTravel;

  if (dap && dap.active) {
    const head = el('div', 'wb-kv-row');
    head.append(
      el('span', 'wb-k', 'DAP timeline'),
      el('span', 'wb-v wb-mono wb-tt-turn', `turn ${dap.turn} / ${dap.maxTurn}`),
    );
    wrap.appendChild(head);

    const scrub = el('div', 'wb-tt-scrub');
    const backBtn = el('button', 'wb-mini-btn wb-tt-back', '◀ Back');
    backBtn.type = 'button';
    backBtn.title = 'Step one op backward (updates Domain Tree, I/O, Authority & Perf)';
    backBtn.disabled = dap.turn <= 0;
    backBtn.addEventListener('click', () => dap.onStepBack?.());

    const range = el('input', 'wb-tt-range');
    range.type = 'range';
    range.min = '0';
    range.max = String(Math.max(dap.maxTurn, dap.turn, 0));
    range.value = String(dap.turn);
    range.title = 'Seek deterministic DAP turn across the domain tree';
    range.disabled = Math.max(dap.maxTurn, dap.turn) === 0;
    range.addEventListener('change', () => dap.onSeek?.(Number(range.value)));

    const stepBtn = el('button', 'wb-mini-btn wb-tt-fwd', '▶ Step');
    stepBtn.type = 'button';
    stepBtn.title = 'Step one op forward';
    stepBtn.addEventListener('click', () => dap.onStepIn?.());

    scrub.append(backBtn, range, stepBtn);
    wrap.appendChild(scrub);

    const actions = el('div', 'wb-tt-actions');
    const revBtn = el('button', 'wb-action', '◀◀ Reverse');
    revBtn.type = 'button';
    revBtn.addEventListener('click', () => dap.onReverseContinue?.());
    const contBtn = el('button', 'wb-action', '▶ Continue');
    contBtn.type = 'button';
    contBtn.addEventListener('click', () => dap.onContinue?.());
    actions.append(revBtn, contBtn);
    if (typeof dap.onResumeFast === 'function') {
      const fastBtn = el('button', 'wb-action', '⚡ Resume fast');
      fastBtn.type = 'button';
      fastBtn.addEventListener('click', () => dap.onResumeFast());
      actions.appendChild(fastBtn);
    }
    wrap.appendChild(actions);
    return wrap;
  }

  const note = el(
    'div',
    'wb-tt-desc',
    'Time-travel debugging, frame scrubbing, and deterministic v61 snapshot freeze/thaw for this domain.',
  );
  wrap.appendChild(note);

  if (ctx.scrubInfo) {
    const row = el('div', 'wb-kv-row');
    row.append(
      el('span', 'wb-k', 'Timeline'),
      el('span', 'wb-v wb-mono', ctx.scrubInfo),
    );
    wrap.appendChild(row);
  }

  const actions = el('div', 'wb-tt-actions');
  if (typeof ctx.onOpenDebug === 'function') {
    const btn = el('button', 'wb-action', 'Launch / Focus Debugger');
    btn.type = 'button';
    btn.addEventListener('click', () => ctx.onOpenDebug());
    actions.appendChild(btn);
  }
  if (typeof ctx.onFocusScrub === 'function') {
    const btn = el('button', 'wb-action', 'Jump to Scrub Bar');
    btn.type = 'button';
    btn.addEventListener('click', () => ctx.onFocusScrub());
    actions.appendChild(btn);
  }
  if (typeof ctx.onSaveSnap === 'function') {
    const btn = el('button', 'wb-action', 'Freeze snapshot');
    btn.type = 'button';
    btn.addEventListener('click', () => ctx.onSaveSnap());
    actions.appendChild(btn);
  }
  if (typeof ctx.onExportSnap === 'function') {
    const btn = el('button', 'wb-action', 'Export v61 file');
    btn.type = 'button';
    btn.addEventListener('click', () => ctx.onExportSnap());
    actions.appendChild(btn);
  }
  if (typeof ctx.onImportSnap === 'function') {
    const btn = el('button', 'wb-action', 'Import v61 file');
    btn.type = 'button';
    btn.addEventListener('click', () => ctx.onImportSnap());
    actions.appendChild(btn);
  }
  wrap.appendChild(actions);
  return wrap;
}

function renderPerfTab(domain, telemetry, delta) {
  const wrap = el('div', 'wb-pane wb-pane-perf');

  // Stacked stage bar (regular across every demo).
  if (telemetry && telemetry.stages) {
    const total = Number(telemetry.total_ms || 0);
    const barHead = el('div', 'wb-perf-head');
    barHead.appendChild(el('span', 'wb-subhead', `Stage breakdown (${formatMs(total)} total)`));
    if (telemetry.executor || telemetry.backend) {
      barHead.appendChild(
        el('span', 'wb-perf-tag', [telemetry.executor, telemetry.backend].filter(Boolean).join(' · ')),
      );
    }
    wrap.appendChild(barHead);

    const bar = el('div', 'wb-stage-bar');
    const legend = el('div', 'wb-stage-legend');
    let anyStage = false;
    for (const k of TELEMETRY_STAGES) {
      const ms = Number(telemetry.stages[k] || 0);
      if (ms <= 0) continue;
      anyStage = true;
      const pct = total > 0 ? Math.max(2, (ms / total) * 100) : 0;
      const seg = el('div', 'wb-stage-seg');
      seg.style.width = `${pct.toFixed(1)}%`;
      seg.style.background = STAGE_COLORS[k];
      seg.title = `${STAGE_LABELS[k]}: ${formatMs(ms)}`;
      bar.appendChild(seg);

      const item = el('span', 'wb-legend-item');
      const sw = el('span', 'wb-legend-swatch');
      sw.style.background = STAGE_COLORS[k];
      item.append(sw, `${STAGE_LABELS[k]} ${formatMs(ms)}`);
      legend.appendChild(item);
    }
    if (anyStage) {
      wrap.append(bar, legend);
    }
  }

  // Automatic vs-previous run delta & Interpreter → wasm-JIT speedup highlight (#3425).
  if (delta) {
    if (delta.speedup && delta.speedup >= 1.15 && delta.prev_backend && delta.curr_backend && delta.prev_backend !== delta.curr_backend) {
      const badge = el('div', 'wb-speedup-banner');
      badge.textContent = `⚡ ${delta.speedup.toFixed(1)}× faster (${delta.prev_backend} → ${delta.curr_backend})`;
      wrap.appendChild(badge);
    }
    const dRow = el('div', 'wb-delta-row');
    const sign = delta.total_ms_delta > 0 ? '+' : '';
    const ratio = delta.total_ms_ratio != null ? ` (${delta.total_ms_ratio.toFixed(2)}×)` : '';
    const tone = delta.total_ms_delta < -0.5 ? 'good' : delta.total_ms_delta > 0.5 ? 'bad' : 'muted';
    dRow.append(
      el('span', 'wb-k', 'vs previous run'),
      el('span', `wb-v wb-tone-${tone}`, `${sign}${formatMs(delta.total_ms_delta)}${ratio}`),
    );
    wrap.appendChild(dRow);
  }

  // Regular per-domain counter grid.
  const grid = el('div', 'wb-stat-grid');
  const stats = [
    ['Fuel burned', formatCount(domain.fuel_burned || 0)],
    ['Window mapped', formatBytes(domain.window_mapped || 0)],
    ['Cap calls', formatCount(domain.cap_calls || 0)],
    ['Tier-ups', formatCount(domain.tierups || 0)],
    ['Bounces', formatCount(domain.bounces || 0)],
    ['vCPUs', formatCount(domain.vcpus_spawned || 1)],
    ['Fibers', formatCount(domain.fibers_created || 0)],
  ];
  if (telemetry?.frames) {
    stats.push(['Frame rate', `${telemetry.frames.fps.toFixed(0)} fps`]);
    stats.push(['Frame p95', formatMs(telemetry.frames.p95_ms)]);
  }
  for (const [label, val] of stats) {
    const cell = el('div', 'wb-stat');
    cell.append(el('div', 'wb-stat-label', label), el('div', 'wb-stat-val', val));
    grid.appendChild(cell);
  }
  wrap.appendChild(grid);

  return wrap;
}

/**
 * Render one tabbed DomainCard element for `domain`.
 */
export function renderDomainCard(domain, report, opts = {}) {
  const ctx = opts.ctx || {};
  const tabs = availableTabsForDomain(domain, ctx);
  const activeTab = tabs.some((t) => t.id === opts.activeTab) ? opts.activeTab : tabs[0].id;
  const st = domainStateMeta(domain.state);

  const card = el('article', `wb-card${opts.isFocused ? ' focused' : ''}`);
  card.dataset.domainCard = String(domain.id);

  // Header.
  const head = el('div', 'wb-card-head');
  const titleWrap = el('div', 'wb-card-title-wrap');
  titleWrap.append(
    el('span', `wb-dot wb-dot-${st.tone}`),
    el('strong', 'wb-card-title', domain.name || `domain-${domain.id}`),
    el('span', 'wb-card-id', `#${domain.id}`),
  );
  if (domain.parent_id != null) {
    titleWrap.appendChild(el('span', 'wb-card-parent', `child of #${domain.parent_id}`));
  }
  head.appendChild(titleWrap);

  const right = el('div', 'wb-card-right');
  right.appendChild(el('span', `wb-pill wb-tone-${st.tone}`, st.label));
  if ((report?.domains?.length || 0) > 1 && typeof opts.onTogglePin === 'function') {
    const pin = el('button', `wb-pin${opts.isPinned ? ' on' : ''}`, opts.isPinned ? 'pinned' : 'pin');
    pin.type = 'button';
    pin.addEventListener('click', () => opts.onTogglePin(domain.id));
    right.appendChild(pin);
  }
  head.appendChild(right);
  card.appendChild(head);

  // Tab strip.
  const tabBar = el('div', 'wb-tabs');
  tabBar.setAttribute('role', 'tablist');
  for (const t of tabs) {
    const btn = el('button', `wb-tab${t.id === activeTab ? ' active' : ''}`, t.label);
    btn.type = 'button';
    btn.dataset.tab = t.id;
    btn.setAttribute('role', 'tab');
    btn.setAttribute('aria-selected', t.id === activeTab ? 'true' : 'false');
    btn.addEventListener('click', () => opts.onSelectTab?.(domain.id, t.id));
    tabBar.appendChild(btn);
  }
  card.appendChild(tabBar);

  // Active pane body.
  const body = el('div', 'wb-card-body');
  if (activeTab === 'io') body.appendChild(renderIoTab(domain, report, ctx));
  else if (activeTab === 'visual') body.appendChild(renderVisualTab(domain, ctx));
  else if (activeTab === 'code') body.appendChild(renderCodeTab(domain, ctx));
  else if (activeTab === 'authority') body.appendChild(renderAuthorityTab(domain, report, ctx));
  else if (activeTab === 'timetravel') body.appendChild(renderTimeTravelTab(domain, ctx));
  else if (activeTab === 'perf') body.appendChild(renderPerfTab(domain, ctx.telemetry, ctx.delta));
  card.appendChild(body);

  // For interactive sessions, dock the live scrub bar + save-state controls right beneath Domain #0's
  // pane so users can scrub the timeline while watching the Visual canvas / Authority / Perf (#3423).
  const dock = ctx.sessionDock;
  if (domain.id === 0 && dock && (dock.scrubWrap || dock.saveWrap)) {
    const dockEl = el('div', 'wb-session-dock');
    if (dock.scrubWrap) dockEl.appendChild(dock.scrubWrap);
    if (dock.saveWrap) dockEl.appendChild(dock.saveWrap);
    card.appendChild(dockEl);
  }

  return card;
}

/**
 * Stateful Workbench controller mounted inside a demo section's `.workbench` container.
 * Renders the Domain Tree strip + auto-expanded (1–4) or focused+pinned (5+) DomainCards.
 */
export function createWorkbenchController(mountEl) {
  let state = {
    report: null,
    telemetry: null,
    delta: null,
    ctx: {},
    focusedId: 0,
    pinnedIds: new Set(),
    layoutMode: null, // null = auto (1–4 grid, 5+ focus)
    activeTabs: new Map(), // domainId -> tabId
  };
  let lastRenderSig = null;

  const treeEl = el('div', 'wb-tree');
  const cardsEl = el('div', 'wb-cards');
  mountEl.append(treeEl, cardsEl);

  function setMountedClass(mounted) {
    const demo = mountEl.closest('.demo');
    if (!demo) return;
    demo.classList.toggle('wb-mounted', !!mounted);
    if (mounted && !demo.dataset.wbLegacyAutoCollapsed) {
      demo.dataset.wbLegacyAutoCollapsed = '1';
      const det = demo.querySelector('.legacy-out');
      if (det) det.open = false;
    }
  }

  // Park any live DOM nodes (canvas, gpucanvas, dpad, scrub/save controls) back to their fallback
  // parent before tearing down cardsEl so they are never orphaned from the document (#3423).
  function parkLiveNodes() {
    const vh = state.ctx?.visualHost;
    if (vh?.fallbackParent) {
      if (vh.canvas && vh.canvas.parentNode !== vh.fallbackParent) vh.fallbackParent.appendChild(vh.canvas);
      if (vh.gpucanvas && vh.gpucanvas.parentNode !== vh.fallbackParent) vh.fallbackParent.appendChild(vh.gpucanvas);
      if (vh.dpad && vh.dpad.parentNode !== vh.fallbackParent) vh.fallbackParent.appendChild(vh.dpad);
    }
    const dock = state.ctx?.sessionDock;
    if (dock?.fallbackParent) {
      if (dock.scrubWrap && dock.scrubWrap.parentNode !== dock.fallbackParent) {
        dock.fallbackParent.insertBefore(dock.scrubWrap, mountEl);
      }
      if (dock.saveWrap && dock.saveWrap.parentNode !== dock.fallbackParent) {
        dock.fallbackParent.insertBefore(dock.saveWrap, mountEl);
      }
    }
  }

  function defaultTabFor(d, domains, ctx) {
    if (d.has_visual || (d.id === 0 && ctx.hasVisual)) return 'visual';
    if (d.state?.kind === 'ready') {
      if (domains.length > 1 && d.id > 0) return 'authority';
      if (ctx.domainSources && ctx.domainSources[d.id]) return 'code';
      return 'io';
    }
    if (domains.length > 1 || (d.stdout_bytes || 0) > 0 || (d.id === 0 && ctx.rootStdout)) return 'io';
    return 'perf';
  }

  function render({ force = false } = {}) {
    const { report, telemetry, delta, ctx } = state;
    if (!report || !Array.isArray(report.domains) || !report.domains.length) {
      // Fallback: if we have telemetry without a DomainTreeReport (e.g. a refused compile or legacy worker),
      // still render a synthetic root card with the regular Visual/I/O/Perf tabs!
      if (!telemetry) {
        parkLiveNodes();
        mountEl.hidden = true;
        setMountedClass(false);
        lastRenderSig = null;
        return;
      }
      const synthetic = {
        id: 0,
        parent_id: null,
        name: telemetry.demoId || 'root',
        state: { kind: 'returned', values: [] },
        argv: [],
        env_count: 0,
        grants: [],
        exported_offers: [],
        budget: null,
        window_mapped: 0,
        window_reserved: 0,
        fuel_burned: 0,
        vcpus_spawned: 1,
        fibers_created: 0,
        cap_calls: 0,
        tierups: 0,
        bounces: 0,
        has_visual: !!ctx.hasVisual,
        stdout_bytes: 0,
        stdout_preview: '',
        stdout_truncated: false,
        stderr_bytes: 0,
        stderr_preview: '',
        stderr_truncated: false,
      };
      const tab = state.activeTabs.get(0) || defaultTabFor(synthetic, [synthetic], ctx);
      const sig = `syn:0:${tab}:${ctx.dapTimeTravel?.active ? 1 : 0}`;
      // On 1 Hz interactive visual refreshes where nothing structural changed, patch visual meta
      // in place so pointer capture on <canvas> and range drags on .scrub-range never drop (#3423).
      if (!force && sig === lastRenderSig && tab === 'visual') {
        const metaEl = cardsEl.querySelector('.wb-visual-meta');
        if (metaEl) metaEl.textContent = formatVisualMeta({ ...ctx, telemetry });
        return;
      }
      parkLiveNodes();
      mountEl.hidden = false;
      setMountedClass(true);
      treeEl.textContent = '';
      cardsEl.textContent = '';
      cardsEl.dataset.cols = '1';
      const synReport = { version: 1, domains: [synthetic], pipes: [], regions: [], offers: [] };
      cardsEl.appendChild(
        renderDomainCard(synthetic, synReport, {
          activeTab: tab,
          isFocused: true,
          isPinned: false,
          ctx: { ...ctx, telemetry, delta },
          onSelectTab: (id, tabId) => {
            state.activeTabs.set(id, tabId);
            render({ force: true });
          },
        }),
      );
      lastRenderSig = sig;
      return;
    }

    const domains = report.domains;
    if (!domains.some((d) => d.id === state.focusedId)) {
      state.focusedId = domains[0].id;
    }
    const effectiveMode = state.layoutMode || (domains.length <= 4 ? 'grid' : 'focus');
    const visible = visibleDomainsForLayout(domains, state.focusedId, state.pinnedIds, effectiveMode);
    const rootVisTab = visible.length === 1 && visible[0].id === 0
      && (state.activeTabs.get(0) || defaultTabFor(visible[0], domains, ctx)) === 'visual';
    const sig = `rep:${visible.map((d) => `${d.id}:${d.state?.kind || ''}:${state.activeTabs.get(d.id) || defaultTabFor(d, domains, ctx)}`).join(',')}:${effectiveMode}:${ctx.dapTimeTravel?.active ? 1 : 0}`;
    if (!force && sig === lastRenderSig && rootVisTab) {
      const metaEl = cardsEl.querySelector('.wb-visual-meta');
      if (metaEl) metaEl.textContent = formatVisualMeta({ ...ctx, telemetry });
      return;
    }

    parkLiveNodes();
    mountEl.hidden = false;
    setMountedClass(true);

    renderDomainTree(treeEl, report, {
      focusedId: state.focusedId,
      pinnedIds: state.pinnedIds,
      layoutMode: effectiveMode,
      onFocus: (id) => {
        state.focusedId = id;
        render({ force: true });
      },
      onTogglePin: (id) => {
        if (state.pinnedIds.has(id)) state.pinnedIds.delete(id);
        else state.pinnedIds.add(id);
        render({ force: true });
      },
      onLayoutMode: (m) => {
        state.layoutMode = m;
        render({ force: true });
      },
    });

    cardsEl.textContent = '';
    cardsEl.dataset.cols = String(Math.min(visible.length, 3));
    for (const d of visible) {
      const defaultTab = defaultTabFor(d, domains, ctx);
      const activeTab = state.activeTabs.get(d.id) || defaultTab;
      cardsEl.appendChild(
        renderDomainCard(d, report, {
          activeTab,
          isFocused: d.id === state.focusedId,
          isPinned: state.pinnedIds.has(d.id),
          ctx: { ...ctx, telemetry, delta },
          onSelectTab: (id, tabId) => {
            state.activeTabs.set(id, tabId);
            render({ force: true });
          },
          onTogglePin: (id) => {
            if (state.pinnedIds.has(id)) state.pinnedIds.delete(id);
            else state.pinnedIds.add(id);
            render({ force: true });
          },
        }),
      );
    }
    lastRenderSig = sig;
  }

  return {
    update({ report, telemetry, delta, ctx = {} }) {
      state.report = report || null;
      state.telemetry = telemetry || null;
      state.delta = delta || null;
      state.ctx = ctx;
      render();
    },
    focusDomain(id) {
      state.focusedId = id;
      render({ force: true });
    },
    selectTab(domainId, tabId) {
      state.activeTabs.set(domainId, tabId);
      render({ force: true });
    },
    getState() {
      return state;
    },
    clear() {
      parkLiveNodes();
      state.report = null;
      state.telemetry = null;
      state.delta = null;
      mountEl.hidden = true;
      setMountedClass(false);
      treeEl.textContent = '';
      cardsEl.textContent = '';
      lastRenderSig = null;
    },
  };
}
