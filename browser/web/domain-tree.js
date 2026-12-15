// Auto-laid-out Domain Tree strip for the Temen Playground Workbench (#3408).
//
// Zero external dependencies. Renders a hierarchical domain containment tree plus
// color-coded Pipe, SharedRegion (RW/RO), and Offer edges with byte/call badges
// directly from the runtime's canonical `version: 1` `DomainTreeReport`.

import { formatBytes, formatCount } from './telemetry.js';

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text != null) n.textContent = text;
  return n;
}

function svgEl(tag, attrs = {}) {
  const n = document.createElementNS('http://www.w3.org/2000/svg', tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v != null) n.setAttribute(k, String(v));
  }
  return n;
}

export function domainStateMeta(state) {
  if (!state || typeof state !== 'object') {
    return { kind: 'running', label: 'running', tone: 'muted' };
  }
  switch (state.kind) {
    case 'running':
      return { kind: 'running', label: 'running', tone: 'accent' };
    case 'paused':
      return { kind: 'paused', label: 'paused', tone: 'warn' };
    case 'returned': {
      const vals = Array.isArray(state.values) && state.values.length
        ? ` ${state.values.join(', ')}`
        : '';
      return { kind: 'returned', label: `returned${vals}`, tone: 'good' };
    }
    case 'exited':
      return {
        kind: 'exited',
        label: `exit ${state.code ?? 0}`,
        tone: (state.code ?? 0) === 0 ? 'good' : 'bad',
      };
    case 'trapped':
      return {
        kind: 'trapped',
        label: `trap ${state.trap || state.code || ''}`.trim(),
        tone: 'bad',
      };
    default:
      return { kind: String(state.kind), label: String(state.kind), tone: 'muted' };
  }
}

/**
 * Compute deterministic tree levels (depth 0 = root(s), depth 1 = children, ...).
 * Pure function exported for Node unit testing.
 */
export function layoutDomainTree(report) {
  const domains = Array.isArray(report?.domains) ? report.domains : [];
  const byId = new Map(domains.map((d) => [d.id, d]));
  const children = new Map();
  const roots = [];
  for (const d of domains) {
    if (d.parent_id == null || !byId.has(d.parent_id) || d.parent_id === d.id) {
      roots.push(d);
    } else {
      let list = children.get(d.parent_id);
      if (!list) {
        list = [];
        children.set(d.parent_id, list);
      }
      list.push(d);
    }
  }
  const levels = [];
  const visited = new Set();
  function walk(node, depth) {
    if (visited.has(node.id)) return;
    visited.add(node.id);
    if (!levels[depth]) levels[depth] = [];
    levels[depth].push(node);
    const kids = children.get(node.id) || [];
    for (const k of kids) walk(k, depth + 1);
  }
  for (const r of roots) walk(r, 0);
  // Catch any disconnected or cyclic nodes safely.
  for (const d of domains) {
    if (!visited.has(d.id)) walk(d, 0);
  }
  return { levels, byId, children };
}

/**
 * Render the interactive Domain Tree strip into `container`.
 *
 * @param {HTMLElement} container
 * @param {object} report - `DomainTreeReport` (`version: 1`)
 * @param {object} opts
 * @param {number} opts.focusedId
 * @param {Set<number>} opts.pinnedIds
 * @param {'grid'|'focus'} opts.layoutMode
 * @param {(id: number) => void} opts.onFocus
 * @param {(id: number) => void} opts.onTogglePin
 * @param {(mode: 'grid'|'focus') => void} [opts.onLayoutMode]
 */
export function renderDomainTree(container, report, opts = {}) {
  container.textContent = '';
  const domains = Array.isArray(report?.domains) ? report.domains : [];
  if (!domains.length) return;

  const pipes = Array.isArray(report.pipes) ? report.pipes : [];
  const regions = Array.isArray(report.regions) ? report.regions : [];
  const offers = Array.isArray(report.offers) ? report.offers : [];

  const focusedId = opts.focusedId ?? domains[0].id;
  const pinnedIds = opts.pinnedIds || new Set();
  const layoutMode = opts.layoutMode || (domains.length <= 4 ? 'grid' : 'focus');

  // Header strip with counts + grid/focus switch (choice 1b).
  const head = el('div', 'wb-tree-head');
  const summaryParts = [`${domains.length} domain${domains.length === 1 ? '' : 's'}`];
  if (pipes.length) summaryParts.push(`${pipes.length} pipe${pipes.length === 1 ? '' : 's'}`);
  if (regions.length) summaryParts.push(`${regions.length} region${regions.length === 1 ? '' : 's'}`);
  if (offers.length) summaryParts.push(`${offers.length} offer${offers.length === 1 ? '' : 's'}`);
  head.appendChild(el('span', 'wb-tree-summary', summaryParts.join(' · ')));

  if (domains.length > 1 && typeof opts.onLayoutMode === 'function') {
    const modeWrap = el('div', 'wb-tree-modes');
    const gridBtn = el('button', `wb-chip${layoutMode === 'grid' ? ' on' : ''}`, 'Side-by-side');
    gridBtn.type = 'button';
    gridBtn.title = 'Show domains side-by-side in a grid';
    gridBtn.addEventListener('click', () => opts.onLayoutMode('grid'));
    const focusBtn = el('button', `wb-chip${layoutMode === 'focus' ? ' on' : ''}`, 'Focused + Pinned');
    focusBtn.type = 'button';
    focusBtn.title = 'Show focused domain plus pinned domains for comparison';
    focusBtn.addEventListener('click', () => opts.onLayoutMode('focus'));
    modeWrap.append(gridBtn, focusBtn);
    head.appendChild(modeWrap);
  }
  container.appendChild(head);

  // Hierarchical canvas: SVG overlay behind HTML domain rows.
  const stage = el('div', 'wb-tree-stage');
  const svg = svgEl('svg', { class: 'wb-tree-svg', 'aria-hidden': 'true' });
  stage.appendChild(svg);

  const { levels } = layoutDomainTree(report);
  const nodeEls = new Map();

  for (let depth = 0; depth < levels.length; depth++) {
    const row = el('div', 'wb-tree-row');
    row.dataset.depth = String(depth);
    for (const d of levels[depth]) {
      const st = domainStateMeta(d.state);
      const isFocused = d.id === focusedId;
      const isPinned = pinnedIds.has(d.id);
      const pill = el(
        'div',
        `wb-node wb-tone-${st.tone}${isFocused ? ' focused' : ''}${isPinned ? ' pinned' : ''}`,
      );
      pill.dataset.domainId = String(d.id);
      pill.tabIndex = 0;
      pill.setAttribute('role', 'button');
      pill.setAttribute('aria-pressed', isFocused ? 'true' : 'false');

      const topLine = el('div', 'wb-node-top');
      topLine.appendChild(el('span', `wb-dot wb-dot-${st.tone}`));
      topLine.appendChild(el('span', 'wb-node-name', d.name || `domain-${d.id}`));
      topLine.appendChild(el('span', 'wb-node-id', `#${d.id}`));
      if (d.has_visual) {
        const vis = el('span', 'wb-node-badge', 'visual');
        vis.title = 'Domain holds display or WebGPU authority';
        topLine.appendChild(vis);
      }
      if (domains.length > 1) {
        const pin = el('button', `wb-pin${isPinned ? ' on' : ''}`, isPinned ? 'pinned' : 'pin');
        pin.type = 'button';
        pin.title = isPinned ? 'Unpin from comparison' : 'Pin domain side-by-side';
        pin.addEventListener('click', (ev) => {
          ev.stopPropagation();
          opts.onTogglePin?.(d.id);
        });
        topLine.appendChild(pin);
      }
      pill.appendChild(topLine);

      const meta = el('div', 'wb-node-meta');
      meta.appendChild(el('span', null, st.label));
      meta.appendChild(el('span', null, `${(d.grants || []).length} grant${(d.grants || []).length === 1 ? '' : 's'}`));
      if (d.fuel_burned > 0) {
        meta.appendChild(el('span', null, `${formatCount(d.fuel_burned)} fuel`));
      }
      pill.appendChild(meta);

      pill.addEventListener('click', (ev) => {
        if (ev.shiftKey) opts.onTogglePin?.(d.id);
        else opts.onFocus?.(d.id);
      });
      pill.addEventListener('keydown', (ev) => {
        if (ev.key === 'Enter' || ev.key === ' ') {
          ev.preventDefault();
          opts.onFocus?.(d.id);
        }
      });

      row.appendChild(pill);
      nodeEls.set(d.id, pill);
    }
    stage.appendChild(row);
  }
  container.appendChild(stage);

  // Edge badge bar (always readable even in narrow viewports, with click-to-focus source/target).
  const edgesBar = el('div', 'wb-edge-bar');
  for (const p of pipes) {
    const w = (p.writers || []).map((x) => `#${x.domain}.${x.name}`).join(', ') || '?';
    const r = (p.readers || []).map((x) => `#${x.domain}.${x.name}`).join(', ') || '?';
    const chip = el('button', 'wb-edge wb-edge-pipe', `Pipe ${w} → ${r} · ${formatBytes(p.bytes_written || 0)}`);
    chip.type = 'button';
    chip.title = p.tap_preview ? `Preview: ${p.tap_preview.slice(0, 120)}` : 'Inter-domain Pipe';
    chip.addEventListener('click', () => {
      const target = p.readers?.[0]?.domain ?? p.writers?.[0]?.domain;
      if (target != null) opts.onFocus?.(target);
    });
    edgesBar.appendChild(chip);
  }
  for (const rg of regions) {
    const eps = (rg.endpoints || [])
      .map((e) => `#${e.domain}.${e.name}(${e.writable ? 'RW' : 'RO'})`)
      .join(' ↔ ');
    const chip = el('button', 'wb-edge wb-edge-region', `Region #${rg.id} ${formatBytes(rg.size_bytes || 0)} · ${eps}`);
    chip.type = 'button';
    chip.addEventListener('click', () => {
      const target = rg.endpoints?.[0]?.domain;
      if (target != null) opts.onFocus?.(target);
    });
    edgesBar.appendChild(chip);
  }
  for (const o of offers) {
    const rev = o.revoked ? ' · revoked' : '';
    const chip = el(
      'button',
      `wb-edge wb-edge-offer${o.revoked ? ' revoked' : ''}`,
      `Offer #${o.provider_domain} → #${o.consumer_domain}.${o.grant_name || 'offer'} · ${formatCount(o.calls || 0)} call${o.calls === 1 ? '' : 's'}${rev}`,
    );
    chip.type = 'button';
    chip.addEventListener('click', () => opts.onFocus?.(o.provider_domain));
    edgesBar.appendChild(chip);
  }
  if (edgesBar.childNodes.length) {
    container.appendChild(edgesBar);
  }

  // Draw SVG connector curves once laid out in the DOM.
  const drawLines = () => {
    const rect = stage.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    svg.setAttribute('viewBox', `0 0 ${rect.width} ${rect.height}`);
    svg.setAttribute('width', String(rect.width));
    svg.setAttribute('height', String(rect.height));
    svg.textContent = '';

    const boxOf = (id) => {
      const n = nodeEls.get(id);
      if (!n) return null;
      const r = n.getBoundingClientRect();
      return {
        x: r.left - rect.left + r.width / 2,
        top: r.top - rect.top,
        bottom: r.bottom - rect.top,
        left: r.left - rect.left,
        right: r.right - rect.left,
        cy: r.top - rect.top + r.height / 2,
      };
    };

    // Parent → child containment curves.
    for (const d of domains) {
      if (d.parent_id == null) continue;
      const a = boxOf(d.parent_id);
      const b = boxOf(d.id);
      if (!a || !b) continue;
      const midY = (a.bottom + b.top) / 2;
      svg.appendChild(svgEl('path', {
        d: `M ${a.x} ${a.bottom} C ${a.x} ${midY}, ${b.x} ${midY}, ${b.x} ${b.top}`,
        class: 'wb-line wb-line-parent',
      }));
    }

    // Inter-domain Pipe curves.
    for (const p of pipes) {
      for (const w of p.writers || []) {
        for (const r of p.readers || []) {
          if (w.domain === r.domain) continue;
          const a = boxOf(w.domain);
          const b = boxOf(r.domain);
          if (!a || !b) continue;
          const fromX = a.x <= b.x ? a.right : a.left;
          const toX = a.x <= b.x ? b.left : b.right;
          const ctrlX = (fromX + toX) / 2;
          const lift = Math.abs(a.cy - b.cy) < 12 ? -14 : 0;
          svg.appendChild(svgEl('path', {
            d: `M ${fromX} ${a.cy} Q ${ctrlX} ${(a.cy + b.cy) / 2 + lift} ${toX} ${b.cy}`,
            class: 'wb-line wb-line-pipe',
          }));
        }
      }
    }

    // Inter-domain Offer curves.
    for (const o of offers) {
      if (o.provider_domain === o.consumer_domain) continue;
      const a = boxOf(o.consumer_domain);
      const b = boxOf(o.provider_domain);
      if (!a || !b) continue;
      const ctrlX = (a.x + b.x) / 2;
      svg.appendChild(svgEl('path', {
        d: `M ${a.x} ${a.cy} Q ${ctrlX} ${(a.cy + b.cy) / 2 + 16} ${b.x} ${b.cy}`,
        class: 'wb-line wb-line-offer',
      }));
    }
  };

  if (typeof requestAnimationFrame === 'function') {
    requestAnimationFrame(drawLines);
  }
}
