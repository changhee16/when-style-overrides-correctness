/* =====================================================================
 * components.js — OPTIONAL interactive components (no dependencies).
 *
 * This file is generic and normally never edited per paper. All paper
 * content (numbers, labels) lives in static/js/project-data.js, which
 * defines window.PROJECT_DATA. Every component is opt-in through a data
 * attribute in index.html; if the element or its config is missing,
 * nothing happens.
 *
 *   <div data-selector="NAME">        segmented control   PROJECT_DATA.selectors.NAME
 *   <div data-chart="ID">             bar / line / scatter PROJECT_DATA.charts.ID
 *   <table data-table="ID">           booktabs table      PROJECT_DATA.tables.ID
 *   <div data-compare="ID">           scored A/B teaser   PROJECT_DATA.comparisons.ID
 *   <div data-tabs>                   tabs (pure HTML, no data needed)
 *
 * See README.md → "Interactive components" for the config formats.
 * ===================================================================== */
(function () {
  'use strict';

  const DATA = window.PROJECT_DATA || {};
  const NS = 'http://www.w3.org/2000/svg';
  const MINUS = '−';
  const $$ = (s, r) => Array.from((r || document).querySelectorAll(s));
  const warn = (msg) => console.warn('[components] ' + msg);

  /* ------------------------------------------------------------------ *
   * Small helpers
   * ------------------------------------------------------------------ */
  function svg(tag, attrs, parent) {
    const n = document.createElementNS(NS, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => {
      if (v == null) return;
      if (k === 'text') n.textContent = v;
      else n.setAttribute(k, v);
    });
    if (parent) parent.appendChild(n);
    return n;
  }

  function html(tag, cls, parent, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    if (parent) parent.appendChild(n);
    return n;
  }

  const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
  const scale = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) / ((d1 - d0) || 1)) * (r1 - r0);
  const fmt = (v, d) => (v == null || Number.isNaN(v) ? '–' : (v < 0 ? MINUS : '') + Math.abs(v).toFixed(d == null ? 2 : d));
  const sgn = (v, d) => (v > 0 ? '+' : v < 0 ? MINUS : '±') + Math.abs(v).toFixed(d == null ? 2 : d);
  const tickFmt = (t) => (t < 0 ? MINUS + Math.abs(t) : String(t));
  const seriesColor = (s, i) => s.color || `var(--series-${(i % 8) + 1})`;

  function niceTicks(min, max, count) {
    const span = max - min || 1;
    let step = Math.pow(10, Math.floor(Math.log10(span / count)));
    const err = span / count / step;
    if (err >= 7.5) step *= 10; else if (err >= 3.5) step *= 5; else if (err >= 1.5) step *= 2;
    const out = [];
    for (let v = Math.ceil(min / step) * step; v <= max + 1e-9; v += step) out.push(+v.toFixed(6));
    return out;
  }

  function extent(values, pad, includeZero) {
    let lo = Math.min(...values), hi = Math.max(...values);
    if (includeZero) { lo = Math.min(lo, 0); hi = Math.max(hi, 0); }
    const p = (hi - lo || Math.abs(hi) || 1) * (pad == null ? 0.08 : pad);
    return [lo - (includeZero && lo === 0 ? 0 : p), hi + p];
  }

  /* Redraw on width changes only (not on height changes we cause). */
  function onResize(node, fn) {
    if (!('ResizeObserver' in window)) return;
    let lastW = node.clientWidth, raf;
    new ResizeObserver((entries) => {
      const w = Math.round(entries[0].contentRect.width);
      if (w === lastW || w === 0) return;
      lastW = w;
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(fn);
    }).observe(node);
  }

  /* ------------------------------------------------------------------ *
   * Tooltip (shared, viewport-clamped, keyboard accessible)
   * ------------------------------------------------------------------ */
  let tipEl = null;
  function tip() {
    if (!tipEl) {
      tipEl = html('div', 'viz-tip', document.body);
      tipEl.setAttribute('role', 'tooltip');
      tipEl.hidden = true;
    }
    return tipEl;
  }
  function showTip(content, x, y) {
    const t = tip();
    t.innerHTML = content;
    t.hidden = false;
    const r = t.getBoundingClientRect();
    let left = x + 14, top = y + 14;
    if (left + r.width > window.innerWidth - 8) left = x - r.width - 14;
    if (top + r.height > window.innerHeight - 8) top = y - r.height - 14;
    t.style.left = Math.max(8, left) + 'px';
    t.style.top = Math.max(8, top) + 'px';
  }
  function hideTip() { if (tipEl) tipEl.hidden = true; }
  function bindTip(node, contentFn) {
    node.setAttribute('tabindex', '0');
    node.addEventListener('pointerenter', (e) => showTip(contentFn(), e.clientX, e.clientY));
    node.addEventListener('pointermove', (e) => showTip(contentFn(), e.clientX, e.clientY));
    node.addEventListener('pointerleave', hideTip);
    node.addEventListener('focus', () => { const b = node.getBoundingClientRect(); showTip(contentFn(), b.right, b.bottom); });
    node.addEventListener('blur', hideTip);
  }
  window.addEventListener('scroll', hideTip, { passive: true });

  /* ------------------------------------------------------------------ *
   * Segmented controls
   * ------------------------------------------------------------------ */
  function segmented(parent, options, current, onChange, ariaLabel) {
    const group = html('div', 'seg', parent);
    group.setAttribute('role', 'group');
    if (ariaLabel) group.setAttribute('aria-label', ariaLabel);
    const btns = options.map((opt) => {
      const value = typeof opt === 'object' ? opt.value : opt;
      const label = typeof opt === 'object' ? (opt.label || opt.value) : opt;
      const b = html('button', '', group, label);
      b.type = 'button';
      b.dataset.value = value;
      b.setAttribute('aria-pressed', String(value === current));
      b.addEventListener('click', () => {
        btns.forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
        onChange(value);
      });
      return b;
    });
    return group;
  }

  /* Global selector state: several charts/tables can share one selector. */
  const state = {};
  const listeners = {};
  function initSelectors() {
    const sels = DATA.selectors || {};
    Object.entries(sels).forEach(([name, cfg]) => {
      const first = cfg.options[0];
      state[name] = cfg.default != null ? cfg.default : (typeof first === 'object' ? first.value : first);
    });
    $$('[data-selector]').forEach((node) => {
      const name = node.dataset.selector, cfg = sels[name];
      if (!cfg) return warn(`selector "${name}" not found in PROJECT_DATA.selectors`);
      node.classList.add('ctl');
      if (cfg.label) html('span', 'ctl-label', node, cfg.label);
      segmented(node, cfg.options, state[name], (v) => {
        state[name] = v;
        (listeners[name] || []).forEach((fn) => fn());
      }, cfg.label || name);
    });
  }
  function subscribe(cfg, fn) {
    [].concat(cfg.selector || []).forEach((name) => {
      if (!(name in state)) warn(`selector "${name}" used but not defined`);
      (listeners[name] = listeners[name] || []).push(fn);
    });
  }
  /* cfg.data indexed by the current value of each selector, in order. */
  function pick(cfg) {
    let d = cfg.data;
    [].concat(cfg.selector || []).forEach((name) => { d = d == null ? d : d[state[name]]; });
    return d;
  }

  /* ------------------------------------------------------------------ *
   * Tabs (pure HTML)
   *   <div data-tabs>
   *     <div class="seg"><button data-tab="a">A</button>...</div>
   *     <div data-tab-panel="a">...</div>
   * ------------------------------------------------------------------ */
  function initTabs() {
    $$('[data-tabs]').forEach((root) => {
      const own = (n) => n.closest('[data-tabs]') === root;
      const btns = $$('[data-tab]', root).filter(own);
      const panels = $$('[data-tab-panel]', root).filter(own);
      const show = (id) => {
        btns.forEach((b) => { b.type = 'button'; b.setAttribute('aria-pressed', String(b.dataset.tab === id)); });
        panels.forEach((p) => { p.hidden = p.dataset.tabPanel !== id; });
      };
      btns.forEach((b) => b.addEventListener('click', () => show(b.dataset.tab)));
      const initial = btns.find((b) => b.getAttribute('aria-pressed') === 'true') || btns[0];
      if (initial) show(initial.dataset.tab);
    });
  }

  /* ------------------------------------------------------------------ *
   * Scored side-by-side comparison (interactive teaser)
   * ------------------------------------------------------------------ */
  function initCompare() {
    $$('[data-compare]').forEach((root) => {
      const cfg = (DATA.comparisons || {})[root.dataset.compare];
      if (!cfg) return warn(`comparison "${root.dataset.compare}" not found in PROJECT_DATA.comparisons`);
      const cols = $$('[data-response]', root);
      const ids = cols.map((c) => c.dataset.response);
      const labelOf = (id) => (root.querySelector(`[data-response="${id}"]`).dataset.label || id.toUpperCase());
      const statusEl = root.querySelector('[data-compare-status]');
      const methods = cfg.methods || [];
      let current = cfg.default || (methods[0] && methods[0].name);

      // Build score footers once.
      const ui = {};
      cols.forEach((col) => {
        const holder = col.querySelector('[data-score]') || html('div', '', col);
        holder.innerHTML = '<div class="score-row"><span class="score-scale"></span><span class="score-num"></span></div>' +
          '<div class="bar-track"><div class="bar-fill"></div></div>';
        ui[col.dataset.response] = {
          scale: holder.querySelector('.score-scale'), num: holder.querySelector('.score-num'),
          bar: holder.querySelector('.bar-fill'), badge: col.querySelector('[data-badge]'),
        };
      });

      function render() {
        const m = methods.find((x) => x.name === current) || methods[0];
        if (!m) return;
        const scores = ids.map((id) => m.scores[id]);
        const [lo, hi] = m.range || extent(scores, 0.6);
        const winner = ids[scores.indexOf(Math.max(...scores))];
        const ok = cfg.expected ? winner === cfg.expected : null;
        const accent = ok === false ? 'var(--negative)' : ok === true ? 'var(--positive)' : 'var(--primary-color)';
        ids.forEach((id, i) => {
          const u = ui[id];
          u.scale.textContent = m.scale != null ? m.scale : (cfg.scale != null ? cfg.scale : 'Score');
          u.num.textContent = sgn(scores[i], cfg.digits == null ? 3 : cfg.digits);
          u.bar.style.width = Math.max(3, Math.min(100, ((scores[i] - lo) / (hi - lo || 1)) * 100)) + '%';
          u.bar.style.backgroundColor = id === winner ? accent : 'var(--baseline-color)';
          if (u.badge) { u.badge.hidden = id !== winner; u.badge.style.color = accent; }
        });
        if (!statusEl) return;
        let margin = '';
        if (ids.length === 2 && cfg.showMargin !== false) {
          const a = cfg.expected || ids[0], b = ids.find((x) => x !== a);
          // `margin` lets you show the paper's exact value when scores are rounded.
          const mv = m.margin != null ? m.margin : m.scores[a] - m.scores[b];
          margin = `<span>Margin (${esc(labelOf(a))} ${MINUS} ${esc(labelOf(b))}): ` +
            `<span class="compare-margin" style="color:${accent}">${sgn(mv, cfg.digits == null ? 3 : cfg.digits)}</span></span>`;
        }
        // successText / failText may contain {method}, replaced by the scorer's name.
        const verdict = (ok === null ? `${m.name} prefers ${labelOf(winner)}`
          : ok ? (cfg.successText || '{method} prefers the expected response')
            : (cfg.failText || '{method} prefers the unexpected response')).replace('{method}', m.name);
        statusEl.innerHTML = margin + `<strong style="color:${accent}">${ok === false ? '✗ ' : ok ? '✓ ' : ''}${esc(verdict)}</strong>`;
      }

      const control = root.querySelector('[data-compare-control]');
      if (control && methods.length > 1) {
        control.classList.add('ctl');
        if (cfg.label) html('span', 'ctl-label', control, cfg.label);
        segmented(control, methods.map((m) => m.name), current, (v) => { current = v; render(); }, cfg.label || 'Method');
      }
      render();
    });
  }

  /* ------------------------------------------------------------------ *
   * Legend
   * ------------------------------------------------------------------ */
  function legend(parent, items) {
    if (items.length < 2) return;
    const box = html('div', 'legend', parent);
    items.forEach((it) => {
      const k = html('span', 'key', box);
      k.style.setProperty('--c', it.color);
      html('span', it.shape || 'dot', k);
      if (it.dashed) k.lastChild.classList.add('is-dashed');
      k.appendChild(document.createTextNode(it.label));
    });
  }

  /* ------------------------------------------------------------------ *
   * Chart: grouped bars
   *   data: [{ label, values: { seriesKey: number }, highlight? }]
   * ------------------------------------------------------------------ */
  function barPath(x, yVal, yBase, w, r) {
    const h = Math.abs(yBase - yVal);
    if (h < 0.5) return `M${x},${yBase}h${w}`;
    r = Math.min(r, w / 2, h);
    if (yVal <= yBase) { // positive: round the top
      return `M${x},${yBase}V${yVal + r}Q${x},${yVal} ${x + r},${yVal}H${x + w - r}Q${x + w},${yVal} ${x + w},${yVal + r}V${yBase}Z`;
    }
    return `M${x},${yBase}V${yVal - r}Q${x},${yVal} ${x + r},${yVal}H${x + w - r}Q${x + w},${yVal} ${x + w},${yVal - r}V${yBase}Z`;
  }

  function renderBar(node, cfg, rows) {
    const series = cfg.series || [];
    legend(node, series.map((s, i) => ({ label: s.label || s.key, color: seriesColor(s, i), shape: 'sq' })));
    const wrap = html('div', 'figure-frame is-scrollable', node);
    // Each group is at least wide enough for its bars and its category label;
    // on narrow screens the frame scrolls horizontally instead of overlapping.
    const n = series.length;
    const longest = Math.max(...rows.map((r) => String(r.label).length));
    const minGroup = Math.max(n * 14 + 28, longest * 7 + 16);
    const W = Math.max(wrap.clientWidth - 40, rows.length * minGroup + 60), H = cfg.height || 300;
    const m = { l: 52, r: 8, t: 14, b: cfg.xLabel ? 46 : 30 };
    const vals = rows.flatMap((r) => series.map((s) => r.values[s.key])).filter((v) => v != null);
    const [d0, d1] = cfg.yDomain || extent(vals, 0.08, true);
    // Bars grow from 0, or from the axis edge when 0 is outside the domain.
    const ys = scale(d0, d1, H - m.b, m.t), base = ys(Math.min(Math.max(0, d0), d1));
    const root = svg('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': cfg.ariaLabel || cfg.yLabel || 'Bar chart' }, wrap);

    niceTicks(d0, d1, 5).forEach((t) => {
      svg('line', { class: t === 0 ? 'zero-l' : 'grid-l', x1: m.l, x2: W - m.r, y1: ys(t), y2: ys(t) }, root);
      svg('text', { class: 'tick', x: m.l - 8, y: ys(t), dy: '0.32em', 'text-anchor': 'end', text: tickFmt(t) }, root);
    });
    if (cfg.yLabel) svg('text', { class: 'axis-title', x: -m.t, y: 12, transform: 'rotate(-90)', 'text-anchor': 'end', text: cfg.yLabel }, root);

    const gw = (W - m.l - m.r) / rows.length;
    const barW = Math.min(24, (gw * 0.78 - 2 * (n - 1)) / n);
    rows.forEach((r, gi) => {
      const gx = m.l + gi * gw, cx = gx + gw / 2, total = n * barW + 2 * (n - 1);
      if (r.highlight) svg('rect', { class: 'hl-band', x: gx + 3, y: m.t - 6, width: gw - 6, height: H - m.b - m.t + 6, rx: 6 }, root);
      series.forEach((s, si) => {
        const v = r.values[s.key];
        if (v == null) return;
        const x = cx - total / 2 + si * (barW + 2);
        const g = svg('g', { class: 'mark' }, root);
        svg('path', { d: barPath(x, ys(v), base, barW, 4), style: `fill:${seriesColor(s, si)}` }, g);
        // Larger invisible hit target.
        svg('rect', { x: x - 1, y: Math.min(ys(v), base) - 6, width: barW + 2, height: Math.abs(base - ys(v)) + 12, fill: 'transparent' }, g);
        bindTip(g, () => `<b>${esc(r.label)}</b><br>${esc(s.label || s.key)}: ${fmt(v, cfg.digits)}`);
      });
      svg('text', { class: 'cat-label' + (r.highlight ? ' is-highlight' : ''), x: cx, y: H - m.b + 18, 'text-anchor': 'middle', text: r.label }, root);
    });
    if (cfg.xLabel) svg('text', { class: 'axis-title', x: W - m.r, y: H - 4, 'text-anchor': 'end', text: cfg.xLabel }, root);
  }

  /* ------------------------------------------------------------------ *
   * Chart: line (small multiples supported)
   *   data: panel or [panel], where panel =
   *     { title, note?, series: [{ label, values: [..], color?, dashed? }],
   *       refs?: [{ label, y }], mark?: { x, label } }
   *   cfg.x: optional array of x values (default 0..n-1)
   * ------------------------------------------------------------------ */
  function renderLine(node, cfg, data) {
    const panels = Array.isArray(data) ? data : [data];
    const first = panels[0] || { series: [] };
    legend(node, cfg.legend || first.series.map((s, i) => ({ label: s.label, color: seriesColor(s, i), shape: 'ln', dashed: s.dashed }))
      .concat((first.refs || []).map((r) => ({ label: r.label, color: r.color || 'var(--reference-color)', shape: 'ln', dashed: true }))));
    const frame = html('div', 'figure-frame', node);
    const grid = html('div', panels.length > 1 ? 'chart-panels' : '', frame);
    const allY = panels.flatMap((p) => p.series.flatMap((s) => s.values).concat((p.refs || []).map((r) => r.y)));
    const [d0, d1] = cfg.yDomain || extent(allY, 0.08);

    panels.forEach((p) => {
      const panel = html('div', '', grid);
      if (p.title || p.note) {
        const t = html('div', 'chart-panel-title', panel);
        html('span', '', t, p.title || '');
        if (p.note) html('small', '', t, p.note);
      }
      const n = p.series[0] ? p.series[0].values.length : 0;
      const xv = cfg.x || Array.from({ length: n }, (_, i) => i);
      const W = panel.clientWidth || 300, H = cfg.height || (panels.length > 1 ? 180 : 300);
      const m = { l: 40, r: 10, t: 10, b: cfg.xLabel ? 38 : 24 };
      // Categorical axes get side padding so end labels don't clip.
      const padX = cfg.xTickLabels ? Math.min(36, (W - m.l - m.r) / (n * 2)) : 0;
      const xs = scale(xv[0], xv[n - 1], m.l + padX, W - m.r - padX), ys = scale(d0, d1, H - m.b, m.t);
      const root = svg('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': (p.title || cfg.yLabel || 'Line chart') }, panel);

      niceTicks(d0, d1, panels.length > 1 ? 4 : 6).forEach((t) => {
        svg('line', { class: 'grid-l', x1: m.l, x2: W - m.r, y1: ys(t), y2: ys(t) }, root);
        svg('text', { class: 'tick', x: m.l - 6, y: ys(t), dy: '0.32em', 'text-anchor': 'end', text: tickFmt(t) }, root);
      });
      if (cfg.xTickLabels) { // categorical x axis: one label per point
        xv.forEach((v, j) => svg('text', { class: 'tick', x: xs(v), y: H - m.b + 16, 'text-anchor': 'middle', text: cfg.xTickLabels[j] }, root));
      } else {
        niceTicks(xv[0], xv[n - 1], Math.max(2, Math.floor(W / 80))).forEach((t) =>
          svg('text', { class: 'tick', x: xs(t), y: H - m.b + 16, 'text-anchor': 'middle', text: tickFmt(t) }, root));
      }
      if (cfg.xLabel) svg('text', { class: 'axis-title', x: W - m.r, y: H - 4, 'text-anchor': 'end', text: cfg.xLabel }, root);
      if (cfg.yLabel && panels.length === 1) svg('text', { class: 'axis-title', x: -m.t, y: 12, transform: 'rotate(-90)', 'text-anchor': 'end', text: cfg.yLabel }, root);

      (p.refs || []).forEach((r) => svg('line', { x1: m.l, x2: W - m.r, y1: ys(r.y), y2: ys(r.y), style: `stroke:${r.color || 'var(--reference-color)'};stroke-width:1.4;stroke-dasharray:4 3` }, root));
      p.series.forEach((s, i) => {
        const d = 'M' + s.values.map((v, j) => `${xs(xv[j])},${ys(v)}`).join('L');
        svg('path', { d, fill: 'none', style: `stroke:${seriesColor(s, i)};stroke-width:2;stroke-linejoin:round;stroke-linecap:round${s.dashed ? ';stroke-dasharray:5 4' : ''}` }, root);
      });
      if (p.mark && p.series[0]) {
        const j = xv.indexOf(p.mark.x);
        if (j >= 0) {
          const y = ys(p.series[0].values[j]);
          svg('circle', { cx: xs(p.mark.x), cy: y, r: 4.5, style: `fill:${seriesColor(p.series[0], 0)};stroke:#fff;stroke-width:2` }, root);
          if (p.mark.label) svg('text', { class: 'pt-label is-highlight', x: xs(p.mark.x), y: y - 10, 'text-anchor': 'middle', text: p.mark.label }, root);
        }
      }

      // Crosshair + tooltip
      const cross = svg('line', { class: 'zero-l', y1: m.t, y2: H - m.b, visibility: 'hidden' }, root);
      const dots = p.series.map((s, i) => svg('circle', { r: 4, visibility: 'hidden', style: `fill:#fff;stroke:${seriesColor(s, i)};stroke-width:2` }, root));
      const hit = svg('rect', { x: m.l, y: 0, width: Math.max(0, W - m.l - m.r), height: H - m.b, fill: 'transparent' }, root);
      const move = (e) => {
        const b = root.getBoundingClientRect();
        const j = Math.max(0, Math.min(n - 1, Math.round(((e.clientX - b.left - m.l - padX) / (W - m.l - m.r - 2 * padX)) * (n - 1))));
        cross.setAttribute('x1', xs(xv[j])); cross.setAttribute('x2', xs(xv[j])); cross.setAttribute('visibility', 'visible');
        p.series.forEach((s, i) => { dots[i].setAttribute('cx', xs(xv[j])); dots[i].setAttribute('cy', ys(s.values[j])); dots[i].setAttribute('visibility', 'visible'); });
        const lines = p.series.map((s) => `${esc(s.label)}: ${fmt(s.values[j], cfg.digits)}`)
          .concat((p.refs || []).map((r) => `<span class="t-mute">${esc(r.label)}: ${fmt(r.y, cfg.digits)}</span>`));
        const xText = cfg.xTickLabels ? cfg.xTickLabels[j] : `${cfg.xName || 'x'} = ${xv[j]}`;
        showTip(`<b>${esc(p.title ? p.title + ' · ' : '')}${esc(xText)}</b><br>${lines.join('<br>')}`, e.clientX, e.clientY);
      };
      hit.addEventListener('pointermove', move);
      hit.addEventListener('pointerenter', move);
      hit.addEventListener('pointerleave', () => { cross.setAttribute('visibility', 'hidden'); dots.forEach((d) => d.setAttribute('visibility', 'hidden')); hideTip(); });
    });
  }

  /* ------------------------------------------------------------------ *
   * Chart: scatter (e.g., trade-off plots) with collision-aware labels
   *   data: [{ label, x, y, group, info? }]
   *   cfg.groups: { key: { label, color?, hollow?, highlight? } }  (order = legend order)
   * ------------------------------------------------------------------ */
  function renderScatter(node, cfg, points) {
    const groups = cfg.groups || {};
    const gKeys = Object.keys(groups);
    const colorOf = (k) => (groups[k] && groups[k].color) || `var(--series-${(gKeys.indexOf(k) % 8) + 1})`;
    legend(node, gKeys.map((k) => ({ label: groups[k].label || k, color: colorOf(k), shape: groups[k].hollow ? 'ring' : 'dot' })));
    const frame = html('div', 'figure-frame', node);
    const W = frame.clientWidth - 40 || 600, narrow = W < 520, H = cfg.height || (narrow ? 320 : 380);
    const m = { l: narrow ? 44 : 54, r: 14, t: 14, b: 44 };
    const [x0, x1] = cfg.xDomain || extent(points.map((p) => p.x), 0.14, cfg.zeroLines);
    const [y0, y1] = cfg.yDomain || extent(points.map((p) => p.y), 0.12, cfg.zeroLines);
    const xs = scale(x0, x1, m.l, W - m.r), ys = scale(y0, y1, H - m.b, m.t);
    const root = svg('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': cfg.ariaLabel || 'Scatter plot' }, frame);

    niceTicks(x0, x1, narrow ? 4 : 7).forEach((t) => {
      svg('line', { class: t === 0 && cfg.zeroLines ? 'zero-l' : 'grid-l', x1: xs(t), x2: xs(t), y1: m.t, y2: H - m.b }, root);
      svg('text', { class: 'tick', x: xs(t), y: H - m.b + 16, 'text-anchor': 'middle', text: tickFmt(t) }, root);
    });
    niceTicks(y0, y1, 6).forEach((t) => {
      svg('line', { class: t === 0 && cfg.zeroLines ? 'zero-l' : 'grid-l', x1: m.l, x2: W - m.r, y1: ys(t), y2: ys(t) }, root);
      svg('text', { class: 'tick', x: m.l - 8, y: ys(t), dy: '0.32em', 'text-anchor': 'end', text: tickFmt(t) }, root);
    });
    if (cfg.xLabel) svg('text', { class: 'axis-title', x: W - m.r, y: H - 6, 'text-anchor': 'end', text: cfg.xLabel }, root);
    if (cfg.yLabel) svg('text', { class: 'axis-title', x: -m.t, y: 12, transform: 'rotate(-90)', 'text-anchor': 'end', text: cfg.yLabel }, root);

    // Optional shaded "good" region, e.g. goodRegion: { x: [0, null], y: [0, null], label: 'Better ↗' }
    // (null = extends to the plot edge). Helps readers see where the ideal points lie.
    if (cfg.goodRegion) {
      const g = cfg.goodRegion, gx = g.x || [null, null], gy = g.y || [null, null];
      const rx0 = gx[0] == null ? m.l : xs(gx[0]), rx1 = gx[1] == null ? W - m.r : xs(gx[1]);
      const ry0 = gy[1] == null ? m.t : ys(gy[1]), ry1 = gy[0] == null ? H - m.b : ys(gy[0]);
      root.insertBefore(svg('rect', { class: 'good-region', x: Math.min(rx0, rx1), y: Math.min(ry0, ry1), width: Math.abs(rx1 - rx0), height: Math.abs(ry1 - ry0) }), root.firstChild);
      if (g.label) svg('text', { class: 'good-label', x: Math.max(rx0, rx1) - 8, y: Math.min(ry0, ry1) + 16, 'text-anchor': 'end', text: g.label }, root);
    }

    const P = points.map((p) => ({ ...p, px: xs(p.x), py: ys(p.y), hl: !!(groups[p.group] && groups[p.group].highlight) }));
    const boxes = [];
    // Highlighted groups get first pick of label positions.
    [...P].sort((a, b) => b.hl - a.hl).forEach((p) => {
      const g = svg('g', { class: 'mark', transform: `translate(${p.px},${p.py})` }, root);
      const r = p.hl ? 6.5 : 5.5, gc = groups[p.group] || {};
      svg('circle', { r: r + 6, fill: 'transparent' }, g); // hit target
      svg('circle', { r, style: gc.hollow ? `fill:#fff;stroke:${colorOf(p.group)};stroke-width:2` : `fill:${colorOf(p.group)};stroke:#fff;stroke-width:2` }, g);
      bindTip(g, () => `<b>${esc(p.label)}</b>${gc.label ? ` <span class="t-mute">(${esc(gc.label)})</span>` : ''}<br>` +
        `${esc(cfg.xName || cfg.xLabel || 'x')}: ${fmt(p.x, cfg.digits)}<br>${esc(cfg.yName || cfg.yLabel || 'y')}: ${fmt(p.y, cfg.digits)}` +
        (p.info ? `<br><span class="t-mute">${esc(p.info)}</span>` : ''));
      if (cfg.labels === false) return;
      const w = p.label.length * 6.8 + 4, h = 14, off = r + 5;
      const cands = [[off, 4, 'start'], [-off, 4, 'end'], [0, -off - 2, 'middle'], [0, off + 11, 'middle'],
        [off - 2, -off, 'start'], [-off + 2, -off, 'end'], [off - 2, off + 9, 'start'], [-off + 2, off + 9, 'end']];
      const fits = cands.find((c) => {
        const bx = p.px + c[0] - (c[2] === 'end' ? w : c[2] === 'middle' ? w / 2 : 0), by = p.py + c[1] - 11;
        const inside = bx >= m.l - 4 && bx + w <= W && by >= 0 && by + h <= H - m.b;
        const hitBox = boxes.some((o) => !(bx + w < o.x || o.x + o.w < bx || by + h < o.y || o.y + o.h < by));
        const hitPt = P.some((q) => q.px + 7 > bx && q.px - 7 < bx + w && q.py + 7 > by && q.py - 7 < by + h);
        if (inside && !hitBox && !hitPt) { boxes.push({ x: bx, y: by, w, h }); return true; }
        return false;
      });
      // Labels that cannot be placed cleanly are omitted; the tooltip still names the point.
      if (fits) svg('text', { class: 'pt-label' + (p.hl ? ' is-highlight' : ''), x: fits[0], y: fits[1], 'text-anchor': fits[2], text: p.label }, g);
    });
  }

  const CHARTS = { bar: renderBar, line: renderLine, scatter: renderScatter };

  function initCharts() {
    $$('[data-chart]').forEach((node) => {
      const id = node.dataset.chart, cfg = (DATA.charts || {})[id];
      if (!cfg) return warn(`chart "${id}" not found in PROJECT_DATA.charts`);
      const draw = CHARTS[cfg.type];
      if (!draw) return warn(`chart "${id}": unknown type "${cfg.type}"`);
      node.classList.add('chart');
      const render = () => {
        hideTip();
        node.innerHTML = '';
        const d = pick(cfg);
        if (d == null) { html('p', 'figure-caption', node, `No data for this selection (chart "${id}").`); return; }
        draw(node, cfg, d);
        if (cfg.source) html('p', 'figure-source', node, 'Data: ' + cfg.source);
      };
      subscribe(cfg, render);
      render();
      onResize(node, render);
    });
  }

  /* ------------------------------------------------------------------ *
   * Booktabs table
   *   cfg.columns: [{ key, label, digits?, better?: 'higher'|'lower' }]
   *   data rows: { <key>: value, group?, ours?, highlight?, warn?: [keys] }
   * ------------------------------------------------------------------ */
  function initTables() {
    $$('table[data-table]').forEach((table) => {
      const id = table.dataset.table, cfg = (DATA.tables || {})[id];
      if (!cfg) return warn(`table "${id}" not found in PROJECT_DATA.tables`);
      table.classList.add('booktabs');
      const render = () => {
        const rows = pick(cfg) || [];
        const cols = cfg.columns;
        const ranks = {};
        cols.forEach((c) => {
          if (!c.better || cfg.markBest === false) return;
          const u = [...new Set(rows.filter((r) => !r.noRank).map((r) => r[c.key]).filter((v) => typeof v === 'number'))]
            .sort((a, b) => (c.better === 'lower' ? a - b : b - a));
          ranks[c.key] = { first: u[0], second: u[1] };
        });
        const arrow = (c) => (c.better === 'higher' ? ' ↑' : c.better === 'lower' ? ' ↓' : '');
        let out = '<thead><tr>' + cols.map((c) => `<th scope="col">${esc(c.label)}${arrow(c)}</th>`).join('') + '</tr></thead><tbody>';
        rows.forEach((r, i) => {
          const cls = [];
          if (i > 0 && r.group !== rows[i - 1].group) cls.push('group-divider');
          if (r.highlight) cls.push('highlight-row');
          out += `<tr class="${cls.join(' ')}">` + cols.map((c, ci) => {
            const v = r[c.key];
            if (ci === 0) return `<td class="${r.ours ? 'is-ours' : ''}">${esc(v)}</td>`;
            const rk = r.noRank ? null : ranks[c.key];
            const k = (r.warn || []).includes(c.key) ? 'warn-val' : rk && v === rk.first ? 'best' : rk && v === rk.second ? 'second' : '';
            return `<td class="${k}">${typeof v === 'number' ? fmt(v, c.digits) : esc(v == null ? '–' : v)}</td>`;
          }).join('') + '</tr>';
        });
        out += '</tbody>';
        if (cfg.source) out += `<caption>Data: ${esc(cfg.source)}</caption>`;
        table.innerHTML = out;
      };
      subscribe(cfg, render);
      render();
    });
  }

  /* ------------------------------------------------------------------ *
   * Placeholder-data banner — keeps you from publishing dummy numbers.
   * Set `placeholder: false` in project-data.js once data is verified.
   * ------------------------------------------------------------------ */
  function initPlaceholderBanner() {
    if (!DATA.placeholder) return;
    if (!document.querySelector('[data-chart],[data-table],[data-compare]')) return;
    const b = html('div', 'placeholder-banner', document.body);
    b.setAttribute('role', 'status');
    b.innerHTML = '<button type="button" class="placeholder-close" aria-label="Dismiss">&times;</button>' +
      '<strong>Placeholder data.</strong> Interactive figures use dummy numbers. ' +
      'Replace them in <code>static/js/project-data.js</code> and set <code>placeholder: false</code>.';
    b.querySelector('button').addEventListener('click', () => b.remove());
  }

  function init() {
    initSelectors();
    initTabs();
    initCompare();
    initCharts();
    initTables();
    initPlaceholderBanner();
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
