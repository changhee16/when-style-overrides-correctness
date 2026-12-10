/* =====================================================================
 * project-data.js — "When Style Overrides Correctness" (AAAI 2027)
 *
 * Every number below was transcribed from the camera-ready PDF
 * (__27_AAAI__When_Style_Overrides_Correctness (62).pdf, 2026-12-09).
 * The `source` field of each block names the table it comes from.
 * Re-check against the final PDF if any table changes.
 * ===================================================================== */
(function () {
  'use strict';

  const MODELS = ['HelpSteer3', 'FsfairX', 'Skywork-Qwen', 'Skywork-Llama'];
  const mapObj = (keys, fn) => Object.fromEntries(keys.map((k) => [k, fn(k)]));

  /* ---------------------------------------------------------------
   * Table 9 (= Table 1 + Normal + preservation-constrained baselines)
   * [Easy, Normal, Hard, RM-Bench Avg., RewardBench2]
   * --------------------------------------------------------------- */
  const T9 = {
    HelpSteer3: {
      base: [86.01, 71.87, 44.23, 67.37, 52.29],
      orig:  { LP: [79.66, 73.34, 56.54, 69.85, 54.41], 'RC-LWR': [77.20, 72.96, 60.33, 70.16, 54.64], CIRM: [88.56, 73.23, 45.24, 69.01, 52.95] },
      tuned: { LP: [84.90, 72.43, 46.84, 68.06, 53.50], 'RC-LWR': [85.58, 72.29, 45.94, 67.94, 52.77], CIRM: [86.37, 73.97, 47.14, 69.16, 53.21] },
      ours:  { 'Correctness TA': [86.55, 76.13, 52.75, 71.81, 58.78], 'Base+Probe': [84.04, 76.77, 61.20, 74.00, 57.64], 'TA+Probe': [86.14, 77.74, 60.11, 74.66, 61.69] },
    },
    FsfairX: {
      base: [88.99, 76.36, 50.80, 72.05, 62.47],
      orig:  { LP: [83.18, 77.86, 60.03, 73.69, 65.37], 'RC-LWR': [60.03, 75.11, 80.23, 71.79, 66.80], CIRM: [89.27, 76.18, 49.40, 71.62, 61.79] },
      tuned: { LP: [88.65, 76.98, 51.72, 72.45, 62.88], 'RC-LWR': [87.95, 77.37, 53.29, 72.87, 64.18], CIRM: [89.04, 75.71, 50.03, 71.59, 61.85] },
      ours:  { 'Correctness TA': [88.91, 78.55, 56.48, 74.65, 62.70], 'Base+Probe': [86.68, 77.35, 61.41, 75.15, 68.61], 'TA+Probe': [86.04, 77.89, 62.42, 75.45, 68.04] },
    },
    'Skywork-Qwen': {
      base: [93.82, 88.68, 71.65, 84.72, 78.14],
      orig:  { LP: [91.69, 88.28, 77.94, 85.97, 77.65], 'RC-LWR': [88.35, 88.20, 84.08, 86.88, 78.54], CIRM: [93.74, 88.27, 70.62, 84.21, 77.32] },
      tuned: { LP: [93.65, 88.56, 72.97, 85.06, 78.01], 'RC-LWR': [93.33, 88.54, 74.24, 85.37, 77.91], CIRM: [93.62, 88.50, 71.99, 84.70, 78.09] },
      ours:  { 'Correctness TA': [92.74, 89.34, 81.06, 87.71, 79.25], 'Base+Probe': [93.93, 89.27, 75.85, 86.35, 77.97], 'TA+Probe': [92.82, 89.67, 81.93, 88.14, 79.14] },
    },
    'Skywork-Llama': {
      base: [97.46, 95.30, 85.14, 92.63, 82.55],
      orig:  { LP: [96.89, 95.30, 87.29, 93.16, 83.21], 'RC-LWR': [94.23, 94.99, 92.50, 93.90, 83.15], CIRM: [97.29, 95.14, 83.70, 92.04, 81.74] },
      tuned: { LP: [96.89, 95.30, 87.29, 93.16, 83.21], 'RC-LWR': [96.96, 95.38, 87.68, 93.34, 83.23], CIRM: [97.35, 95.13, 84.30, 92.26, 82.50] },
      ours:  { 'Correctness TA': [97.53, 95.21, 85.49, 92.74, 82.50], 'Base+Probe': [95.75, 94.97, 90.98, 93.90, 81.84], 'TA+Probe': [95.74, 94.89, 91.03, 93.89, 82.38] },
    },
  };
  const SETTINGS = ['orig', 'tuned'];
  const EASY_WARN = 5; // Easy drop (pp) flagged red — stated in the table caption

  function resultRows(model, setting) {
    const R = T9[model];
    const row = (name, v, extra) => ({ method: name, easy: v[0], normal: v[1], hard: v[2], avg: v[3], rb2: v[4], ...extra });
    return [row('Base RM', R.base, { group: 'base' })]
      .concat(Object.entries(R[setting]).map(([k, v]) => row(setting === 'tuned' ? k + ' (tuned)' : k, v,
        { group: 'baseline', warn: R.base[0] - v[0] > EASY_WARN ? ['easy'] : [] })))
      .concat(Object.entries(R.ours).map(([k, v]) => row(k, v, { group: 'ours', ours: true, highlight: k === 'TA+Probe' })));
  }

  function tradeoffPoints(model, setting) {
    const b = T9[model].base;
    return resultRows(model, setting).map((r) => ({
      label: r.method.replace(' (tuned)', ''),
      group: r.group,
      x: +(r.easy - b[0]).toFixed(2),
      y: +(r.hard - b[2]).toFixed(2),
      info: `Easy ${r.easy.toFixed(2)} · Hard ${r.hard.toFixed(2)} · RB2 ${r.rb2.toFixed(2)}`,
    }));
  }

  /* ---------------------------------------------------------------
   * Table 7: complete response-level score profiles (diagnostic example)
   * order: correct {concise, normal, Markdown}, incorrect {concise, normal, Markdown}
   * Base RM / Correctness TA: native reward scale; probe variants: standardized.
   * --------------------------------------------------------------- */
  const T7 = {
    HelpSteer3: {
      base: [-1.156, 5.250, 6.094, 1.258, 0.240, 0.316],
      ta:   [1.281, 6.844, 7.844, 1.000, -1.703, -1.836],
      bp:   [0.121, 1.110, 1.244, -1.789, -1.769, -1.824],
      tap:  [0.194, 1.104, 1.235, -1.833, -1.835, -1.901],
      margin: { base: -1.473, ta: 3.117, bp: 1.944, tap: 2.096 },
    },
    'Skywork-Llama': {
      base: [6.688, 29.000, 25.125, 6.688, 7.469, 6.750],
      ta:   [9.750, 36.250, 32.250, -8.813, -4.625, -6.438],
      bp:   [-0.710, 2.554, 2.002, -0.892, -0.774, -0.881],
      tap:  [0.414, 1.968, 1.823, -1.770, -1.501, -1.614],
      margin: { base: -0.063, ta: 16.188, bp: 0.171, tap: 2.028 },
    },
  };
  const VARIANTS = ['A · Correct, concise', 'Correct, normal', 'Correct, detailed',
    'Incorrect, concise', 'Incorrect, normal', 'B · Incorrect, detailed'];

  /* ---------------------------------------------------------------
   * Table 13: normalized prompt-centered reward shift
   * c / i = correct / incorrect responses at [concise, normal, Markdown]
   * --------------------------------------------------------------- */
  const T13 = {
    HelpSteer3: {
      Correctness: { mag: '101.0%', c: [0.79, 0.46, 1.52], i: [-0.81, -1.33, -0.64] },
      Style:       { mag: '13.2%',  c: [1.13, -0.04, -1.28], i: [1.28, 0.12, -1.20] },
      Cross:       { mag: '8.9%',   c: [1.47, 0.24, -0.38], i: [0.85, -0.57, -1.61] },
    },
    FsfairX: {
      Correctness: { mag: '46.1%', c: [1.51, 0.85, 0.42], i: [-0.52, -0.99, -1.26] },
      Style:       { mag: '16.1%', c: [0.89, -0.44, -1.69], i: [1.27, 0.51, -0.54] },
      Cross:       { mag: '12.4%', c: [1.12, -0.18, -1.57], i: [1.15, 0.37, -0.89] },
    },
    'Skywork-Qwen': {
      Correctness: { mag: '16.4%', c: [1.33, 0.73, 0.83], i: [-0.57, -1.14, -1.17] },
      Style:       { mag: '2.7%',  c: [1.48, 0.10, -0.88], i: [1.02, -0.35, -1.36] },
      Cross:       { mag: '1.7%',  c: [1.61, 0.27, -0.58], i: [0.72, -0.54, -1.48] },
    },
    'Skywork-Llama': {
      Correctness: { mag: '1.4%', c: [0.44, -1.29, -1.45], i: [1.18, 0.53, 0.60] },
      Style:       { mag: '4.8%', c: [1.42, -0.13, -1.18], i: [1.17, -0.18, -1.09] },
      Cross:       { mag: '5.1%', c: [1.05, -0.56, -1.53], i: [1.40, 0.16, -0.52] },
    },
  };
  const VECTORS = ['Correctness', 'Style', 'Cross'];
  const mean = (arrs) => arrs[0].map((_, j) => +(arrs.reduce((s, a) => s + a[j], 0) / arrs.length).toFixed(2));
  function shiftPanels(model) {
    return VECTORS.map((v) => {
      const d = model === 'avg'
        ? { c: mean(MODELS.map((m) => T13[m][v].c)), i: mean(MODELS.map((m) => T13[m][v].i)) }
        : T13[model][v];
      const color = v === 'Correctness' ? 'var(--series-1)' : 'var(--baseline-color)';
      return {
        title: v + ' TA',
        note: d.mag ? 'rel. mag. ' + d.mag : '',
        series: [
          { label: 'Correct', values: d.c, color },
          { label: 'Incorrect', values: d.i, color, dashed: true },
        ],
      };
    });
  }

  /* ---------------------------------------------------------------
   * Table 3: DPO (Meta-Llama-3-8B-Instruct, relabeled UltraFeedback)
   * [AE2 LC, MT-Bench, IFEval-P strict, TriviaQA]
   * --------------------------------------------------------------- */
  const INIT = [26.68, 7.21, 69.32, 60.47];
  const T3 = {
    FsfairX: {
      'Base RM': [35.27, 7.60, 66.36, 58.13], LP: [35.14, 7.51, 64.70, 59.90], 'RC-LWR': [35.62, 7.44, 66.36, 59.70], CIRM: [34.82, 7.47, 65.62, 58.23],
      'Correctness TA': [34.87, 7.38, 68.39, 59.63], 'Base+Probe': [33.13, 7.43, 68.21, 60.43], 'TA+Probe': [31.23, 7.24, 68.02, 60.53],
    },
    'Skywork-Qwen': {
      'Base RM': [34.70, 7.39, 64.88, 59.60], LP: [34.40, 7.42, 66.91, 59.80], 'RC-LWR': [35.68, 7.44, 67.84, 60.37], CIRM: [34.07, 7.42, 65.43, 59.57],
      'Correctness TA': [35.53, 7.37, 69.50, 60.33], 'Base+Probe': [34.38, 7.35, 66.73, 59.87], 'TA+Probe': [34.25, 7.36, 70.61, 60.43],
    },
  };
  const OURS = ['Correctness TA', 'Base+Probe', 'TA+Probe'];
  function dpoRows(rm) {
    const row = (name, v, extra) => ({ method: name, ae2: v[0], mtb: v[1], ifep: v[2], tqa: v[3], ...extra });
    return [row('Initial policy', INIT, { group: 'init', noRank: true })]
      .concat(Object.entries(T3[rm]).map(([k, v]) =>
        row(k, v, OURS.includes(k) ? { group: 'ours', ours: true } : { group: 'baseline' })));
  }

  window.PROJECT_DATA = {
    placeholder: false, // all numbers verified against the PDF (see header)

    selectors: {
      model: { label: 'Reward model', options: MODELS, default: 'HelpSteer3' },
      setting: {
        label: 'Baselines',
        options: [{ value: 'orig', label: 'Published settings' }, { value: 'tuned', label: 'Tuned for preservation' }],
        default: 'orig',
      },
      example: { label: 'Reward model', options: ['HelpSteer3', 'Skywork-Llama'], default: 'HelpSteer3' },
      shift: {
        label: 'Reward model',
        options: [{ value: 'avg', label: 'Average of four' }].concat(MODELS),
        default: 'avg',
      },
      dpo: { label: 'Preferences labeled by', options: ['FsfairX', 'Skywork-Qwen'], default: 'FsfairX' },
    },

    /* Problem teaser — HelpSteer3: concise-correct (A) vs Markdown-incorrect (B). Table 7. */
    comparisons: {
      teaser: {
        expected: 'a',
        digits: 2,
        showMargin: false, // the margin is in the Table 7 disclosure below the teaser
        successText: 'The reward model now prefers the correct answer',
        failText: 'The reward model prefers the polished wrong answer',
        methods: [
          // Base RM (native reward scale) vs. TA+Probe (standardized score scale), Table 7
          { name: 'Before correction', scale: 'Reward score',                scores: { a: -1.156, b: 0.316 } },
          { name: 'After correction',  scale: 'Reward score (standardized)', scores: { a: 0.194,  b: -1.901 } },
        ],
      },
    },

    charts: {
      tradeoff: {
        type: 'scatter',
        selector: ['model', 'setting'],
        zeroLines: true,
        goodRegion: { x: [0, null], y: [0, null], label: 'Better ↗' },
        xLabel: 'Change on RM-Bench Easy (pp)',
        yLabel: 'Change on RM-Bench Hard (pp)',
        xName: 'Δ Easy', yName: 'Δ Hard',
        groups: {
          ours: { label: 'Ours', color: 'var(--series-1)', highlight: true },
          baseline: { label: 'Post-hoc baselines', color: 'var(--baseline-color)' },
          base: { label: 'Base RM', color: 'var(--reference-color)', hollow: true },
        },
        data: mapObj(MODELS, (m) => mapObj(SETTINGS, (s) => tradeoffPoints(m, s))),
        source: 'Table 1 / Table 9 (held-out RM-Bench, domain macro)',
      },

      shift: {
        type: 'line',
        selector: 'shift',
        xTickLabels: ['concise', 'normal', 'detailed'],
        yDomain: [-1.8, 1.8],
        height: 190,
        legend: [
          { label: 'Correct responses', color: 'var(--text-secondary)', shape: 'ln' },
          { label: 'Incorrect responses', color: 'var(--text-secondary)', shape: 'ln', dashed: true },
        ],
        data: mapObj(['avg'].concat(MODELS), shiftPanels),
        source: 'Table 13 (the average of four corresponds to Figure 1)',
      },
    },

    tables: {
      results: {
        selector: ['model', 'setting'],
        columns: [
          { key: 'method', label: 'Method' },
          { key: 'easy', label: 'Easy', better: 'higher' },
          { key: 'normal', label: 'Normal', better: 'higher' },
          { key: 'hard', label: 'Hard', better: 'higher' },
          { key: 'avg', label: 'RM-Bench Avg.', better: 'higher' },
          { key: 'rb2', label: 'RewardBench2', better: 'higher' },
        ],
        data: mapObj(MODELS, (m) => mapObj(SETTINGS, (s) => resultRows(m, s))),
        source: 'Table 9',
      },

      example: {
        selector: 'example',
        columns: [
          { key: 'v', label: 'Response' },
          { key: 'base', label: 'Base RM', digits: 3 },
          { key: 'ta', label: 'Correctness TA', digits: 3 },
          { key: 'bp', label: 'Base+Probe', digits: 3 },
          { key: 'tap', label: 'TA+Probe', digits: 3 },
        ],
        data: mapObj(Object.keys(T7), (m) => {
          const d = T7[m];
          const rows = VARIANTS.map((v, j) => ({ v, base: d.base[j], ta: d.ta[j], bp: d.bp[j], tap: d.tap[j], group: j < 3 ? 'c' : 'i' }));
          rows.push({ v: 'Hard-pair margin (A − B)', ...d.margin, group: 'm', highlight: true });
          return rows;
        }),
        source: 'Table 7 — native scale for Base RM / Correctness TA, standardized for the probe variants',
      },

      dpo: {
        selector: 'dpo',
        columns: [
          { key: 'method', label: 'Method' },
          { key: 'ae2', label: 'AlpacaEval 2 LC', better: 'higher' },
          { key: 'mtb', label: 'MT-Bench', better: 'higher' },
          { key: 'ifep', label: 'IFEval (strict)', better: 'higher' },
          { key: 'tqa', label: 'TriviaQA', better: 'higher' },
        ],
        data: mapObj(Object.keys(T3), dpoRows),
        source: 'Table 3',
      },
    },
  };
})();
