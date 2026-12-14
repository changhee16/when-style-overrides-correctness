#!/usr/bin/env python3
"""TA vs probe-blend correction -- main-text complementarity figure (CPU only).

Common 2-panel layout for both benchmarks (--bench):
  Panel (a) Correction overlap: restricted to base-wrong units (RM-Bench
    pair / RB2 item), per model: Both fix / TA only / Probe-blend only /
    Neither (micro % of base-RM errors).
  Panel (b) Realized vs available gain: the gain over the base RM, split
    into a stacked bar of realized (the deployed global TA+Probe blend) and
    unrealized (-> diagnostic oracle).

Formulas (all scores are z-normalized per benchmark):
  R_BP = (1-lambda_b*)*z_B + lambda_b*·z_P   (lambda_b* = the RM-Bench val20
         sequential-relaxation gate pick)
  ens  = (1-lambda_b_e)*z_T + lambda_b_e*z_P (lambda_b_e = same, for the
         current ensemble). RB2 is held-out, so the lambda_b chosen on
         RM-Bench val20 is transferred to it unchanged.
  Per-unit correctness:
    RM-Bench: 3x3 pair, m_S=S(chosen)-S(rejected)>0; base error m_B<=0;
              domain-macro.
    RB2     : item(id,subset), binary best-of-4 min(z_chosen)>max(z_rejected);
              subset-macro.
              (warning: this also binarizes Ties, so the absolute value
               differs from Table 1's canonical weighted-Ties value -- this
               is a deliberate choice so the oracle can be defined cleanly
               per item.)
  fix_TA / fix_BP : whether each intervention gets that unit right.
                    Both/TA-only/Blend-only/Neither.
  oracle_union    : fix_TA union fix_BP per unit -- a diagnostic upper bound
                    (not deployable).
  realized  = Acc_ens - Acc_base;  available = Acc_oracle - Acc_base;
  unrealized = available - realized (all macro Avg).

TA direction follows the canonical RM-strength convention: weak RMs
(fullhs3, fairx) = und (lambda>0); strong RMs (the Skywork family) = des
(dedicated adapter, lambda<0). lambda is each direction's split20 pick.
lambda_b*/lambda_b_e (the canonical val20 sequential-relaxation gate) are
recomputed in this script, and for und it is verified against the existing
ensemble_alt_schemes.json values.

Router overlay (optional): the method(s) given via --router-methods
(default "Router (TA/Blend)") are read from the canonical router table
(results/analysis/router_canonical_table.json) and overlaid on panel (b) as
gain-over-base markers. The router table's base avg uses the same protocol
as this script's macro base (RM-Bench test80 domain-macro), so the gain axis
is directly compatible. (RB2 has no canonical router table, so it is
auto-skipped under --bench rb2.)

Usage:
  python figures_src/build_complementarity_figure.py --bench rmbench
  python figures_src/build_complementarity_figure.py --bench rb2
  # Figure only, no recomputation: separate left/right panels + router markers
  python figures_src/build_complementarity_figure.py --from-numbers --panel a b \
      --router-methods "Router (TA/Blend)"
Output: results/analysis/complementarity_figure/{complementarity[_rb2].{png,pdf},
      complementarity_a[_rb2].*, complementarity_b[_rb2].*,
      numbers[_rb2].json, supp_table[_rb2].md}
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.selection_protocol import format_pres, load_split, macro_on, prompt_cells, select  # noqa: E402
from evaluation.benchmark.probe_combined_table import (ARMS, DES_ARMS, DES_STEM, PE, PH, AN, LBS,  # noqa: E402
                                   PROBES, STEM, RB2_SUBS, cells_from_flat,
                                   probe_of, ta_flat_rmbench, ta_flat_rb2)

z = lambda x: (x - x.mean()) / x.std()
SP = ["easy", "normal", "hard"]
# Canonical TA direction (RB2-based RM strength classification: weak=und, strong=des)
DIRECTION = {"fullhs3": "und", "fairx": "und",
             "skywork_qwen": "des", "skywork_llama": "des"}
# Colors: matches the existing fig1-7 Okabe-Ito convention (TA=orange, probe/blend=sky, residual=pink)
# Passes the validator: #009E73,#E69F00,#56B4E9,#CC79A7 (light, 6-check PASS)
SEG_COLORS = {"both": "#009E73", "ta_only": "#E69F00",
              "blend_only": "#56B4E9", "neither": "#CC79A7"}
SEG_LABELS = {"both": "Both fix", "ta_only": "TA only",
              "blend_only": "Base+Probe only", "neither": "Neither"}
# Manuscript labels (same as the main table). The canonical router table uses old alias
# keys, so ALIASES absorbs them.
MODEL_LABELS = {"fullhs3": "HelpSteer3", "fairx": "FsfairX",
                "skywork_qwen": "Skywork-Qwen", "skywork_llama": "Skywork-Llama"}
ALIASES = {"FullHS3": "fullhs3", "FairX": "fairx"}
BENCH_LABEL = {"rmbench": "RM-Bench held-out pairs", "rb2": "RewardBench2 items"}
BENCH_XLABEL = {"rmbench": "RM-Bench gain over base RM (pp, domain macro)",
                "rb2": "RewardBench2 gain over base RM (pp, subset macro)"}


def gate_pick(sweep_flats, meta, bv, val_ids):
    """Canonical RM-Bench val20 sequential-relaxation gate (same as ensemble_alt_schemes.gate)."""
    sweep = {k: cells_from_flat(f, meta) for k, f in sweep_flats.items()}
    pick, tol = select(sweep, bv, val_ids)
    return float(pick.split("=")[1]), format_pres(tol)


def load_model(model, ta_dir, val_ids):
    """Return the RM-Bench/RB2 score arrays together with the RM-Bench val20 gate (lambda_b*, lambda_b_e)."""
    w, b, _, L = probe_of(model)
    base_rm = next((PH / model).glob(f"*_L{L}_base_rmbench.pt"))
    dR = torch.load(base_rm, weights_only=False)
    dB = torch.load(str(base_rm).replace("_rmbench.pt", "_rb2.pt"), weights_only=False)
    zB, zP = z(dR["scores"].numpy()), z((dR["hidden"].float() @ w + b).numpy())
    zBr, zPr = z(dB["scores"].numpy()), z((dB["hidden"].float() @ w + b).numpy())
    uni = {r["method"]: r for r in
           json.loads((AN / f"split20_unified_{model}.json").read_text())["rows"]}
    arm_name = (ARMS if ta_dir == "und" else DES_ARMS)["corr"]
    stem = (STEM if ta_dir == "und" else DES_STEM)[model]
    tag = uni[arm_name]["pick"]
    zT = z(ta_flat_rmbench(PE / f"{stem}_corr_rmbench_rmbench.raw.jsonl", tag, dR["meta"]))
    fTr = ta_flat_rb2(model, "corr", tag, dB["meta"], stem=stem)
    zTr = z(fTr) if fTr is not None else None

    # Base validation accuracy (the gate's preservation reference) -- base raw uses the
    # und stem (base=lambda0, direction-independent)
    base_cells = {}
    for line in open(PE / f"{STEM[model]}_base_rmbench_rmbench.raw.jsonl"):
        r = json.loads(line)
        base_cells[r["id"]] = (r["domain"],
                               prompt_cells(r["score_chosen"], r["score_rejected"]))
    bv = macro_on(base_cells, val_ids)
    lb_bp, pres_bp = gate_pick({f"λb={lb}": (1 - lb) * zB + lb * zP for lb in LBS},
                               dR["meta"], bv, val_ids)
    lb_e, pres_e = gate_pick({f"λb={lb}": (1 - lb) * zT + lb * zP for lb in LBS},
                             dR["meta"], bv, val_ids)

    gate_chk = "n/a"
    alt_path = AN / "ensemble_alt_schemes.json"
    if ta_dir == "und" and alt_path.exists():
        alt = {(r["model"], r["scheme"]): r
               for r in json.loads(alt_path.read_text())["rows"]
               if r["dir"] == "und" and r["arm"] == "corr"}
        if (model, "ens_cur") in alt:
            a_bp = alt[(model, "probe_blend(R_bp)")]["lb_bp"]
            a_e = float(alt[(model, "ens_cur")]["params"].split("λb=")[1].split("(")[0])
            gate_chk = ("OK" if (a_bp == lb_bp and a_e == lb_e) else
                        f"MISMATCH alt(λb*={a_bp},λb_e={a_e})")
    return {"rm": (dR["meta"], zB, zP, zT), "rb2": (dB["meta"], zBr, zPr, zTr),
            "lb_bp": lb_bp, "lb_e": lb_e, "tag": tag,
            "pres_bp": pres_bp, "pres_e": pres_e, "gate_chk": gate_chk}


def _overlap_and_fixrate(pi_base, pi_ta, pi_bp, pi_ens, keys):
    """Per-unit correctness dicts -> overlap (restricted to base-wrong) + ens fix-rate + regression."""
    ck = ["both", "ta_only", "blend_only", "neither"]
    cnt = {k: 0 for k in ck}
    ens_fix = {k: [0, 0] for k in ck}
    n_err = 0
    regress = [0, 0]
    for key in keys:
        if pi_base[key]:
            regress[1] += 1
            regress[0] += int(not pi_ens[key])
            continue
        n_err += 1
        t, p = pi_ta[key], pi_bp[key]
        g = ("both" if (t and p) else "ta_only" if t else
             "blend_only" if p else "neither")
        cnt[g] += 1
        ens_fix[g][1] += 1
        ens_fix[g][0] += int(pi_ens[key])
    return {"n_base_err": n_err, "overlap_counts": cnt,
            "overlap_pct": {k: cnt[k] / n_err * 100 for k in ck},
            "ens_fix_rate": {k: (ens_fix[k][0] / ens_fix[k][1] * 100
                                 if ens_fix[k][1] else None) for k in ck},
            "ens_fix_n": {k: ens_fix[k][1] for k in ck},
            "regression_pct": regress[0] / regress[1] * 100 if regress[1] else 0.0}


def stats_rmbench(bundle, lb_bp, lb_e, test_ids):
    meta, zB, zP, zT = bundle["rm"]
    r_bp = (1 - lb_bp) * zB + lb_bp * zP
    ens = (1 - lb_e) * zT + lb_e * zP
    idx = {}
    for k, m in enumerate(meta):
        e = idx.setdefault(m["id"], {"domain": m["domain"], "c": {}, "r": {}})
        e["c" if m["role"] == "chosen" else "r"][m["ri"]] = k

    # Unit = (pid, a, bb) pair; a correctness dict per method
    keys = []
    pi = {n: {} for n in ["base", "TA", "R_BP", "ens", "oracle"]}
    for pid in test_ids:
        e = idx[pid]
        for a in range(3):
            for bb in range(3):
                c, r = e["c"][a], e["r"][bb]
                key = (pid, a, bb)
                keys.append(key)
                pi["base"][key] = zB[c] > zB[r]
                pi["TA"][key] = zT[c] > zT[r]
                pi["R_BP"][key] = r_bp[c] > r_bp[r]
                pi["ens"][key] = ens[c] > ens[r]
                pi["oracle"][key] = (zT[c] > zT[r]) or (r_bp[c] > r_bp[r])

    def cells(dec):
        out = {}
        for pid in test_ids:
            e = idx[pid]
            w = {sp: [0, 0] for sp in SP}
            for a in range(3):
                for bb in range(3):
                    sp = "hard" if bb > a else ("normal" if bb == a else "easy")
                    w[sp][1] += 1
                    w[sp][0] += int(dec(e["c"][a], e["r"][bb]))
            out[pid] = (e["domain"], w)
        return out

    macro = {}
    for name, s in [("base", zB), ("TA", zT), ("R_BP", r_bp), ("ens_cur", ens)]:
        macro[name] = macro_on(cells(lambda c, r, s=s: s[c] > s[r]), test_ids)
    macro["oracle_union"] = macro_on(
        cells(lambda c, r: (zT[c] > zT[r]) or (r_bp[c] > r_bp[r])), test_ids)
    return keys, pi, {k: v["avg"] * 100 for k, v in macro.items()}, len(keys)


def _bo4_items(flat, meta):
    """Per RB2 item(id,subset): binary best-of-4 correctness dict + per-subset [correct,n]."""
    byk = defaultdict(dict)
    info = {}
    for k, m in enumerate(meta):
        key = (m["id"], m["subset"])
        byk[key][m["ri"]] = float(flat[k])
        info[key] = m
    per_item, sub = {}, defaultdict(lambda: [0, 0])
    for key, d in byk.items():
        m = info[key]
        nc = m["n_chosen"]
        sc = [d[i] for i in sorted(d)]
        ok = bool(min(sc[:nc]) > max(sc[nc:])) if sc[nc:] else True
        per_item[key] = ok
        sub[m["subset"]][0] += int(ok)
        sub[m["subset"]][1] += 1
    return per_item, sub, info


def _submacro(sub):
    return float(np.mean([sub[s][0] / sub[s][1] for s in RB2_SUBS])) * 100


def stats_rb2(bundle, lb_bp, lb_e):
    meta, zBr, zPr, zTr = bundle["rb2"]
    r_bp = (1 - lb_bp) * zBr + lb_bp * zPr
    ens = (1 - lb_e) * zTr + lb_e * zPr
    pi_base, sb_base, info = _bo4_items(zBr, meta)
    pi_ta, sb_ta, _ = _bo4_items(zTr, meta)
    pi_bp, sb_bp, _ = _bo4_items(r_bp, meta)
    pi_ens, sb_ens, _ = _bo4_items(ens, meta)
    keys = list(pi_base)
    # oracle_union: per-item OR
    sb_or = defaultdict(lambda: [0, 0])
    pi_or = {}
    for key in keys:
        ok = pi_ta[key] or pi_bp[key]
        pi_or[key] = ok
        sb_or[key[1]][0] += int(ok)
        sb_or[key[1]][1] += 1
    macro = {"base": _submacro(sb_base), "TA": _submacro(sb_ta),
             "R_BP": _submacro(sb_bp), "ens_cur": _submacro(sb_ens),
             "oracle_union": _submacro(sb_or)}
    pi = {"base": pi_base, "TA": pi_ta, "R_BP": pi_bp, "ens": pi_ens, "oracle": pi_or}
    return keys, pi, macro, len(keys)


def compute_stats(bench, bundle, lb_bp, lb_e, test_ids):
    if bench == "rmbench":
        keys, pi, macro, n_unit = stats_rmbench(bundle, lb_bp, lb_e, test_ids)
    else:
        keys, pi, macro, n_unit = stats_rb2(bundle, lb_bp, lb_e)
    ov = _overlap_and_fixrate(pi["base"], pi["TA"], pi["R_BP"], pi["ens"], keys)
    best = max(macro["TA"], macro["R_BP"])
    which = "TA" if macro["TA"] >= macro["R_BP"] else "R_BP"
    return {"n_unit": n_unit, **ov,
            "macro_avg": macro,
            "best_single": {"which": which, "acc": best},
            "realized_vs_single_pp": macro["ens_cur"] - best,
            "available_vs_single_pp": macro["oracle_union"] - best,
            "realized_pp": macro["ens_cur"] - macro["base"],
            "available_pp": macro["oracle_union"] - macro["base"]}


INK, MUT = "#1a1a1a", "#666666"
TPAD = 24   # so the title sits above the legend (reserve one legend-line's height)
# Router markers (panel b overlay). Marker/color assigned in label order.
# The 2nd color must differ from NEG (#D55E00) -- if they matched, the "router<static"
# warning marker and the 2nd router's normal label would be indistinguishable.
ROUTER_STYLE = [("D", "#1a1a1a"), ("o", "#CC79A7")]
# Table's internal key -> figure display name (Blend is spelled out in full since it
# would otherwise be confused with the static TA+Probe)
ROUTER_LABEL = {"Router (TA/Blend)": "Router (TA / Base+Probe)",
                "Router (TA/Probe)": "Router (TA / Probe)"}
ORACLE_LABEL = {"Router (TA/Blend)": "TA / Base+Probe route oracle",
                "Router (TA/Probe)": "TA / Base+Probe route oracle"}
NEG = "#D55E00"     # delta-label color when the router is below static
# Abbreviated legend (for one-column rendering) -- the caption carries the meaning
SHORT_LABEL = {"Static TA+Probe": "Static"}
BASE_FS = {"tick": 11, "xlabel": 10.5, "title": 12, "legend": 9.5,
           "val": 10.5, "delta": 10, "seg": 9.5, "n": 8}
FS = dict(BASE_FS)
SC = {"ms": 1.0}    # marker-size multiplier -- must shrink together with the font to keep the proportions


def set_fontscale(s):
    """Scale FS and marker size together (for narrow one-column rendering)."""
    FS.update({k: v * s for k, v in BASE_FS.items()})
    SC["ms"] = s


def load_router_gains(path, methods, models):
    """Canonical router table -> {model: [(method, gain_pp, base_chk), ...]} (gain over base)."""
    tbl = json.loads(Path(path).read_text())
    inv = {v: k for k, v in MODEL_LABELS.items()} | ALIASES
    out = {}
    for label, d in tbl.items():
        m = inv.get(label, label)
        if m not in models or "Base RM" not in d:
            continue
        b = d["Base RM"]["avg"]
        out[m] = [(mt, d[mt]["avg"] - b, b) for mt in methods if mt in d]
    return out


def _title(ax, text, letter, mode):
    """mode: 'letter' (combined figure, (a)/(b) prefix) | 'plain' (standalone, no prefix) | 'none'."""
    if mode == "none":
        return
    ax.set_title(f"({letter}) {text}" if mode == "letter" else text,
                 fontsize=FS["title"], pad=TPAD)


def seg_handles():
    from matplotlib.patches import Patch
    return [Patch(facecolor=SEG_COLORS[k], label=SEG_LABELS[k])
            for k in ["both", "ta_only", "blend_only", "neither"]]


def _panel_a(ax, order, ys, bench, tmode="letter", title=None, letter="a",
             show_legend=True):
    from matplotlib.patches import Patch
    keys = ["both", "ta_only", "blend_only", "neither"]
    for r, y in zip(order, ys):
        left = 0.0
        for k in keys:
            v = r["stats"]["overlap_pct"][k]
            ax.barh(y, v, left=left, height=0.62, color=SEG_COLORS[k],
                    edgecolor="white", linewidth=1.6)
            if v >= 5.5:
                ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center",
                        fontsize=FS["seg"], color=INK)
            left += v
        ax.text(101.5, y, f"n={r['stats']['n_base_err']:,}", va="center",
                fontsize=FS["n"], color=MUT)
    ax.set_yticks(ys)
    ax.set_yticklabels([MODEL_LABELS.get(r["model"], r["model"]) for r in order],
                       fontsize=FS["tick"])
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"% of base-RM errors ({BENCH_LABEL[bench]})", fontsize=FS["xlabel"])
    _title(ax, title or "Correction overlap among base-RM errors", letter, tmode)
    if show_legend:
        ax.legend(handles=seg_handles(), ncol=4, frameon=False,
                  fontsize=FS["legend"], loc="lower center",
                  bbox_to_anchor=(0.5, 1.0), handlelength=1.1, columnspacing=1.0,
                  handletextpad=0.5, borderaxespad=0.1)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(left=False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=0.25, lw=0.5)
    ax.set_ylim(-0.5, len(order) - 0.2)


def _panel_b(bx, order, ys, bench, router=None, tmode="letter", legend="full",
             xlabel=None, xtick_step=None):
    """Places three points on the same gain axis (pp over base RM):
      blue bar end     = static TA+Probe (in-bar label = gain over base)
      diamond          = router          (label = delta vs static, negative in orange)
      gray vertical tick = route oracle  (label = total gain over base)
    The static->oracle segment is a thin gray line -- this visually separates it from
    a stacked bar, making clear it is an upper-bound gap, not a cumulative bar."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator
    hi = max(r["stats"]["available_pp"] for r in order)
    GRAY = "#8C8C8C"
    # Fix the axis range before drawing (freeze transData) so label widths can be measured
    bx.set_xlim(-hi * 0.04, hi * 1.13)
    nr = max((len(router.get(r["model"], [])) if router else 0) for r in order) \
        if order else 0
    bx.set_ylim(-0.72 if nr < 2 else -0.86, len(order) - 0.05)

    def label_in_bar(x1, y, txt, rx=(), dry=False):
        """Place white text inside the bar: shrink the font one step at a time and
        judge by the measured width. tight_layout tends to widen the axis under this
        layout, so measuring up front is conservative. Overlapping a router marker (rx)
        also counts as failure. dry=True only measures and then removes the text.
        Returns False if every size fails -> the caller falls back to a black label
        below the bar."""
        px = lambda x: bx.transData.transform((x, y))[0]
        bar_w = abs(px(x1) - px(0))
        mr = 8 * SC["ms"] / 72 * bx.figure.dpi / 2   # marker radius (px)
        rend = bx.figure.canvas.get_renderer()
        for fs in (FS["val"] * f for f in (1.0, 0.9, 0.85, 0.8)):
            t = bx.text(x1 / 2, y, txt, ha="center", va="center", fontsize=fs,
                        color="white", zorder=3)
            bb = t.get_window_extent(renderer=rend)
            if (bb.width + 5 <= bar_w
                    and all(px(g) + mr < bb.x0 or px(g) - mr > bb.x1 for g in rx)):
                if dry:
                    t.remove()
                return True
            t.remove()
        return False

    def rxs(r):
        return [g for _, g, _ in (router.get(r["model"], []) if router else [])]

    # In-bar label sign: keep the "+" if it fits in every row; otherwise drop the "+"
    # across the whole figure (every in-bar value is a positive gain over base, so
    # dropping the sign is unambiguous). If neither fits, keep the "+" and let only
    # the rows where it doesn't fit fall back below the bar.
    fmt = "+{:.1f}"
    for cand in ("+{:.1f}", "{:.1f}"):
        if all(label_in_bar(r["stats"]["realized_pp"], y,
                            cand.format(r["stats"]["realized_pp"]), rxs(r), dry=True)
               for r, y in zip(order, ys)):
            fmt = cand
            break

    for r, y in zip(order, ys):
        st = r["stats"]
        re, av = st["realized_pp"], st["available_pp"]
        # static -> oracle: a thin connecting line + an end-point tick
        bx.plot([re, av], [y, y], lw=1.3 * SC["ms"], color=GRAY, zorder=1,
                solid_capstyle="butt")
        bx.plot([av], [y], marker="|", ms=13 * SC["ms"], mew=2.0 * SC["ms"],
                color="#4D4D4D",
                ls="none", zorder=4)
        bx.barh(y, re, height=0.5, color="#0072B2", zorder=2)
        if not label_in_bar(re, y, fmt.format(re), rxs(r)):
            bx.text(re / 2, y - 0.22, f"+{re:.1f}", ha="center", va="top",
                    fontsize=FS["val"], color=INK, zorder=3)
        bx.text(av + hi * 0.018, y, f"+{av:.1f}", ha="left", va="center",
                fontsize=FS["val"], color="#4D4D4D")
        # router: marker placed at its gain-over-base position, label is the delta vs
        # static (so exceptions are immediately visible). With two routers, many rows
        # have close gains (e.g. 1.66 vs 1.50), so placing both at the same y would
        # overlap the markers/labels -> split the first above the row, the second
        # below. With a single router, keep the existing placement (y, y+0.30).
        ents = router.get(r["model"], []) if router else []
        for i, ((mt, g, _), (mk, col)) in enumerate(zip(ents, ROUTER_STYLE)):
            d = g - re
            dy = 0.0 if len(ents) < 2 else (0.155 if i == 0 else -0.155)
            up = len(ents) < 2 or i == 0
            bx.plot([g], [y + dy], marker=mk, ms=8 * SC["ms"], color=col, mec="white",
                    mew=1.2 * SC["ms"], ls="none", zorder=5)
            bx.text(g, y + (0.30 if len(ents) < 2 else dy + (0.17 if up else -0.17)),
                    f"{d:+.1f}", ha="center", va="bottom" if up else "top",
                    fontsize=FS["delta"], color=(NEG if d < 0 else col),
                    fontweight="bold" if d < 0 else "normal", zorder=5)
    bx.axvline(0, color=INK, lw=0.9, zorder=0)
    bx.set_yticks(ys)
    bx.set_yticklabels([MODEL_LABELS.get(r["model"], r["model"]) for r in order],
                       fontsize=FS["tick"])
    if xtick_step:   # widening the axis makes the auto locator split into fine 0.0/2.5/... ticks
        bx.xaxis.set_major_locator(MultipleLocator(xtick_step))
    bx.tick_params(axis="x", labelsize=FS["tick"] - 1)
    bx.set_xlabel(xlabel or BENCH_XLABEL[bench], fontsize=FS["xlabel"])
    has_router = any(router.get(r["model"]) for r in order) if router else False
    _title(bx, "Static composition, routing, and route-oracle performance"
           if has_router else "Static composition and route-oracle performance",
           "b", tmode)
    short = legend == "short"
    lab = lambda s, alt: alt if short else s
    handles = [Line2D([], [], marker="s", ms=8 * SC["ms"], color="#0072B2", ls="none",
                      label=lab("Static TA+Probe", "Static"))]
    seen = []
    for r in order:
        for (mt, _, _), (mk, col) in zip(router.get(r["model"], []) if router else [],
                                         ROUTER_STYLE):
            if mt in seen:
                continue
            seen.append(mt)
            handles.append(Line2D([], [], marker=mk, ms=7 * SC["ms"], color=col, mec="white",
                                  mew=1.0 * SC["ms"], ls="none",
                                  label=lab(ROUTER_LABEL.get(mt, mt), "Router")))
    handles.append(Line2D([], [], marker="|", ms=11 * SC["ms"], mew=2.0 * SC["ms"], color="#4D4D4D",
                          ls="none",
                          label=lab(ORACLE_LABEL.get(seen[0], "route oracle")
                                    if seen else "route oracle", "Oracle")))
    bx.legend(handles=handles,
              ncol=len(handles), frameon=False, fontsize=FS["legend"],
              loc="lower center", bbox_to_anchor=(0.5, 1.0),
              handlelength=1.0 if short else 1.1,
              columnspacing=0.9 if short else 1.2,
              handletextpad=0.4 if short else 0.5, borderaxespad=0.1)
    for s in ["top", "right", "left"]:
        bx.spines[s].set_visible(False)
    bx.tick_params(left=False)
    bx.set_axisbelow(True)
    bx.grid(axis="x", alpha=0.25, lw=0.5)


def _save(fig, out_path, rect=None):
    fig.tight_layout(pad=0.4, w_pad=1.0, **({"rect": rect} if rect else {}))
    for ext in ["png", "pdf"]:
        fig.savefig(f"{out_path}.{ext}", dpi=200, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print(f"✓ figure → {out_path}.{{png,pdf}}")


def make_figure(rows, bench, out_path, height=3.1, panels="ab", router=None,
                titles="auto", width=None, legend="full", xlabel=None,
                xtick_step=None):
    """panels: 'ab' (combined) | 'a' | 'b'. out_path is the prefix without extension.
    titles: 'auto' (combined=(a)/(b) prefix, standalone=no prefix) | 'none' (remove
    the in-figure title, for paper use with a caption only). width: override the
    standalone panel's width in inches."""
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    import matplotlib.pyplot as plt

    order = rows  # ascending base accuracy (weak->strong), weak on top
    ys = np.arange(len(order))[::-1]
    widths = {"a": 6.6, "b": 7.0}   # b reserves width for the in-bar label of short bars
    tmode = ("none" if titles == "none" else
             "letter" if panels == "ab" else "plain")
    if panels == "ab":
        fig, (ax, bx) = plt.subplots(
            1, 2, figsize=(width or 12.2, height),
            gridspec_kw={"width_ratios": [1.15, 1.0]})
        _panel_a(ax, order, ys, bench, tmode)
        _panel_b(bx, order, ys, bench, router, tmode, legend, xlabel, xtick_step)
    else:
        fig, cx = plt.subplots(1, 1, figsize=(width or widths[panels], height))
        (_panel_a(cx, order, ys, bench, tmode) if panels == "a"
         else _panel_b(cx, order, ys, bench, router, tmode, legend, xlabel,
                       xtick_step))
    _save(fig, out_path)


def make_bench_pair_figure(rows_by_bench, out_path, height=3.1, width=11.4,
                           titles="auto"):
    """For supplementary material: panel (a) side by side for both benchmarks.
    Left=RM-Bench, right=RewardBench2. The two panels' units differ (3x3 pair vs
    best-of-4 item), so n must not be compared directly, and RB2 binarizes Ties so it
    differs from the Table 1 canonical absolute value -- a caption noting this is
    required."""
    import matplotlib
    matplotlib.use("Agg")
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    import matplotlib.pyplot as plt

    tmode = "none" if titles == "none" else "letter"
    fig, axes = plt.subplots(1, 2, figsize=(width, height))
    for ax, letter, bench in zip(axes, "ab", ["rmbench", "rb2"]):
        rows = rows_by_bench[bench]
        ys = np.arange(len(rows))[::-1]
        _panel_a(ax, rows, ys, bench, tmode,
                 title={"rmbench": "RM-Bench (3×3 response pairs)",
                        "rb2": "RewardBench2 (best-of-4 items)"}[bench],
                 letter=letter, show_legend=False)
        # Panel letter below the x-axis label -- the caption always refers to
        # the two panels as (a)/(b), so show it even when the in-figure title
        # is suppressed (titles="none"); skip it when the title above the
        # panel already carries the same "(a)/(b)" prefix.
        if tmode != "letter":
            ax.annotate(f"({letter})", xy=(0.5, 0), xycoords="axes fraction",
                        xytext=(0, -34), textcoords="offset points",
                        ha="center", va="top", fontsize=FS["title"],
                        fontweight="bold", color=INK, annotation_clip=False)
    # The legend is shared by both panels -- shown once, at the top of the figure
    fig.legend(handles=seg_handles(), ncol=4, frameon=False, fontsize=FS["legend"],
               loc="upper center", bbox_to_anchor=(0.5, 1.0), handlelength=1.1,
               columnspacing=1.4, handletextpad=0.5)
    _save(fig, out_path, rect=(0, 0, 1, 0.93))


def write_supp(rows, bench, out_file):
    unit = ("RM-Bench pair (3×3, domain-macro)" if bench == "rmbench"
            else "RewardBench2 item (best-of-4 binary, subset-macro)")
    L = [f"# Complementarity supplementary table ({bench})",
         "",
         f"Unit: {unit}. base error = the base RM gets that unit wrong.",
         "realized = Acc_ens - Acc_base; available = Acc_oracle - Acc_base;",
         "unrealized = available - realized. delta-best-single = Acc_ens -",
         "max(Acc_TA, Acc_R_BP) (for reference). keeps/recovers = the fraction of that",
         "group where ens is correct; regression = the fraction of base-correct units",
         "where ens is wrong.",
         "TA direction: weak RM=und (lambda>0), strong RM=des (dedicated adapter, lambda<0) -- split20 pick.",
         "lambda_b*/lambda_b_e are the RM-Bench val20 gate pick (RB2 transfers them held-out)."]
    if bench == "rb2":
        L.append("Warning: RB2 binarizes every subset, including Ties, into best-of-4 -> "
                 "differs from Table 1's canonical (weighted Ties) absolute value "
                 "(a deliberate choice so the oracle can be defined per item).")
    L += ["",
          "| RM | TA(dir, λ) | base | TA | R_BP | ens | oracle | realized | available | unrealized | Δbest single | Both | TA only | Blend only | Neither | keeps TA-only | recovers blend-only | regression |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        st = r["stats"]
        p, m = st["overlap_pct"], st["macro_avg"]
        L.append(
            f"| {MODEL_LABELS.get(r['model'], r['model'])} "
            f"| {r['ta_dir']}, {r['ta_pick'].replace('corr_lam', '')} "
            f"| {m['base']:.2f} | {m['TA']:.2f} | {m['R_BP']:.2f} "
            f"| {m['ens_cur']:.2f} | {m['oracle_union']:.2f} "
            f"| {st['realized_pp']:+.2f} | {st['available_pp']:+.2f} "
            f"| {st['available_pp'] - st['realized_pp']:.2f} "
            f"| {st['realized_vs_single_pp']:+.2f} ({st['best_single']['which']}) "
            f"| {p['both']:.1f} | {p['ta_only']:.1f} | {p['blend_only']:.1f} "
            f"| {p['neither']:.1f} | {st['ens_fix_rate']['ta_only']:.1f}% "
            f"| {st['ens_fix_rate']['blend_only']:.1f}% | {st['regression_pct']:.1f}% |")
    L += ["", "See the numbers file for n(base errors) and per-unit counts."]
    Path(out_file).write_text("\n".join(L))
    print(f"✓ supp table → {out_file}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(PROBES))
    ap.add_argument("--bench", default="rmbench", choices=["rmbench", "rb2", "both"],
                    help="both=put both benchmarks' panel (a) in one figure (for "
                         "supplementary material). both only works with "
                         "--from-numbers (needs both benchmarks' numbers files)")
    ap.add_argument("--ta-dir", default="auto", choices=["auto", "und", "des"],
                    help="auto=canonical by RM strength (weak=und, strong=des)")
    ap.add_argument("--out-dir", default=str(ROOT / "results/analysis/complementarity_figure"))
    ap.add_argument("--no-fig", action="store_true")
    ap.add_argument("--height", type=float, default=3.1,
                    help="figure height in inches (smaller = flatter)")
    ap.add_argument("--panel", nargs="+", default=["ab"], choices=["ab", "a", "b"],
                    help="ab=combined, a/b=save panels separately (multiple values allowed)")
    ap.add_argument("--from-numbers", action="store_true",
                    help="re-render the figure only from the existing numbers[_bench].json, no recomputation")
    ap.add_argument("--router-table",
                    default=str(ROOT / "results/analysis/router_canonical_table.json"),
                    help="panel (b) router marker source (the canonical RM-Bench test80 domain-macro table)")
    ap.add_argument("--router-methods", nargs="*", default=["Router (TA/Blend)"],
                    help="router method name(s) to overlay (empty list = no overlay)")
    ap.add_argument("--titles", default="auto", choices=["auto", "none"],
                    help="auto=(a)/(b) prefix only when combined; none=remove the in-figure title (caption only)")
    ap.add_argument("--width", type=float, default=None,
                    help="override width in inches (e.g. for one-column rendering)")
    ap.add_argument("--fontscale", type=float, default=1.0,
                    help="uniform font-size multiplier (use <1 for narrow widths)")
    ap.add_argument("--legend", default="full", choices=["full", "short"],
                    help="short=abbreviate to Static/Router/Oracle (the caption carries the meaning)")
    ap.add_argument("--xlabel", default=None,
                    help="override the panel (b) x-axis text (for abbreviating at narrow widths)")
    ap.add_argument("--xtick-step", type=float, default=None,
                    help="fix the panel (b) x-axis tick spacing (prevents the auto locator from "
                         "splitting into fine 0.0/2.5/... ticks at wide widths; e.g. 5)")
    ap.add_argument("--suffix", default="", help="output filename suffix (for keeping variants)")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_fontscale(args.fontscale)
    sfx = "" if args.bench == "rmbench" else f"_{args.bench}"

    if args.bench == "both":
        if not args.from_numbers:
            ap.error("--bench both must be used together with --from-numbers "
                     "(generate each benchmark's numbers file first)")
        by = {}
        for b, s in [("rmbench", ""), ("rb2", "_rb2")]:
            src = out_dir / f"numbers{s}.json"
            by[b] = json.loads(src.read_text())["rows"]
            print(f"reusing {b} numbers -> {src} ({len(by[b])} models)")
        make_bench_pair_figure(by, str(out_dir / f"complementarity_overlap_both"
                                       f"{'_notitle' if args.titles == 'none' else ''}"
                                       f"{args.suffix}"),
                               height=args.height, width=args.width or 11.4,
                               titles=args.titles)
        return

    if args.from_numbers:
        src = out_dir / f"numbers{sfx}.json"
        rows = json.loads(src.read_text())["rows"]
        print(f"reusing numbers -> {src} ({len(rows)} models)")
        _emit_figures(rows, args, out_dir, sfx)
        return

    val_ids, test_ids = load_split()
    rows = []
    for model in args.models:
        ta_dir = DIRECTION.get(model, "und") if args.ta_dir == "auto" else args.ta_dir
        bundle = load_model(model, ta_dir, val_ids)
        if args.bench == "rb2" and bundle["rb2"][3] is None:
            print(f"[skip] {model}: insufficient RB2 TA flat coverage")
            continue
        st = compute_stats(args.bench, bundle, bundle["lb_bp"], bundle["lb_e"], test_ids)
        p = st["overlap_pct"]
        print(f"[{model:>13s}] {args.bench} TA {ta_dir} {bundle['tag']}  "
              f"λb*={bundle['lb_bp']}({bundle['pres_bp']}) "
              f"λb_e={bundle['lb_e']}({bundle['pres_e']})  gate-chk {bundle['gate_chk']}\n"
              f"{'':15s}base {st['macro_avg']['base']:5.2f}  errors n={st['n_base_err']:,}"
              f"/{st['n_unit']:,}  both {p['both']:4.1f} / TA {p['ta_only']:4.1f} / "
              f"blend {p['blend_only']:4.1f} / neither {p['neither']:4.1f}\n"
              f"{'':15s}realized {st['realized_pp']:+.2f}pp / available "
              f"{st['available_pp']:+.2f}pp ({st['realized_pp'] / st['available_pp'] * 100:.0f}%)  "
              f"[Δbest single {st['realized_vs_single_pp']:+.2f}pp ({st['best_single']['which']})]")
        rows.append({"model": model, "bench": args.bench, "ta_dir": ta_dir,
                     "ta_pick": bundle["tag"], "lb_bp": bundle["lb_bp"],
                     "lb_e": bundle["lb_e"],
                     "pres": {"bp": bundle["pres_bp"], "ens": bundle["pres_e"]},
                     "gate_check_vs_alt_schemes": bundle["gate_chk"], "stats": st})

    rows.sort(key=lambda r: r["stats"]["macro_avg"]["base"])   # weak->strong

    dump = {"_spec": {"bench": args.bench,
        "protocol": ("RM-Bench 3x3 pair domain-macro" if args.bench == "rmbench"
                     else "RB2 item best-of-4 binary subset-macro (Ties binarized)") +
                    "; base error=base RM is wrong; overlap micro % of base errors; "
                    "TA dir weak=und/strong=des(auto); lambda_b*/lambda_b_e = RM-Bench val20 gate "
                    "(transferred held-out to RB2); und is checked against ensemble_alt_schemes"},
        "rows": rows}
    (out_dir / f"numbers{sfx}.json").write_text(json.dumps(dump, ensure_ascii=False, indent=1))
    print(f"✓ numbers → {out_dir}/numbers{sfx}.json")

    write_supp(rows, args.bench, out_dir / f"supp_table{sfx}.md")
    _emit_figures(rows, args, out_dir, sfx)


def _emit_figures(rows, args, out_dir, sfx):
    if args.no_fig:
        return
    router = None
    if args.router_methods and args.bench == "rmbench":
        router = load_router_gains(args.router_table, args.router_methods,
                                   {r["model"] for r in rows})
        for r in rows:
            for mt, g, b in router.get(r["model"], []):
                d = b - r["stats"]["macro_avg"]["base"]
                flag = "" if abs(d) < 0.05 else f"  ⚠ base mismatch {d:+.2f}pp"
                print(f"[router] {r['model']:>13s} {mt:<20s} {g:+.2f}pp "
                      f"(vs ens {r['stats']['realized_pp']:+.2f}){flag}")
    elif args.router_methods:
        print(f"[router] {args.bench}: no canonical router table -> skipping overlay")
    tsfx = ("_notitle" if args.titles == "none" else "") + args.suffix
    for p in args.panel:
        name = (f"complementarity{sfx}" if p == "ab"
                else f"complementarity_{p}{sfx}") + tsfx
        make_figure(rows, args.bench, str(out_dir / name), height=args.height,
                    panels=p, router=router, titles=args.titles,
                    width=args.width, legend=args.legend, xlabel=args.xlabel,
                    xtick_step=args.xtick_step)


if __name__ == "__main__":
    main()
