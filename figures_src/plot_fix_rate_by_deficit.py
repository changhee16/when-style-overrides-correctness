#!/usr/bin/env python3
"""Correction rate by base-margin deficit -- main-text margin figure + supplementary (CPU only).

Supports the main-text claim "weight editing primarily reaches near-boundary
errors". The score / TA-arm / lambda_b* definitions are shared verbatim with
the canonical build_complementarity_figure.load_model (TA direction = the
RM-strength convention: weak RM = undesired, strong RM = desired, with a
dedicated adapter; lambda_b* = the RM-Bench val20 sequential-relaxation
gate). Warning: this differs from analyze_worst_case.py's 'corr' (undesired
for every model) -- here, the desired direction is canonical for the
Skywork family.

Formulas (all scores are benchmark-z-normed, per RM-Bench test80 3x3 pair):
  m_X(pair)  = X(chosen) - X(rejected),  X in {base, TA, R_BP, probe}
  R_BP       = (1-lambda_b*)*z_B + lambda_b**z_P
  base error = { pair : m_base <= 0 },  deficit = -m_base >= 0
  bin        = within-model deficit quantile (default quartile, base errors only)
  rescue rate(bin, X) = |{pair in bin : m_X > 0}| / |bin|
  macro curve = simple mean across models (reward scales differ, so raw
                deficits are never summed across models)

Outputs:
  {out}/fix_rate_by_deficit.{pdf,png}        main text: TA vs Base+Probe,
                                             thin per-model lines + a bold 4-model macro line
  {out}/fix_rate_by_deficit_supp.{pdf,png}   supplementary: 4 panels per model x 3 methods (+probe-only)
  {out}/fix_rate_by_deficit.json             all numbers + bin edges + n

Usage:
  python figures_src/plot_fix_rate_by_deficit.py
  python figures_src/plot_fix_rate_by_deficit.py --models fullhs3 fairx --n-bins 5
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.transforms as mtransforms

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.selection_protocol import load_split  # noqa: E402
from figures_src.build_complementarity_figure import DIRECTION, MODEL_LABELS, load_model  # noqa: E402

# colors: same Okabe-Ito palette as the complementarity figure (TA=orange,
# Base+Probe=sky, probe-only=green). Passes the validator's 6-check (light) --
# see build_complementarity_figure.
COLORS = {"ta": "#E69F00", "bp": "#56B4E9", "probe": "#009E73", "tap": "#CC79A7"}
LABELS = {"ta": "Correctness TA", "bp": "Base+Probe", "probe": "Probe only",
          "tap": "TA+Probe"}
METHOD_KEYS = ["ta", "bp", "probe", "tap"]
INK, MUT = "#1a1a1a", "#666666"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})


def pair_margins(bundle, test_ids):
    """m_X arrays per RM-Bench test80 3x3 pair (X in base/ta/bp/probe)."""
    meta, zB, zP, zT = bundle["rm"]
    r_bp = (1 - bundle["lb_bp"]) * zB + bundle["lb_bp"] * zP
    ens = (1 - bundle["lb_e"]) * zT + bundle["lb_e"] * zP   # TA+probe ensemble
    idx = {}
    for k, m in enumerate(meta):
        e = idx.setdefault(m["id"], {"c": {}, "r": {}})
        e["c" if m["role"] == "chosen" else "r"][m["ri"]] = k
    cols = {x: [] for x in ["base"] + METHOD_KEYS}
    smap = [("base", zB), ("ta", zT), ("bp", r_bp), ("probe", zP), ("tap", ens)]
    for pid in test_ids:
        e = idx[pid]
        for a in range(3):
            for b in range(3):
                c, r = e["c"][a], e["r"][b]
                for x, s in smap:
                    cols[x].append(float(s[c] - s[r]))
    return {x: np.asarray(v) for x, v in cols.items()}


def deficit_bins(M, n_bins):
    """Within-model quantile bins over base errors only -> rescue rate per method."""
    fail = M["base"] <= 0
    deficit = -M["base"][fail]
    edges = np.quantile(deficit, np.linspace(0, 1, n_bins + 1)[1:-1])
    binid = np.digitize(deficit, edges)          # 0..n_bins-1
    out = {"n_base_err": int(fail.sum()), "edges": edges.tolist(), "bins": []}
    for qi in range(n_bins):
        sel = binid == qi
        row = {"n": int(sel.sum()), "deficit_mean": float(deficit[sel].mean())}
        for x in METHOD_KEYS:
            row[x] = float((M[x][fail][sel] > 0).mean())
        out["bins"].append(row)
    return out


def signed_accuracy(M, n_bins):
    """Net accuracy per method, splitting all pairs into within-model signed-margin quantiles."""
    mb = M["base"]
    edges = np.quantile(mb, np.linspace(0, 1, n_bins + 1)[1:-1])
    binid = np.clip(np.digitize(mb, edges), 0, n_bins - 1)
    out = {"bins": []}
    for i in range(n_bins):
        sel = binid == i
        row = {"n": int(sel.sum()), "m_base_mean": float(mb[sel].mean())}
        for x in METHOD_KEYS:
            row[x] = float((M[x][sel] > 0).mean())
        out["bins"].append(row)
    return out


def draw_curves(ax, res, methods, n_bins):
    """Thin per-model lines + a bold macro line."""
    xs = np.arange(1, n_bins + 1)
    for x in methods:
        for model, r in res.items():
            ax.plot(xs, [100 * b[x] for b in r["bins"]], color=COLORS[x],
                    lw=0.9, alpha=0.35, zorder=2)
        macro = [100 * np.mean([r["bins"][qi][x] for r in res.values()])
                 for qi in range(n_bins)]
        ax.plot(xs, macro, color=COLORS[x], lw=2.2, marker="o", ms=4.5,
                markeredgecolor="white", markeredgewidth=0.8,
                label=LABELS[x], zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"Q{i}" for i in xs] if n_bins == 4
                       else [str(i) for i in xs])
    ax.set_ylim(0, None)
    ax.grid(axis="y", alpha=0.25, lw=0.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["fullhs3", "fairx", "skywork_llama", "skywork_qwen"])
    ap.add_argument("--n-bins", type=int, default=4)
    ap.add_argument("--netacc-bins", type=int, default=10,
                    help="number of quantiles for the signed-margin net-accuracy figure")
    ap.add_argument("--netacc-methods", nargs="+", default=["ta", "probe"],
                    choices=["ta", "bp", "probe", "tap"],
                    help="methods to draw in the crossover figure (default TA vs Probe)")
    ap.add_argument("--netacc-figsize", nargs=2, type=float, default=[7.0, 2.7],
                    help="crossover figure (width height) in inches -- raise width to widen it")
    ap.add_argument("--netacc-xlim", nargs=2, type=float, default=None,
                    help="crossover x-axis range (e.g. -1.3 3.0) -- for zooming into a boundary")
    ap.add_argument("--netacc-tag", default="",
                    help="crossover filename tag (fix_rate_netacc_crossover{tag}{_thin})")
    ap.add_argument("--netacc-legend", default="inside",
                    choices=["inside", "top"],
                    help="legend position: inside=lower right, top=one row above the axes")
    ap.add_argument("--netacc-thin-alpha", type=float, default=0.28,
                    help="opacity of the thin per-model lines (0.4 recommended for 1-column)")
    ap.add_argument("--netacc-annot", nargs=2, default=None,
                    metavar=("LEFT", "RIGHT"),
                    help="left/right annotation text (use '' to omit one side). "
                         "Defaults to text matched to --netacc-methods if not given")
    ap.add_argument("--netacc-annot-y", nargs=2, type=float, default=[0.06, 0.30],
                    metavar=("LEFT", "RIGHT"),
                    help="y position of the left/right annotations (axes fraction)")
    ap.add_argument("--netacc-xlabel", default="Base RM margin  (incorrect ← 0 → correct)",
                    help="crossover x-axis label")
    ap.add_argument("--netacc-margin-signs", action="store_true",
                    help="label m_R<0 / m_R>0 just inside the axis on either side of the zero line")
    ap.add_argument("--netacc-tickfont", type=float, default=8.0,
                    help="crossover tick label font size (7 recommended for narrow figures)")
    ap.add_argument("--out-dir", default="results/a6000/analysis/figs")
    args = ap.parse_args()

    val_ids, test_ids = load_split()
    res = {}
    for model in args.models:
        bundle = load_model(model, DIRECTION[model], val_ids)
        M = pair_margins(bundle, test_ids)
        res[model] = deficit_bins(M, args.n_bins)
        res[model]["netacc"] = signed_accuracy(M, args.netacc_bins)
        res[model]["ta_dir"] = DIRECTION[model]
        res[model]["lb_bp"] = bundle["lb_bp"]
        print(f"[{model}] dir={DIRECTION[model]} λb*={bundle['lb_bp']} "
              f"n_err={res[model]['n_base_err']} "
              + " ".join(f"Q{i+1}:ta={100*b['ta']:.1f}/bp={100*b['bp']:.1f}"
                         f"/pr={100*b['probe']:.1f}"
                         for i, b in enumerate(res[model]["bins"])))

    out = ROOT / args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    nb = args.n_bins

    # ---- main text: TA vs Base+Probe, one-column ----
    fig, ax = plt.subplots(figsize=(3.35, 2.5))
    draw_curves(ax, res, ["ta", "bp"], nb)
    ax.set_xlabel("Initial margin deficit (within-model quantile)",
                  fontsize=8, color=INK)
    ax.set_ylabel("Correction rate (%)", fontsize=8, color=INK)
    ax.text(0.02, -0.26, "near boundary", transform=ax.transAxes,
            fontsize=6.5, color=MUT, ha="left")
    ax.text(0.98, -0.26, "strongly incorrect", transform=ax.transAxes,
            fontsize=6.5, color=MUT, ha="right")
    ax.legend(loc="upper right", fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(out / f"fix_rate_by_deficit.{ext}", dpi=300,
                    bbox_inches="tight")
    plt.close(fig)

    # ---- supplementary: per-model panels x 3 methods ----
    ncol = min(4, len(args.models))
    nrow = -(-len(args.models) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(1.9 * ncol + 0.4, 2.0 * nrow),
                             sharey=True, squeeze=False)
    xs = np.arange(1, nb + 1)
    for i, model in enumerate(args.models):
        ax = axes[i // ncol][i % ncol]
        for x in ["ta", "bp", "probe"]:
            ax.plot(xs, [100 * b[x] for b in res[model]["bins"]],
                    color=COLORS[x], lw=1.6, marker="o", ms=3.5,
                    markeredgecolor="white", markeredgewidth=0.6,
                    label=LABELS[x])
        ax.set_title(MODEL_LABELS.get(model, model), fontsize=8, color=INK)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"Q{i}" for i in xs] if nb == 4
                           else [str(i) for i in xs], fontsize=7)
        ax.set_ylim(0, None)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        if i % ncol == 0:
            ax.set_ylabel("Correction rate (%)", fontsize=8)
        ax.set_xlabel("Deficit quantile", fontsize=7.5, color=MUT)
    for j in range(len(args.models), nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7.5,
               frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(out / f"fix_rate_by_deficit_supp.{ext}", dpi=300,
                    bbox_inches="tight")
    plt.close(fig)

    # ---- crossover: signed-margin net accuracy (TA vs probe) ----
    # Bakes both versions (with and without the thin per-model lines) together.
    nab = args.netacc_bins
    xmb = [np.mean([res[m]["netacc"]["bins"][i]["m_base_mean"]
                    for m in args.models]) for i in range(nab)]  # macro x

    if args.netacc_annot is not None:   # turn the CLI's literal "\n" into an actual newline
        annot_l, annot_r = (s.replace("\\n", "\n") for s in args.netacc_annot)
    elif "ta" in args.netacc_methods:
        annot_l = "TA cannot reach\ndeep errors"
        annot_r = "probe breaks\nconfident-correct"
    else:
        annot_l = "probe fixes\ndeep errors"
        annot_r = "probe breaks\nconfident-correct"

    def draw_netacc(thin, suffix):
        fig, ax = plt.subplots(figsize=tuple(args.netacc_figsize))
        ax.axvline(0, color=MUT, lw=1.0, ls="--", zorder=1)
        for x in args.netacc_methods:
            if thin:
                for model in args.models:
                    xm = [res[model]["netacc"]["bins"][i]["m_base_mean"]
                          for i in range(nab)]
                    ax.plot(xm, [100 * res[model]["netacc"]["bins"][i][x]
                                 for i in range(nab)],
                            color=COLORS[x], lw=0.9,
                            alpha=args.netacc_thin_alpha, zorder=2)
            macro = [100 * np.mean([res[m]["netacc"]["bins"][i][x]
                                    for m in args.models]) for i in range(nab)]
            ax.plot(xmb, macro, color=COLORS[x], lw=2.3, marker="o", ms=4.5,
                    markeredgecolor="white", markeredgewidth=0.8,
                    label=LABELS[x], zorder=3)
        ax.set_xlabel(args.netacc_xlabel, fontsize=8, color=INK)
        ax.set_ylabel("Accuracy (%)", fontsize=8, color=INK)
        ax.set_ylim(0, 103)
        if args.netacc_xlim:
            ax.set_xlim(*args.netacc_xlim)
        ax.tick_params(labelsize=args.netacc_tickfont)
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        if args.netacc_margin_signs:   # mark the sign on either side of the zero line, just inside the axis (x=data, y=axes)
            tr = mtransforms.blended_transform_factory(ax.transData,
                                                       ax.transAxes)
            dx = 0.02 * (ax.get_xlim()[1] - ax.get_xlim()[0])
            ax.text(-dx, 0.03, r"$m_R\!<\!0$", transform=tr, fontsize=6.3,
                    color=MUT, ha="right", va="bottom")
            ax.text(dx, 0.03, r"$m_R\!>\!0$", transform=tr, fontsize=6.3,
                    color=MUT, ha="left", va="bottom")
        if annot_l:
            ax.text(0.015, args.netacc_annot_y[0], annot_l, transform=ax.transAxes,
                    fontsize=6.3, color=MUT, va="bottom", ha="left")
        if annot_r:
            ax.text(0.985, args.netacc_annot_y[1], annot_r, transform=ax.transAxes,
                    fontsize=6.3, color=MUT, va="bottom", ha="right")
        if args.netacc_legend == "top":
            ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0),
                      ncol=len(args.netacc_methods), fontsize=7,
                      frameon=False, handlelength=1.6, columnspacing=1.2,
                      handletextpad=0.5, borderpad=0.0)
        else:
            ax.legend(loc="lower right", fontsize=7, frameon=False)
        fig.tight_layout()
        tag = args.netacc_tag
        for ext in ["pdf", "png"]:
            fig.savefig(out / f"fix_rate_netacc_crossover{tag}{suffix}.{ext}",
                        dpi=300, bbox_inches="tight")
        plt.close(fig)

    draw_netacc(thin=False, suffix="")            # main text: macro only
    draw_netacc(thin=True, suffix="_thin")        # includes the thin per-model lines

    (out / "fix_rate_by_deficit.json").write_text(json.dumps({
        "formula": {"margin": "m_X = X(chosen) - X(rejected), z-normed",
                    "R_BP": "(1-lb*)*z_B + lb**z_P (val20 gate)",
                    "deficit": "-m_base over base errors (m_base<=0)",
                    "bins": f"within-model {args.n_bins}-quantile",
                    "rescue": "P(m_X>0 | bin)",
                    "macro": "unweighted model mean per bin"},
        "split": "test80", "ta_direction": DIRECTION, "results": res,
    }, indent=2))
    print(f"saved → {out}/fix_rate_by_deficit.{{pdf,png,json}} + _supp")


if __name__ == "__main__":
    main()
