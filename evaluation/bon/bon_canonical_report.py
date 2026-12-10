#!/usr/bin/env python3
"""Canonical BoN report — 4 RM × 2 dataset, fixed to a single final configuration for the paper.

This file is the single canonical source for "which scored file / probe / corr
direction / λ was used." It removes the earlier problem where n_sweep JSON
files were distinguished only by filename suffix, making the configuration
hard to track.

Finalized conventions (2026-07-23):
  - probe(standalone) / blend probe: the same artifact probe recorded in the
    Excel (split20) log
    * fullhs3 standalone uses the alpha_0p1/layer_29 re-scored version, not
      the root layer_29.pt (α=0.3)
  - correctness TA direction: branches by RM strength (rm-strength taxonomy)
    * weak RM (fullhs3, fairx) = undesired (positive λ = subtract undesired)
    * strong RM (skywork llama/qwen) = desired (negative λ = add desired, via
      a desired-only head-patched adapter)
  - scoring: LLM judge (rule-based scoring is excluded from the canonical
    setup because it produces errors correlated with style)

Formula (identical to bon_method_scores.compute_method_scores; z is computed
over the full dataset pool):
  z(x) = (x - mean_pool(x)) / std_pool(x)
  base        = z_R
  probe       = z_P(standalone)
  blend       = (1-λ_b)·z_R + λ_b·z_P(blend probe)
  corr        = z_TA
  ta_ensemble = z_TA - λ_e·(z_TA - z_P(blend probe))
  BoN pick    = argmax over the n sampled candidates

Usage:
    python evaluation/bon/bon_canonical_report.py --stage all
    python evaluation/bon/bon_canonical_report.py --stage plot --dataset gsm8k
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DATASETS = {
    "gsm8k": dict(
        label="GSM8K",
        ds_arg="gsm8k_llm",
        root="results/bon_gsm8k_analysis",
        gen="results/bon_gsm8k/llama3_gsm8k_test_n64_t1p0.jsonl",
        llm="results/bon_gsm8k_analysis/llm_graded_correctness.jsonl",
        stem="results/bon_gsm8k/llama3_gsm8k_test_n64_t1p0",
    ),
    "popqa": dict(
        label="PopQA",
        ds_arg="popqa_llm",
        root="results/bon_popqa_analysis",
        gen="results/bon_popqa/llama3_popqa_test_n64_t1p1.jsonl",
        llm="results/bon_popqa_analysis/llm_graded_correctness.jsonl",
        stem="results/bon_popqa/llama3_popqa_test_n64_t1p1",
    ),
}

# scored/blend/corr are suffixes relative to {stem}. corr_tag is the scores key inside that file.
MODELS = {
    "fullhs3": dict(
        label="HelpSteer3 RM", full="Llama-3.1-8B + HelpSteer3 (trained from scratch for this paper)",
        strength="weak", direction="undesired",
        scored="_scored_probeL29a0p1.jsonl", blend="_scored_blendprobe.jsonl",
        corr="_corr_lam07.jsonl", corr_tag="correctness_lam0.7", corr_lam="+0.7",
        lam_blend=0.5, lam_ta=0.3,
        probe="L29 α=0.1", blend_probe="L25 α=0.07",
    ),
    "fairx": dict(
        label="FsfairX-LLaMA3-RM-v0.1", full="sfairXC/FsfairX-LLaMA3-RM-v0.1",
        strength="weak", direction="undesired",
        scored="_fairx_scored.jsonl", blend="_fairx_scored_blendprobe.jsonl",
        corr="_fairx_corr_lam15.jsonl", corr_tag="correctness_lam1.5", corr_lam="+1.5",
        lam_blend=0.7, lam_ta=0.4,
        probe="L31 α=0.1", blend_probe="L30 α=0.03",
    ),
    "skyllama": dict(
        label="Skywork-Reward-V2-Llama-3.1-8B", full="Skywork/Skywork-Reward-V2-Llama-3.1-8B",
        strength="strong", direction="desired",
        scored="_skyllama_scored.jsonl", blend="_skyllama_scored_blendprobe.jsonl",
        corr="_skyllama_corr_des01.jsonl", corr_tag="correctness_lam-0.1", corr_lam="-0.1",
        lam_blend=0.4, lam_ta=0.25,
        probe="L30 α=0.3", blend_probe="L20 α=0.1",
    ),
    "skyqwen": dict(
        label="Skywork-Reward-V2-Qwen3-8B", full="Skywork/Skywork-Reward-V2-Qwen3-8B",
        strength="strong", direction="desired",
        scored="_skyqwen_scored.jsonl", blend="_skyqwen_scored_blendprobe.jsonl",
        corr="_skyqwen_corr_des07.jsonl", corr_tag="correctness_lam-0.7", corr_lam="-0.7",
        lam_blend=0.2, lam_ta=0.5,
        probe="L35 α=0.1", blend_probe="L35 α=0",
    ),
}

METHODS = ["base", "probe", "blend", "corr", "ta_ensemble"]
METHOD_LABELS = {"base": "Base RM", "probe": "Probe only", "blend": "Base+probe blend",
                 "corr": "Correctness TA", "ta_ensemble": "TA+probe ensemble"}
# repo-standard palette (Okabe-Ito, CVD-safe) — same mapping as existing report figures
PALETTE = {"base": "#E69F00", "probe": "#0072B2", "blend": "#009E73",
           "corr": "#D55E00", "ta_ensemble": "#CC79A7"}
N_VALUES = [1, 2, 4, 8, 16, 32, 64]
INK, MUTED = "#1a1a1a", "#6b6b6b"


def out_json(ds_key, model):
    return ROOT / DATASETS[ds_key]["root"] / f"n_sweep_canonical_{model}.json"


def run_sweep(ds_key, model, n_bootstrap):
    d, m = DATASETS[ds_key], MODELS[model]
    stem = str(ROOT / d["stem"])
    cmd = [sys.executable, str(ROOT / "evaluation/bon/bon_n_sweep.py"),
           "--dataset", d["ds_arg"],
           "--gen", str(ROOT / d["gen"]),
           "--llm-graded", str(ROOT / d["llm"]),
           "--scored", stem + m["scored"],
           "--scored-blend", stem + m["blend"],
           "--scored-corr", stem + m["corr"],
           "--corr-tag", m["corr_tag"],
           "--lam-blend", str(m["lam_blend"]),
           "--lam-ta-ensemble", str(m["lam_ta"]),
           "--n-values", *[str(x) for x in N_VALUES],
           "--n-bootstrap", str(n_bootstrap),
           "--query-bootstrap",  # also resample queries (with replacement) so the CI doesn't collapse to 0 at N=64
           "--out", str(out_json(ds_key, model))]
    print(f"[sweep] {ds_key}/{model} ({m['direction']})")
    subprocess.run(cmd, check=True, cwd=str(ROOT))


def load(ds_key, model):
    return json.loads(out_json(ds_key, model).read_text())["results"]


def _setup_font():
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    for f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",):
        if Path(f).exists():
            fm.fontManager.addfont(f)
            plt.rcParams["font.family"] = fm.FontProperties(fname=f).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False


def plot_combined(ds_key):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _setup_font()

    d = DATASETS[ds_key]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6), sharex=True)
    for ax, (model, m) in zip(axes.flat, MODELS.items()):
        r = load(ds_key, model)
        ns = sorted(int(n) for n in r["base"])
        for meth in METHODS:
            acc = [r[meth][str(n)] for n in ns]
            ax.plot(ns, [x["acc_mean"] for x in acc], marker="o", ms=4, lw=2,
                    color=PALETTE[meth], label=METHOD_LABELS[meth])
            ax.fill_between(ns, [x["acc_ci"][0] for x in acc], [x["acc_ci"][1] for x in acc],
                            color=PALETTE[meth], alpha=0.12, lw=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns); ax.set_xticklabels(ns)
        tag = f"TA: {m['direction']} (λ={m['corr_lam']})  ·  probe {m['probe']}"
        ax.set_title(f"{m['label']}  [{m['strength']} RM]\n{tag}", fontsize=10, color=INK)
        ax.grid(alpha=0.25); ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("N (candidates)", fontsize=10, color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("BoN accuracy (%)", fontsize=10, color=MUTED)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, 0.955), fontsize=10)
    fig.suptitle(f"Downstream Best-of-N — {d['label']} (canonical setting, LLM-graded)",
                 fontsize=13.5, fontweight="bold", color=INK, y=0.995)
    fig.text(0.5, 0.005,
             "pool N=64, bootstrap mean with 95% CI · TA direction by RM strength "
             "(weak→undesired, strong→desired) · probe/λ = split20 selection",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.018, 1, 0.925))
    out = ROOT / d["root"] / "figs" / "n_sweep_canonical_4models.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"✓ {out}")


def plot_delta(ds_key, metric="acc"):
    """Δ vs base + paired 95% CI — the absolute curves let the common N-scaling
    trend dominate the y-axis, hiding 1-4pp differences between methods, so we
    look at the difference with that common component removed instead."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _setup_font()

    d = DATASETS[ds_key]
    mkey, ckey = (f"d{metric}_mean", f"d{metric}_ci")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6), sharex=True)
    for ax, (model, m) in zip(axes.flat, MODELS.items()):
        r = load(ds_key, model)
        ns = sorted(int(n) for n in r["base"])
        ax.axhline(0, color="#999", lw=1.5, ls="--", zorder=1)
        for meth in METHODS:
            if meth == "base":
                continue
            e = [r[meth][str(n)] for n in ns]
            if mkey not in e[0]:
                raise SystemExit("missing paired Δ — rerun bon_canonical_report.py --stage sweep")
            ax.plot(ns, [x[mkey] for x in e], marker="o", ms=4, lw=2,
                    color=PALETTE[meth], label=METHOD_LABELS[meth], zorder=3)
            ax.fill_between(ns, [x[ckey][0] for x in e], [x[ckey][1] for x in e],
                            color=PALETTE[meth], alpha=0.15, lw=0, zorder=2)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns); ax.set_xticklabels(ns)
        ax.set_title(f"{m['label']}  [{m['strength']} RM]\n"
                     f"TA: {m['direction']} (λ={m['corr_lam']})", fontsize=10, color=INK)
        ax.grid(alpha=0.25); ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    unit = "accuracy" if metric == "acc" else "verbose-wrong rate"
    better = "higher is better" if metric == "acc" else "lower is better"
    for ax in axes[1]:
        ax.set_xlabel("N (candidates)", fontsize=10, color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"Δ {unit} vs Base RM (pp)", fontsize=10, color=MUTED)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.955), fontsize=10)
    fig.suptitle(f"Downstream BoN — Δ vs Base RM, {d['label']} (canonical, LLM-graded)",
                 fontsize=13.5, fontweight="bold", color=INK, y=0.995)
    fig.text(0.5, 0.005,
             f"dashed 0 = Base RM · band = paired 95% CI (difference within the same "
             f"bootstrap subsample, narrower than a marginal CI) · {better}",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.018, 1, 0.925))
    out = ROOT / d["root"] / "figs" / f"n_sweep_canonical_delta_{metric}.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"✓ {out}")


def plot_forest(n_at=64, metric="acc"):
    """Effect-size forest plot at a single N — Δ and paired CI for 4 models ×
    4 methods on one figure.

    Curves are hard to read against the N-trend, and tables don't make
    significance visually obvious. A forest plot, judged directly by whether
    it crosses the zero line, is the most direct format for "is there really
    a difference"."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _setup_font()

    mkey, ckey = f"d{metric}_mean", f"d{metric}_ci"
    plot_methods = [m for m in METHODS if m != "base"]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.2), sharey=True)

    ylabels, ypos = [], []
    for mi, (model, m) in enumerate(MODELS.items()):
        for mj, meth in enumerate(plot_methods):
            ypos.append(mi * (len(plot_methods) + 1) + mj)
            ylabels.append(METHOD_LABELS[meth])
    ymax = max(ypos)

    for ax, (ds_key, d) in zip(axes, DATASETS.items()):
        ax.axvline(0, color="#666", lw=1.5, ls="--", zorder=1)
        k = 0
        for mi, (model, m) in enumerate(MODELS.items()):
            r = load(ds_key, model)
            for meth in plot_methods:
                e = r[meth][str(n_at)]
                y = ymax - ypos[k]
                lo, hi = e[ckey]
                sig = lo > 0 or hi < 0
                ax.errorbar(e[mkey], y, xerr=[[e[mkey] - lo], [hi - e[mkey]]],
                            fmt="o", ms=7 if sig else 6, lw=2, capsize=3,
                            color=PALETTE[meth], zorder=3,
                            markerfacecolor=PALETTE[meth] if sig else "white",
                            markeredgecolor=PALETTE[meth], markeredgewidth=2)
                k += 1
            if mi < len(MODELS) - 1:
                sep = ymax - (mi * (len(plot_methods) + 1) + len(plot_methods) - 0.5) - 0.5
                ax.axhline(sep, color="#ddd", lw=1)
        ax.set_title(d["label"], fontsize=12, fontweight="bold", color=INK)
        ax.set_xlabel(f"Δ {'accuracy' if metric == 'acc' else 'verbose-wrong'} vs Base RM (pp)",
                      fontsize=10, color=MUTED)
        ax.grid(axis="x", alpha=0.25); ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED, labelsize=9)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)

    axes[0].set_yticks([ymax - y for y in ypos])
    axes[0].set_yticklabels(ylabels, fontsize=9)
    axes[0].set_ylim(-1, ymax + 1)
    # place model names as group labels outside the plot on the left
    for mi, (model, m) in enumerate(MODELS.items()):
        ycen = ymax - (mi * (len(plot_methods) + 1) + (len(plot_methods) - 1) / 2)
        axes[0].text(-0.42, ycen, f"{m['label']}\n[{m['strength']}, TA {m['direction']}]",
                     transform=axes[0].get_yaxis_transform(), ha="right", va="center",
                     fontsize=9.5, fontweight="bold", color=INK)

    fig.suptitle(f"Effect size at N={n_at} — Δ vs Base RM with paired 95% CI",
                 fontsize=13.5, fontweight="bold", color=INK)
    fig.text(0.5, 0.012,
             "filled marker = CI excludes 0 (significant) · empty marker = not significant · "
             "CI is the paired difference from a query+candidate double bootstrap",
             ha="center", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0.13, 0.03, 1, 0.95))
    out = ROOT / DATASETS["gsm8k"]["root"] / "figs" / f"bon_forest_N{n_at}_{metric}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ {out}")


def render_tables(ds_key):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _setup_font()

    d = DATASETS[ds_key]
    for model, m in MODELS.items():
        r = load(ds_key, model)
        ns = sorted(int(n) for n in r["base"])
        vals = [[r[meth][str(n)]["acc_mean"] for n in ns] for meth in METHODS]
        best = [max(range(len(METHODS)), key=lambda i: vals[i][j]) for j in range(len(ns))]

        fig, ax = plt.subplots(figsize=(8.8, 2.7))
        ax.axis("off")
        t = ax.table(cellText=[[f"{v:.2f}" for v in row] for row in vals],
                     rowLabels=[METHOD_LABELS[x] for x in METHODS],
                     colLabels=[f"N={n}" for n in ns],
                     cellLoc="center", rowLoc="center", loc="center")
        t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1.0, 1.5)
        for j, bi in enumerate(best):
            if ns[j] == 1:
                continue
            t[bi + 1, j].set_text_props(fontweight="bold")
            t[bi + 1, j].set_facecolor("#fff3c4")
        for j in range(len(ns)):
            t[0, j].set_text_props(fontweight="bold"); t[0, j].set_facecolor("#e8e8e8")
        for i in range(len(METHODS)):
            t[i + 1, -1].set_text_props(fontweight="bold")

        ax.set_title(f"BoN accuracy (%) vs N — {m['label']}  ({d['label']})",
                     fontsize=12, color=INK, pad=18)
        fig.text(0.5, 0.03,
                 f"{m['full']} · TA {m['direction']} λ={m['corr_lam']} · probe {m['probe']}, "
                 f"blend probe {m['blend_probe']} λ_b={m['lam_blend']}, λ_e={m['lam_ta']} · "
                 f"LLM-graded, pool N=64, bootstrap mean. Bold/yellow = best per N.",
                 ha="center", fontsize=6.8, color=MUTED)
        out = ROOT / d["root"] / "figs" / f"bon_acc_table_canonical_{model}.png"
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"✓ {out}")


def write_summary():
    lines = ["# Canonical BoN summary (N=64, LLM-graded)", "",
             "Settings: probe/λ = split20-selected values, TA direction = by RM strength "
             "(weak→undesired, strong→desired), scoring = LLM judge.", ""]
    rows = []
    for ds_key, d in DATASETS.items():
        lines.append(f"## {d['label']}")
        lines.append("")
        lines.append("| Model | strength | TA dir (λ) | " +
                     " | ".join(METHOD_LABELS[x] for x in METHODS) + " | best |")
        lines.append("|---|---|---|" + "---|" * (len(METHODS) + 1))
        for model, m in MODELS.items():
            r = load(ds_key, model)
            v = {x: r[x]["64"]["acc_mean"] for x in METHODS}
            top = max(v, key=v.get)
            lines.append(f"| {m['label']} | {m['strength']} | {m['direction']} ({m['corr_lam']}) | "
                         + " | ".join(f"{v[x]:.2f}" + ("**" if x == top else "") for x in METHODS)
                         + f" | {METHOD_LABELS[top]} |")
            rows.append(dict(dataset=d["label"], model=model, strength=m["strength"],
                             direction=m["direction"], corr_lam=m["corr_lam"],
                             **{x: round(v[x], 2) for x in METHODS},
                             vw_base=round(r["base"]["64"]["vw_mean"], 2),
                             vw_blend=round(r["blend"]["64"]["vw_mean"], 2),
                             best=top))
        lines.append("")
        # paired Δ table — point estimates alone don't show significance, so CI is included (★ = CI excludes 0)
        for metric, unit in (("acc", "accuracy"), ("vw", "verbose-wrong")):
            lines.append(f"**Δ {unit} vs Base RM** (paired 95% CI, ★ = significant)")
            lines.append("")
            lines.append("| Model | " + " | ".join(METHOD_LABELS[x] for x in METHODS[1:]) + " |")
            lines.append("|---|" + "---|" * (len(METHODS) - 1))
            for model, m in MODELS.items():
                r = load(ds_key, model)
                cells = []
                for x in METHODS[1:]:
                    e = r[x]["64"]
                    lo, hi = e[f"d{metric}_ci"]
                    star = "★" if (lo > 0 or hi < 0) else ""
                    cells.append(f"{e[f'd{metric}_mean']:+.2f} [{lo:+.2f}, {hi:+.2f}]{star}")
                lines.append(f"| {m['label']} | " + " | ".join(cells) + " |")
            lines.append("")
    md = ROOT / "results/bon_gsm8k_analysis/CANONICAL_BON_SUMMARY.md"
    md.write_text("\n".join(lines))
    (ROOT / "results/bon_gsm8k_analysis/canonical_bon_summary.json").write_text(
        json.dumps(rows, indent=1))
    print(f"✓ {md}")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage",
                    choices=["sweep", "plot", "delta", "forest", "table", "summary", "all"],
                    default="all")
    ap.add_argument("--dataset", choices=list(DATASETS) + ["both"], default="both")
    ap.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    ap.add_argument("--n-bootstrap", type=int, default=200)
    args = ap.parse_args()
    ds_keys = list(DATASETS) if args.dataset == "both" else [args.dataset]

    if args.stage in ("sweep", "all"):
        for ds_key in ds_keys:
            for model in args.models:
                run_sweep(ds_key, model, args.n_bootstrap)
    if args.stage in ("plot", "all"):
        for ds_key in ds_keys:
            plot_combined(ds_key)
    if args.stage in ("delta", "all"):
        for ds_key in ds_keys:
            plot_delta(ds_key, "acc")
            plot_delta(ds_key, "vw")
    if args.stage in ("forest", "all"):
        plot_forest(64, "acc")
        plot_forest(64, "vw")
    if args.stage in ("table", "all"):
        for ds_key in ds_keys:
            render_tables(ds_key)
    if args.stage in ("summary", "all"):
        write_summary()


if __name__ == "__main__":
    main()
