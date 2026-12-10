#!/usr/bin/env python3
"""How the three task vectors reshape the reward structure -- main-text figure (CPU only).

RM-Bench gives six responses per prompt: {correct, incorrect} x {concise,
normal, markdown}. This script draws one panel per vector showing how each
edit redistributes those six scores.

Computation (model m, arm q):
  1. prompt-centering: subtract the mean of the six scores within the
     prompt. This removes the per-prompt difficulty offset, leaving only
     "relative position within the same prompt".
  2. Delta = pcenter(edited) - pcenter(base), averaged over prompts -> 6
     numbers (3 solid + 3 dashed). Because of the centering, the six Deltas
     always sum to 0 -- the figure is a redistribution, not an addition or
     subtraction.
  3. Normalization: divide Delta by the RMS of those same 6 values
     (`--norm rms`, default). Reward scale and lambda differ across
     model/arm, so raw values cannot be overlaid; after dividing, each
     curve's RMS is exactly 1, so only the "shape" is compared. The y-axis
     is not in score units -- edit strength is reported separately as S in
     numbers.json.
  4. Model averaging: average the normalized 6 values across models
     (`--agg mean`, default). `--agg models` instead draws each model's
     curve individually.

route (--route):
  canonical: each model's canonical direction. Weak RMs (fullhs3, fairx) =
             undesired (theta_0 - lambda*tau, lambda>0); strong RMs (the
             Skywork family) = desired (theta_0 + lambda*tau, lambda<0).
             Both the direction and lambda are chosen by the same val20
             sequential-relaxation gate; this rule is not a prior
             specification but matches what the gate actually picked
             across the 4 models.
  undesired / desired: fix every model to one direction (for a
             route-controlled comparison).

Usage:
  python figures_src/plot_edit_shift_profiles.py
  python figures_src/plot_edit_shift_profiles.py --agg models --out-name profiles_per_model
  python figures_src/plot_edit_shift_profiles.py --route undesired
Output: results/a6000/analysis/figs/edit_shift_profiles/{name}.{png,pdf},
      numbers.json, caption.tex
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from figures_src.plot_reward_geometry_edit_profile import collect, NAMES  # noqa: E402

MODELS = ["fullhs3", "fairx", "skywork_qwen", "skywork_llama"]
CANON = {"fullhs3": "undesired", "fairx": "undesired",
         "skywork_qwen": "desired", "skywork_llama": "desired"}
ARMS = [("corr", "#009E73", "Correctness TA"),
        ("style", "#E69F00", "Style TA"),
        ("cross", "#0072B2", "Cross TA")]
MK = {"fullhs3": "o", "fairx": "s", "skywork_qwen": "^", "skywork_llama": "D"}
X, XT = [0, 1, 2], ["concise", "normal", "markdown"]
XT_SHORT = ["conc.", "norm.", "md"]        # abbreviated for the 1x3 single-column layout (meaning is in the caption)
INK, MUT = "#1a1a1a", "#666666"

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


def normalize(p, how):
    if how == "none":
        return p, 1.0
    u = float(np.sqrt((p ** 2).mean()))
    return p / u, u


def gather(models, route, norm):
    """{(model, arm): dict} + the model-averaged profile."""
    out, meta = {}, {}
    for m in models:
        r = CANON[m] if route == "canonical" else route
        D = collect(m, [r], "selected", None, True)
        b = D["base"]
        margin = float(np.mean(b[:3] - b[3:]))
        meta[m] = {"route": r, "n_prompts": D["n"], "base_margin": margin,
                   "base_profile": b.tolist()}
        for arm, _, _ in ARMS:
            rec = D["arms"][(r, arm)]
            prof, u = normalize(rec["prof"], norm)
            out[(m, arm)] = {
                "route": r, "lam_signed": rec["lam_signed"], "lam": rec["lam"],
                "S": rec["S"], "S_over_base_margin": rec["S"] / margin,
                "normalizer": u, "raw_profile": rec["prof"].tolist(),
                "profile": prof.tolist(), "method": rec["method"]}
    mean = {arm: np.array([out[(m, arm)]["profile"] for m in models]).mean(0)
            for arm, _, _ in ARMS}
    return out, mean, meta


def make_figure(models, per, mean, route, agg, out_path, height, width, titles,
                layout="row", fs=1.0, compact=False, lw=2.6, ms=7.5):
    """layout: row=1x3 (two-column figure), col=3x1 (single-column figure).
    fs: font-size scale -- adjust when rendering natively at a narrow width.
    compact: for the 1x3 single-column layout -- abbreviates x-ticks, drops
    'TA' from panel titles, and removes the legend (the caption's
    solid/dashed description substitutes for the legend content).
    lw/ms: line width / marker size of the mean curve (agg=models scales
    these by 0.58 and 0.8 respectively)."""
    xt = XT_SHORT if compact else XT
    nrow, ncol = (1, 3) if layout == "row" else (3, 1)
    fig, axes = plt.subplots(nrow, ncol, figsize=(width, height),
                             sharey=(layout == "row"),
                             sharex=(layout == "col"))
    for ax, (arm, col, lab) in zip(np.ravel(axes), ARMS):
        ax.axhline(0, color="#bbb", lw=.9, zorder=0)
        if agg == "mean":
            mu = mean[arm]
            ax.plot(X, mu[:3], "-o", color=col, lw=lw, ms=ms, zorder=3)
            ax.plot(X, mu[3:], "--s", color=col, lw=lw, ms=ms, mfc="white",
                    zorder=3)
        else:
            for m in models:
                p = np.array(per[(m, arm)]["profile"])
                ax.plot(X, p[:3], "-", color=col, lw=lw * .58, marker=MK[m],
                        ms=ms * .8, zorder=3)
                ax.plot(X, p[3:], "--", color=col, lw=lw * .58, marker=MK[m],
                        ms=ms * .8, mfc="white", zorder=3)
        if titles != "none":
            ax.set_title(lab.replace(" TA", "") if compact else lab,
                         fontsize=13.5 * fs, color=col, pad=4)
        ax.set_xticks(X)
        ax.set_xticklabels(xt, fontsize=12 * fs)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", alpha=.22, lw=.5)
        ax.tick_params(labelsize=11.5 * fs)
        if compact:                      # reduce to 3 y-ticks to save horizontal space
            ax.set_yticks([-1, 0, 1])
    A = np.ravel(axes)
    (A[1] if layout == "row" else A[2]).set_xlabel("response style",
                                                   fontsize=13 * fs)
    if layout == "row":
        A[0].set_ylabel("normalized reward change", fontsize=13 * fs)
    else:
        fig.supylabel("normalized reward change", fontsize=13 * fs, x=.005)
    handles = [Line2D([], [], color=INK, lw=lw * .85, ls="-", marker="o", ms=6 * fs,
                      label="correct"),
               Line2D([], [], color=INK, lw=lw * .85, ls="--", marker="s", ms=6 * fs,
                      mfc="white", label="incorrect")]
    if agg == "models":
        handles += [Line2D([], [], color=MUT, lw=0, marker=MK[m], ms=6 * fs,
                           label=NAMES[m]) for m in models]
    if not compact:
        A[0].legend(handles=handles, frameon=False, fontsize=11.5 * fs,
                    loc="lower left", bbox_to_anchor=(0, .04),
                    handlelength=1.6, handletextpad=.5)
    fig.tight_layout(pad=.4, w_pad=.9, h_pad=.7)
    for ext in ["png", "pdf"]:
        fig.savefig(f"{out_path}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"✓ figure → {out_path}.{{png,pdf}}")


CAPTION = r"""% generated by: python figures_src/plot_edit_shift_profiles.py {cmd}
% numbers sourced from: numbers.json in the same folder
\caption{{%
\textbf{{How each preference contrast reshapes the reward profile.}}
RM-Bench pairs every prompt with six responses: correct and incorrect answers
written in three styles (concise, normal, markdown). Within each prompt we
center the six scores to zero mean, which removes the prompt-specific offset
and leaves only how the six responses rank relative to one another. Each panel
plots the change in these centered scores produced by one task-vector edit,
$\Delta=\text{{edited}}-\text{{base}}$, averaged over the {n_prompts}
held-out test prompts; solid lines are correct responses and dashed lines are
incorrect ones.{abbrev} Because of the centering the six changes sum to zero by
construction, so an edit redistributes reward among the six responses rather
than adding to all of them. Curves are divided by the root-mean-square of
their own six values so that edits applied at different strengths and to RMs
with different reward scales can be drawn on one axis; the vertical axis is
therefore not in score units, and the realized edit magnitude $S$ is reported
separately in Table~\ref{{tab:ta_edit_strength}}. Each line is the mean over
the {n_models} RMs. Edits follow the direction and strength chosen on the
RM-Bench validation split{route_sentence}
Correctness TA raises correct responses and lowers incorrect ones at every
style, widening the correct--incorrect separation. Style TA moves correct and
incorrect responses along the same trajectory, lowering markdown relative to
concise and thus shifting the overall style preference from markdown toward
concise without conditioning on correctness. Cross TA likewise suppresses
stylized responses, but does not confine that suppression to incorrect ones:
its correct curve declines almost as steeply as its incorrect one. The
correctness direction holds in three of the four RMs; in Skywork-Llama the
preservation constraint admits only a very small correctness edit
({llama_ratio:.1f}\% of that RM's base correct--incorrect margin), which
moves the profile in the opposite direction while leaving RM-Bench accuracy
unchanged ({llama_delta:+.2f} points, 95\% CI
[{llama_lo:+.2f}, {llama_hi:+.2f}]).%
}}
"""

ROUTE_SENTENCE = {
    "canonical": (", which subtracts the undesired vector "
                  "($\\theta_0-\\lambda\\tau_{und}$) for HelpSteer3 and FsfairX "
                  "and adds the desired vector "
                  "($\\theta_0+\\lambda\\tau_{des}$) for the two Skywork RMs."),
    "undesired": (", here fixed to the undesired route "
                  "($\\theta_0-\\lambda\\tau_{und}$) for every RM."),
    "desired": (", here fixed to the desired route "
                "($\\theta_0+\\lambda\\tau_{des}$) for every RM.")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--route", default="canonical",
                    choices=["canonical", "undesired", "desired"])
    ap.add_argument("--agg", default="mean", choices=["mean", "models"],
                    help="mean=2 model-averaged lines, models=individual per-model lines")
    ap.add_argument("--norm", default="rms", choices=["rms", "none"])
    ap.add_argument("--out-dir",
                    default=str(ROOT / "results/a6000/analysis/figs/edit_shift_profiles"))
    ap.add_argument("--out-name", default="edit_shift_profiles")
    ap.add_argument("--height", type=float, default=3.4)
    ap.add_argument("--width", type=float, default=10.6)
    ap.add_argument("--titles", default="auto", choices=["auto", "none"])
    ap.add_argument("--layout", default="row", choices=["row", "col"],
                    help="row=1×3 (two-column figure), col=3×1 (single column)")
    ap.add_argument("--fontscale", type=float, default=1.0,
                    help="font/marker scale. Adjust when rendering natively at a narrow width")
    ap.add_argument("--linewidth", type=float, default=2.6,
                    help="line width of the mean curve (agg=models applies a 0.58x reduction)")
    ap.add_argument("--markersize", type=float, default=7.5,
                    help="marker size of the mean curve (agg=models applies a 0.8x reduction)")
    ap.add_argument("--compact", action="store_true",
                    help="for the 1x3 single-column layout: abbreviate x-ticks, shorten titles, remove legend")
    ap.add_argument("--llama-delta", nargs=3, type=float,
                    default=[0.11, -0.07, 0.29],
                    help="Skywork-Llama Correctness Delta-test80 and its 95%% CI, for the caption")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    per, mean, meta = gather(args.models, args.route, args.norm)
    for m in args.models:
        for arm, _, _ in ARMS:
            r = per[(m, arm)]
            print(f"[{NAMES[m]:>13s}] {arm:6s} {r['route']:9s} "
                  f"λ={r['lam_signed']:+g}  S={r['S']:.3f}  "
                  f"S/margin={r['S_over_base_margin']:.3f}")
    for arm, _, _ in ARMS:
        mu = mean[arm]
        sep = float(mu[:3].min() - mu[3:].max())
        print(f"  mean[{arm:6s}] correct {mu[0]:+.2f} {mu[1]:+.2f} {mu[2]:+.2f} | "
              f"incorrect {mu[3]:+.2f} {mu[4]:+.2f} {mu[5]:+.2f}   "
              f"separation {sep:+.2f} ({'split' if sep > 0 else 'overlap'})")

    dump = {"_spec": {"route": args.route, "agg": args.agg, "norm": args.norm,
                      "styles": XT,
                      "profile_order": ["correct×3 styles", "incorrect×3 styles"],
                      "note": "profile = raw_profile / normalizer; "
                              "raw_profile = prompt-centered (edited − base), "
                              "averaged over test prompts"},
            "models": {m: meta[m] for m in args.models},
            "arms": {f"{m}|{arm}": per[(m, arm)]
                     for m in args.models for arm, _, _ in ARMS},
            "mean_profile": {arm: mean[arm].tolist() for arm, _, _ in ARMS}}
    (out_dir / "numbers.json").write_text(json.dumps(dump, ensure_ascii=False, indent=1))
    print(f"✓ numbers → {out_dir}/numbers.json")

    d, lo, hi = args.llama_delta
    (out_dir / "caption.tex").write_text(CAPTION.format(
        cmd=f"--route {args.route} --agg {args.agg}",
        n_prompts=f"{meta[args.models[0]]['n_prompts']:,}",
        n_models=len(args.models),
        route_sentence=ROUTE_SENTENCE[args.route],
        abbrev=(" Style names are abbreviated on the axis "
                "(conc./norm./md)." if args.compact else ""),
        llama_ratio=100 * per[("skywork_llama", "corr")]["S_over_base_margin"]
        if ("skywork_llama", "corr") in per else float("nan"),
        llama_delta=d, llama_lo=lo, llama_hi=hi))
    print(f"✓ caption → {out_dir}/caption.tex")

    make_figure(args.models, per, mean, args.route, args.agg,
                str(out_dir / args.out_name), args.height, args.width,
                args.titles, args.layout, args.fontscale, args.compact,
                args.linewidth, args.markersize)


if __name__ == "__main__":
    main()
