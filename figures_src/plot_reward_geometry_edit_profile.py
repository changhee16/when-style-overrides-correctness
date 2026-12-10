#!/usr/bin/env python3
"""Base reward geometry + edit-induced score change, per task vector and per route.

Generalizes the paper's main figure (base RM preference profile over
{concise, normal, markdown} x {correct, incorrect}, plus one panel per task
vector showing the prompt-centered score change induced by the edit) to cover
BOTH edit routes:

    theta_edit = theta_0 + lam * s_q * tau_q,   s_des = +1, s_und = -1, lam >= 0

The undesired route subtracts the bias vector; the desired route adds the
improving vector. Sign bookkeeping matches the eval pipeline, which stores the
signed lambda in the method tag (`{arm}_lam{+/-}{x}`) and scales the adapter by
`-lam * orig_scaling`. Here lambda is always displayed as a magnitude with an
explicit route label.

Data sources (all canonical, no re-scoring needed):
  base scores : results/a6000/probe_hidden/{dir}/{dir}_{layer}_base_rmbench.pt
  edited      : results/a6000/projection_eval/{model}[_desired]_cross_orth_svd_{arm}_rmbench_rmbench.raw.jsonl

Lambda selection modes:
  --lam-mode selected  (default) use each route's validation-selected lambda.
      Those entries were re-scored on the full test split (~1327 prompts);
      every other lambda in the file only covers the val20 subset (266).
      NOTE: the two routes generally land on different |lambda|, so a
      route-vs-route difference here mixes route with edit magnitude.
  --lam-mode matched   use the same |lambda| on both routes (val20 subset only).
      This is the clean comparison for the desired/undesired asymmetry claim.

Examples:
  # desired-route analogue of the current main figure
  python figures_src/plot_reward_geometry_edit_profile.py --models fullhs3 \
      --routes desired --layout 2x2

  # both routes side by side, shared y per column
  python figures_src/plot_reward_geometry_edit_profile.py --models fullhs3 \
      --routes undesired desired --layout grid --share-y column

  # magnitude-controlled asymmetry check
  python figures_src/plot_reward_geometry_edit_profile.py --models fullhs3 \
      --routes undesired desired --layout grid --lam-mode matched --matched-lam 0.7
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common.selection_protocol import load_split  # noqa: E402
from common.model_paths import MODELS_DIR  # noqa: E402

PROJ = ROOT / "results/a6000/projection_eval"
NAMES = {"fullhs3": "HelpSteer3", "fairx": "FsfairX",
         "skywork_llama": "Skywork-Llama", "skywork_qwen": "Skywork-Qwen"}
ARMS = [("corr", "#009E73", "Correctness TA"),
        ("style", "#E69F00", "Style TA"),
        ("cross", "#0072B2", "Cross TA")]
ARM_COL = {a: c for a, c, _ in ARMS}
ARM_LAB = {a: l for a, _, l in ARMS}
GRAY = "#4d4d4d"
X, XT = [0, 1, 2], ["concise", "normal", "markdown"]
ROUTE_TAG = {"undesired": "Und.", "desired": "Des."}
ROUTE_LONG = {"undesired": r"Undesired route  ($\theta_0 - \lambda\,\tau_{und}$)",
              "desired": r"Desired route  ($\theta_0 + \lambda\,\tau_{des}$)"}
# full-test re-scoring only exists for the selected lambda; everything else is val20
FULL_TEST_MIN = 1000

FS_SUP, FS_COL, FS_YLAB, FS_CORNER, FS_LEG, FS_TICK, FS_XT = 15, 14, 12.5, 11, 10.5, 10.5, 12

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["pdf.fonttype"] = 42
plt.rcParams["ps.fonttype"] = 42


def pcenter(A):
    """Remove the per-prompt mean so only the within-prompt preference shape remains."""
    return A - A.mean(1, keepdims=True)


def raw_path(model, route, arm):
    stem = f"{model}_desired_cross_orth_svd" if route == "desired" else f"{model}_cross_orth_svd"
    return PROJ / f"{stem}_{arm}_rmbench_rmbench.raw.jsonl"


def load_arm_rows(model, route, arm):
    """method -> {id: (chosen_scores, rejected_scores)}"""
    by = defaultdict(dict)
    with open(raw_path(model, route, arm)) as f:
        for line in f:
            r = json.loads(line)
            by[r["method"]][r["id"]] = (r["score_chosen"], r["score_rejected"])
    return by


def pick_method(by, arm, route, lam_mode, matched_lam):
    """Return (method_key, signed_lambda). Raises KeyError if unavailable."""
    if lam_mode == "selected":
        cands = [k for k, v in by.items() if k != "base" and len(v) >= FULL_TEST_MIN]
        if not cands:
            raise KeyError(f"no full-test method in {arm}/{route}")
        if len(cands) > 1:
            raise KeyError(f"ambiguous full-test methods in {arm}/{route}: {cands}")
        key = cands[0]
    else:
        sign = "-" if route == "desired" else "+"
        key = f"{arm}_lam{sign}{matched_lam:.2f}"
        if key not in by:
            raise KeyError(f"{key} absent from {raw_path('<m>', route, arm).name}")
    return key, float(key.split("lam")[1])


def load_base(model):
    cfg = MODELS_DIR[model]
    d, l = cfg["dir_"], cfg["layer_tag"]
    db = torch.load(ROOT / f"results/a6000/probe_hidden/{d}/{d}_{l}_base_rmbench.pt",
                    weights_only=False)
    scores = db["scores"].numpy()
    idx = defaultdict(lambda: {"chosen": [None] * 3, "rejected": [None] * 3})
    for k, mm in enumerate(db["meta"]):
        idx[mm["id"]][mm["role"]][mm["ri"]] = k
    return scores, idx


def collect(model, routes, lam_mode, matched_lam, restrict_test):
    """Return dict with base profile and per-(route, arm) change profile on a
    single common prompt set, so every panel is directly comparable."""
    scores, idx = load_base(model)
    complete = {i for i in idx if None not in idx[i]["chosen"] + idx[i]["rejected"]}
    if restrict_test:
        _, test = load_split()
        complete &= set(test)

    rows, methods = {}, {}
    for route in routes:
        for arm, _, _ in ARMS:
            by = load_arm_rows(model, route, arm)
            key, lam = pick_method(by, arm, route, lam_mode, matched_lam)
            rows[(route, arm)] = by[key]
            methods[(route, arm)] = (key, lam)
            complete &= set(by[key])

    ids = sorted(complete)
    if not ids:
        raise SystemExit(f"[{model}] empty common id set")

    B = np.array([[scores[idx[i]["chosen"][s]] for s in range(3)]
                  + [scores[idx[i]["rejected"][s]] for s in range(3)] for i in ids])
    out = {"n": len(ids), "base": pcenter(B).mean(0), "arms": {}}
    for (route, arm), rr in rows.items():
        E = np.array([rr[i][0] + rr[i][1] for i in ids])   # both are 3-lists -> concat
        dl = pcenter(E - B)
        key, lam = methods[(route, arm)]
        out["arms"][(route, arm)] = {
            "prof": dl.mean(0),
            "lam_signed": lam,
            "lam": abs(lam),
            "route": route,
            "S": float(np.sqrt((dl ** 2).mean())),
            "method": key,
        }
    return out


def draw(ax, prof, col, lw=2.2):
    C, I = prof[:3], prof[3:]
    ax.axhline(0, color="#bbb", lw=.9, zorder=0)
    ax.plot(X, C, "-o", color=col, lw=lw, ms=7, zorder=3)
    ax.plot(X, I, "--s", color=col, lw=lw, ms=6.5, mfc="white", zorder=3)
    ax.fill_between(X, I, C, color=col, alpha=.14, zorder=1)


def annotate(ax, rec, col, show_route):
    tag = f"$\\lambda$={rec['lam']:g}"
    if show_route:
        tag += f" ({ROUTE_TAG[rec['route']]})"
    ax.text(.955, .95, f"{tag}\nS={rec['S']:.2f}", transform=ax.transAxes,
            fontsize=FS_CORNER, color=col, ha="right", va="top")


def pad_lim(lo, hi):
    sp = hi - lo
    if sp <= 0:
        sp = max(abs(hi), 1e-6)
    return lo - .30 * sp, hi + .22 * sp


def style_axes(ax, bottom):
    ax.tick_params(labelsize=FS_TICK)
    ax.grid(alpha=.2, lw=.5)
    ax.set_xticks(X)
    ax.set_xticklabels(XT if bottom else ["", "", ""], fontsize=FS_XT)


def save(fig, out_dir, name, dpi):
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{name}.png"
    fig.savefig(png, dpi=dpi)
    fig.savefig(out_dir / f"{name}.pdf")
    plt.close(fig)
    print(f"  wrote {png}")
    return png


def build_2x2(model, D, route, out_dir, name, title, dpi):
    """Single model, single route: Base / Corr / Style / Cross in a 2x2."""
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.4))
    cells = [("base", GRAY, "Base RM"), *ARMS]
    for (a, col, lab), ax in zip(cells, axes.ravel()):
        if a == "base":
            draw(ax, D["base"], col)
            ax.set_ylabel("prompt-centered reward", fontsize=FS_YLAB)
            ax.plot([], [], "-o", color=col, label="correct")
            ax.plot([], [], "--s", color=col, mfc="white", label="incorrect")
            ax.legend(fontsize=FS_LEG, frameon=False, loc="lower right")
        else:
            rec = D["arms"][(route, a)]
            draw(ax, rec["prof"], col)
            ax.set_ylim(*pad_lim(rec["prof"].min(), rec["prof"].max()))
            annotate(ax, rec, col, show_route=True)
            if a != "cross":
                ax.set_ylabel("prompt-centered\nscore change", fontsize=FS_YLAB)
        ax.set_title(lab, fontsize=FS_COL, color=col)
    for j, ax in enumerate(axes.ravel()):
        style_axes(ax, bottom=j >= 2)
    if title:
        fig.suptitle(f"{NAMES[model]} ({ROUTE_TAG[route]} route): base reward geometry "
                     f"and edit-induced changes", fontsize=FS_SUP)
    fig.tight_layout(rect=[0, 0, 1, .93 if title else 1.0])
    return save(fig, out_dir, name, dpi)


def build_grid(model, D, routes, out_dir, name, title, share_y, dpi, subtitle=""):
    """Rows = route, cols = Base / Corr / Style / Cross. Base repeated per row so
    each row reads as a self-contained profile figure."""
    n = len(routes)
    fig, axes = plt.subplots(n, 4, figsize=(14.6, 3.9 * n + 1.1), squeeze=False)

    if share_y == "column":
        col_lim = {}
        for arm, _, _ in ARMS:
            vals = np.concatenate([D["arms"][(r, arm)]["prof"] for r in routes])
            col_lim[arm] = pad_lim(vals.min(), vals.max())

    for i, route in enumerate(routes):
        ax = axes[i, 0]
        draw(ax, D["base"], GRAY)
        ax.set_ylabel(f"{ROUTE_LONG[route]}\n\nprompt-centered\nreward", fontsize=FS_YLAB)
        if i == 0:
            ax.set_title("Base RM", fontsize=FS_COL, color=GRAY)
            ax.plot([], [], "-o", color=GRAY, label="correct")
            ax.plot([], [], "--s", color=GRAY, mfc="white", label="incorrect")
            ax.legend(fontsize=FS_LEG, frameon=False, loc="lower right")
        for j, (arm, col, lab) in enumerate(ARMS):
            ax = axes[i, j + 1]
            rec = D["arms"][(route, arm)]
            draw(ax, rec["prof"], col)
            ax.set_ylim(*(col_lim[arm] if share_y == "column"
                          else pad_lim(rec["prof"].min(), rec["prof"].max())))
            annotate(ax, rec, col, show_route=True)
            if j == 0:
                ax.set_ylabel("prompt-centered\nscore change", fontsize=FS_YLAB)
            if i == 0:
                ax.set_title(lab, fontsize=FS_COL, color=col)
        for j in range(4):
            style_axes(axes[i, j], bottom=i == n - 1)

    if title:
        head = f"{NAMES[model]}: edit-induced changes, undesired vs desired route"
        fig.suptitle(head + (f"\n{subtitle}" if subtitle else ""), fontsize=FS_SUP)
    fig.tight_layout(rect=[0, 0, 1, (.90 if subtitle else .93) if title else 1.0])
    return save(fig, out_dir, name, dpi)


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter,
                                 description=__doc__)
    ap.add_argument("--models", nargs="+", default=["fullhs3"], choices=list(NAMES))
    ap.add_argument("--routes", nargs="+", default=["undesired", "desired"],
                    choices=["undesired", "desired"])
    ap.add_argument("--layout", nargs="+", default=["grid"], choices=["2x2", "grid"],
                    help="2x2 = one figure per route; grid = routes stacked as rows")
    ap.add_argument("--lam-mode", default="selected", choices=["selected", "matched"])
    ap.add_argument("--matched-lam", type=float, default=0.7,
                    help="|lambda| to use on both routes when --lam-mode matched")
    ap.add_argument("--share-y", default="none", choices=["none", "column"],
                    help="grid layout: share y-limits down each task-vector column")
    ap.add_argument("--no-title", action="store_true")
    ap.add_argument("--dpi", type=int, default=200)
    ap.add_argument("--out-dir", type=Path,
                    default=ROOT / "results/a6000/analysis/figs/route_profiles")
    ap.add_argument("--tag", default="", help="suffix appended to output filenames")
    args = ap.parse_args()

    # matched lambdas only exist on the val20 subset, so drop the test restriction
    restrict_test = args.lam_mode == "selected"

    for model in args.models:
        D = collect(model, args.routes, args.lam_mode, args.matched_lam, restrict_test)
        split_note = ("test split" if restrict_test else "val20 subset")
        print(f"[{model}] n={D['n']} prompts ({split_note}), lam-mode={args.lam_mode}")
        for (route, arm), rec in sorted(D["arms"].items()):
            print(f"    {route:<9} {arm:<6} {rec['method']:<16} "
                  f"lam={rec['lam']:g} ({ROUTE_TAG[route]})  S={rec['S']:.4f}")

        mtag = "" if args.lam_mode == "selected" else f"_matched{args.matched_lam:g}"
        stag = "_sharey" if args.share_y == "column" else ""
        base = f"reward_geometry_{model}{mtag}{args.tag}"
        subtitle = (f"validation-selected $\\lambda$ per route, n={D['n']} ({split_note})"
                    if args.lam_mode == "selected"
                    else f"magnitude-matched $|\\lambda|$={args.matched_lam:g}, "
                         f"n={D['n']} ({split_note})")

        if "2x2" in args.layout:
            for route in args.routes:
                build_2x2(model, D, route, args.out_dir,
                          f"{base}_{ROUTE_TAG[route].rstrip('.').lower()}_2x2",
                          not args.no_title, args.dpi)
        if "grid" in args.layout:
            build_grid(model, D, args.routes, args.out_dir, f"{base}_grid{stag}",
                       not args.no_title, args.share_y, args.dpi, subtitle)


if __name__ == "__main__":
    main()
