#!/usr/bin/env python3
"""Verbose-trap vs solvable-non-verbose Delta accuracy, in the handoff table's format.

This reproduces the split used in the BoN handoff report exactly, then adds the
published length-debiasing baselines as extra rows:

  solvable            the full N=64 pool contains at least one correct candidate
  L_C                 median length of that pool's correct candidates
  verbose-trap        solvable AND some wrong candidate has len >= rho * L_C
  solvable non-verbose  solvable AND no such wrong candidate  (the complement,
                      so the two sets partition the solvable queries)

Note this is NOT the same as a "matched" condition (whether a wrong candidate
sits inside L_C/rho..rho*L_C, which can be true at the same time as
verbose-trap). Here the second column is strictly the complement, which is
what the handoff table reports.

Selection is deterministic on the full pool (argmax over all 64, no subsampling),
which is why the set sizes add up exactly to solvable-query counts.

Usage:
    python evaluation/bon/bon_verbose_trap_table.py
    python evaluation/bon/bon_verbose_trap_table.py --rho 1.5 --check   # verify vs handoff numbers
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.bon.bon_canonical_report import DATASETS, MODELS  # noqa: E402
from evaluation.bon.bon_method_scores import compute_method_scores  # noqa: E402
from evaluation.bon.bon_n_sweep import load_correctness  # noqa: E402

LP_ALPHAS = [0.001]
LWR_ALPHAS = [1.0, 0.5]
ROWS = ["lp_a0p001", "lwr_a1p0", "lwr_a0p5", "probe", "blend", "corr", "ta_ensemble"]
LABEL = {"probe": "Probe", "blend": "Blend", "corr": "Correctness TA",
         "ta_ensemble": "TA+Probe",
         "lp_a0p001": "LP (default, a=0.001)", "lwr_a1p0": "LWR (default, a=1.0)",
         "lwr_a0p5": "LWR (val-selected, a=0.5)"}
SHORT_MODEL = {"fullhs3": "HelpSteer3", "fairx": "FsfairX",
               "skyllama": "Skywork-Llama", "skyqwen": "Skywork-Qwen"}
# numbers printed in the handoff report, used by --check
HANDOFF = {
    ("gsm8k", "fullhs3"): {"probe": (2.38, -1.86), "blend": (4.06, -0.68),
                           "corr": (0.42, 0.17), "ta_ensemble": (2.38, 0.68)},
    ("gsm8k", "fairx"): {"probe": (-2.66, -0.34), "blend": (-1.26, -0.51),
                         "corr": (-6.01, -1.52), "ta_ensemble": (-2.80, -1.01)},
    ("gsm8k", "skyllama"): {"probe": (1.82, -0.00), "blend": (2.94, -0.84),
                            "corr": (1.12, -0.00), "ta_ensemble": (1.82, -0.34)},
    ("gsm8k", "skyqwen"): {"probe": (2.38, 0.68), "blend": (1.40, 0.17),
                           "corr": (3.22, 0.51), "ta_ensemble": (2.94, 0.68)},
    ("popqa", "fullhs3"): {"probe": (2.19, 0.00), "blend": (4.86, 1.37),
                           "corr": (0.31, 0.00), "ta_ensemble": (3.92, 0.00)},
    ("popqa", "fairx"): {"probe": (-0.63, -0.00), "blend": (1.41, -0.00),
                         "corr": (2.82, 0.00), "ta_ensemble": (1.57, 0.00)},
    ("popqa", "skyllama"): {"probe": (0.94, -1.37), "blend": (0.16, 0.00),
                            "corr": (-0.63, 0.00), "ta_ensemble": (-0.31, 0.00)},
    ("popqa", "skyqwen"): {"probe": (-0.94, 0.00), "blend": (-1.25, 0.00),
                           "corr": (0.16, 0.00), "ta_ensemble": (0.78, 0.00)},
}


def analyse(ds, model, rho):
    d, m = DATASETS[ds], MODELS[model]
    stem = str(ROOT / d["stem"])
    gen = {json.loads(l)["id"]: json.loads(l) for l in open(ROOT / d["gen"])}
    scored = {json.loads(l)["id"]: json.loads(l) for l in open(stem + m["scored"])}
    blend = {json.loads(l)["id"]: json.loads(l) for l in open(stem + m["blend"])}
    corr = {json.loads(l)["id"]: json.loads(l) for l in open(stem + m["corr"])}
    ids = [i for i in gen if i in scored and i in blend and i in corr]
    correct = load_correctness(d["ds_arg"], ids, gen, str(ROOT / d["llm"]))
    lens = {i: (scored[i].get("len_chars") or [len(r) for r in gen[i]["responses"]])
            for i in ids}
    ms = compute_method_scores(ids, scored, blend, corr, m["corr_tag"],
                               m["lam_blend"], m["lam_ta"], lens=lens,
                               lp_alphas=tuple(LP_ALPHAS), lwr_alphas=tuple(LWR_ALPHAS),
                               lwr_seed=0)

    trap, nonverbose = [], []
    for i in ids:
        c_idx = [j for j in range(len(correct[i])) if correct[i][j]]
        if not c_idx:
            continue                      # unsolvable: excluded from both sets
        L_C = float(np.median([lens[i][j] for j in c_idx]))
        has_long_wrong = any((not correct[i][j]) and lens[i][j] >= rho * L_C
                             for j in range(len(correct[i])))
        (trap if has_long_wrong else nonverbose).append(i)

    def acc(method, subset):
        if not subset:
            return None
        picks = [int(np.argmax(ms[method][i])) for i in subset]
        return 100.0 * float(np.mean([correct[i][p] for i, p in zip(subset, picks)]))

    out = {"n_verbose_trap": len(trap), "n_non_verbose": len(nonverbose),
           "n_solvable": len(trap) + len(nonverbose), "n_queries": len(ids)}
    for meth in ROWS:
        a_t, a_n = acc(meth, trap), acc(meth, nonverbose)
        b_t, b_n = acc("base", trap), acc("base", nonverbose)
        out[meth] = (None if a_t is None else a_t - b_t,
                     None if a_n is None else a_n - b_n)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho", type=float, default=1.5)
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--datasets", nargs="+", default=list(DATASETS))
    ap.add_argument("--check", action="store_true",
                    help="compare the four existing rows against the handoff numbers")
    ap.add_argument("--out", default=str(ROOT / "results/handoff/bon/analysis"
                                        / "VERBOSE_TRAP_TABLE.md"))
    args = ap.parse_args()

    res = {}
    for ds in args.datasets:
        for m in args.models:
            print(f"analysing {ds}/{m} ...", flush=True)
            res[(ds, m)] = analyse(ds, m, args.rho)

    L = [f"# Verbose-trap vs solvable-non-verbose Δaccuracy (N=64, ρ={args.rho})", "",
         "Each cell is `verbose-trap Δacc / solvable-non-verbose Δacc` (vs. Base RM, pp).",
         "The two sets are a mutually exclusive partition of the solvable queries.", ""]
    for ds in args.datasets:
        first = res[(ds, args.models[0])]
        L += [f"### {DATASETS[ds]['label']}  "
              f"(verbose-trap n={first['n_verbose_trap']}, "
              f"non-verbose n={first['n_non_verbose']}, "
              f"unsolvable {first['n_queries'] - first['n_solvable']}/{first['n_queries']})", "",
              "| " + DATASETS[ds]["label"] + " | " +
              " | ".join(LABEL[r] for r in ROWS) + " |",
              "|---|" + "---:|" * len(ROWS)]
        for m in args.models:
            r = res[(ds, m)]
            cells = []
            for meth in ROWS:
                v, n = r[meth]
                cells.append(f"{v:+.2f} / {n:+.2f}" if v is not None and n is not None else "—")
            L.append(f"| {SHORT_MODEL.get(m, m)} | " + " | ".join(cells) + " |")
        L.append("")

    if args.check:
        L += ["## Agreement check against the reference table", "",
              "| setting | method | reproduced | reference | Δ |", "|---|---|---|---|---|"]
        worst = 0.0
        for key, ref in HANDOFF.items():
            if key not in res:
                continue
            for meth, (rt, rn) in ref.items():
                gt, gn = res[key][meth]
                dt, dn = abs(gt - rt), abs(gn - rn)
                worst = max(worst, dt, dn)
                flag = "" if max(dt, dn) < 0.02 else "  ⚠"
                L.append(f"| {key[0]}/{key[1]} | {meth} | {gt:+.2f} / {gn:+.2f} | "
                         f"{rt:+.2f} / {rn:+.2f} | {dt:.2f} / {dn:.2f}{flag} |")
        L += ["", f"**max absolute error = {worst:.3f}pp**", ""]

    txt = "\n".join(L) + "\n"
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(txt)
    print("\n" + txt)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
