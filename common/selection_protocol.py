#!/usr/bin/env python3
"""RM-Bench 20/80 hyperparameter selection protocol — single canonical source.

Every script imports prompt_cells / macro_on / select from this module.
If the selection rule ever needs to change, edit only this file.

Selection rule -- sequential-relaxation preservation gate:
  1. On val 20%, require macro Easy/Normal >= val-base - tol (tol starts at 1pp)
  2. If no candidate passes, relax tol by 1pp at a time (2pp, 3pp, ...)
  3. At the first tol where a candidate passes, pick the configuration with the
     highest val macro Hard
  4. Report the selected tol alongside the pick -- a row with tol > 1pp means no
     configuration in the lambda grid satisfied the base preservation gate
     (this replaces the old '✗ + highest Avg' fallback; at tol=1pp the pick
     exactly matches the old rule)

split: results/analysis/rmbench_split_v1.json (seed 0, frozen, do not regenerate)
Reporting: selection uses val 20%, final numbers use test 80% (+ RB2 uses the full benchmark).
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SPLIT_PATH = ROOT / "results/analysis/rmbench_split_v1.json"
SP = ("easy", "normal", "hard")

BASE_TOL_PP = 1     # starting tolerance (1pp)
MAX_TOL_PP = 100    # safety ceiling (a candidate must appear within this range)


def load_split():
    """(val_ids, test_ids) from the frozen v1 split."""
    s = json.loads(SPLIT_PATH.read_text())
    return s["val_ids"], s["test_ids"]


def prompt_cells(sc, sr):
    """One prompt's 3x3 style matrix -> [win, total] per subset.

    sc/sr: the 3 chosen/rejected scores (in style-index order). b>a=hard, b==a=normal, b<a=easy.
    """
    w = {sp: [0, 0] for sp in SP}
    for a in range(3):
        for b in range(3):
            sp = "hard" if b > a else ("normal" if b == a else "easy")
            w[sp][1] += 1
            w[sp][0] += (sc[a] > sr[b])
    return w


def macro_on(cells, ids):
    """cells: {id: (domain, prompt_cells)} -> domain-macro E/N/H/Avg over the given ids."""
    agg = defaultdict(lambda: {sp: [0, 0] for sp in SP})
    for i in ids:
        dom, w = cells[i]
        for sp in SP:
            agg[dom][sp][0] += w[sp][0]
            agg[dom][sp][1] += w[sp][1]
    m = {sp: float(np.mean([c / n for ws in agg.values() for c, n in [ws[sp]] if n])) for sp in SP}
    m["avg"] = float(np.mean([m[sp] for sp in SP]))
    return m


def select(sweep, base_val, val_ids):
    """Sequential-relaxation gate selection.

    sweep: {label: cells}, base_val: macro_on(base_cells, val_ids).
    Returns: (pick_label, tol_pp) -- tol_pp is the tolerance (integer pp) at
    which the first passing candidate appeared.
    """
    vals = {lab: macro_on(cells, val_ids) for lab, cells in sweep.items()}
    for tol_pp in range(BASE_TOL_PP, MAX_TOL_PP + 1):
        tol = tol_pp / 100
        passing = {lab: v for lab, v in vals.items()
                   if v["easy"] >= base_val["easy"] - tol
                   and v["normal"] >= base_val["normal"] - tol}
        if passing:
            return max(passing, key=lambda k: passing[k]["hard"]), tol_pp
    raise RuntimeError("No passing candidate up to MAX_TOL_PP -- check whether the sweep is empty")


def format_pres(tol_pp):
    """pres column notation: 'Y' for passing the base gate, 'Y@Npp' for passing under relaxation."""
    return "Y" if tol_pp <= BASE_TOL_PP else f"Y@{tol_pp}pp"


def select_avg(sweep, val_ids):
    """Select the maximum of simple val Avg (mean of macro E/N/H) (secondary objective -- for sensitivity analysis).

    Does not need a base (no preservation concept). Returns: (pick_label, val_avg).
    """
    vals = {lab: macro_on(cells, val_ids)["avg"] for lab, cells in sweep.items()}
    pick = max(vals, key=vals.get)
    return pick, vals[pick]


def select_sg(sweep, base_val, val_ids):
    """Select the maximum Selective-Gain (secondary objective -- for appendix/sensitivity analysis).

    SG = DeltaHard - max(0,-DeltaNormal) - max(0,-DeltaEasy), Delta = val macro - val base.
    The older 20/80 convention: select on val 20% only, report on test 80%.
    Returns: (pick_label, sg) -- sg is the selected configuration's val SG.
    """
    def sg_of(v):
        return ((v["hard"] - base_val["hard"])
                - max(0.0, base_val["normal"] - v["normal"])
                - max(0.0, base_val["easy"] - v["easy"]))
    vals = {lab: sg_of(macro_on(cells, val_ids)) for lab, cells in sweep.items()}
    pick = max(vals, key=vals.get)
    return pick, vals[pick]
