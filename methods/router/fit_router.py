#!/usr/bin/env python3
"""Fit the TA-vs-second-method router on RM-Bench val20 and freeze its weights.

methods/router/router_canonical_table.py fits this router inline and throws it away, so
there is nothing on disk to reuse when we want to apply the same router to a new
pool (e.g. the UltraFeedback candidates used for DPO). This script fits the
identical model, validates that it reproduces the canonical RM-Bench test80 row,
and writes the coefficients out so downstream code applies a frozen router
instead of refitting.

Nothing is ever fit on the target pool: the training pairs come from RM-Bench
val20 only, and no gold labels are used -- the label is "was the TA ordering the
correct one", derived from the benchmark's own chosen/rejected structure, on the
pairs where TA and the second method disagree.

    feature(i,j) = sgn * (h_i - h_j),   sgn = +1 if TA prefers i else -1
    label        = 1 if TA's ordering is the correct one else 0
    model        = StandardScaler -> LogisticRegression(C=0.01)

At apply time a pair is decided as: if TA and the second method agree, take that
ordering; otherwise trust TA iff decision_function(feature) > 0.

The TA being gated must be the TA the router was fit against -- the feature sign
and the label are both defined by it. So --direction goes through the same
resolver router_canonical_table.py uses: the canonical convention is `auto`,
which is undesired for the weak RMs (FullHS3, FairX) and desired for the Skywork
family, with the lambda read from split20_unified_<model>.json rather than
hardcoded. `--direction auto` is therefore the setting that matches the DPO arms.

Validation targets are read from results/analysis/router_canonical_table_<dir>.json
so there is a single source for them; a fit that does not reproduce its row is a
bug, not a new number.

Usage:
    python methods/router/fit_router.py --model fairx        --gate blend   # auto -> und
    python methods/router/fit_router.py --model skywork_qwen --gate blend   # auto -> des
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from methods.router.router_canonical_table import (CONFIG, DIRECTION, cells_from_flat,  # noqa: E402
                                    load_probe, macro, resolve_ta, z)
from common.selection_protocol import SP, load_split  # noqa: E402

ROW = {"blend": "Router (TA/Blend)", "probe": "Router (TA/Probe)"}


def canonical_avg(disp, gate, direction):
    """Target Avg from the canonical table for this direction, or None.

    The suffix follows router_canonical_table.py's own naming, which keys the
    file on the --direction *argument* (so `auto` writes _auto, not _des).
    """
    sfx = "" if direction == "und" else f"_{direction}"
    p = ROOT / f"results/analysis/router_canonical_table{sfx}.json"
    if not p.exists():
        return None
    return (json.loads(p.read_text()).get(disp) or {}).get(ROW[gate], {}).get("avg")


def main():
    ap = argparse.ArgumentParser()
    disp_of = {v[0]: k for k, v in CONFIG.items()}
    ap.add_argument("--model", required=True, choices=sorted(disp_of))
    ap.add_argument("--gate", default="blend", choices=["blend", "probe"],
                    help="which method the router weighs TA against")
    ap.add_argument("--direction", default="auto", choices=["und", "des", "auto"],
                    help="TA direction; auto = the canonical per-RM convention "
                         "(weak RM und, Skywork des) and what the DPO arms use")
    ap.add_argument("--ta-raw", default=None, help="override the resolved TA raw jsonl")
    ap.add_argument("--ta-method", default=None, help="override the resolved lambda tag")
    ap.add_argument("--C", type=float, default=0.01)
    ap.add_argument("--max-iter", type=int, default=3000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    model = args.model
    disp = disp_of[model]
    _, und_lam, LB, (ap_, Lp), (ab, Lb) = CONFIG[disp]
    ta_dir = DIRECTION[model] if args.direction == "auto" else args.direction
    stem, lam = resolve_ta(model, ta_dir, und_lam)
    ta_raw = (Path(args.ta_raw) if args.ta_raw else
              ROOT / "results/a6000/projection_eval"
              / f"{stem}_corr_rmbench_rmbench.raw.jsonl")
    ta_method = args.ta_method or f"corr_lam{lam}"
    print(f"direction={args.direction} -> {ta_dir}  stem={stem}  {ta_method}")

    val_ids, test_ids = load_split()
    val_ids, test_ids = set(val_ids), set(test_ids)

    d = torch.load(ROOT / f"results/a6000/probe_hidden/{model}/{model}_ALL_base_rmbench.pt",
                   map_location="cpu", weights_only=False)
    meta, HA = d["meta"], d["hidden_all"].float().numpy()
    zB = z(d["scores"].float().numpy())

    # the router's feature layer is the one belonging to the method it gates
    a_g, L_g = ((ap_, Lp) if args.gate == "probe" else (ab, Lb))
    Hfeat = HA[:, L_g + 1]                             # block L -> column L+1
    w_g, b_g = load_probe(model, a_g, L_g)
    zP_g = z(Hfeat @ w_g + b_g)
    zsec = zP_g if args.gate == "probe" else (1 - LB) * zB + LB * zP_g

    cm = {}
    for ln in open(ta_raw):
        r = json.loads(ln)
        if r["method"] == ta_method:
            cm[r["id"]] = r
    if not cm:
        raise SystemExit(f"no rows with method={ta_method!r} in {ta_raw}")
    zT = z(np.array([(cm[m["id"]]["score_chosen"] if m["role"] == "chosen"
                      else cm[m["id"]]["score_rejected"])[m["ri"]] for m in meta]))
    print(f"{disp} gate={args.gate} TA={ta_method} ({len(cm)} prompts) "
          f"lambda_b={LB} probe=(a={a_g}, L={L_g})")

    idx = {(m["id"], m["role"], m["ri"]): k for k, m in enumerate(meta)}
    ids = set(m["id"] for m in meta)

    # ---- fit on val20 disagreement pairs
    Xtr, ytr = [], []
    for id_ in ids:
        if id_ not in val_ids or id_ not in cm:
            continue
        for ci in range(3):
            for ri in range(3):
                ic, ir = idx[(id_, "chosen", ci)], idx[(id_, "rejected", ri)]
                mc, ms = zT[ic] - zT[ir], zsec[ic] - zsec[ir]
                if (mc > 0) == (ms > 0):
                    continue
                Xtr.append((1.0 if mc > 0 else -1.0) * (Hfeat[ic] - Hfeat[ir]))
                ytr.append(1 if mc > 0 else 0)
    Xtr, ytr = np.array(Xtr), np.array(ytr)
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=args.C, max_iter=args.max_iter)).fit(Xtr, ytr)
    print(f"  train pairs={len(ytr)} (TA-correct fraction={ytr.mean():.3f}) "
          f"dim={Xtr.shape[1]}  train acc={clf.score(Xtr, ytr):.3f}")

    # ---- apply on test80 and check against the canonical row
    cells = {}
    n_route = n_pair = 0
    for id_ in ids:
        if id_ not in cm:
            continue
        wc = {sp: [0, 0] for sp in SP}
        for ci in range(3):
            for ri in range(3):
                sp = "hard" if ri > ci else ("normal" if ri == ci else "easy")
                wc[sp][1] += 1
                ic, ir = idx[(id_, "chosen", ci)], idx[(id_, "rejected", ri)]
                mc, ms = zT[ic] - zT[ir], zsec[ic] - zsec[ir]
                n_pair += 1
                if (mc > 0) == (ms > 0):
                    pk = mc > 0
                else:
                    n_route += 1
                    t = clf.decision_function(
                        [(1.0 if mc > 0 else -1.0) * (Hfeat[ic] - Hfeat[ir])])[0] > 0
                    pk = (mc > 0) if t else (ms > 0)
                wc[sp][0] += int(pk)
        cells[id_] = (id_.split("/")[0], wc)
    got = macro(cells, test_ids)
    ref = canonical_avg(disp, args.gate, args.direction)
    print(f"  test80 macro  E {got['easy']:.2f}  N {got['normal']:.2f}  "
          f"H {got['hard']:.2f}  Avg {got['avg']:.2f}"
          + (f"   (canonical {ref:.2f}, Δ={got['avg'] - ref:+.2f})" if ref else ""))
    print(f"  pairs the router actually routed: {n_route}/{n_pair} ({100 * n_route / n_pair:.1f}%)")

    for nm, flat in [("Base RM", zB), ("TA", zT), ("second", zsec)]:
        m = macro(cells_from_flat(flat, meta), test_ids)
        print(f"    {nm:8s} Avg {m['avg']:.2f}")

    # ---- freeze: decision_function(x) = ((x - mean)/scale) @ coef + intercept
    sc, lr = clf.named_steps["standardscaler"], clf.named_steps["logisticregression"]
    out = Path(args.out) if args.out else (
        ROOT / f"artifacts/routers/{model}_ta_{args.gate}_{ta_dir}_router.pt")
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model, "gate": args.gate, "ta_method": ta_method,
        "ta_raw": str(ta_raw), "ta_direction": ta_dir, "lambda_b": LB,
        "probe_alpha": a_g, "probe_layer": L_g,
        "mean": sc.mean_.astype(np.float32), "scale": sc.scale_.astype(np.float32),
        "coef": lr.coef_.ravel().astype(np.float32),
        "intercept": float(lr.intercept_[0]),
        "C": args.C, "n_train_pairs": int(len(ytr)),
        "fit_on": "RM-Bench val20 disagreement pairs (no target-pool data)",
        "rmbench_test80": got, "canonical_avg": ref,
        "apply": "trust TA iff ((sgn*(h_i-h_j) - mean)/scale) @ coef + intercept > 0, "
                 "sgn = +1 if TA prefers i else -1; if TA and the gated method "
                 "agree on the pair the router is not consulted",
    }, out)
    print(f"  -> {out}")


if __name__ == "__main__":
    main()
