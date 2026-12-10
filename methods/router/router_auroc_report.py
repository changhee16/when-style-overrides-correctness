#!/usr/bin/env python
"""Re-measure the Router's deployment AUROC under the canonical direction (auto) -- writes nothing to disk.

Follows the same procedure as methods/router/fit_router.py (fit a logistic
regression on val20 disagreement pairs -> apply to test80), but (1)
additionally computes AUROC over the test80 disagreement pairs, and (2)
does not save the frozen router (.pt). Results are reported to stdout only.

AUROC definition (not circular):
  feature  = sgn * (h_i - h_j),  sgn = +1 if TA prefers i else -1   (usable at deployment time)
  label    = 1 iff TA's choice is actually correct     (ground truth, needed only for evaluation)
  score    = the fitted router's decision_function
  subject  = test80 pairs where TA and the gated method disagree (the pairs where the router actually intervenes)

Usage:
  python router_auroc_report.py                          # 4 models x 2 gates, auto
  python router_auroc_report.py --direction und          # compare against the 07-20 doc's values
  python router_auroc_report.py --models fairx --gates probe
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from methods.router.router_canonical_table import (CONFIG, DIRECTION, cells_from_flat,  # noqa: E402
                                    load_probe, macro, resolve_ta, z)
from common.selection_protocol import SP, load_split  # noqa: E402

DISP_OF = {v[0]: k for k, v in CONFIG.items()}

_HCACHE = {}


def load_hidden(model):
    """Don't re-read the 2GB .pt for every gate (probe/blend share the same base hidden states)."""
    if model not in _HCACHE:
        import time
        t0 = time.time()
        d = torch.load(ROOT / f"results/a6000/probe_hidden/{model}/{model}_ALL_base_rmbench.pt",
                       map_location="cpu", weights_only=False)
        _HCACHE.clear()                         # keep only one model in memory at a time
        _HCACHE[model] = (d["meta"], d["hidden_all"].float().numpy(),
                          z(d["scores"].float().numpy()))
        print(f"  [{model}] loaded hidden states in {time.time() - t0:.0f}s", flush=True)
    return _HCACHE[model]


def run(model, gate, direction, C=0.01, max_iter=3000):
    disp = DISP_OF[model]
    _, und_lam, LB, (ap_, Lp), (ab, Lb) = CONFIG[disp]
    ta_dir = DIRECTION[model] if direction == "auto" else direction
    stem, lam = resolve_ta(model, ta_dir, und_lam)
    ta_raw = (ROOT / "results/a6000/projection_eval"
              / f"{stem}_corr_rmbench_rmbench.raw.jsonl")
    ta_method = f"corr_lam{lam}"

    val_ids, test_ids = load_split()
    val_ids, test_ids = set(val_ids), set(test_ids)

    meta, HA, zB = load_hidden(model)          # loaded only once per model (shared across gates)

    a_g, L_g = ((ap_, Lp) if gate == "probe" else (ab, Lb))
    Hfeat = HA[:, L_g + 1]                              # block L -> column L+1
    w_g, b_g = load_probe(model, a_g, L_g)
    zP_g = z(Hfeat @ w_g + b_g)
    zsec = zP_g if gate == "probe" else (1 - LB) * zB + LB * zP_g

    cm = {}
    for ln in open(ta_raw):
        r = json.loads(ln)
        if r["method"] == ta_method:
            cm[r["id"]] = r
    if not cm:
        raise SystemExit(f"no rows with method={ta_method!r} in {ta_raw}")
    zT = z(np.array([(cm[m["id"]]["score_chosen"] if m["role"] == "chosen"
                      else cm[m["id"]]["score_rejected"])[m["ri"]] for m in meta]))

    idx = {(m["id"], m["role"], m["ri"]): k for k, m in enumerate(meta)}
    ids = set(m["id"] for m in meta)

    # ---- fit on val20 disagreement pairs (same as fit_router.py)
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
                        LogisticRegression(C=C, max_iter=max_iter)).fit(Xtr, ytr)

    # ---- apply to test80: accuracy (canonical comparison) + disagreement-pair AUROC
    cells, Xte, yte = {}, [], []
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
                    x = (1.0 if mc > 0 else -1.0) * (Hfeat[ic] - Hfeat[ir])
                    if id_ in test_ids:                 # AUROC uses test80 only
                        Xte.append(x)
                        yte.append(1 if mc > 0 else 0)
                    pk = (mc > 0) if clf.decision_function([x])[0] > 0 else (ms > 0)
                wc[sp][0] += int(pk)
        cells[id_] = (id_.split("/")[0], wc)

    Xte, yte = np.array(Xte), np.array(yte)
    s = clf.decision_function(Xte)
    auroc = roc_auc_score(yte, s)
    acc = float(((s > 0) == (yte == 1)).mean())
    got = macro(cells, test_ids)
    ta_only = macro(cells_from_flat(zT, meta), test_ids)
    sec_only = macro(cells_from_flat(zsec, meta), test_ids)
    return {
        "model": model, "disp": disp, "gate": gate, "ta_dir": ta_dir,
        "ta_method": ta_method, "n_train": int(len(ytr)),
        "train_ta_correct": float(ytr.mean()),
        "n_test_pairs": int(len(yte)), "test_ta_correct": float(yte.mean()),
        "route_frac": 100 * n_route / n_pair,
        "auroc": float(auroc), "acc_at_0": acc,
        "avg": got["avg"], "easy": got["easy"], "normal": got["normal"],
        "hard": got["hard"], "ta_avg": ta_only["avg"], "sec_avg": sec_only["avg"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+",
                    default=["fullhs3", "fairx", "skywork_qwen", "skywork_llama"])
    ap.add_argument("--gates", nargs="+", default=["probe", "blend"],
                    choices=["probe", "blend"])
    ap.add_argument("--direction", default="auto", choices=["auto", "und", "des"])
    ap.add_argument("--C", type=float, default=0.01)
    ap.add_argument("--max-iter", type=int, default=3000)
    args = ap.parse_args()

    rows = []
    for m in args.models:
        for g in args.gates:
            r = run(m, g, args.direction, args.C, args.max_iter)
            rows.append(r)
            print(f"[{r['disp']:>13s}] gate={g:5s} dir={r['ta_dir']:3s} "
                  f"{r['ta_method']:12s} train={r['n_train']:5d} "
                  f"test_pairs={r['n_test_pairs']:5d} "
                  f"AUROC={r['auroc']:.3f} acc@0={r['acc_at_0']:.3f} "
                  f"base_rate={r['test_ta_correct']:.3f} "
                  f"route={r['route_frac']:.1f}%  Avg={r['avg']:.2f}", flush=True)

    print("\n| RM | gate | dir | test80 disagreement pairs | AUROC | acc@0 | TA-correct rate | Avg |")
    print("|---|---|---|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['disp']} | {r['gate']} | {r['ta_dir']} | {r['n_test_pairs']} | "
              f"{r['auroc']:.3f} | {r['acc_at_0']:.3f} | "
              f"{r['test_ta_correct']:.3f} | {r['avg']:.2f} |")


if __name__ == "__main__":
    main()
