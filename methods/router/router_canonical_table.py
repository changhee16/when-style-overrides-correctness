#!/usr/bin/env python3
"""TA×Probe Router — canonical unified table (RM-Bench test80, domain-macro).

Each method uses its own canonical probe:
  - Probe only        : standalone-optimal probe (selected by probe_artifact_full_search)
  - Base RM + Probe   : blend-optimal probe (probe_combined_table PROBES)
  - Router (TA/Probe) : Correctness TA vs Probe-only  → probe-only probe/layer
  - Router (TA/Blend) : Correctness TA vs Base RM+Probe → blend probe/layer

Router = L2-logistic trained on val20 disagreement pairs (feature = hidden-state
difference aligned with the TA selection, no ground-truth label needed) → applied
to test80. metric = selection_protocol.prompt_cells + domain-macro (same as the
canonical table; base/probe-only/blend match Table 1 to the decimal point).

TA direction (--direction):
  und  : undesired TV (subtract, +λ) — the direction used in the existing table,
         common to all models (default, backward-compatible)
  des  : desired TV (add, −λ, dedicated adapter)
  auto : canonical RM-strength convention — weak RMs (fullhs3, fairx) = und,
         strong RMs (the Skywork family) = des
The λ tag and raw stem are resolved automatically from the corresponding arm pick
in split20_unified_{model}.json (no hardcoding), and for und it is verified against
the existing CONFIG value. The probe (α,L) and λ_b are gated on the base RM and are
direction-independent, so they are used as-is.

Note: previous non-canonical numbers (both routers unified under a single
layer-29 probe) have been discarded.

Usage:
    python methods/router/router_canonical_table.py            # und, all models, saves md+json
    python methods/router/router_canonical_table.py --models FullHS3 FairX
    python methods/router/router_canonical_table.py --direction auto   # canonical direction convention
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
from common.selection_protocol import SP, load_split, prompt_cells  # noqa: E402
from evaluation.benchmark.probe_combined_table import ARMS, DES_ARMS, STEM, DES_STEM, AN  # noqa: E402

z = lambda x: (x - x.mean()) / x.std()

# disp: (model, und corr λ tag (for verification), λ_b, probe-only (α,L), blend (α,L))
CONFIG = {
    "FullHS3":       ("fullhs3",       "+0.70", 0.5, (0.1, 29), (0.07, 25)),
    "FairX":         ("fairx",         "+1.50", 0.7, (0.1, 31), (0.03, 30)),
    "Skywork-Qwen":  ("skywork_qwen",  "+3.00", 0.2, (0.1, 35), (0.0, 35)),
    "Skywork-Llama": ("skywork_llama", "+0.10", 0.4, (0.3, 30), (0.1, 20)),
}
# Canonical RM-strength convention (RB2 basis: weak=und, strong=des)
DIRECTION = {"fullhs3": "und", "fairx": "und",
             "skywork_qwen": "des", "skywork_llama": "des"}
METHODS = ["Base RM", "Correctness TA", "Probe only", "Base RM + Probe",
           "Correctness TA + Probe", "Router (TA/Probe)", "Router (TA/Blend)"]


def resolve_ta(model, ta_dir, und_lam):
    """direction → (raw stem, corr λ tag). λ is resolved from the split20 pick."""
    arm = (ARMS if ta_dir == "und" else DES_ARMS)["corr"]
    stem = (STEM if ta_dir == "und" else DES_STEM)[model]
    rows = {r["method"]: r for r in
            json.loads((AN / f"split20_unified_{model}.json").read_text())["rows"]}
    lam = rows[arm]["pick"].replace("corr_lam", "")
    if ta_dir == "und" and lam != und_lam:
        print(f"  ⚠ {model}: und λ pick {lam} ≠ CONFIG {und_lam}")
    return stem, lam


def atag(a):
    return "alpha_0" if a == 0 else "alpha_" + str(a).replace(".", "p")


def load_probe(model, a, L):
    p = torch.load(ROOT / f"artifacts/probes/{model}/{atag(a)}/probes/layer_{L}.pt",
                   map_location="cpu", weights_only=False)
    return p["weight"].float().view(-1).numpy(), float(p.get("bias", 0) or 0)


def cells_from_flat(flat, meta):
    rec = defaultdict(lambda: {"dom": None, "c": {}, "r": {}})
    for k, m in enumerate(meta):
        e = rec[m["id"]]
        e["dom"] = m["domain"]
        e["c" if m["role"] == "chosen" else "r"][m["ri"]] = float(flat[k])
    return {i: (e["dom"], prompt_cells([e["c"][k] for k in range(3)],
                                       [e["r"][k] for k in range(3)]))
            for i, e in rec.items()}


def macro(cells, test_ids):
    agg = defaultdict(lambda: {sp: [0, 0] for sp in SP})
    for i, (dom, w) in cells.items():
        if i in test_ids:
            for sp in SP:
                agg[dom][sp][0] += w[sp][0]
                agg[dom][sp][1] += w[sp][1]
    lv = {sp: 100 * np.mean([agg[d][sp][0] / agg[d][sp][1] for d in agg]) for sp in SP}
    return dict(easy=lv["easy"], normal=lv["normal"], hard=lv["hard"],
                avg=float(np.mean([lv[s] for s in SP])))


def run_model(disp, val_ids, test_ids, direction="und"):
    model, und_lam, LB, (ap, Lp), (ab, Lb) = CONFIG[disp]
    ta_dir = DIRECTION[model] if direction == "auto" else direction
    stem, lam = resolve_ta(model, ta_dir, und_lam)
    print(f"[{disp}] TA {ta_dir} corr_lam{lam}  (stem {stem})")
    d = torch.load(ROOT / f"results/a6000/probe_hidden/{model}/{model}_ALL_base_rmbench.pt",
                   map_location="cpu", weights_only=False)
    meta, HA = d["meta"], d["hidden_all"].float().numpy()
    Hpo, Hbl = HA[:, Lp + 1], HA[:, Lb + 1]          # block L → column L+1
    wpo, bpo = load_probe(model, ap, Lp)
    wbl, bbl = load_probe(model, ab, Lb)
    zB = z(d["scores"].float().numpy())
    zPo, zPb = z(Hpo @ wpo + bpo), z(Hbl @ wbl + bbl)
    cm = {}
    raw = ROOT / f"results/a6000/projection_eval/{stem}_corr_rmbench_rmbench.raw.jsonl"
    for ln in open(raw):
        r = json.loads(ln)
        if r["method"] == f"corr_lam{lam}":
            cm[r["id"]] = r
    zT = z(np.array([(cm[m["id"]]["score_chosen"] if m["role"] == "chosen"
                      else cm[m["id"]]["score_rejected"])[m["ri"]] for m in meta]))
    zBl = (1 - LB) * zB + LB * zPb
    zTP = (1 - LB) * zT + LB * zPb

    out = {}
    for name, flat in [("Base RM", zB), ("Correctness TA", zT), ("Probe only", zPo),
                       ("Base RM + Probe", zBl), ("Correctness TA + Probe", zTP)]:
        out[name] = macro(cells_from_flat(flat, meta), test_ids)

    idx = {(m["id"], m["role"], m["ri"]): k for k, m in enumerate(meta)}
    ids = set(m["id"] for m in meta)

    def router(zsec, Hfeat):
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
                    sgn = 1.0 if mc > 0 else -1.0
                    Xtr.append(sgn * (Hfeat[ic] - Hfeat[ir]))
                    ytr.append(1 if mc > 0 else 0)
        clf = make_pipeline(StandardScaler(),
                            LogisticRegression(C=0.01, max_iter=3000)).fit(np.array(Xtr), np.array(ytr))
        cells = {}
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
                    if (mc > 0) == (ms > 0):
                        pk = mc > 0
                    else:
                        t = clf.decision_function([(1.0 if mc > 0 else -1.0) * (Hfeat[ic] - Hfeat[ir])])[0] > 0
                        pk = (mc > 0) if t else (ms > 0)
                    wc[sp][0] += int(pk)
            cells[id_] = (id_.split("/")[0], wc)
        return macro(cells, test_ids)

    out["Router (TA/Probe)"] = router(zPo, Hpo)   # probe-only probe·layer
    out["Router (TA/Blend)"] = router(zBl, Hbl)   # blend probe·layer
    out["_config"] = dict(ta_dir=ta_dir, ta_stem=stem, corr_lam=lam, lambda_b=LB,
                          probe_only=[ap, Lp], blend=[ab, Lb])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(CONFIG), choices=list(CONFIG))
    ap.add_argument("--direction", default="und", choices=["und", "des", "auto"],
                    help="TA direction. auto=canonical RM-strength convention (weak=und, strong=des)")
    ap.add_argument("--out-md", default=None,
                    help="Default: results/analysis/router_canonical_table[_{dir}].md (no suffix for und)")
    ap.add_argument("--out-json", default=None)
    args = ap.parse_args()
    sfx = "" if args.direction == "und" else f"_{args.direction}"
    out_md = args.out_md or f"results/analysis/router_canonical_table{sfx}.md"
    out_json = args.out_json or f"results/analysis/router_canonical_table{sfx}.json"
    val_ids, test_ids = load_split()
    val_ids, test_ids = set(val_ids), set(test_ids)

    results = {disp: run_model(disp, val_ids, test_ids, args.direction)
               for disp in args.models}

    dtxt = {"und": "undesired TV (+λ), common to all models",
            "des": "desired TV (−λ, dedicated adapter), common to all models",
            "auto": "canonical RM-strength convention — weak RMs (FullHS3, FairX)=und, strong RMs (the Skywork family)=des"}
    lines = ["# TA×Probe Router — canonical unified table (RM-Bench test80, domain-macro)", "",
             "Each router uses the same probe as the method it gates (TA/Probe→standalone, TA/Blend→blend).",
             "Router = trained on val20 disagreement pairs → applied to test80. Previous non-canonical numbers (single layer-29 probe) have been discarded.",
             f"TA direction: **{args.direction}** — {dtxt[args.direction]}. "
             "probe (α,L) and λ_b are gated on the base RM and are direction-independent.", "",
             "| Model | Method | Easy | Normal | Hard | Avg |", "|---|---|---|---|---|---|"]
    for disp in args.models:
        for nm in METHODS:
            r = results[disp][nm]
            lines.append(f"| {disp} | {nm} | {r['easy']:.2f} | {r['normal']:.2f} | {r['hard']:.2f} | {r['avg']:.2f} |")
    md = "\n".join(lines) + "\n"
    (ROOT / out_md).write_text(md)
    (ROOT / out_json).write_text(json.dumps(results, ensure_ascii=False, indent=1))
    print(md)
    print(f"Saved: {out_md} / {out_json}")


if __name__ == "__main__":
    main()
