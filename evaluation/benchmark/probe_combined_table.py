#!/usr/bin/env python3
"""Combined-row recomputation from the canonical probe HP search — CPU only.

  Ensemble (4 models x und corr/cross/orth_style):
    z(TA-edited RM score @pick lambda) (+) z(probe on **base** hidden), lambda_b is
    re-selected via the val20 canonical gate over 19 LBS points (0.05...0.95) (the
    lambda* is the base-blend optimum and is not carried over to TA-blend — decided 2026-07-13).
  Integrated transfer (fullhs3 x corr/cross/orth_style):
    z(edited score) (+) z(probe on **edited** hidden @L25) — single-model, one pass.

probe: artifacts/probes/{model}/{alpha}/probes/layer_{L}.pt (blend-HP combination)
hidden: results/a6000/probe_hidden/{model}/ (206643-49, A6000)
TA score: pick-lambda rows from results/a6000/projection_eval und raw (RM-Bench/RB2)

Output: results/a6000/analysis/probe_combined.json
Usage: python evaluation/benchmark/probe_combined_table.py
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from common.rb2_metrics import per_subset_accuracy_by_group  # noqa: E402
from common.selection_protocol import (format_pres, load_split, macro_on,  # noqa: E402
                                prompt_cells, select)

A6000 = ROOT / "results/a6000"
PE = A6000 / "projection_eval"
PH = A6000 / "probe_hidden"
AN = A6000 / "analysis"
LBS = [round(x * 0.05, 2) for x in range(1, 20)]
SP = ["easy", "normal", "hard"]
RB2_SUBS = ["Factuality", "Precise IF", "Math", "Safety", "Focus", "Ties"]

# blend-HP combination (canonical HP search)
PROBES = {"fullhs3": ("alpha_0p07", 25), "fairx": ("alpha_0p03", 30),
          "skywork_qwen": ("alpha_0", 35), "skywork_llama": ("alpha_0p1", 20)}
STEM = {"fullhs3": "fullhs3_cross_orth_svd", "fairx": "fairx_cross_orth_svd",
        "skywork_llama": "skywork_llama_cross_orth_svd",
        "skywork_qwen": "skywork_qwen_cross_orth_svd"}
ARMS = {"corr": "Correctness (und)", "cross": "Cross (und)", "orth_style": "Cross⊥style",
        "style": "Style (und)"}  # style ensemble added (2026-07-14); integrated skips if no dump
# des ensemble (2026-07-22): puts the des TA's (separate adapter, lambda<0) split20 pick in the base slot.
# Because the 2-stage raw only covers the pick lambda over the full set, there is no lambda re-search, only a lambda_b gate re-selection.
DES_ARMS = {"corr": "Correctness (des)", "cross": "Cross (des)",
            "orth_style": "Cross⊥style (des)", "style": "Style (des)"}
DES_STEM = {m: s.replace("_cross_orth_svd", "_desired_cross_orth_svd")
            for m, s in STEM.items()}

z = lambda x: (x - x.mean()) / x.std()


def probe_of(model):
    a, L = PROBES[model]
    p = torch.load(ROOT / f"artifacts/probes/{model}/{a}/probes/layer_{L}.pt",
                   weights_only=False, map_location="cpu")
    return p["weight"].float().squeeze(0), float(p["bias"]), a, L


def cells_from_flat(flat, meta):
    rec = defaultdict(lambda: {"domain": None, "c": {}, "r": {}})
    for k, m in enumerate(meta):
        e = rec[m["id"]]
        e["domain"] = m["domain"]
        e["c" if m["role"] == "chosen" else "r"][m["ri"]] = float(flat[k])
    return {i: (e["domain"], prompt_cells([e["c"][k] for k in range(3)],
                                          [e["r"][k] for k in range(3)]))
            for i, e in rec.items()}


def domain_breakdown(cells, ids):
    ids = set(ids)
    agg = defaultdict(lambda: {sp: [0, 0] for sp in SP})
    for i, (dom, w) in cells.items():
        if i in ids:
            for sp in SP:
                agg[dom][sp][0] += w[sp][0]
                agg[dom][sp][1] += w[sp][1]
    out = {}
    for dom, ws in sorted(agg.items()):
        m = {sp: ws[sp][0] / ws[sp][1] for sp in SP}
        m["avg"] = float(np.mean([m[sp] for sp in SP]))
        out[dom] = m
    return out


def ta_flat_rmbench(path, tag, meta):
    """Tag rows from the und raw -> flat array in dump-meta order (None if coverage is insufficient)"""
    cm = {}
    for l in open(path):
        r = json.loads(l)
        if r["method"] == tag:
            cm[r["id"]] = r
    flat = np.empty(len(meta))
    for k, m in enumerate(meta):
        r = cm.get(m["id"])
        if r is None:
            return None
        flat[k] = (r["score_chosen"] if m["role"] == "chosen" else r["score_rejected"])[m["ri"]]
    return flat


def ta_flat_rb2(model, arm, tag, meta, stem=None):
    # RB2 ids collide across subsets -> look up by (id, subset) key (fixed 2026-07-14)
    stem = stem or STEM[model]
    paths = [PE / f"{stem}_{arm}_rb2_rb2.raw.jsonl"] + \
            sorted(PE.glob(f"{stem}_ext*_rb2.raw.jsonl"))
    cm = {}
    for p in paths:
        if not p.exists():
            continue
        for l in open(p):
            r = json.loads(l)
            if r["method"] == tag:
                cm[(r["id"], r["subset"])] = r
        if cm:
            break
    if not cm:
        return None
    flat = np.empty(len(meta))
    for k, m in enumerate(meta):
        r = cm.get((m["id"], m["subset"]))
        if r is None:
            return None
        flat[k] = r["scores"][m["ri"]]
    return flat


def rb2_result(blend, meta):
    by_id = defaultdict(dict)
    info = {}
    for k, m in enumerate(meta):
        key = (m["id"], m["subset"])   # avoid id collisions (2026-07-14)
        by_id[key][m["ri"]] = float(blend[k])
        info[key] = m
    recs = [{"id": key[0], "subset": info[key]["subset"], "num_correct": info[key]["n_chosen"],
             "scores": [v[i] for i in sorted(v)]} for key, v in by_id.items()]
    subs = per_subset_accuracy_by_group(recs, lambda r: 0)[0]
    return {"subsets": {k: float(subs[k]) for k in RB2_SUBS},
            "overall": float(np.mean(list(subs.values())))}


def blend_and_select(zT, zP, meta, base_val, val_ids, test_ids, label):
    sweep, cells_by = {}, {}
    for lb in LBS:
        c = cells_from_flat((1 - lb) * zT + lb * zP, meta)
        sweep[f"λb={lb}"] = c
    pick, tol_pp = select(sweep, base_val, val_ids)
    lb = float(pick.split("=")[1])
    cells = sweep[pick]
    return {"row": label, "lb": lb, "pres": format_pres(tol_pp),
            "val20": macro_on(cells, val_ids), "test80": macro_on(cells, test_ids),
            "test80_domains": domain_breakdown(cells, test_ids)}, lb


def main():
    val_ids, test_ids = load_split()
    out = {"_spec": {"probes": {m: {"alpha": a, "layer": L} for m, (a, L) in PROBES.items()},
                     "protocol": "lambda_b re-selected via val20 gate over 19 LBS points; z-blend; "
                                 "probe=canonical blend-HP search result; hidden=A6000 probe_hidden dumps"},
           "ensemble": [], "ensemble_des": [], "integrated": []}

    for model in PROBES:
        w, b, a_tag, L = probe_of(model)
        dR_p = PH / model / f"{model}_L{L}_base_rmbench.pt"
        if not dR_p.exists():
            # extraction filenames differ per model (fullhs3_L25_base etc.)
            cands = list((PH / model).glob(f"*_L{L}_base_rmbench.pt"))
            if not cands:
                print(f"[skip] {model}: no base hidden")
                continue
            dR_p = cands[0]
        dR = torch.load(dR_p, weights_only=False)
        dB = torch.load(str(dR_p).replace("_rmbench.pt", "_rb2.pt"), weights_only=False)
        zP_rm = z((dR["hidden"].float() @ w + b).numpy())
        zP_rb = z((dB["hidden"].float() @ w + b).numpy())

        # base cells (canonical base raw) -> gate reference
        base_cells = {}
        for l in open(PE / f"{STEM[model]}_base_rmbench_rmbench.raw.jsonl"):
            r = json.loads(l)
            base_cells[r["id"]] = (r["domain"], prompt_cells(r["score_chosen"], r["score_rejected"]))
        bv = macro_on(base_cells, val_ids)

        uni = {r["method"]: r for r in
               json.loads((AN / f"split20_unified_{model}.json").read_text())["rows"]}
        for arm, method in ARMS.items():
            r = uni.get(method)
            if r is None or "lam" not in (r.get("pick") or ""):
                print(f"[skip] {model}/{arm}: no und pick")
                continue
            tag = r["pick"]
            und_raw = PE / f"{STEM[model]}_{arm}_rmbench_rmbench.raw.jsonl"
            fT = ta_flat_rmbench(und_raw, tag, dR["meta"]) if und_raw.exists() else None
            if fT is None:
                print(f"[skip] {model}/{arm}: insufficient TA flat coverage ({tag})")
                continue
            res, lb = blend_and_select(z(fT), zP_rm, dR["meta"], bv, val_ids, test_ids,
                                       f"{method} + probe (ensemble)")
            res.update({"model": model, "arm": arm, "ta_pick": tag,
                        "probe": {"alpha": a_tag, "layer": L}})
            fTr = ta_flat_rb2(model, arm, tag, dB["meta"])
            if fTr is not None:
                res["rb2"] = rb2_result((1 - lb) * z(fTr) + lb * zP_rb, dB["meta"])
            out["ensemble"].append(res)
            t = res["test80"]
            rb = res.get("rb2", {}).get("overall")
            print(f"[ens] {model:14s} {arm:10s} {tag:22s} λb={lb:<4} ({res['pres']}) "
                  f"H {t['hard']*100:.2f} Avg {t['avg']*100:.2f} RB2 {rb*100 if rb else float('nan'):.2f}")

        # -- des ensemble: puts the des TA pick in the base slot (probe/lambda_b protocol is the same as und) --
        for arm, method in DES_ARMS.items():
            r = uni.get(method)
            if r is None or "lam" not in (r.get("pick") or ""):
                print(f"[skip] {model}/{arm}(des): no des pick")
                continue
            tag = r["pick"]
            des_raw = PE / f"{DES_STEM[model]}_{arm}_rmbench_rmbench.raw.jsonl"
            fT = ta_flat_rmbench(des_raw, tag, dR["meta"]) if des_raw.exists() else None
            if fT is None:
                print(f"[skip] {model}/{arm}(des): insufficient TA flat coverage ({tag})")
                continue
            res, lb = blend_and_select(z(fT), zP_rm, dR["meta"], bv, val_ids, test_ids,
                                       f"{method} + probe (ensemble)")
            res.update({"model": model, "arm": arm, "ta_pick": tag,
                        "probe": {"alpha": a_tag, "layer": L}})
            fTr = ta_flat_rb2(model, arm, tag, dB["meta"], stem=DES_STEM[model])
            if fTr is not None:
                res["rb2"] = rb2_result((1 - lb) * z(fTr) + lb * zP_rb, dB["meta"])
            out["ensemble_des"].append(res)
            t = res["test80"]
            rb = res.get("rb2", {}).get("overall")
            print(f"[des] {model:14s} {arm:10s} {tag:22s} λb={lb:<4} ({res['pres']}) "
                  f"H {t['hard']*100:.2f} Avg {t['avg']*100:.2f} RB2 {rb*100 if rb else float('nan'):.2f}")

        # -- integrated transfer: every arm with an edited hidden dump (based on the und pick) --
        TAGARM = {"corr": "corr", "cross": "cross", "orth_style": "orthstyle", "style": "style"}
        for arm, method in ARMS.items():
            r = uni.get(method)
            if r is None or "lam" not in (r.get("pick") or ""):
                continue
            lam_pick = float(r["pick"].split("lam")[1])
            dump_tag = f"{model}_L{L}_{TAGARM[arm]}_lam{lam_pick:+.2f}"
            p_rm = PH / model / f"{dump_tag}_rmbench.pt"
            if True:
                if not p_rm.exists():
                    print(f"[skip] integrated {model}/{arm}: no dump ({dump_tag})")
                    continue
                de = torch.load(p_rm, weights_only=False)
                drb_e = torch.load(PH / model / f"{dump_tag}_rb2.pt", weights_only=False)
                zBe = z(de["scores"].numpy())
                zPe = z((de["hidden"].float() @ w + b).numpy())
                res, lb = blend_and_select(zBe, zPe, de["meta"], bv, val_ids, test_ids,
                                           f"{ARMS[arm]} + probe (integrated, transfer)")
                res.update({"model": model, "arm": arm, "ta_pick": dump_tag,
                            "probe": {"alpha": a_tag, "layer": L}})
                blend_rb = ((1 - lb) * z(drb_e["scores"].numpy())
                            + lb * z((drb_e["hidden"].float() @ w + b).numpy()))
                res["rb2"] = rb2_result(blend_rb, drb_e["meta"])
                out["integrated"].append(res)
                t = res["test80"]
                print(f"[int] {model:14s} {arm:10s} {dump_tag:28s} λb={lb:<4} ({res['pres']}) "
                      f"H {t['hard']*100:.2f} Avg {t['avg']*100:.2f} RB2 {res['rb2']['overall']*100:.2f}")

    p = AN / "probe_combined.json"
    # Preserve existing rows for uncomputed combinations (prevents row loss while a dump is isolated/pending re-extraction)
    if p.exists():
        prev = json.loads(p.read_text())
        for kind in ("ensemble", "ensemble_des", "integrated"):
            have = {(r["model"], r["arm"]) for r in out[kind]}
            for r in prev.get(kind, []):
                if (r["model"], r["arm"]) not in have:
                    out[kind].append(r)
                    print(f"[keep] {kind} {r['model']}/{r['arm']} (preserving existing row)")
    AN.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"\n✓ {p}")


if __name__ == "__main__":
    main()
