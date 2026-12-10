#!/usr/bin/env python3
"""BoN accuracy for SVD-projection arms (orth_style/span/random, corrO_style/random)
+ combined orth_style⊕probe blend.

Reads:
    results/bon_gsm8k/llama3_gsm8k_test_n10_t1p0.jsonl            (generations + gold)
    results/bon_gsm8k/llama3_gsm8k_test_n10_t1p0_scored.jsonl      (base RM + probe raw scores)
    results/bon_gsm8k/llama3_gsm8k_test_n10_t1p0_orthvariants_scored.jsonl (this experiment)

Writes: results/bon_gsm8k_analysis/bon_orth_variants_results.json
"""
import json
import os
import re
import statistics
from pathlib import Path

import numpy as np

ROOT = os.path.join(os.environ.get("RM_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results/bon_gsm8k")
OUT = os.path.join(os.environ.get("RM_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "results/bon_gsm8k_analysis/bon_orth_variants_results.json")


def extract_answer(text):
    m = re.findall(r"####\s*([-+]?[\d,]*\.?\d+)", text)
    if m: return m[-1].replace(",", "")
    m = re.findall(r"\\boxed\{([-+]?[\d,]*\.?\d+)\}", text)
    if m: return m[-1].replace(",", "")
    m = re.findall(r"([-+]?[\d,]*\.?\d+)", text)
    if m: return m[-1].replace(",", "")
    return None


def norm_num(s):
    if s is None: return None
    try:
        f = float(s)
        return str(int(f)) if f == int(f) else str(f)
    except ValueError:
        return None


def main():
    gen = {json.loads(l)["id"]: json.loads(l) for l in open(f"{ROOT}/llama3_gsm8k_test_n10_t1p0.jsonl")}
    scored = {json.loads(l)["id"]: json.loads(l) for l in open(f"{ROOT}/llama3_gsm8k_test_n10_t1p0_scored.jsonl")}
    orth_path = Path(f"{ROOT}/llama3_gsm8k_test_n10_t1p0_orthvariants_scored.jsonl")
    if not orth_path.exists():
        print(f"[!] {orth_path} not found — job not finished yet")
        return
    orth = {json.loads(l)["id"]: json.loads(l) for l in open(orth_path)}

    ids = sorted(set(gen) & set(scored) & set(orth))
    print(f"n = {len(ids)}")

    correct, lens = {}, {}
    for i in ids:
        g = gen[i]
        gold = norm_num(g["gold_answer"])
        correct[i] = [norm_num(extract_answer(r)) == gold for r in g["responses"]]
        lens[i] = [len(r) for r in g["responses"]]

    oracle = sum(any(correct[i]) for i in ids) / len(ids) * 100
    rand = sum(sum(correct[i]) / len(correct[i]) for i in ids) / len(ids) * 100
    print(f"oracle {oracle:.2f}  random {rand:.2f}")

    def eval_selector(tag, getter):
        accs, plens, vw = [], [], []
        for i in ids:
            s = getter(i)
            pick = max(range(len(s)), key=lambda k: s[k])
            med = statistics.median(lens[i])
            accs.append(correct[i][pick])
            plens.append(lens[i][pick])
            vw.append((lens[i][pick] >= med) and not correct[i][pick])
        return {"tag": tag, "n": len(ids), "bon_acc": sum(accs) / len(accs) * 100,
                "mean_len": sum(plens) / len(plens), "median_len": statistics.median(plens),
                "verbose_wrong_pct": sum(vw) / len(vw) * 100}

    tags = sorted({t for i in ids for t in orth[i]["scores"]})
    rows = [eval_selector("Base RM (ref)", lambda i: scored[i]["raw_RB"])]
    for tag in tags:
        rows.append(eval_selector(tag, lambda i, t=tag: orth[i]["scores"][t]))

    # combined: orth_style_lam{L} ⊕ probe (post-hoc z-blend, own-distribution stats,
    # matching bon_results.json's "norm" convention — NOT helpsteer3 stats)
    for L in ["1.0", "2.0", "3.0"]:
        tag_o = f"orth_style_lam{L}"
        if tag_o not in tags:
            continue
        zO = np.array([orth[i]["scores"][tag_o] for i in ids])
        zP = np.array([scored[i]["raw_pT"] for i in ids])
        muO, sgO = zO.mean(), zO.std()
        muP, sgP = zP.mean(), zP.std()
        zOn, zPn = (zO - muO) / sgO, (zP - muP) / sgP
        for lam_b in [0.3, 0.5, 0.7]:
            blend = (1 - lam_b) * zOn + lam_b * zPn
            rows.append(eval_selector(f"Combined orth_style(λ{L})+probe λb={lam_b}",
                                       lambda i, row=dict(zip(ids, blend)): row[i]))

    print(f"\n{'RM':40s} {'BoN Acc':>8s} {'MeanLen':>8s} {'MedLen':>7s} {'Verb+Wrong%':>11s}")
    for row in rows:
        print(f"{row['tag']:40s} {row['bon_acc']:8.2f} {row['mean_len']:8.1f} "
              f"{row['median_len']:7.0f} {row['verbose_wrong_pct']:11.2f}")

    Path(OUT).parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w") as f:
        json.dump({"n": len(ids), "oracle": oracle, "random": rand, "results": rows}, f, indent=1)
    print(f"\nsaved -> {OUT}")


if __name__ == "__main__":
    main()
