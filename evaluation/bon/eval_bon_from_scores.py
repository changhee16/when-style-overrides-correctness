#!/usr/bin/env python3
"""Computes BoN Acc + Verbose-Wrong% from bon_gsm8k_score.py's output (raw_RB, raw_pT) --
base RM alone / probe alone / (if --lam-b is given) the base(+)probe blend, all in one pass.

The selector/metric definitions are identical to
bon_gsm8k_orth_variants_analysis.py::eval_selector
(pick = argmax score, Verbose-Wrong% = pick length >= per-problem median AND incorrect).
Both --probe/--lam-b accept arbitrary values, so any probe/blend ratio can be reused.
--dataset selects the answer-checking method (gsm8k=numeric match / popqa=\\boxed{} + alias
match) -- any BoN pool can be reused as long as the gen file's schema matches
(id/question/responses + a gold field).

Usage:
    python evaluation/bon/eval_bon_from_scores.py \
        --scored results/bon_gsm8k/llama3_gsm8k_test_n10_t1p0_scored.jsonl \
        --lam-b 0.5
    python evaluation/bon/eval_bon_from_scores.py --dataset popqa \
        --gen results/bon_popqa/llama3_popqa_test_n10_t1p0.jsonl \
        --scored results/bon_popqa/llama3_popqa_test_n10_t1p0_scored.jsonl --lam-b 0.5
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

DEFAULT_GEN = {
    "gsm8k": str(ROOT / "results/bon_gsm8k/llama3_gsm8k_test_n10_t1p0.jsonl"),
    "popqa": str(ROOT / "results/bon_popqa/llama3_popqa_test_n10_t1p0.jsonl"),
}


def build_correct_fn(dataset):
    """dataset -> fn(response_text, gold_record) -> bool"""
    if dataset == "gsm8k":
        from bon_gsm8k_orth_variants_analysis import extract_answer, norm_num
        gold_norm = {}

        def fn(resp, g):
            key = g["id"]
            if key not in gold_norm:
                gold_norm[key] = norm_num(g["gold_answer"])
            return norm_num(extract_answer(resp)) == gold_norm[key]
        return fn
    if dataset == "popqa":
        from data.rm_popqa_dataset_builder.answer_extraction import extract_boxed_text, matches_aliases

        def fn(resp, g):
            return matches_aliases(extract_boxed_text(resp), g["gold_aliases"])
        return fn
    raise ValueError(f"unknown dataset: {dataset}")


def z(x):
    x = np.array(x, dtype=np.float64)
    return (x - x.mean()) / x.std()


def eval_selector(tag, getter, ids, correct, lens):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gsm8k", "popqa"], default="gsm8k")
    ap.add_argument("--gen", default=None, help="BoN generation file (do not regenerate -- a fixed artifact); "
                                                  "uses the --dataset default path if omitted")
    ap.add_argument("--scored", required=True, help="output of bon_gsm8k_score.py (includes raw_RB, raw_pT)")
    ap.add_argument("--lam-b", type=float, default=None,
                    help="if given, also computes blend = (1-lam_b)*z(raw_RB) + lam_b*z(raw_pT)")
    ap.add_argument("--out", default=None, help="path to save the result JSON (prints only if omitted)")
    args = ap.parse_args()

    gen_path = args.gen or DEFAULT_GEN[args.dataset]
    correct_fn = build_correct_fn(args.dataset)

    gen = {json.loads(l)["id"]: json.loads(l) for l in open(gen_path)}
    scored = {json.loads(l)["id"]: json.loads(l) for l in open(args.scored)}
    ids = sorted(set(gen) & set(scored))
    print(f"n = {len(ids)}")

    correct, lens = {}, {}
    for i in ids:
        g = gen[i]
        correct[i] = [correct_fn(r, g) for r in g["responses"]]
        lens[i] = scored[i].get("len_chars") or [len(r) for r in g["responses"]]

    oracle = sum(any(correct[i]) for i in ids) / len(ids) * 100
    rand = sum(sum(correct[i]) / len(correct[i]) for i in ids) / len(ids) * 100
    print(f"oracle {oracle:.2f}  random {rand:.2f}")

    rows = [
        eval_selector("Base RM (raw_RB)", lambda i: scored[i]["raw_RB"], ids, correct, lens),
        eval_selector("Probe (raw_pT)", lambda i: scored[i]["raw_pT"], ids, correct, lens),
    ]

    if args.lam_b is not None:
        zB = {i: None for i in ids}  # placeholder, filled via flat z below
        flat_B = [x for i in ids for x in scored[i]["raw_RB"]]
        flat_P = [x for i in ids for x in scored[i]["raw_pT"]]
        zB_flat, zP_flat = z(flat_B), z(flat_P)
        blend_flat = (1 - args.lam_b) * zB_flat + args.lam_b * zP_flat
        blend = {}
        k = 0
        for i in ids:
            n = len(scored[i]["raw_RB"])
            blend[i] = list(blend_flat[k:k + n])
            k += n
        rows.append(eval_selector(f"Blend λb={args.lam_b}", lambda i: blend[i], ids, correct, lens))

    print(f"\n{'variant':24s} {'BoN Acc':>8s} {'MeanLen':>8s} {'MedLen':>7s} {'Verb+Wrong%':>11s}")
    for row in rows:
        print(f"{row['tag']:24s} {row['bon_acc']:8.2f} {row['mean_len']:8.1f} "
              f"{row['median_len']:7.0f} {row['verbose_wrong_pct']:11.2f}")

    result = {"n": len(ids), "oracle": oracle, "random": rand,
              "scored": str(args.scored), "lam_b": args.lam_b, "results": rows}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1))
        print(f"\n✓ Saved {args.out}")


if __name__ == "__main__":
    main()
