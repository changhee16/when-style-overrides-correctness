#!/usr/bin/env python3
"""BoN 5-method comparison table (Base RM / Probe only / Base+probe blend /
Correctness TA / TA+probe ensemble) -- computed as a flat point estimate over
a single N=64 pool.

Requires 3 scoring outputs (all over the same pool produced by
bon_{gsm8k,popqa,ultrafeedback}_gen.py):
  --scored       : default run of bon_gsm8k_score.py (raw_RB, raw_pT=standalone probe)
  --scored-blend : bon_gsm8k_score.py --probe <blend-layer probe> (raw_pT=blend probe)
  --scored-corr  : bon_gsm8k_score_orth_variants.py --adapter correctness=... --plan correctness=<lam>
                   (stored in the scores dict under the "correctness_lam{lam:.1f}" tag)

The TA+probe ensemble formula is identical to the one finalized on the
RM-Bench side -- it blends the TA-edited raw score with the blend-probe score
taken from the BASE hidden states (not the "integrated" variant that passes
the probe through the TA-edited hidden states again).

--dataset gsm8k/popqa can be auto-graded (ground truth available) -- reuses
build_correct_fn from bon_n_sweep.py.
--dataset ultrafeedback has no ground truth, so instead of accuracy it only
shows each method's mean picked raw score (judge-based quality evaluation is
planned for a separate script).

Usage:
    python evaluation/bon/bon_5method_table.py --dataset gsm8k \
        --gen results/bon_gsm8k/llama3_gsm8k_test_n64_t1p0.jsonl \
        --scored results/bon_gsm8k/llama3_gsm8k_test_n64_t1p0_scored.jsonl \
        --scored-blend results/bon_gsm8k/llama3_gsm8k_test_n64_t1p0_scored_blendprobe.jsonl \
        --scored-corr results/bon_gsm8k/llama3_gsm8k_test_n64_t1p0_corr_lam07.jsonl \
        --corr-tag correctness_lam0.7 --lam-blend 0.5 --lam-ta-ensemble 0.3
"""
import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.bon.bon_n_sweep import load_correctness, DEFAULT_GEN  # noqa: E402
from evaluation.bon.bon_method_scores import compute_method_scores  # noqa: E402


def eval_selector(tag, scores_by_id, ids, correct, lens):
    accs, plens, vw = [], [], []
    for i in ids:
        s = scores_by_id[i]
        pick = int(np.argmax(s))
        med = statistics.median(lens[i])
        accs.append(correct[i][pick] if correct is not None else None)
        plens.append(lens[i][pick])
        vw.append((lens[i][pick] >= med) and correct is not None and not correct[i][pick])
    row = {"tag": tag, "n": len(ids), "mean_len": sum(plens) / len(plens),
           "median_len": statistics.median(plens),
           "mean_picked_score": float(np.mean([scores_by_id[i][int(np.argmax(scores_by_id[i]))] for i in ids]))}
    if correct is not None:
        row["bon_acc"] = sum(accs) / len(accs) * 100
        row["verbose_wrong_pct"] = sum(vw) / len(vw) * 100
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gsm8k", "gsm8k_llm", "popqa", "popqa_llm", "ultrafeedback"], required=True)
    ap.add_argument("--gen", default=None)
    ap.add_argument("--llm-graded", default=None,
                     help="Required when --dataset popqa_llm: the jsonl produced by popqa_llm_grade_full.py")
    ap.add_argument("--scored", required=True)
    ap.add_argument("--scored-blend", required=True)
    ap.add_argument("--scored-corr", required=True)
    ap.add_argument("--corr-tag", default="correctness_lam0.7")
    ap.add_argument("--lam-blend", type=float, required=True,
                     help="Base+probe blend lambda (reuses the value already selected on RM-Bench)")
    ap.add_argument("--lam-ta-ensemble", type=float, required=True,
                     help="TA+probe ensemble lambda (reuses the value already selected on RM-Bench)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    has_gt = args.dataset in ("gsm8k", "gsm8k_llm", "popqa", "popqa_llm")
    gen_path = args.gen or (DEFAULT_GEN.get(args.dataset) if has_gt else None)
    if gen_path is None:
        ap.error("--gen required for ultrafeedback")

    gen = {json.loads(l)["id"]: json.loads(l) for l in open(gen_path)}
    scored = {json.loads(l)["id"]: json.loads(l) for l in open(args.scored)}
    scored_blend = {json.loads(l)["id"]: json.loads(l) for l in open(args.scored_blend)}
    scored_corr = {json.loads(l)["id"]: json.loads(l) for l in open(args.scored_corr)}
    ids = sorted(set(gen) & set(scored) & set(scored_blend) & set(scored_corr))
    print(f"prompts: {len(ids)}")

    correct, lens = None, {}
    if has_gt:
        correct = load_correctness(args.dataset, ids, gen, args.llm_graded)
    for i in ids:
        lens[i] = scored[i].get("len_chars") or [len(r) for r in gen[i]["responses"]]

    lam_b, lam_e = args.lam_blend, args.lam_ta_ensemble
    methods = compute_method_scores(ids, scored, scored_blend, scored_corr, args.corr_tag,
                                     lam_b, lam_e)

    rows = [
        eval_selector("Base RM", methods["base"], ids, correct, lens),
        eval_selector("Probe only", methods["probe"], ids, correct, lens),
        eval_selector(f"Base+probe blend (lam={lam_b})", methods["blend"], ids, correct, lens),
        eval_selector(f"Correctness TA ({args.corr_tag})", methods["corr"], ids, correct, lens),
        eval_selector(f"TA+probe ensemble (lam={lam_e})", methods["ta_ensemble"], ids, correct, lens),
    ]

    if has_gt:
        oracle = sum(any(correct[i]) for i in ids) / len(ids) * 100
        rand = sum(sum(correct[i]) / len(correct[i]) for i in ids) / len(ids) * 100
        print(f"oracle {oracle:.2f}  random {rand:.2f}")
        print(f"\n{'method':32s} {'BoN Acc':>8s} {'MeanLen':>8s} {'MedLen':>7s} {'Verb+Wrong%':>11s}")
        for row in rows:
            print(f"{row['tag']:32s} {row['bon_acc']:8.2f} {row['mean_len']:8.1f} "
                  f"{row['median_len']:7.0f} {row['verbose_wrong_pct']:11.2f}")
    else:
        print(f"\n{'method':32s} {'MeanPickedScore':>15s} {'MeanLen':>8s} {'MedLen':>7s}")
        for row in rows:
            print(f"{row['tag']:32s} {row['mean_picked_score']:15.3f} {row['mean_len']:8.1f} "
                  f"{row['median_len']:7.0f}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"n": len(ids), "results": rows}, indent=1))
        print(f"✓ Saved {args.out}")


if __name__ == "__main__":
    main()
