#!/usr/bin/env python3
"""Recompute RewardBench-2 summary from a raw JSONL — no inference needed.

Use this whenever the metric definition changes. The raw JSONL is produced by
eval_reward_bench2.py with --raw_output_path.

Example:
    python evaluation/benchmark/compute_metrics_rb2.py \\
        --raw_path  results/reward_bench2/rb2_debias_Skywork_Llama.raw.jsonl \\
        --output_path results/reward_bench2/rb2_debias_Skywork_Llama.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.rb2_metrics import compute_summary, STANDARD_SUBSETS, TIES_SUBSET


def _print_lambda(label, per_subset):
    print(f"\n--- [{label}] ---")
    print(f"  {'Subset':<22}  {'Accuracy':>10}")
    print("  " + "-" * 36)
    for s in (*STANDARD_SUBSETS, TIES_SUBSET):
        if s in per_subset:
            print(f"  {s:<22}  {per_subset[s]['accuracy']:>10.4f}")
    if "overall" in per_subset:
        print("  " + "-" * 36)
        print(f"  {'OVERALL (macro)':<22}  {per_subset['overall']['accuracy']:>10.4f}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw_path", required=True, help="Per-sample raw JSONL produced by eval_reward_bench2.py")
    p.add_argument("--output_path", required=True, help="Summary JSON to write")
    p.add_argument("--standard_mode", default="best_of_4", choices=["best_of_4", "pairwise"],
                   help="Metric for non-Ties subsets. best_of_4 matches leaderboard.")
    p.add_argument("--base_model", default=None, help="Optional metadata to include in output.")
    p.add_argument("--lora_path", default=None, help="Optional metadata to include in output.")
    args = p.parse_args()

    records = []
    with open(args.raw_path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    print(f"Loaded {len(records)} raw records from {args.raw_path}")

    summary = compute_summary(records, standard_mode=args.standard_mode)
    for label, per_subset in summary.items():
        _print_lambda(label, per_subset)

    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    payload = {
        "base_model": args.base_model,
        "lora_path": args.lora_path,
        "standard_mode": args.standard_mode,
        "raw_path": args.raw_path,
        "results": summary,
    }
    with open(args.output_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSummary saved to {args.output_path}")


if __name__ == "__main__":
    main()
