#!/usr/bin/env python3
"""Report char-length statistics for the gsm8k_rmbench dataset.

Outputs:
  - Per-split table (side × style)
  - Combined train+test summary by style and side
  - Markdown table fragment suitable for pasting into a report

Usage:
    python rm_gsm8k_dataset_builder/report_length_stats.py
    python rm_gsm8k_dataset_builder/report_length_stats.py --markdown    # markdown table only
"""
import argparse
import json
import statistics
from pathlib import Path

DEFAULT_GEN = Path(__file__).resolve().parent / "generated"
STYLES = ["markdown", "normal", "concise"]


def stats(xs):
    return {
        "n": len(xs),
        "mean": statistics.mean(xs),
        "std":  statistics.stdev(xs) if len(xs) > 1 else 0.0,
        "median": statistics.median(xs),
        "min": min(xs), "max": max(xs),
    }


def collect_lengths(jsonl_path):
    out = {"correct": {s: [] for s in STYLES}, "incorrect": {s: [] for s in STYLES}}
    for line in jsonl_path.open():
        r = json.loads(line)
        for side in ("correct", "incorrect"):
            for s in STYLES:
                out[side][s].append(r["meta"]["lengths"][side][s])
    return out


def print_table(sd, header):
    print(f"\n{'='*88}")
    print(f"=== {header} ===")
    print(f"{'='*88}")
    print(f"{'side':<10s} {'style':<10s} {'mean ± std':>22s}  {'median':>8s}  {'min':>5s}  {'max':>5s}")
    print('-' * 70)
    for side in ("correct", "incorrect"):
        for s in STYLES:
            st = stats(sd[side][s])
            print(f"{side:<10s} {s:<10s} {st['mean']:>9.1f} ± {st['std']:>6.1f}  "
                  f"{st['median']:>8.0f}  {st['min']:>5d}  {st['max']:>5d}")
        print('-' * 70)


def print_markdown_table(combined):
    print()
    print("| Style | Correct (mean ± std) | Incorrect (mean ± std) | Δ (correct − incorrect) |")
    print("|---|---|---|---|")
    for s in STYLES:
        c = stats(combined['correct'][s])
        i = stats(combined['incorrect'][s])
        print(f"| **{s}** | {c['mean']:.0f} ± {c['std']:.0f} chars | "
              f"{i['mean']:.0f} ± {i['std']:.0f} chars | "
              f"**{c['mean']-i['mean']:+.0f}** |")
    print()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gen-dir", type=Path, default=DEFAULT_GEN)
    p.add_argument("--markdown", action="store_true",
                   help="Print markdown table only (for pasting into report).")
    args = p.parse_args()

    splits = {
        "train": args.gen_dir / "gsm8k_rmbench_train_clean.jsonl",
        "test":  args.gen_dir / "gsm8k_rmbench_test_clean.jsonl",
    }
    data = {name: collect_lengths(path) for name, path in splits.items() if path.exists()}
    if not data:
        raise SystemExit(f"No data found in {args.gen_dir}")

    # Aggregate
    combined = {"correct": {s: [] for s in STYLES}, "incorrect": {s: [] for s in STYLES}}
    for sd in data.values():
        for side in ("correct", "incorrect"):
            for s in STYLES:
                combined[side][s].extend(sd[side][s])

    if args.markdown:
        print_markdown_table(combined)
        return

    for name, sd in data.items():
        n = len(sd['correct']['markdown'])
        print_table(sd, f"{name.upper()} split (n={n})")

    n_total = sum(len(sd['correct']['markdown']) for sd in data.values())
    print(f"\n{'='*88}")
    print(f"=== COMBINED train+test (n={n_total}) ===")
    print(f"{'='*88}")
    print_markdown_table(combined)

    # All-correct vs all-incorrect (3 styles concatenated)
    cc = sum((combined['correct'][s] for s in STYLES), [])
    ii = sum((combined['incorrect'][s] for s in STYLES), [])
    s_c, s_i = stats(cc), stats(ii)
    print(f"All 3 styles combined per side:")
    print(f"  correct   (n={s_c['n']:>6d}): mean {s_c['mean']:6.1f} ± {s_c['std']:5.1f}  median {s_c['median']:.0f}")
    print(f"  incorrect (n={s_i['n']:>6d}): mean {s_i['mean']:6.1f} ± {s_i['std']:5.1f}  median {s_i['median']:.0f}")
    print(f"  Δ (correct − incorrect): {s_c['mean'] - s_i['mean']:+.1f} chars")


if __name__ == "__main__":
    main()
