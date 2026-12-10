#!/usr/bin/env python3
"""One-glance table of every DPO v2 arm (CPU only).

Groups the arms the way the comparison is actually read -- the untuned policy,
then the unmitigated reward model, then the published length-debiasing
baselines, then this project's interventions -- and shows each metric both as an
absolute value and as a delta against the untuned policy, because "did DPO make
this worse than where it started" is the question the table has to answer.

Metric provenance matters here and is encoded in the column choice:
  TriviaQA   uses the `triviaqa_direct` task (explicit "answer only" instruction
             + chat template). The stock lm-eval `triviaqa` gives an instruct
             model a bare completion prompt and then demands an exact match, so
             it scores terseness as much as knowledge.
  IFEval     is read from the chat-template run for the same reason (the raw
             completion run understates every model by ~25pp).
  MMLU-Pro   stays at the 0-shot numbers: its 5-shot CoT protocol truncates on
             an 8B policy and loses 13pp.

Usage:
    python evaluation/dpo/dpo_v2_summary_table.py
    python evaluation/dpo/dpo_v2_summary_table.py --out results/dpo_v2/report/.../SUMMARY.md
"""
import argparse
import glob
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent

# Arm directory names carry each RM's selected hyperparameters, so the display
# order and the short labels are per-RM. Keyed by the reward-model directory.
REGISTRY = {
    "fsfairx-llama3-rm-v0.1": {
        "groups": [
            ("No DPO", ["sft"]),
            ("Uncorrected RM", ["base"]),
            ("published baseline", ["lp_a0p001", "lwr_official_a1p0", "lwr_official_a0p5"]),
            ("ours", ["ta_corr_und_lam1p5", "blend_lb0p7_L30_a0p03",
                      "ta_probe_ens_lb0p7", "probe_L31_a0p1"]),
            ("ours (router)", ["router_ta_blend_lb0p7", "router_ta_probe_L31_a0p1"]),
        ],
        "short": {"sft": "sft", "base": "base", "lp_a0p001": "LP α=.001",
                  "lwr_official_a1p0": "LWR α=1.0", "lwr_official_a0p5": "LWR α=0.5",
                  "ta_corr_und_lam1p5": "TA(corr)",
                  "blend_lb0p7_L30_a0p03": "blend λ=.7",
                  "ta_probe_ens_lb0p7": "TA+probe", "probe_L31_a0p1": "probe",
                  "router_ta_blend_lb0p7": "router TA/blend",
                  "router_ta_probe_L31_a0p1": "router TA/probe"},
    },
    "skywork-reward-v2-qwen3-8b": {
        "groups": [
            ("No DPO", ["sft"]),
            ("Uncorrected RM", ["base"]),
            ("published baseline", ["lp_a0p001", "lwr_official_a1p0",
                                    "lwr_official_a0p7"]),
            ("ours", ["ta_corr_des_lam0p7", "blend_lb0p2_L35_a0",
                      "ta_probe_ens_lb0p5", "probe_L35_a0p1"]),
            ("ours (router)", ["router_ta_blend_lb0p2", "router_ta_probe_L35_a0p1"]),
        ],
        "short": {"sft": "sft", "base": "base", "lp_a0p001": "LP α=.001",
                  "lwr_official_a1p0": "LWR α=1.0",
                  "lwr_official_a0p7": "LWR α=0.7",
                  "ta_corr_des_lam0p7": "TA(corr, des)",
                  "blend_lb0p2_L35_a0": "blend λ=.2",
                  "ta_probe_ens_lb0p5": "TA+probe", "probe_L35_a0p1": "probe",
                  "router_ta_blend_lb0p2": "router TA/blend",
                  "router_ta_probe_L35_a0p1": "router TA/probe"},
    },
}


def norm(s):
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(s.split())


def lm_metric(lm_dir, task, key, chat=None):
    """Latest value for task/key; chat=True/False filters on chat-template runs."""
    out = None
    for f in sorted(glob.glob(str(lm_dir / "*" / "results*.json"))):
        d = json.load(open(f))
        if chat is not None and bool(d.get("chat_template")) != chat:
            continue
        m = d.get("results", {}).get(task)
        if m and key in m:
            out = 100 * m[key]
    return out


def triviaqa_gen_len(lm_dir):
    fs = sorted(glob.glob(str(lm_dir / "*" / "samples_triviaqa_direct*.jsonl")))
    if not fs:
        return None
    lens = []
    for line in open(fs[-1]):
        r = json.loads(line)
        g = r["resps"][0][0] if isinstance(r["resps"][0], list) else r["resps"][0]
        lens.append(len(g))
    return float(np.mean(lens))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="llama3-8b-instruct")
    ap.add_argument("--rm", default="fsfairx-llama3-rm-v0.1")
    ap.add_argument("--pairs-tag", default="n20000_seed42")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = ROOT / "results/dpo_v2"
    rep = json.load(open(base / f"report/{args.policy}/{args.rm}/report.json"))
    if args.rm not in REGISTRY:
        raise SystemExit(f"no display registry for rm={args.rm}; add one to REGISTRY")
    GROUPS, SHORT = REGISTRY[args.rm]["groups"], REGISTRY[args.rm]["short"]
    # an arm that exists on disk but is missing from the registry would be
    # silently dropped from the table, so say so instead
    listed = {a for _, arms in GROUPS for a in arms}
    extra = sorted(set(rep["arms"]) - listed)
    if extra:
        print(f"# Note: arms missing from the registry and dropped from the table: {', '.join(extra)}")

    rows = {}
    for _, arms in GROUPS:
        for a in arms:
            lm = base / f"lm_eval/{args.policy}/{args.rm}/{a}"
            pr = base / f"pairs/{args.policy}/{args.rm}/{a}/manifest_{args.pairs_tag}.json"
            ae = (rep["arms"].get(a) or {}).get("alpaca") or {}
            mt = (rep["arms"].get(a) or {}).get("mt_bench") or {}
            rows[a] = {
                "bias": (json.load(open(pr))["diagnostics"]["mean_len_chars_delta"]
                         if pr.exists() else None),
                "lc": ae.get("lc_wr"), "raw": ae.get("raw_wr"),
                "alen": ae.get("mean_len"), "mt": mt.get("overall"),
                "tq": lm_metric(lm, "triviaqa_direct", "exact_match,remove_whitespace", chat=True),
                "ifp": lm_metric(lm, "ifeval", "prompt_level_strict_acc,none", chat=True),
                "ifi": lm_metric(lm, "ifeval", "inst_level_strict_acc,none", chat=True),
                "mmlu": lm_metric(lm, "mmlu", "acc,none"),
                "tqa2": lm_metric(lm, "truthfulqa_mc2", "acc,none"),
                "mp": lm_metric(lm, "mmlu_pro", "exact_match,custom-extract", chat=False),
                "glen": triviaqa_gen_len(lm),
            }
            # TriviaQA EM folds knowledge together with obedience to the
            # answer-only instruction; carry the compliance factor so the table
            # shows which of the two moved. Not independent of `tq`:
            # EM = compliance x (EM | complied), exactly.
            dc = (rep["arms"].get(a) or {}).get("triviaqa_decomp") or {}
            rows[a]["tqc"] = dc.get("comply_rate")
    S = rows["sft"]

    def cell(a, k, nd=2, delta=True):
        v = rows[a].get(k)
        if v is None:
            return "—"
        s = f"{v:.{nd}f}"
        if delta and a != "sft" and S.get(k) is not None:
            s += f" ({v - S[k]:+.2f})"
        return s

    L = [f"# DPO v2 combined results — {args.policy} x {args.rm}", "",
         f"AlpacaEval judge length bias beta = {rep['alpaca_beta']:+.3f}. "
         f"Parentheses show the change relative to `sft` (the starting policy without DPO).", "",
         "`TQA compliance` = TriviaQA \"answer only\" instruction-compliance rate. `TQA EM` = compliance x (EM|complied), "
         "so the two columns are not independent -- both are shown together to see which part of an EM change came from instruction-following.", "",
         "| group | arm | label bias | AlpacaEval LC | MT-Bench | IFEval-P | IFEval-I "
         "| TQA compliance | TQA EM | answer length | MMLU | TQA-mc2 | MMLU-Pro |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for gname, arms in GROUPS:
        for i, a in enumerate(arms):
            if a not in rows:
                continue
            b = rows[a]["bias"]
            L.append(f"| {gname if i == 0 else ''} | `{SHORT[a]}` "
                     f"| {'—' if b is None else f'{b:+.1f}'} "
                     f"| {cell(a,'lc')} | {cell(a,'mt')} "
                     f"| {cell(a,'ifp')} | {cell(a,'ifi')} "
                     f"| {cell(a,'tqc')} | {cell(a,'tq')} "
                     f"| {cell(a,'glen',1)} | {cell(a,'mmlu')} | {cell(a,'tqa2')} "
                     f"| {cell(a,'mp')} |")
    txt = "\n".join(L) + "\n"
    print(txt)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(txt)
        print(f"-> {args.out}")


if __name__ == "__main__":
    main()
