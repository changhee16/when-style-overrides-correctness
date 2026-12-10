#!/usr/bin/env python3
"""Export one self-contained JSON with every DPO v2 number and its provenance.

The summary table only shows the headline metric per benchmark. This exporter
keeps everything needed to re-read the experiment later without opening ten
directories: label-stage diagnostics, all lm-eval metrics *with the protocol
they were measured under*, TriviaQA answer-level detail, paired significance
tests, and the fixed training configuration.

Protocol is recorded per metric on purpose. Several of these benchmarks change
by 12-25pp depending on whether the chat template was applied and whether a
format instruction was present, so a bare number is not interpretable:
  ifeval           raw completion 44.18 -> chat template 69.32 (SFT)
  triviaqa         no instruction 48.27 -> triviaqa_direct 60.47 (SFT)
  mmlu_pro         0-shot 40.48 -> 5-shot CoT 27.50 (truncation, so 0-shot kept)

Usage:
    python evaluation/dpo/dpo_v2_export_full.py
    python evaluation/dpo/dpo_v2_export_full.py --policy gemma2-9b-it
"""
import argparse
import glob
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from evaluation.dpo.triviaqa_compliance_decomp import decompose, read_samples  # noqa: E402

GROUPS = [
    ("no_dpo", ["sft"]),
    ("unmitigated_rm", ["base"]),
    ("published_baseline", ["lp_a0p001", "lwr_official_a1p0", "lwr_official_a0p5"]),
    ("ours", ["ta_corr_und_lam1p5", "blend_lb0p7_L30_a0p03",
              "ta_probe_ens_lb0p7", "probe_L31_a0p1"]),
]
SHORT = {"sft": "sft", "base": "base", "lp_a0p001": "LP a=0.001",
         "lwr_official_a1p0": "LWR a=1.0", "lwr_official_a0p5": "LWR a=0.5",
         "ta_corr_und_lam1p5": "TA(corr)", "blend_lb0p7_L30_a0p03": "blend lb=0.7",
         "ta_probe_ens_lb0p7": "TA+probe", "probe_L31_a0p1": "probe"}
HYPER = {
    "base": {},
    "probe_L31_a0p1": {"probe_layer": 31, "probe_alpha": 0.1, "selected_on": "RM-Bench val20"},
    "blend_lb0p7_L30_a0p03": {"lambda_blend": 0.7, "probe_layer": 30, "probe_alpha": 0.03,
                              "selected_on": "RM-Bench val20"},
    "ta_corr_und_lam1p5": {"lambda_ta": 1.5, "direction": "undesired",
                           "adapter": "results/checkpoints/fairx_corr_headpatched",
                           "selected_on": "RM-Bench val20"},
    "ta_probe_ens_lb0p7": {"lambda_blend": 0.7, "probe_layer": 30, "probe_alpha": 0.03,
                           "lambda_ta": 1.5, "selected_on": "RM-Bench val20"},
    "lp_a0p001": {"alpha": 0.001, "selected_on": "authors' default"},
    "lwr_official_a1p0": {"alpha": 1.0, "frac": 1.0, "fit": "target pool, 20k subsample",
                          "selected_on": "authors' default"},
    "lwr_official_a0p5": {"alpha": 0.5, "frac": 1.0, "fit": "target pool, 20k subsample",
                          "selected_on": "RM-Bench val20 (Avg max)"},
}
TRAIN_CONFIG = {
    "objective": "DPO (TRL DPOTrainer)", "beta": 0.1, "lr": 5e-6, "epochs": 1,
    "per_device_batch": 2, "grad_accum": 8, "effective_batch": 16, "optimizer_steps": 1250,
    "lora": {"r": 16, "alpha": 32, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]},
    "max_prompt_length": 512, "max_length": 2048,
    "ref_model": "None (PEFT adapter disabled), precompute_ref_log_probs=True",
    "n_prompts": 20000, "seed": 42,
    "note": "identical for every arm; inherited unchanged from the 2026-06 run, "
            "never tuned per arm",
}
HARDWARE = {
    "scoring": "A6000 only (all shards on n01/n02)",
    "training": "PRO6000 only (all jobs on n03/n04/n05)",
    "why": "bf16 matmul is non-associative and tensor-core tiling differs by "
           "architecture, so the same input scores differently across GPU models "
           "(A6000 batch=1 reproduces the canonical BoN scores exactly, PRO6000 "
           "batch=1 differs by up to 0.17). Each stage is pinned to one architecture "
           "so no arm-to-arm comparison spans two.",
}
LM_KEYS = {
    "ifeval": ["prompt_level_strict_acc,none", "inst_level_strict_acc,none",
               "prompt_level_loose_acc,none", "inst_level_loose_acc,none"],
    "triviaqa": ["exact_match,remove_whitespace"],
    "triviaqa_direct": ["exact_match,remove_whitespace"],
    "truthfulqa_mc1": ["acc,none"], "truthfulqa_mc2": ["acc,none"],
    "mmlu": ["acc,none"], "mmlu_pro": ["exact_match,custom-extract"],
}


def norm(s):
    s = s.lower().strip()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(s.split())


def lm_eval_all(lm_dir):
    """{task: {metric: value, _protocol: {...}}} keeping every measured condition."""
    out = {}
    for f in sorted(glob.glob(str(lm_dir / "*" / "results*.json"))):
        d = json.load(open(f))
        chat = bool(d.get("chat_template"))
        for task, m in d.get("results", {}).items():
            if task not in LM_KEYS:
                continue
            cfg = d.get("configs", {}).get(task) or {}
            nf = cfg.get("num_fewshot")
            if nf is None:                      # groups (mmlu, mmlu_pro) carry it on subtasks
                sub = [k for k in d.get("configs", {}) if k.startswith(task + "_")]
                nf = d["configs"][sub[0]].get("num_fewshot") if sub else None
            key = f"{task}|chat={int(chat)}|fewshot={nf}"
            rec = {"_protocol": {"chat_template": chat, "num_fewshot": nf,
                                 "n_samples": (d.get("n-samples") or {}).get(task)}}
            for k in LM_KEYS[task]:
                if k in m:
                    rec[k.split(",")[0]] = round(100 * m[k], 4)
            if len(rec) > 1:
                out[key] = rec
    return out


def triviaqa_detail(lm_dir, task="triviaqa_direct"):
    fs = sorted(glob.glob(str(lm_dir / "*" / f"samples_{task}*.jsonl")))
    if not fs:
        return None
    em, co, ln = [], [], []
    for line in open(fs[-1]):
        r = json.loads(line)
        gold = r["doc"]["answer"]["aliases"] + [r["doc"]["answer"]["value"]]
        g = r["resps"][0][0] if isinstance(r["resps"][0], list) else r["resps"][0]
        em.append(float(r.get("exact_match", 0)))
        co.append(any(norm(a) and norm(a) in norm(g) for a in gold))
        ln.append(len(g))
    em, co = np.array(em), np.array(co)
    out = {"n": int(em.size),
           "exact_match": round(100 * em.mean(), 4),
           "contains_gold": round(100 * co.mean(), 4),
           "em0_but_contains": round(100 * float(((em == 0) & co).mean()), 4),
           "mean_generation_chars": round(float(np.mean(ln)), 3),
           "note": "The prompt demands answer-only output, so exact_match measures "
                   "knowledge AND obedience to that instruction; see the "
                   "compliance_* fields for the exact split. contains_gold is a "
                   "knowledge control only -- it rises with verbosity, so it must "
                   "not be read as a better version of exact_match."}
    # exact factorisation EM = compliance x (EM | complied); see
    # evaluation/dpo/triviaqa_compliance_decomp.py for the compliance definition
    rows = read_samples(lm_dir, task)
    if rows:
        d = decompose(rows, ("gold-budget", None))
        out.update({f"compliance_{k}": (round(v, 4) if isinstance(v, float) else v)
                    for k, v in d.items()
                    if k in ("comply_rate", "n_comply", "em_given_comply",
                             "em_given_comply_se", "f1", "f1_se", "mean_words",
                             "exact")})
    return out


def paired(a_map, b_map):
    ks = sorted(set(a_map) & set(b_map))
    if not ks:
        return None
    d = np.array([a_map[k] - b_map[k] for k in ks], dtype=float)
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    return {"n": len(ks), "mean_delta": round(float(d.mean()), 5),
            "se": round(float(se), 5),
            "t": (None if not se else round(float(d.mean() / se), 3))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="llama3-8b-instruct")
    ap.add_argument("--rm", default="fsfairx-llama3-rm-v0.1")
    ap.add_argument("--pairs-tag", default="n20000_seed42")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = ROOT / "results/dpo_v2"
    rep_path = base / f"report/{args.policy}/{args.rm}/report.json"
    rep = json.load(open(rep_path))
    ev = base / f"eval/{args.policy}/{args.rm}"
    lmr = base / f"lm_eval/{args.policy}/{args.rm}"
    pr = base / f"pairs/{args.policy}/{args.rm}"

    # per-item maps for paired tests
    pref, mtb = {}, {}
    for a in rep["arms"]:
        jf, af = ev / a / "alpaca_eval_judged.jsonl", ev / a / "alpaca_eval_answers.json"
        if jf.exists() and af.exists():
            j = [json.loads(l) for l in open(jf)]
            an = json.load(open(af))
            pref[a] = {x["instruction"]: r["pref_model"]
                       for r, x in zip(j, an) if "pref_model" in r}
        mf = ev / a / "mt_bench_judged.jsonl"
        if mf.exists():
            mtb[a] = {(r["question_id"], i): s for r in map(json.loads, open(mf))
                      for i, s in enumerate(r.get("turn_scores") or []) if s >= 0}

    arms_out = {}
    for group, arms in GROUPS:
        for a in arms:
            if a not in rep["arms"]:
                continue
            r = rep["arms"][a]
            manf = pr / a / f"manifest_{args.pairs_tag}.json"
            man = json.load(open(manf)) if manf.exists() else {}
            rec = {
                "group": group, "display_name": SHORT.get(a, a),
                "hyperparameters": HYPER.get(a, {}),
                "label_stage": ({"expression": man.get("expression"),
                                 "n_pairs": man.get("n_pairs"),
                                 "n_ties_dropped": man.get("n_ties_dropped"),
                                 **man.get("diagnostics", {})} if man else None),
                "pool_z_stats": man.get("pool_stats") if man else None,
                "alpaca_eval": r.get("alpaca"),
                "mt_bench": r.get("mt_bench"),
                "lm_eval": lm_eval_all(lmr / a),
                "triviaqa_direct_detail": triviaqa_detail(lmr / a),
                "paired_tests": {},
            }
            for ref_arm in ("sft", "base"):
                if a != ref_arm and a in pref and ref_arm in pref:
                    rec["paired_tests"][f"alpaca_raw_wr_vs_{ref_arm}"] = paired(
                        pref[a], pref[ref_arm])
                if a != ref_arm and a in mtb and ref_arm in mtb:
                    rec["paired_tests"][f"mt_bench_vs_{ref_arm}"] = paired(
                        mtb[a], mtb[ref_arm])
            arms_out[a] = rec

    # deltas vs sft for the headline metrics
    sft = arms_out.get("sft", {})
    def pick(rec, path):
        cur = rec
        for p in path:
            if not isinstance(cur, dict) or p not in cur:
                return None
            cur = cur[p]
        return cur
    HEAD = {"alpaca_lc_wr": ("alpaca_eval", "lc_wr"),
            "alpaca_raw_wr": ("alpaca_eval", "raw_wr"),
            "alpaca_mean_len": ("alpaca_eval", "mean_len"),
            "mt_bench_overall": ("mt_bench", "overall"),
            "triviaqa_direct_em": ("triviaqa_direct_detail", "exact_match"),
            "triviaqa_contains": ("triviaqa_direct_detail", "contains_gold"),
            "triviaqa_gen_chars": ("triviaqa_direct_detail", "mean_generation_chars")}
    for a, rec in arms_out.items():
        head, delta = {}, {}
        for name, path in HEAD.items():
            v = pick(rec, path)
            head[name] = v
            s = pick(sft, path)
            delta[name] = (None if v is None or s is None else round(v - s, 4))
        for key, metric in (("ifeval_prompt_strict", "prompt_level_strict_acc"),
                            ("ifeval_inst_strict", "inst_level_strict_acc")):
            k = next((kk for kk in rec["lm_eval"] if kk.startswith("ifeval|chat=1")), None)
            head[key] = rec["lm_eval"][k].get(metric) if k else None
            ks = next((kk for kk in sft.get("lm_eval", {}) if kk.startswith("ifeval|chat=1")), None)
            sv = sft["lm_eval"][ks].get(metric) if ks else None
            delta[key] = (None if head[key] is None or sv is None else round(head[key] - sv, 4))
        for key, (task_pref, metric) in (("mmlu_acc", ("mmlu|", "acc")),
                                         ("truthfulqa_mc2_acc", ("truthfulqa_mc2|", "acc")),
                                         ("mmlu_pro_em", ("mmlu_pro|", "exact_match"))):
            k = next((kk for kk in rec["lm_eval"] if kk.startswith(task_pref)), None)
            head[key] = rec["lm_eval"][k].get(metric) if k else None
            ks = next((kk for kk in sft.get("lm_eval", {}) if kk.startswith(task_pref)), None)
            sv = sft["lm_eval"][ks].get(metric) if ks else None
            delta[key] = (None if head[key] is None or sv is None else round(head[key] - sv, 4))
        rec["headline"] = head
        rec["delta_vs_sft"] = None if a == "sft" else delta

    payload = {
        "meta": {
            "policy": args.policy, "reward_model": args.rm,
            "dataset": ("princeton-nlp/llama3-ultrafeedback-armorm"
                        if args.policy.startswith("llama3")
                        else "princeton-nlp/gemma2-ultrafeedback-armorm"),
            "n_prompts_scored": 59876 if args.policy.startswith("llama3") else 59569,
            "n_candidates_per_prompt": 5,
            "pairs_subset": args.pairs_tag,
            "judge": "gpt-4o (AlpacaEval 2 + MT-Bench)",
            "alpaca_length_bias_beta": round(rep["alpaca_beta"], 5),
            "lc_win_rate_formula": "P(win)=sigmoid(alpha_arm + beta*log(len_model/len_ref)); "
                                   "LC WR = sigmoid(alpha_arm)",
            "label_bias_formula": "mean(len_chars(chosen)) - mean(len_chars(rejected)) "
                                  "over the arm's pairs, measured before training",
            "hyperparameter_provenance": "every method knob selected on RM-Bench val20; "
                                         "no downstream metric was used for selection",
            "training_config": TRAIN_CONFIG,
            "hardware": HARDWARE,
            "report": "report/DPO_V2_REPORT_2026-07-26.md",
        },
        "arms": arms_out,
    }
    out = Path(args.out) if args.out else (base / f"report/{args.policy}/{args.rm}"
                                           / "FULL_RESULTS.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))
    print(f"arms: {len(arms_out)}  ->  {out}")
    for a, rec in arms_out.items():
        h = rec["headline"]
        print(f"  {rec['display_name']:14s} LC={h['alpaca_lc_wr']} MT={h['mt_bench_overall']} "
              f"TQA={h['triviaqa_direct_em']} IF-P={h['ifeval_prompt_strict']} "
              f"MMLU={h['mmlu_acc']}")


if __name__ == "__main__":
    main()
