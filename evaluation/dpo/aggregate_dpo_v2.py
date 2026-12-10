#!/usr/bin/env python3
"""Aggregate the results/dpo_v2 evaluation tree into one table (CPU only).

Collects, per arm:
  AlpacaEval 2  raw (logprob-weighted) win rate, discrete win rate, mean answer
                length, and the length-controlled win rate
  MT-Bench      overall / turn-1 / turn-2 / per-category means
  lm-eval       whatever task metrics were produced (missing tasks are shown as
                such rather than silently dropped)
  pair labels   the preference-label diagnostics from build_dpo_pairs manifests

Length-controlled win rate follows the 2026-06 aggregate_dpo_stage4.py: fit
    P(win) = sigmoid(alpha_arm + beta * log(len_model / len_reference))
pooled over all arms, then report sigmoid(alpha_arm), i.e. the win rate the arm
would get at parity of length. beta is the judge's length bias and is reported.

Usage:
    python evaluation/dpo/aggregate_dpo_v2.py --policy llama3-8b-instruct \
        --rm fsfairx-llama3-rm-v0.1
"""
import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

# Two different things are easy to confuse in these tables, so label them
# explicitly: the SFT row is the policy with no DPO at all (the starting point),
# while the "base" arm IS a DPO run -- one whose preference labels came from the
# unmitigated reward model. Everything else is DPO with a bias-mitigated RM.
def arm_kind(arm):
    if arm == "sft":
        return (0, "No DPO (starting policy)")
    if arm == "base":
        return (1, "DPO / uncorrected RM")
    return (2, "DPO / corrected RM")


# An arm directory accumulates every lm-eval run ever made for it, including
# runs from conditions we later rejected: ifeval without a chat template (44.36
# vs 68.39), mmlu_pro at 5-shot CoT (27.50 vs 40.48), and the stock `triviaqa`
# task that gave no answer-only instruction. Those files are deliberately kept
# for comparison, so the aggregator must select rather than glob -- and the
# selection cannot be "newest wins", because sft's newest mmlu_pro run IS the
# rejected 5-shot one. Declare the canonical protocol per task and take the
# newest run that matches it.
#
# Both `fewshot` and `chat` are checked against the harness's own record, not
# against file order: config.num_fewshot, and the top-level `chat_template` key
# (None when the run used raw completions, the Jinja template otherwise). That
# is what separates the rejected ifeval run from the accepted one -- 44.36 vs
# 68.39 on the same task at the same shot count. `chat: None` = don't care.
LM_EVAL_KEYS = {
    "ifeval": {"metrics": ["prompt_level_strict_acc,none", "inst_level_strict_acc,none"],
               "fewshot": 0, "chat": True},
    "triviaqa_direct": {"metrics": ["exact_match,remove_whitespace"],
                        "fewshot": 0, "chat": True},
    "truthfulqa_mc1": {"metrics": ["acc,none"], "fewshot": 0, "chat": None},
    "truthfulqa_mc2": {"metrics": ["acc,none"], "fewshot": 0, "chat": None},
    "mmlu": {"metrics": ["acc,none"], "fewshot": 5, "chat": None},
    "mmlu_pro": {"metrics": ["exact_match,custom-extract"], "fewshot": 0, "chat": False},
}
# kept on disk, never aggregated: no answer-only instruction, so its EM is not
# comparable to triviaqa_direct's (see report section 2.3)
REJECTED_TASKS = {"triviaqa"}


def load_reference_lengths():
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(repo_id="tatsu-lab/alpaca_eval",
                        filename="alpaca_eval_gpt4_baseline.json",
                        repo_type="dataset")
    return {r["instruction"]: len(r["output"]) for r in json.load(open(p))}


def alpaca_items(eval_dir, ref_len_by_instr):
    jf, af = eval_dir / "alpaca_eval_judged.jsonl", eval_dir / "alpaca_eval_answers.json"
    if not (jf.exists() and af.exists()):
        return []
    judged = [json.loads(l) for l in open(jf)]
    answers = json.load(open(af))
    items = []
    for r, a in zip(judged, answers):
        if "error" in r.get("raw", {}) or "pref_model" not in r:
            continue
        ref_len = ref_len_by_instr.get(a["instruction"])
        model_len = len(a["output"])
        if not ref_len or model_len <= 0:
            continue
        items.append({"pref": r["pref_model"], "model_len": model_len,
                      "log_len_ratio": math.log(model_len / ref_len)})
    return items


def fit_lc(per_arm_items):
    """-> ({arm: lc_win_rate}, beta). Pooled logistic fit, one intercept per arm."""
    from scipy.optimize import minimize
    arms = [a for a, it in per_arm_items.items() if it]
    flat = [(i, x["log_len_ratio"], x["pref"])
            for i, a in enumerate(arms) for x in per_arm_items[a]]
    if not flat:
        return {}, float("nan")

    def nll(params):
        alphas, beta = params[:-1], params[-1]
        tot = 0.0
        for ai, llr, pref in flat:
            z = alphas[ai] + beta * llr
            log_p = z if z < -30 else -math.log1p(math.exp(-z))
            log_1mp = -z if z > 30 else -math.log1p(math.exp(z))
            tot -= pref * log_p + (1 - pref) * log_1mp
        return tot

    init = []
    for a in arms:
        p = min(0.99, max(0.01, float(np.mean([x["pref"] for x in per_arm_items[a]]))))
        init.append(math.log(p / (1 - p)))
    init.append(0.0)
    res = minimize(nll, init, method="L-BFGS-B", options={"maxiter": 400})
    lc = {a: 100 / (1 + math.exp(-res.x[i])) for i, a in enumerate(arms)}
    return lc, float(res.x[-1])


def mt_bench(eval_dir):
    p = eval_dir / "mt_bench_judged.jsonl"
    if not p.exists():
        return None
    rows = [json.loads(l) for l in open(p)]
    t1 = [r["turn_scores"][0] for r in rows if r.get("turn_scores") and r["turn_scores"][0] >= 0]
    t2 = [r["turn_scores"][1] for r in rows
          if r.get("turn_scores") and len(r["turn_scores"]) > 1 and r["turn_scores"][1] >= 0]
    allsc = t1 + t2
    cats = {}
    for r in rows:
        for s in (r.get("turn_scores") or []):
            if s >= 0:
                cats.setdefault(r.get("category", "?"), []).append(s)
    return {"n_questions": len(rows), "overall": float(np.mean(allsc)) if allsc else None,
            "turn1": float(np.mean(t1)) if t1 else None,
            "turn2": float(np.mean(t2)) if t2 else None,
            "by_cat": {k: round(float(np.mean(v)), 2) for k, v in sorted(cats.items())}}


def task_fewshot(d, task):
    """num_fewshot the harness recorded for `task`.

    Group tasks (mmlu, mmlu_pro) record None on the group and the real value on
    each subtask, so fall back to any subtask of the same family.
    """
    cfgs = d.get("configs", {})
    n = (cfgs.get(task) or {}).get("num_fewshot")
    if n is not None:
        return n
    for name, c in cfgs.items():
        if name.startswith(task + "_") and c.get("num_fewshot") is not None:
            return c["num_fewshot"]
    return None


def lm_eval_metrics(lm_dir, verbose=False):
    """-> {task/metric: value}, taking the newest run at the canonical protocol."""
    # newest last, so a later match overwrites an earlier one; lm-eval names
    # files results_<ISO timestamp>.json, which sorts chronologically
    files = sorted(glob.glob(str(lm_dir / "*" / "results*.json")),
                   key=lambda p: Path(p).name)
    out, skipped = {}, []
    for f in files:
        d = json.load(open(f))
        for task, m in d.get("results", {}).items():
            if task in REJECTED_TASKS:
                skipped.append((Path(f).name, task, "rejected task"))
                continue
            spec = LM_EVAL_KEYS.get(task)
            if not spec:
                continue
            fs = task_fewshot(d, task)
            if spec["fewshot"] is not None and fs != spec["fewshot"]:
                skipped.append((Path(f).name, task, f"fewshot={fs}, want {spec['fewshot']}"))
                continue
            chat = d.get("chat_template") is not None
            if spec["chat"] is not None and chat != spec["chat"]:
                skipped.append((Path(f).name, task, f"chat={chat}, want {spec['chat']}"))
                continue
            for k in spec["metrics"]:
                if k in m:
                    out[f"{task}/{k.split(',')[0]}"] = round(100 * m[k], 2)
    if verbose and skipped:
        for name, task, why in skipped:
            print(f"    skip {task:16s} ({why})  {name}")
    return out


def triviaqa_decomp(lm_dir, task="triviaqa_direct"):
    """Compliance-rate / conditional-accuracy split of triviaqa_direct EM.

    The task's prompt demands answer-only output, so EM scores knowledge and
    instruction-following together; carry both factors so a table reader can
    see which one moved. See evaluation/dpo/triviaqa_compliance_decomp.py for the
    definition and why containment match must not replace EM.
    """
    from evaluation.dpo.triviaqa_compliance_decomp import decompose, read_samples
    rows = read_samples(lm_dir, task)
    if not rows:
        return None
    r = decompose(rows, ("gold-budget", None))
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="llama3-8b-instruct")
    ap.add_argument("--rm", default="fsfairx-llama3-rm-v0.1")
    ap.add_argument("--arms", nargs="*", default=None,
                    help="default: every arm directory found under eval/ or lm_eval/")
    ap.add_argument("--pairs-tag", default="n20000_seed42")
    ap.add_argument("--show-skipped", action="store_true",
                    help="print which lm-eval runs were rejected and why")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    ev = ROOT / f"results/dpo_v2/eval/{args.policy}/{args.rm}"
    lm = ROOT / f"results/dpo_v2/lm_eval/{args.policy}/{args.rm}"
    pr = ROOT / f"results/dpo_v2/pairs/{args.policy}/{args.rm}"
    arms = args.arms or sorted({p.name for base in (ev, lm) if base.exists()
                                for p in base.iterdir() if p.is_dir()})
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / f"results/dpo_v2/report/{args.policy}/{args.rm}"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading AlpacaEval reference lengths ...")
    ref = load_reference_lengths()

    items = {a: alpaca_items(ev / a, ref) for a in arms}
    lc, beta = fit_lc(items)

    report = {"policy": args.policy, "rm": args.rm, "alpaca_beta": beta, "arms": {}}
    for a in arms:
        it = items[a]
        if args.show_skipped:
            print(f"  {a}:")
        rec = {"alpaca": None, "mt_bench": mt_bench(ev / a),
               "lm_eval": lm_eval_metrics(lm / a, args.show_skipped),
               "triviaqa_decomp": triviaqa_decomp(lm / a)}
        if it:
            rec["alpaca"] = {
                "n": len(it),
                "raw_wr": 100 * float(np.mean([x["pref"] for x in it])),
                "discrete_wr": 100 * float(np.mean([x["pref"] > 0.5 for x in it])),
                "lc_wr": lc.get(a),
                "mean_len": float(np.mean([x["model_len"] for x in it])),
            }
        mf = sorted(glob.glob(str(pr / a / f"manifest_{args.pairs_tag}.json")))
        if mf:
            man = json.load(open(mf[0]))
            rec["pair_labels"] = {"n_pairs": man["n_pairs"],
                                  "expression": man["expression"],
                                  **man["diagnostics"]}
        report["arms"][a] = rec

    # display order: SFT, then the unmitigated-RM arm, then mitigated arms from
    # the most residual length bias to the least (that ordering is what the
    # dose-response reading depends on, so make it visible)
    def sort_key(a):
        kind = arm_kind(a)[0]
        d = report["arms"][a].get("pair_labels") or {}
        return (kind, -(d.get("mean_len_chars_delta") or 0), a)
    arms = sorted(arms, key=sort_key)

    (out_dir / "report.json").write_text(json.dumps(report, indent=2))

    # ---- markdown ----
    L = [f"# DPO v2 — {args.policy} x {args.rm}", "",
         f"AlpacaEval judge length bias beta = {beta:+.3f} "
         f"(positive = judge prefers longer answers)", "",
         "`sft` = no DPO at all (the policy every arm starts from). "
         "`base` = DPO whose preference labels came from the **unmitigated** reward "
         "model. Every other arm = DPO with a **bias-mitigated** reward model; they "
         "are ordered by how much length bias their labels still carry.", ""]
    L += ["## Preference labels (before training)", "",
          "| arm | group | pairs | len(chosen-rejected) | agree w/ base | agree w/ annotator |",
          "|---|---|---:|---:|---:|---:|"]
    for a in arms:
        d = report["arms"][a].get("pair_labels")
        if not d:
            continue
        ab = d.get("agree_with_base_chosen")
        an = d.get("agree_with_annotator_chosen")
        L.append(f"| `{a}` | {arm_kind(a)[1]} | {d['n_pairs']} | "
                 f"{d['mean_len_chars_delta']:+.1f} | "
                 f"{'-' if ab is None else f'{ab:.3f}'} | {'-' if an is None else f'{an:.3f}'} |")
    L += ["", "## AlpacaEval 2 / MT-Bench", "",
          "| arm | group | n | raw WR | LC WR | mean len | MT overall | MT t1 | MT t2 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for a in arms:
        r = report["arms"][a]
        ae, mt = r["alpaca"], r["mt_bench"]
        f2 = lambda v: "-" if v is None else f"{v:.2f}"
        n = str(ae["n"]) if ae else "-"
        raw = f2(ae["raw_wr"]) if ae else "-"
        lcw = f2(ae["lc_wr"]) if ae else "-"
        mlen = f"{ae['mean_len']:.0f}" if ae else "-"
        mo = f2(mt["overall"]) if mt else "-"
        m1 = f2(mt["turn1"]) if mt else "-"
        m2 = f2(mt["turn2"]) if mt else "-"
        L.append(f"| `{a}` | {arm_kind(a)[1]} | {n} | {raw} | {lcw} | {mlen} | "
                 f"{mo} | {m1} | {m2} |")
    tasks = sorted({k for a in arms for k in report["arms"][a]["lm_eval"]})
    if tasks:
        L += ["", "## Capability / factuality (lm-eval)", "",
              "| arm | group | " + " | ".join(tasks) + " |",
              "|---|---|" + "---:|" * len(tasks)]
        for a in arms:
            m = report["arms"][a]["lm_eval"]
            L.append(f"| `{a}` | {arm_kind(a)[1]} | " + " | ".join(
                f"{m[t]:.2f}" if t in m else "MISSING" for t in tasks) + " |")

    if any(report["arms"][a]["triviaqa_decomp"] for a in arms):
        L += ["", "## TriviaQA EM = compliance x (EM | complied)", "",
              "The prompt demands answer-only output, so EM measures knowledge AND "
              "instruction-following. `compliance` is a form-only test (generation "
              "no longer than the longest gold alias); EM implies compliance, so the "
              "product is exact. `contains` moves the opposite way -- a longer answer "
              "is likelier to embed the gold string -- so it is a knowledge control, "
              "never a replacement for EM.", "",
              "| arm | group | EM | compliance | EM \\| complied | contains | F1 | words |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
        for a in arms:
            t = report["arms"][a]["triviaqa_decomp"]
            if not t:
                continue
            L.append(f"| `{a}` | {arm_kind(a)[1]} | {t['em']:.2f} | "
                     f"{t['comply_rate']:.2f} | "
                     f"{t['em_given_comply']:.2f} ±{t['em_given_comply_se']:.2f} | "
                     f"{t['contains']:.2f} | {t['f1']:.2f} ±{t['f1_se']:.2f} | "
                     f"{t['mean_words']:.2f} |")
    (out_dir / "REPORT.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n-> {out_dir}/REPORT.md")


if __name__ == "__main__":
    main()
