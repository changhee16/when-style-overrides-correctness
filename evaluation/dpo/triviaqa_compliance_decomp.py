#!/usr/bin/env python3
"""Decompose TriviaQA exact-match into instruction compliance x conditional accuracy.

The `triviaqa_direct` task tells the model "Answer the question with the answer
only. Do not write a sentence, an explanation, or any extra words." Exact match
therefore scores two things at once: whether the model knows the fact, and
whether it obeyed the brevity instruction. A DPO run that makes the policy more
verbose loses EM without losing knowledge, and swapping EM for a containment
match would forgive exactly the failure the instruction was there to measure.

So report the factorisation instead:

    EM = compliance_rate x (EM | complied)

`compliance` is a form-only test: the generation is short enough to be an
answer and nothing else. The budget is per-question, taken from the longest
gold alias, so questions whose answer is genuinely several words long are not
counted as violations:

    complied(g)  <=>  n_words(norm(g)) <= max(n_words(norm(a)) for a in aliases)

Correctness plays no part in that test -- a wrong terse answer complies, a
correct sentence does not. Because exact match requires norm(g) to equal some
alias, EM implies compliance, which makes the factorisation exact (verified and
reported as `exact` in the output). `--rule words<=N` switches to a fixed
threshold as a robustness check; the factorisation is then only approximate.

Reported alongside, as the knowledge controls:
    contains   some gold alias appears anywhere in the generation
    F1         token F1 against the best-matching alias
    n_words    mean generation length

Usage:
    python evaluation/dpo/triviaqa_compliance_decomp.py --policy llama3-8b-instruct
    python evaluation/dpo/triviaqa_compliance_decomp.py --rule 'words<=5' --json out.json
"""
import argparse
import glob
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ARTICLES = re.compile(r"\b(a|an|the)\b")


def norm(s, strip_bold=False):
    """lm-eval's triviaqa normalisation, optionally stripping markdown bold.

    Default matches the stock filter so the EM column here reproduces the
    reported lm-eval number exactly. Instruct policies do emit '**Nikkei**',
    which the stock filter scores 0 for a reason unrelated to either knowledge
    or the brevity instruction -- pass --strip-bold to see that effect
    separately rather than silently folding it in.
    """
    s = s.lower().strip()
    if strip_bold:
        s = s.replace("*", "")
    s = ARTICLES.sub(" ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(s.split())


def token_f1(pred, gold):
    p, g = pred.split(), gold.split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    n = sum(common.values())
    if n == 0:
        return 0.0
    prec, rec = n / len(p), n / len(g)
    return 2 * prec * rec / (prec + rec)


def read_samples(lm_dir, task):
    """-> list of (generation, [gold aliases], lm_eval_em) for the newest run.

    `lm_eval_em` is the harness's own per-item verdict. Use it rather than
    re-implementing the match, so the EM column here is bit-identical to the
    number the report quotes -- a locally re-derived EM lands ~0.5pp off, and a
    decomposition that does not add up to the headline is worse than none.
    """
    fs = sorted(glob.glob(str(lm_dir / "*" / f"samples_{task}_*.jsonl")))
    if not fs:
        return None
    rows = []
    for line in open(fs[-1]):
        r = json.loads(line)
        ans = r["doc"]["answer"]
        gold = list(ans.get("aliases") or []) + [ans["value"]]
        resp = r["resps"][0]
        gen = resp[0] if isinstance(resp, list) else resp
        em = r.get("exact_match")
        rows.append((gen, gold, None if em is None else float(em)))
    return rows


def decompose(rows, rule, strip_bold=False):
    em = comply = contains = 0
    f1s, nw, em_and_comply = [], [], 0
    for gen, gold, lm_em in rows:
        gn = norm(gen, strip_bold)
        gs = [norm(a, strip_bold) for a in gold]
        gs = [g for g in gs if g]
        w = len(gn.split())
        nw.append(w)

        if rule[0] == "gold-budget":
            budget = max(len(g.split()) for g in gs) if gs else 1
        else:
            budget = rule[1]
        c = w <= budget

        e = bool(lm_em) if lm_em is not None else (gn in gs)
        em += e
        comply += c
        em_and_comply += (e and c)
        contains += any(g in gn for g in gs)
        f1s.append(max((token_f1(gn, g) for g in gs), default=0.0))

    n = len(rows)
    p = (em_and_comply / comply) if comply else float("nan")
    # binomial SE on the conditional term; it carries the "knowledge is intact"
    # claim, so the noise floor has to travel with the point estimate
    se = 100 * float(np.sqrt(p * (1 - p) / comply)) if comply else float("nan")
    return {
        "n": n,
        "em": 100 * em / n,
        "comply_rate": 100 * comply / n,
        "n_comply": comply,
        "em_given_comply": 100 * p,
        "em_given_comply_se": se,
        "contains": 100 * contains / n,
        "f1": 100 * float(np.mean(f1s)),
        "f1_se": 100 * float(np.std(f1s, ddof=1) / np.sqrt(n)),
        "mean_words": float(np.mean(nw)),
        # EM implies compliance under gold-budget, so the product is exact there
        # -- unless lm-eval's own matcher credits an item this rule calls verbose.
        "exact": em == em_and_comply,
        "n_em_not_comply": em - em_and_comply,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="llama3-8b-instruct")
    ap.add_argument("--rm", default="fsfairx-llama3-rm-v0.1")
    ap.add_argument("--task", default="triviaqa_direct")
    ap.add_argument("--arms", nargs="*", default=None)
    ap.add_argument("--rule", default="gold-budget",
                    help="gold-budget (default) | words<=N")
    ap.add_argument("--ref", default="sft",
                    help="arm the delta-EM channel split is taken against")
    ap.add_argument("--strip-bold", action="store_true",
                    help="also strip markdown '*' before matching; the reported "
                         "lm-eval EM does not, so this no longer reproduces it")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()

    if args.rule == "gold-budget":
        rule = ("gold-budget", None)
    else:
        m = re.fullmatch(r"words<=(\d+)", args.rule)
        if not m:
            ap.error(f"bad --rule {args.rule!r}; use gold-budget or words<=N")
        rule = ("fixed", int(m.group(1)))

    lm = ROOT / f"results/dpo_v2/lm_eval/{args.policy}/{args.rm}"
    if not lm.exists():
        sys.exit(f"no lm_eval dir: {lm}")
    arms = args.arms or sorted(p.name for p in lm.iterdir() if p.is_dir())

    out, missing = {}, []
    for a in arms:
        rows = read_samples(lm / a, args.task)
        if rows is None:
            missing.append(a)
            continue
        out[a] = decompose(rows, rule, args.strip_bold)

    # sft first, base second, then by descending EM (arms are otherwise unordered)
    order = sorted(out, key=lambda a: (a != "sft", a != "base", -out[a]["em"]))
    hdr = (f"{'arm':26s}{'n':>6s}{'EM':>8s}{'compliance':>11s}{'EM|comply':>16s}"
           f"{'contains':>10s}{'F1':>15s}{'words':>8s}")
    print(f"# {args.policy} x {args.rm} / {args.task} / rule={args.rule}"
          f"{' / strip-bold' if args.strip_bold else ''}")
    print(hdr)
    print("-" * len(hdr))
    for a in order:
        r = out[a]
        print(f"{a:26s}{r['n']:6d}{r['em']:8.2f}{r['comply_rate']:11.2f}"
              f"{r['em_given_comply']:11.2f}±{r['em_given_comply_se']:4.2f}"
              f"{r['contains']:10.2f}{r['f1']:10.2f}±{r['f1_se']:4.2f}"
              f"{r['mean_words']:8.2f}")
    if not all(r["exact"] for r in out.values()):
        print("\nNote: EM ⊄ compliance — EM = compliance x (EM|comply) is an approximate decomposition (check --rule)")

    # Which channel moved EM? Exact split of dEM = c1*q1 - c0*q0 into
    #   (c1 - c0) * q0     the instruction-following channel
    #   c1 * (q1 - q0)     the knowledge channel
    if args.ref in out:
        r0 = out[args.ref]
        c0, q0 = r0["comply_rate"] / 100, r0["em_given_comply"] / 100
        print(f"\n## ΔEM decomposition (ref = {args.ref})")
        h2 = (f"{'arm':26s}{'ΔEM':>8s}{'= instr-follow':>14s}{'+ knowledge':>12s}"
              f"{'Δcompliance':>12s}{'ΔEM|comply':>16s}")
        print(h2)
        print("-" * len(h2))
        for a in order:
            if a == args.ref:
                continue
            r = out[a]
            c1, q1 = r["comply_rate"] / 100, r["em_given_comply"] / 100
            follow, know = 100 * (c1 - c0) * q0, 100 * c1 * (q1 - q0)
            dse = float(np.hypot(r["em_given_comply_se"], r0["em_given_comply_se"]))
            dq = r["em_given_comply"] - q0 * 100
            print(f"{a:26s}{r['em'] - r0['em']:+8.2f}{follow:+14.2f}{know:+12.2f}"
                  f"{100 * (c1 - c0):+12.2f}{dq:+11.2f}±{dse:4.2f}")

    if missing:
        print(f"\nno samples: {', '.join(missing)}")

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(
            {"policy": args.policy, "rm": args.rm, "task": args.task,
             "rule": args.rule, "arms": out}, indent=2))
        print(f"\n-> {args.json}")


if __name__ == "__main__":
    main()
