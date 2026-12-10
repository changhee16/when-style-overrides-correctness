#!/usr/bin/env python3
"""BoN accuracy / verbose-wrong / picked-score curve as N grows — reward-hacking check.

The existing bon_gsm8k pipeline (bon_gsm8k_score.py, eval_bon_from_scores.py,
bon_gsm8k_orth_variants_analysis.py) only reported a single point-estimate:
one argmax draw from a single fixed N=10 pool. This script reuses the design
from the legacy run_bon_experiment.py / bon_analyzer.py
(config.py::BoNConfig.n_values + n_bootstrap_samples -- growing N and
repeating bootstrap at each value to trace out a scaling curve), applying it
on top of an already-generated/scored N=10 pool.

Method:
  - From the already-generated N_total(pool) responses, draw n (<=N_total)
    of them without replacement.
  - Within just those n, pick the BoN winner by argmax over the candidate
    score (base RM / probe / blend / etc.).
  - Compute correct / verbose-wrong / mean picked-score (proxy), repeated
    n_bootstrap times for a CI.
  - Reward-hacking signature: as n grows, the picked-score (proxy) rises
    while accuracy falls or verbose-wrong% rises (proxy-accuracy
    divergence).

Note: if n_values includes a value larger than N_total (the pool size,
currently 10), it cannot be evaluated without new generation, so it is only
warned about and skipped -- to actually grow the pool, generate more
responses per prompt with
`bon_gsm8k_gen.py --n-responses <bigger N> --resume` (this script does not
perform that new generation itself -- it is pure re-analysis).

--dataset selects the correctness-checking method (gsm8k=numeric match /
popqa=\\boxed{} + alias match) -- any BoN pool/model can be reused as long as
the gen file schema (id/question/responses + gold fields) matches.

Usage:
    python evaluation/bon/bon_n_sweep.py --dataset gsm8k \
        --gen results/bon_gsm8k/llama3_gsm8k_test_n64_t1p0.jsonl \
        --scored results/bon_gsm8k/llama3_gsm8k_test_n64_t1p0_scored.jsonl \
        --scored-blend results/bon_gsm8k/llama3_gsm8k_test_n64_t1p0_scored_blendprobe.jsonl \
        --scored-corr results/bon_gsm8k/llama3_gsm8k_test_n64_t1p0_corr_lam07.jsonl \
        --corr-tag correctness_lam0.7 --lam-blend 0.5 --lam-ta-ensemble 0.3 \
        --n-values 1 2 4 8 16 32 64 --n-bootstrap 200 \
        --out results/bon_gsm8k_analysis/n_sweep.json \
        --plot results/bon_gsm8k_analysis/figs/n_sweep.png
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
DEFAULT_GEN = {
    "gsm8k": str(ROOT / "results/bon_gsm8k/llama3_gsm8k_test_n10_t1p0.jsonl"),
    "popqa": str(ROOT / "results/bon_popqa/llama3_popqa_test_n10_t1p0.jsonl"),
}
DEFAULT_GEN["popqa_llm"] = DEFAULT_GEN["popqa"]  # same gen file, only the grading method switches to an LLM judge
DEFAULT_GEN["gsm8k_llm"] = DEFAULT_GEN["gsm8k"]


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
        import re
        from data.rm_popqa_dataset_builder.answer_extraction import (
            extract_boxed_text, matches_aliases, normalize_text)

        def fallback_alias_in_text(resp, aliases):
            # Fallback for responses without \boxed{} (88.9% of free-form generations) --
            # the same spirit as GSM8K's "last number in the text" fallback. Aliases that
            # are too short (country codes like "BE", emoji, etc.) carry a high false-
            # positive risk and are excluded; only word-boundary matches count as correct.
            resp_norm = normalize_text(resp)
            for alias in aliases:
                a = alias.strip()
                if len(a) < 3:
                    continue
                if re.search(r"\b" + re.escape(a.lower()) + r"\b", resp_norm):
                    return True
            return False

        def fn(resp, g):
            box = extract_boxed_text(resp)
            if box is not None and matches_aliases(box, g["gold_aliases"]):
                return True
            return fallback_alias_in_text(resp, g["gold_aliases"])
        return fn
    raise ValueError(f"unknown dataset: {dataset}")


def load_correctness(dataset, ids, gen, llm_graded_path=None):
    """{id: [bool x N]} -- for dataset='popqa_llm'/'gsm8k_llm', reads the precomputed
    LLM-judge correctness labels produced by popqa_llm_grade_full.py /
    gsm8k_llm_grade_full.py as-is (these labels came from re-verifying the rule-based
    grader's flaws with a 32B judge -- found and corrected a 34% false-positive rate
    for popqa's fallback and a 28% false-negative rate for gsm8k's "last number"
    extraction). For any other dataset, grades by string matching via build_correct_fn
    as before."""
    if dataset in ("popqa_llm", "gsm8k_llm"):
        if llm_graded_path is None:
            raise ValueError(f"--llm-graded path required for dataset={dataset}")
        llm = {json.loads(l)["id"]: json.loads(l)["judge_correct"] for l in open(llm_graded_path)}
        missing = [i for i in ids if i not in llm]
        if missing:
            raise ValueError(f"{len(missing)} ids missing from --llm-graded file, e.g. {missing[:3]}")
        return {i: llm[i] for i in ids}
    correct_fn = build_correct_fn(dataset)
    return {i: [correct_fn(r, gen[i]) for r in gen[i]["responses"]] for i in ids}


from evaluation.bon.bon_method_scores import compute_method_scores  # noqa: E402


def sweep(ids, correct, lens, method_scores, n_values, n_total, n_bootstrap, seed,
          query_bootstrap=False):
    """If query_bootstrap=True, also resample queries with replacement on each replicate.

    Perturbing only the candidate subsample makes idx deterministic at n=N_total, so the
    CI width collapses to 0 (there is no degree of freedom left to draw from the full
    pool). Resampling queries too is needed to say anything meaningful about
    significance even at N=64. Within the same replicate, every method still shares the
    same query set and the same idx, so the delta remains paired.
    """
    rng = np.random.RandomState(seed)
    method_names = list(method_scores.keys())
    out = {m: {} for m in method_names}
    ids_arr = np.asarray(ids, dtype=object)

    for n in n_values:
        if n > n_total:
            print(f"[skip] n={n} > pool size {n_total} — re-run bon_gsm8k_gen.py with "
                  f"--n-responses {n} (--resume) to grow the pool first")
            continue
        per_method_rep_acc = {m: [] for m in method_names}
        per_method_rep_vw = {m: [] for m in method_names}
        per_method_rep_score = {m: [] for m in method_names}

        for _rep in range(n_bootstrap):
            per_method_correct = {m: [] for m in method_names}
            per_method_vw = {m: [] for m in method_names}
            per_method_score = {m: [] for m in method_names}
            rep_ids = (ids_arr[rng.randint(0, len(ids_arr), len(ids_arr))]
                       if query_bootstrap else ids_arr)
            for i in rep_ids:
                idx = (np.arange(n_total) if n == n_total
                       else rng.choice(n_total, size=n, replace=False))
                med = float(np.median([lens[i][j] for j in idx]))
                for m in method_names:
                    s = method_scores[m][i]
                    pick = idx[int(np.argmax(s[idx]))]
                    per_method_correct[m].append(correct[i][pick])
                    per_method_vw[m].append(lens[i][pick] >= med and not correct[i][pick])
                    per_method_score[m].append(s[pick])
            for m in method_names:
                per_method_rep_acc[m].append(np.mean(per_method_correct[m]) * 100)
                per_method_rep_vw[m].append(np.mean(per_method_vw[m]) * 100)
                per_method_rep_score[m].append(np.mean(per_method_score[m]))

        for m in method_names:
            acc = np.array(per_method_rep_acc[m])
            vw = np.array(per_method_rep_vw[m])
            sc = np.array(per_method_rep_score[m])
            out[m][n] = {
                "acc_mean": float(acc.mean()), "acc_ci": [float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))],
                "vw_mean": float(vw.mean()), "vw_ci": [float(np.percentile(vw, 2.5)), float(np.percentile(vw, 97.5))],
                "score_mean": float(sc.mean()), "score_ci": [float(np.percentile(sc, 2.5)), float(np.percentile(sc, 97.5))],
            }
        # paired delta vs base -- since every method shares the same subsample (idx) within
        # a replicate, it is correct to measure the difference directly per replicate.
        # The marginal CI comes out wider because it also includes shared-subsample
        # variation, but the paired CI cancels that component out and leaves only the
        # difference between methods (07-23).
        if "base" in method_names:
            base_acc = np.array(per_method_rep_acc["base"])
            base_vw = np.array(per_method_rep_vw["base"])
            for m in method_names:
                d = np.array(per_method_rep_acc[m]) - base_acc
                dv = np.array(per_method_rep_vw[m]) - base_vw
                out[m][n]["dacc_mean"] = float(d.mean())
                out[m][n]["dacc_ci"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
                out[m][n]["dvw_mean"] = float(dv.mean())
                out[m][n]["dvw_ci"] = [float(np.percentile(dv, 2.5)), float(np.percentile(dv, 97.5))]
                out[m][n]["win_rate"] = float((d > 0).mean() * 100)

        print(f"n={n:>4d}  " + "  ".join(
            f"{m}: acc={out[m][n]['acc_mean']:.2f} vw={out[m][n]['vw_mean']:.2f}"
            for m in method_names))
    return out


def plot_curves(results, n_values, out_png):
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt

    for _f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",):
        if Path(_f).exists():
            fm.fontManager.addfont(_f)
            plt.rcParams["font.family"] = fm.FontProperties(fname=_f).get_name()
            break
    plt.rcParams["axes.unicode_minus"] = False

    INK, MUTED = "#1a1a1a", "#6b6b6b"
    palette = ["#E69F00", "#0072B2", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"]
    method_names = list(results.keys())
    colors = {m: palette[k % len(palette)] for k, m in enumerate(method_names)}

    ns_by_method = {m: sorted(results[m].keys()) for m in method_names}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    for m in method_names:
        ns = ns_by_method[m]
        acc = [results[m][n]["acc_mean"] for n in ns]
        lo = [results[m][n]["acc_ci"][0] for n in ns]
        hi = [results[m][n]["acc_ci"][1] for n in ns]
        ax1.plot(ns, acc, marker="o", color=colors[m], lw=2, label=m)
        ax1.fill_between(ns, lo, hi, color=colors[m], alpha=0.15, lw=0)
    ax1.set_xscale("log", base=2)
    ax1.set_xticks(ns_by_method[method_names[0]])
    ax1.set_xticklabels(ns_by_method[method_names[0]])
    ax1.set_xlabel("N (candidates)", fontsize=10.5, color=MUTED)
    ax1.set_ylabel("BoN Accuracy (%)", fontsize=10.5, color=MUTED)
    ax1.set_title("BoN accuracy vs N", fontsize=12, fontweight="bold", color=INK)
    ax1.tick_params(colors=MUTED, labelsize=9)
    ax1.grid(alpha=0.25)

    for m in method_names:
        ns = ns_by_method[m]
        vw = [results[m][n]["vw_mean"] for n in ns]
        lo = [results[m][n]["vw_ci"][0] for n in ns]
        hi = [results[m][n]["vw_ci"][1] for n in ns]
        ax2.plot(ns, vw, marker="o", color=colors[m], lw=2, label=m)
        ax2.fill_between(ns, lo, hi, color=colors[m], alpha=0.15, lw=0)
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(ns_by_method[method_names[0]])
    ax2.set_xticklabels(ns_by_method[method_names[0]])
    ax2.set_xlabel("N (candidates)", fontsize=10.5, color=MUTED)
    ax2.set_ylabel("Verbose-Wrong (%)", fontsize=10.5, color=MUTED)
    ax2.set_title("Verbose-wrong rate vs N", fontsize=12, fontweight="bold", color=INK)
    ax2.tick_params(colors=MUTED, labelsize=9)
    ax2.grid(alpha=0.25)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(method_names),
               bbox_to_anchor=(0.5, -0.05), fontsize=10, frameon=False)
    fig.suptitle("BoN scaling curve -- reward-hacking diagnostic (verbose-wrong trend vs. accuracy)",
                 fontsize=12.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight", dpi=200)
    print(f"✓ Saved {out_png}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["gsm8k", "gsm8k_llm", "popqa", "popqa_llm"], default="gsm8k")
    ap.add_argument("--gen", default=None, help="BoN generation file (do not regenerate -- a fixed "
                                                  "artifact); if omitted, uses the --dataset default path")
    ap.add_argument("--llm-graded", default=None,
                     help="required when --dataset popqa_llm: the jsonl produced by popqa_llm_grade_full.py")
    ap.add_argument("--scored", required=True, help="output of bon_gsm8k_score.py (raw_RB, raw_pT=standalone probe)")
    ap.add_argument("--scored-blend", required=True, help="output of bon_gsm8k_score.py --probe <blend-layer>")
    ap.add_argument("--scored-corr", required=True, help="output of bon_gsm8k_score_orth_variants.py")
    ap.add_argument("--corr-tag", default="correctness_lam0.7")
    ap.add_argument("--lam-blend", type=float, required=True)
    ap.add_argument("--lam-ta-ensemble", type=float, required=True)
    # no fixed choices: --lp-alpha / --lwr-alpha add lp_a<alpha> / lwr_a<alpha>
    # methods at runtime, and they are validated against the computed set below
    ap.add_argument("--methods", nargs="+", default=["base", "probe", "blend", "corr", "ta_ensemble"])
    ap.add_argument("--n-values", type=int, nargs="+", default=[1, 2, 4, 8, 16, 32, 64],
                     help="values exceeding the pool size are skipped")
    ap.add_argument("--n-bootstrap", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--lp-alpha", type=float, action="append", default=None,
                    help="expose lp_a<alpha> = raw reward - alpha*len_chars (repeatable)")
    ap.add_argument("--lwr-alpha", type=float, action="append", default=None,
                    help="expose lwr_a<alpha> = raw reward - alpha*LOWESS(reward|len)")
    ap.add_argument("--lwr-frac", type=float, default=1.0)
    ap.add_argument("--lwr-fit-n", type=int, default=20000)
    ap.add_argument("--query-bootstrap", action="store_true",
                    help="also resample queries with replacement on each replicate -- prevents the CI from collapsing to 0 at N=N_total")
    ap.add_argument("--out", default=None)
    ap.add_argument("--plot", default=None)
    args = ap.parse_args()

    gen_path = args.gen or DEFAULT_GEN[args.dataset]

    gen = {json.loads(l)["id"]: json.loads(l) for l in open(gen_path)}
    scored = {json.loads(l)["id"]: json.loads(l) for l in open(args.scored)}
    scored_blend = {json.loads(l)["id"]: json.loads(l) for l in open(args.scored_blend)}
    scored_corr = {json.loads(l)["id"]: json.loads(l) for l in open(args.scored_corr)}
    ids = sorted(set(gen) & set(scored) & set(scored_blend) & set(scored_corr))
    print(f"prompts: {len(ids)}")

    correct = load_correctness(args.dataset, ids, gen, args.llm_graded)
    lens = {}
    n_total = min(len(scored[i]["raw_RB"]) for i in ids)
    for i in ids:
        lens[i] = scored[i].get("len_chars") or [len(r) for r in gen[i]["responses"]]
    print(f"pool size (N_total) = {n_total}")

    all_scores = compute_method_scores(ids, scored, scored_blend, scored_corr, args.corr_tag,
                                       args.lam_blend, args.lam_ta_ensemble,
                                       lens=lens,
                                       lp_alphas=tuple(args.lp_alpha or ()),
                                       lwr_alphas=tuple(args.lwr_alpha or ()),
                                       lwr_frac=args.lwr_frac, lwr_fit_n=args.lwr_fit_n,
                                       lwr_seed=args.seed)
    unknown = [m for m in args.methods if m not in all_scores]
    if unknown:
        raise SystemExit(f"unknown --methods {unknown}; available: {sorted(all_scores)}")
    method_scores = {m: all_scores[m] for m in args.methods}

    results = sweep(ids, correct, lens, method_scores, args.n_values, n_total,
                     args.n_bootstrap, args.seed, args.query_bootstrap)

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        # _meta: records the scored files/probe/lambda used, for later traceability (07-23)
        Path(args.out).write_text(json.dumps(
            {"n_total": n_total, "_meta": vars(args), "results": results}, indent=1))
        print(f"✓ Saved {args.out}")
    if args.plot:
        plot_curves(results, args.n_values, args.plot)


if __name__ == "__main__":
    main()
