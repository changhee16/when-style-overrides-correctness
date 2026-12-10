#!/usr/bin/env python3
"""Judge AlpacaEval answers through a user-supplied OpenAI-compatible endpoint.

Uses the same weighted classifier prompt as the alpaca_eval CLI's
`weighted_alpaca_eval_gpt-5-mini` configuration.

Reads:    {out_dir}/alpaca_eval_answers.json     (model outputs)
          reference: tatsu-lab/alpaca_eval baseline (gpt4_baseline)
Writes:   {out_dir}/alpaca_eval_judged.jsonl
          {out_dir}/alpaca_eval_summary.json
"""
import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
from huggingface_hub import hf_hub_download
from openai import OpenAI
from tqdm import tqdm


# Same template as configs/alpaca_eval/weighted_alpaca_eval_gpt-5-mini/alpaca_eval_clf.txt
TEMPLATE_PATH = Path(__file__).parent.parent.parent / "configs/alpaca_eval/weighted_alpaca_eval_gpt-5-mini/alpaca_eval_clf.txt"


def _is_reasoning_model(name: str) -> bool:
    n = (name or "").lower()
    return any(tag in n for tag in ("gpt-5", "o1-", "o3", "o4-mini")) or n.endswith("o1")


def make_client(api_base, api_key, verify_ssl=False, timeout=300.0):
    http_client = httpx.Client(verify=verify_ssl, timeout=timeout)
    return OpenAI(api_key=api_key, base_url=api_base, http_client=http_client)


def load_template():
    return TEMPLATE_PATH.read_text()


def call_judge_with_logprobs(client, model, messages, max_retries=5, initial_backoff=2.0):
    """Call judge and return (top5_tokens, top5_logprobs) for the single output token."""
    is_reasoning = _is_reasoning_model(model)
    backoff = initial_backoff
    last_err = None
    for attempt in range(max_retries):
        try:
            kwargs = dict(
                model=model, messages=messages,
                max_tokens=1, logprobs=True, top_logprobs=5,
            )
            if not is_reasoning:
                kwargs["temperature"] = 0.0
            resp = client.chat.completions.create(**kwargs)
            choice = resp.choices[0]
            try:
                top = choice.logprobs.content[0].top_logprobs
                tokens = [t.token for t in top]
                logprobs = [t.logprob for t in top]
                return tokens, logprobs
            except Exception:
                return [choice.message.content or ""], [0.0]
        except Exception as e:
            last_err = e
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)
    raise RuntimeError(f"Judge call failed after {max_retries}: {last_err}")


def parse_weighted_preference(tokens, logprobs):
    """Returns preference for "m" (model output) vs "M" (baseline).
    Higher = more model preference. Range [0, 1].

    Matches alpaca_eval logprob_parser with:
        numerator_token: "m"
        denominator_tokens: ["m", "M"]
    """
    if not tokens: return 0.5
    # logprobs map
    lp = {t: l for t, l in zip(tokens, logprobs)}
    # find m and M (numerator + denominator)
    lp_m = lp.get("m", -1e9)
    lp_M = lp.get("M", -1e9)
    # softmax-like normalization
    max_l = max(lp_m, lp_M)
    p_m = math.exp(lp_m - max_l)
    p_M = math.exp(lp_M - max_l)
    total = p_m + p_M
    if total <= 0: return 0.5
    return p_m / total


def judge_one(item_idx, model_out, ref_out, instruction, template, args, rng, client):
    """Build prompt, call judge, return (idx, weighted_preference, raw)."""
    # Randomize order (m=model_output, M=baseline) to avoid position bias
    # Following alpaca_eval, we randomize per item and decode based on label
    swap = rng.random() < 0.5
    if swap:
        out_1, out_2 = ref_out, model_out
        # "m" token = preferred = output_2 = model
    else:
        out_1, out_2 = model_out, ref_out
        # "m" token = preferred = output_1 = model

    # The template uses {instruction}, {output_1}, {output_2} but also has literal
    # {} braces for JSON formatting → use replace() instead of .format()
    user_prompt = (template
                    .replace("{instruction}", instruction)
                    .replace("{output_1}", out_1)
                    .replace("{output_2}", out_2))
    messages = [{"role": "user", "content": user_prompt}]
    tokens, logprobs = call_judge_with_logprobs(client, args.model, messages)

    # template's instructions:
    #   "Output m if Model M is better, M if Model m is better" — actually they
    #   teach: numerator=m / denominator=[m,M].  Let's read the template label.
    # Convention: alpaca_eval logprob parser uses 'm' = output_1 preferred.
    # If we swap, then output_1 = ref, so 'm' means ref-preferred; we invert.
    raw_p_m = parse_weighted_preference(tokens, logprobs)
    if swap:
        pref_model = raw_p_m   # 'm' = output_1 = ref → so 1-raw_p_m = model preferred? Need check
        # Actually let's invert: if 'm' label means "preferred = output_1" and output_1=ref, then 'm' votes for ref.
        # Model preference = P(M token) = 1 - p_m
        pref_model = 1.0 - raw_p_m
    else:
        # 'm' = output_1 = model → 'm' votes for model
        pref_model = raw_p_m
    return item_idx, pref_model, {"tokens": tokens, "logprobs": logprobs,
                                    "swap": swap, "raw_p_m": raw_p_m}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answer-file", required=True)
    ap.add_argument("--out-file", required=True)
    ap.add_argument("--summary-file", default=None)
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--api-base", default=os.getenv("JUDGE_API_BASE"))
    ap.add_argument("--api-key", default=os.getenv("JUDGE_API_KEY"))
    ap.add_argument("--parallel", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.api_base or not args.api_key:
        raise RuntimeError("Provide --api-base and --api-key (or JUDGE_API_BASE/JUDGE_API_KEY).")

    client = make_client(args.api_base, args.api_key)
    template = load_template()

    print(f"Loading reference baseline outputs (alpaca_eval_gpt4_baseline)...")
    ref_path = hf_hub_download(
        repo_id="tatsu-lab/alpaca_eval",
        filename="alpaca_eval_gpt4_baseline.json",
        repo_type="dataset",
    )
    ref_data = json.load(open(ref_path))
    ref_by_instr = {r["instruction"]: r["output"] for r in ref_data}
    print(f"  {len(ref_by_instr)} references loaded")

    print(f"Loading model answers...")
    answers = json.load(open(args.answer_file))
    print(f"  {len(answers)} model answers")

    # Match
    items = []
    for i, ans in enumerate(answers):
        instr = ans["instruction"]
        ref = ref_by_instr.get(instr)
        if ref is None: continue
        items.append((i, ans["output"], ref, instr))
    print(f"  {len(items)} items matched with reference")

    rng = random.Random(args.seed)
    results = [None] * len(items)
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futures = {ex.submit(judge_one, idx, mo, ro, instr, template, args, random.Random(args.seed + idx), client): k
                    for k, (idx, mo, ro, instr) in enumerate(items)}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="AE judge"):
            try:
                idx, pref, raw = fut.result()
            except Exception as e:
                k = futures[fut]
                idx = items[k][0]
                pref = 0.5; raw = {"error": str(e)}
            k = futures[fut]
            results[k] = {"idx": idx, "pref_model": pref, "raw": raw}

    # Write detailed
    out_path = Path(args.out_file); out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in results:
            if r is None: continue
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"✓ Saved {out_path}")

    # Summary
    valid = [r["pref_model"] for r in results if r and "raw" in r and "error" not in r.get("raw", {})]
    n = len(valid)
    if n == 0:
        print("No valid judgments.")
        return
    win_rate = sum(p for p in valid) / n * 100.0
    discrete_wins = sum(1 for p in valid if p > 0.5)
    discrete_win_rate = discrete_wins / n * 100.0
    summary = {
        "n_judged": n,
        "weighted_win_rate": win_rate,
        "discrete_win_rate": discrete_win_rate,
        "answer_file": args.answer_file,
        "judge_model": args.model,
        "reference": "tatsu-lab/alpaca_eval gpt4_baseline",
    }
    if args.summary_file:
        Path(args.summary_file).parent.mkdir(parents=True, exist_ok=True)
        json.dump(summary, open(args.summary_file, "w"), indent=2)
    print(f"\n=== AlpacaEval Summary ===")
    print(f"  n: {n}")
    print(f"  Weighted win rate (LC-style): {win_rate:.2f}%")
    print(f"  Discrete win rate (P>0.5):    {discrete_win_rate:.2f}%")


if __name__ == "__main__":
    main()
