#!/usr/bin/env python3
"""Judge MT-Bench answers through a user-supplied OpenAI-compatible endpoint.

Reads:    {out_dir}/mt_bench_answers.jsonl
Writes:   {out_dir}/mt_bench_judged.jsonl

Each answer is judged twice (one per turn) using the single-v1 (or single-math-v1)
prompt from data/mt_bench/judge_prompts.jsonl. Score is parsed from `[[X.X]]`.
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import httpx
from openai import OpenAI
from tqdm import tqdm


def _is_reasoning_model(name: str) -> bool:
    n = (name or "").lower()
    return any(tag in n for tag in ("gpt-5", "o1-", "o3", "o4-mini")) or n.endswith("o1")


def make_client(api_base, api_key, verify_ssl=False, timeout=300.0):
    http_client = httpx.Client(verify=verify_ssl, timeout=timeout)
    return OpenAI(api_key=api_key, base_url=api_base, http_client=http_client)


def get_judge_prompt(judge_prompts, category, turn, has_reference):
    is_multi = turn > 1
    is_math = category in ["math", "reasoning", "coding"] and has_reference
    if is_math:
        prompt_id = "single-math-v1-multi-turn" if is_multi else "single-math-v1"
    else:
        prompt_id = "single-v1-multi-turn" if is_multi else "single-v1"
    for p in judge_prompts:
        if p["name"] == prompt_id:
            return p
    return judge_prompts[0]


def call_judge(client, model, messages, temperature, max_tokens, max_retries=5, initial_backoff=2.0):
    is_reasoning = _is_reasoning_model(model)
    backoff = initial_backoff
    last_err = None
    for attempt in range(max_retries):
        try:
            kwargs = dict(model=model, messages=messages, max_tokens=max_tokens)
            if not is_reasoning:
                kwargs["temperature"] = temperature
            resp = client.chat.completions.create(**kwargs)
            return resp.choices[0].message.content or ""
        except Exception as e:
            last_err = e
            time.sleep(backoff)
            backoff = min(backoff * 2, 30)
    raise RuntimeError(f"Judge call failed after {max_retries}: {last_err}")


def judge_one_answer(ans, questions, judge_prompts, args, client):
    q_id = ans["question_id"]
    q = questions[q_id]
    category = q["category"]
    has_ref = "reference" in q
    turn_scores = []
    judgments = []
    for turn_idx, response in enumerate(ans["choices"][0]["turns"]):
        prompt_data = get_judge_prompt(judge_prompts, category, turn_idx + 1, has_ref)
        format_dict = {}
        if turn_idx == 0:
            format_dict["question"] = q["turns"][0]
            format_dict["answer"] = response
            if has_ref: format_dict["ref_answer_1"] = q["reference"][0]
        else:
            format_dict["question_1"] = q["turns"][0]
            format_dict["answer_1"] = ans["choices"][0]["turns"][0]
            format_dict["question_2"] = q["turns"][1]
            format_dict["answer_2"] = response
            if has_ref:
                format_dict["ref_answer_1"] = q["reference"][0]
                if len(q["reference"]) > 1:
                    format_dict["ref_answer_2"] = q["reference"][1]
        user_prompt = prompt_data["prompt_template"].format(**format_dict)
        messages = [
            {"role": "system", "content": prompt_data["system_prompt"]},
            {"role": "user", "content": user_prompt},
        ]
        judgment = call_judge(client, args.model, messages,
                              temperature=args.temperature,
                              max_tokens=args.max_tokens)
        m = re.search(r'\[\[(\d+(?:\.\d+)?)\]\]', judgment)
        score = float(m.group(1)) if m else 0.0
        turn_scores.append(score)
        judgments.append(judgment)
    return {
        "question_id": q_id,
        "model_id": ans.get("model_id", "unknown"),
        "category": category,
        "turn_scores": turn_scores,
        "avg_score": sum(turn_scores) / len(turn_scores) if turn_scores else 0.0,
        "judgments": judgments,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answer-file", required=True)
    ap.add_argument("--question-file", default="data/mt_bench/question.jsonl")
    ap.add_argument("--judge-prompt-file", default="data/mt_bench/judge_prompts.jsonl")
    ap.add_argument("--out-file", required=True)
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--api-base", default=os.getenv("JUDGE_API_BASE"))
    ap.add_argument("--api-key", default=os.getenv("JUDGE_API_KEY"))
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--parallel", type=int, default=8)
    args = ap.parse_args()

    if not args.api_base or not args.api_key:
        raise RuntimeError("Provide --api-base and --api-key (or JUDGE_API_BASE/JUDGE_API_KEY).")

    client = make_client(args.api_base, args.api_key)

    questions = {}
    for line in open(args.question_file):
        q = json.loads(line); questions[q["question_id"]] = q

    judge_prompts = [json.loads(l) for l in open(args.judge_prompt_file)]
    answers = [json.loads(l) for l in open(args.answer_file)]
    print(f"Judging {len(answers)} answers with model={args.model}, parallel={args.parallel}")

    results = []
    with ThreadPoolExecutor(max_workers=args.parallel) as ex:
        futures = {ex.submit(judge_one_answer, a, questions, judge_prompts, args, client): a
                    for a in answers}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="MT-Bench judge"):
            try:
                results.append(fut.result())
            except Exception as e:
                a = futures[fut]
                print(f"  ERROR for q_id={a['question_id']}: {e}")
                results.append({
                    "question_id": a["question_id"],
                    "model_id": a.get("model_id", "unknown"),
                    "category": questions.get(a["question_id"], {}).get("category", "?"),
                    "turn_scores": [],
                    "avg_score": 0.0,
                    "judgments": [],
                    "error": str(e),
                })

    out_path = Path(args.out_file); out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for r in results: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"✓ Saved {out_path}")

    # Summary
    from collections import defaultdict
    by_cat = defaultdict(list)
    for r in results:
        if r["avg_score"] > 0: by_cat[r["category"]].append(r["avg_score"])
    print(f"\n=== Summary ===")
    overall = []
    for cat in sorted(by_cat.keys()):
        scores = by_cat[cat]
        avg = sum(scores) / len(scores)
        overall.extend(scores)
        print(f"  {cat:<14s} n={len(scores):3d}  avg={avg:.4f}")
    if overall:
        print(f"  {'OVERALL':<14s} n={len(overall):3d}  avg={sum(overall)/len(overall):.4f}")


if __name__ == "__main__":
    main()
