#!/usr/bin/env python3
"""Generate N responses per GSM8K test prompt with vLLM for Best-of-N experiment.

Output JSONL:
    {"id": gsm8k_test_XXXXX, "question": str, "gold_answer": str,
     "responses": [str × N]}
"""
import argparse
import json
import re
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


_GSM_GOLD_RE = re.compile(r"####\s*(-?\d[\d,]*\.?\d*)")


def parse_gsm8k_gold(answer_str: str) -> str:
    m = _GSM_GOLD_RE.search(answer_str)
    if m:
        return m.group(1).replace(",", "")
    return ""


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--n-responses", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    return ap.parse_args()


def main():
    args = parse()
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)

    done_ids = set()
    if args.resume and out.exists():
        with open(out) as f:
            for line in f:
                try: done_ids.add(json.loads(line)["id"])
                except: pass
        print(f"Resuming — {len(done_ids)} already done")

    print("Loading GSM8K test ...")
    ds = load_dataset("openai/gsm8k", "main", split="test")
    if args.limit: ds = ds.select(range(args.limit))
    print(f"  {len(ds)} test questions")

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    todo = []
    for i, ex in enumerate(ds):
        rid = f"gsm8k_test_{i:05d}"
        if rid in done_ids: continue
        todo.append({
            "id": rid,
            "question": ex["question"],
            "gold_answer": parse_gsm8k_gold(ex["answer"]),
            "gold_answer_text": ex["answer"],
        })
    print(f"To generate: {len(todo)}")
    if not todo: return

    print(f"Loading vLLM: {args.model}")
    llm = LLM(model=args.model,
              max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization,
              trust_remote_code=True)

    sp = SamplingParams(n=args.n_responses,
                        temperature=args.temperature, top_p=args.top_p,
                        max_tokens=args.max_new_tokens)

    prompts_text = []
    for r in todo:
        msgs = [{"role": "user", "content": r["question"]}]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts_text.append(text)

    BATCH = 256
    with open(out, "a" if args.resume else "w") as fout:
        for start in tqdm(range(0, len(prompts_text), BATCH), desc="generate"):
            batch = prompts_text[start:start+BATCH]
            outs = llm.generate(batch, sp)
            for r, o in zip(todo[start:start+BATCH], outs):
                resps = [c.text for c in o.outputs]
                rec = {"id": r["id"], "question": r["question"],
                        "gold_answer": r["gold_answer"],
                        "gold_answer_text": r["gold_answer_text"],
                        "responses": resps}
                fout.write(json.dumps(rec) + "\n")
            fout.flush()
    print(f"✓ Saved {out}")


if __name__ == "__main__":
    main()
