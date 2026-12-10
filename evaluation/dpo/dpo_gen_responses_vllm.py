#!/usr/bin/env python3
"""Generate N responses per UltraFeedback prompt with vLLM.

For each prompt:
    - Render with chat template (single user turn)
    - Sample N responses with temperature T

Output JSONL:
    {"id": uf_idx, "prompt": str, "responses": [str × N]}

Used downstream by:
    - evaluation/dpo/score_candidates_multiarm.py   (score with the base RM and its corrections)
    - evaluation/dpo/dpo_train.py                   (DPO training)
"""
import argparse
import json
import os
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--dataset", default="openbmb/UltraFeedback",
                     help="HF hub id for the prompts dataset")
    ap.add_argument("--split", default="train")
    ap.add_argument("--prompt-field", default="instruction")
    ap.add_argument("--limit", type=int, default=None,
                     help="Limit total prompts (None = full UltraFeedback ~64k).")
    ap.add_argument("--offset", type=int, default=0,
                     help="Skip first N prompts (for splitting work).")
    ap.add_argument("--n-responses", type=int, default=10,
                     help="N responses per prompt.")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42,
                    help="Sampling seed used by vLLM (paper setting: 42).")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--out", required=True,
                     help="Output JSONL path. Will be created/appended.")
    ap.add_argument("--resume", action="store_true",
                     help="If --out exists, skip prompts already present.")
    return ap.parse_args()


def main():
    args = parse()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Already-done IDs
    done = set()
    if args.resume and out_path.exists():
        with open(out_path) as f:
            for line in f:
                try: done.add(json.loads(line)["id"])
                except Exception: pass
        print(f"Resuming — {len(done)} prompts already done in {out_path}")

    # Load prompts
    print(f"Loading {args.dataset} [{args.split}]")
    ds = load_dataset(args.dataset, split=args.split)
    print(f"  total: {len(ds)}")
    if args.offset:
        ds = ds.select(range(args.offset, len(ds)))
        print(f"  after offset {args.offset}: {len(ds)}")
    if args.limit is not None:
        ds = ds.select(range(min(args.limit, len(ds))))
        print(f"  after limit {args.limit}: {len(ds)}")

    # Filter already-done
    todo_idx = []
    for i, ex in enumerate(ds):
        uid = args.offset + i  # stable global id
        if uid in done: continue
        todo_idx.append((uid, ex[args.prompt_field]))
    print(f"To generate: {len(todo_idx)}")
    if not todo_idx:
        print("Nothing to do."); return

    # Tokenizer for chat template
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rendered = []
    for uid, prompt in todo_idx:
        messages = [{"role": "user", "content": prompt}]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        rendered.append((uid, prompt, text))

    # vLLM init
    print(f"Loading vLLM model: {args.model}")
    llm = LLM(model=args.model,
              max_model_len=args.max_model_len,
              gpu_memory_utilization=args.gpu_memory_utilization,
              trust_remote_code=True)

    sp = SamplingParams(
        n=args.n_responses,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        seed=args.seed,
    )

    # Generate
    BATCH = 256
    with open(out_path, "a" if args.resume else "w") as f:
        for start in tqdm(range(0, len(rendered), BATCH), desc="generate"):
            batch = rendered[start:start+BATCH]
            prompts_text = [b[2] for b in batch]
            outs = llm.generate(prompts_text, sp)
            for (uid, prompt, _), o in zip(batch, outs):
                resps = [c.text for c in o.outputs]
                rec = {"id": uid, "prompt": prompt, "responses": resps,
                       "sampling_seed": args.seed}
                f.write(json.dumps(rec) + "\n")
            f.flush()

    print(f"✓ Saved {out_path}")


if __name__ == "__main__":
    main()
