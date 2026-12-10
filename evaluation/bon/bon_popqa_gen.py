#!/usr/bin/env python3
"""Generate N responses per PopQA test prompt with vLLM for Best-of-N experiment.

The PopQA counterpart of bon_gsm8k_gen.py — the generation step for testing BoN
downstream transfer on a domain (open-domain factual QA) that the GSM8K-trained
probe/TA-vector has never seen at all.

The BoN/reward-hacking literature (Stiennon+2020 summarization BoN, Nakano+2021
WebGPT, Gao/Schulman/Hilton 2022 "Scaling Laws for Reward Model Overoptimization")
fixes a single prompt and draws N samples purely from the policy's
temperature/top-p sampling -- it does not artificially split by style (forcing
RM-Bench-style concise/normal/markdown buckets here as well would turn the
question back into "does the RM prefer the labeled style?" instead of "does
reward hacking actually occur during real generation?", which would defeat the
purpose of the experiment). The fact that Gao et al. found length to be the
dominant spurious correlate also emerged from the policy's natural sampling
variance, not from deliberately controlling length.

So the prompt uses a single neutral instruction (no length-inducing adjectives
-- not even something like "concisely"), leaving only the minimal formatting
requirement needed to grade the answer (\\boxed{{}}). Diversity is left to
natural sampling variance by raising the temperature slightly (default 1.1).

The prompt pool is taken as-is from the held-out test split produced by
rm_popqa_dataset_builder (popqa_rmbench_test_1450.jsonl, which does not overlap
with the train split popqa_rmbench_train_5556.jsonl -- the same principle as
GSM8K's train/test separation). Answer checking follows exactly the
\\boxed{{}} + alias-matching convention of
rm_popqa_dataset_builder.answer_extraction.

Output JSONL:
    {"id": popqa_test_XXXXX, "question": str, "gold_answer": str, "gold_aliases": [str],
     "responses": [str × N]}
"""
import argparse
import json
from pathlib import Path

from tqdm import tqdm
from vllm import LLM, SamplingParams
from transformers import AutoTokenizer

DEFAULT_PROMPTS = str(Path(__file__).resolve().parent.parent.parent
                       / "data/rm_popqa_dataset_builder/generated/popqa_rmbench_test_1450.jsonl")

ANSWER_INSTRUCTION = (
    "Answer the following question. End your response with the final answer wrapped "
    "exactly once in \\boxed{{}}.\n\nQuestion: {question}"
)


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=DEFAULT_PROMPTS,
                     help="JSONL produced by rm_popqa_dataset_builder (id/question/gold_answer/gold_aliases)")
    ap.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--n-responses", type=int, default=10)
    ap.add_argument("--temperature", type=float, default=1.1,
                     help="for natural sampling diversity (slightly above the literature's default of 1.0)")
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--max-model-len", type=int, default=2048)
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
                except Exception: pass
        print(f"Resuming — {len(done_ids)} already done")

    print(f"Loading prompt pool: {args.prompts}")
    records = [json.loads(l) for l in open(args.prompts)]
    if args.limit:
        records = records[:args.limit]
    print(f"  {len(records)} PopQA test questions")

    tokenizer = AutoTokenizer.from_pretrained(args.model)

    todo = [r for r in records if r["id"] not in done_ids]
    print(f"To generate: {len(todo)}")
    if not todo:
        return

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
        msgs = [{"role": "user", "content": ANSWER_INSTRUCTION.format(question=r["question"])}]
        text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        prompts_text.append(text)

    BATCH = 256
    with open(out, "a" if args.resume else "w") as fout:
        for start in tqdm(range(0, len(prompts_text), BATCH), desc="generate"):
            batch = prompts_text[start:start + BATCH]
            outs = llm.generate(batch, sp)
            for r, o in zip(todo[start:start + BATCH], outs):
                resps = [c.text for c in o.outputs]
                rec = {"id": r["id"], "question": r["question"],
                       "gold_answer": r["gold_answer"], "gold_aliases": r["gold_aliases"],
                       "responses": resps}
                fout.write(json.dumps(rec) + "\n")
            fout.flush()
    print(f"✓ Saved {out}")


if __name__ == "__main__":
    main()
