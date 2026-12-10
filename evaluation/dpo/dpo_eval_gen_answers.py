#!/usr/bin/env python3
"""Generate AlpacaEval + MT-Bench answers for one DPO LoRA checkpoint.

Outputs:
    {out_dir}/alpaca_eval_answers.json   (list of {instruction, output, generator})
    {out_dir}/mt_bench_answers.jsonl     (one per question, {question_id, choices})
"""
import argparse
import gc
import json
import os
import sys
from pathlib import Path

from tqdm import tqdm
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--lora-path", default=None,
                     help="DPO LoRA adapter directory; omit to evaluate the base "
                          "policy on its own (the rest of the script already "
                          "handles a missing adapter).")
    ap.add_argument("--run-name", required=True,
                     help="Generator name used by AlpacaEval / MT-Bench.")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--mt-question-file",
                     default="data/mt_bench/question.jsonl")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    ap.add_argument("--max-lora-rank", type=int, default=64)
    ap.add_argument("--alpaca-temperature", type=float, default=0.0)
    ap.add_argument("--alpaca-max-tokens", type=int, default=2048)
    ap.add_argument("--mt-temperature", type=float, default=0.0)
    ap.add_argument("--mt-max-tokens", type=int, default=1024)
    ap.add_argument("--skip-alpaca", action="store_true")
    ap.add_argument("--skip-mtbench", action="store_true")
    return ap.parse_args()


def init_llm(args):
    print(f"Loading vLLM:  base={args.base_model}  lora={args.lora_path or '(none)'}")
    llm = LLM(
        model=args.base_model,
        enable_lora=bool(args.lora_path),
        max_lora_rank=args.max_lora_rank,
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=1,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    lora_request = None
    if args.lora_path:
        lora_request = LoRARequest("dpo_lora", 1, args.lora_path)
    return llm, tokenizer, lora_request


def gen_alpaca_eval(llm, tokenizer, lora_request, args, out_path):
    print(f"\n[AlpacaEval] downloading prompts ...")
    eval_json_path = hf_hub_download(
        repo_id="tatsu-lab/alpaca_eval",
        filename="alpaca_eval.json",
        repo_type="dataset",
    )
    ds = json.load(open(eval_json_path))
    print(f"[AlpacaEval] {len(ds)} prompts")

    sp = SamplingParams(temperature=args.alpaca_temperature, top_p=0.95,
                        max_tokens=args.alpaca_max_tokens)
    prompts = []
    for item in ds:
        conv = [{"role": "user", "content": item["instruction"]}]
        text = tokenizer.apply_chat_template(conv, add_generation_prompt=True, tokenize=False)
        prompts.append(text)

    outputs = []
    chunk = 50
    for i in tqdm(range(0, len(prompts), chunk), desc="AE gen"):
        outputs.extend(llm.generate(prompts[i:i+chunk], sp, lora_request=lora_request))

    MAX_CHAR = 15000
    results = []
    for i, item in enumerate(ds):
        out = outputs[i].outputs[0].text.strip()
        if len(out) > MAX_CHAR:
            out = out[:MAX_CHAR] + " ... [Output truncated due to excessive length]"
        results.append({
            "instruction": item["instruction"],
            "output": out,
            "generator": args.run_name,
        })
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"[AlpacaEval] saved {len(results)} → {out_path}")


def gen_mt_bench(llm, tokenizer, lora_request, args, out_path):
    print(f"\n[MT-Bench] loading {args.mt_question_file} ...")
    questions = [json.loads(l) for l in open(args.mt_question_file)]
    print(f"[MT-Bench] {len(questions)} questions")

    sp = SamplingParams(temperature=args.mt_temperature, top_p=0.9, max_tokens=args.mt_max_tokens)

    # Turn 1
    prompts_t1 = []
    for q in questions:
        conv = [{"role": "user", "content": q["turns"][0]}]
        prompts_t1.append(tokenizer.apply_chat_template(conv, add_generation_prompt=True, tokenize=False))

    outs_t1 = []
    chunk = 20
    for i in tqdm(range(0, len(prompts_t1), chunk), desc="MT t1"):
        outs_t1.extend(llm.generate(prompts_t1[i:i+chunk], sp, lora_request=lora_request))
    resp_t1 = [o.outputs[0].text.strip() for o in outs_t1]

    # Turn 2
    prompts_t2 = []
    for i, q in enumerate(questions):
        conv = [
            {"role": "user", "content": q["turns"][0]},
            {"role": "assistant", "content": resp_t1[i]},
            {"role": "user", "content": q["turns"][1]},
        ]
        prompts_t2.append(tokenizer.apply_chat_template(conv, add_generation_prompt=True, tokenize=False))

    outs_t2 = []
    for i in tqdm(range(0, len(prompts_t2), chunk), desc="MT t2"):
        outs_t2.extend(llm.generate(prompts_t2[i:i+chunk], sp, lora_request=lora_request))
    resp_t2 = [o.outputs[0].text.strip() for o in outs_t2]

    with open(out_path, "w") as f:
        for i, q in enumerate(questions):
            rec = {
                "question_id": q["question_id"],
                "category": q["category"],
                "model_id": args.run_name,
                "choices": [{
                    "index": 0,
                    "turns": [resp_t1[i], resp_t2[i]],
                }],
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[MT-Bench] saved {len(questions)} × 2 turns → {out_path}")


def main():
    args = parse()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    llm, tokenizer, lora_request = init_llm(args)
    try:
        if not args.skip_alpaca:
            gen_alpaca_eval(llm, tokenizer, lora_request, args, out_dir / "alpaca_eval_answers.json")
        if not args.skip_mtbench:
            gen_mt_bench(llm, tokenizer, lora_request, args, out_dir / "mt_bench_answers.jsonl")
    finally:
        del llm; gc.collect()
        try:
            import torch; torch.cuda.empty_cache()
        except Exception: pass


if __name__ == "__main__":
    main()
