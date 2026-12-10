#!/usr/bin/env python3
"""Score existing BoN GSM8K generations with the SVD-projection arms
(orth_style / orth_span / orth_random from cross; corrO_style / corrO_random
from correctness) — extends bon_gsm8k_add_forget_scores.py's convention
(scaling = -λ·orig, i.e. same "subtract direction" as everywhere else in the
τ_interaction line of experiments) to the standalone projected adapters.

Unlike bon_gsm8k_add_forget_scores.py (3 raw forget-LoRAs needing per-response
un-batched multi-adapter toggling), each arm here is already a complete,
independent LoRA adapter — so scoring is a plain batched forward per (arm, λ)
config, reusing the length-sorted batching from eval_cross_orth_projection.py.

Reads a shared BoN JSONL pool and writes one score vector per requested
adapter/lambda configuration. Paths and plans are explicit CLI inputs so this
entry point is independent of the development machine.

Defaults score the fullhs3 arm/λ table below. For other models, override on the
CLI instead of copying this file or monkeypatching module globals:

    python evaluation/bon/bon_gsm8k_score_orth_variants.py \
        --base "Skywork/Skywork-Reward-V2-Llama-3.1-8B" \
        --adapter correctness=results/checkpoints/correctness_lora_..._freeze \
        --plan correctness=0.5,1.0 \
        --out results/bon_gsm8k/..._skywork_corr.jsonl
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoTokenizer

from rm_training.reward_model import RewardModel
from rm_training.config import ExperimentConfig

def set_adapter_scaling(model, adapter, scaling):
    for m in model.modules():
        if hasattr(m, "scaling") and isinstance(m.scaling, dict) and adapter in m.scaling:
            m.scaling[adapter] = scaling


def get_orig_scaling(model, adapter):
    cfg = model.peft_config[adapter]
    return cfg.lora_alpha / cfg.r


@torch.no_grad()
def batch_score(rm, tokenizer, texts, max_length, batch_size, device):
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = [None] * len(texts)
    for i in tqdm(range(0, len(order), batch_size), desc="scoring", leave=False):
        idxs = order[i:i + batch_size]
        chunk = [texts[j] for j in idxs]
        enc = tokenizer(chunk, return_tensors="pt", truncation=True,
                         max_length=max_length, padding=True).to(device)
        logits = rm.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        if logits.dim() > 1: logits = logits.squeeze(-1)
        for j, s in zip(idxs, logits.float().cpu().tolist()):
            out[j] = s
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", required=True, help="Hub model id or local RM checkpoint")
    ap.add_argument("--adapter", action="append", metavar="NAME=PATH", required=True,
                    help="adapter to attach (repeatable)")
    ap.add_argument("--plan", action="append", metavar="NAME=LAM[,LAM...]", required=True,
                    help="lambdas to score per adapter (repeatable)")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    adapters = dict(kv.split("=", 1) for kv in args.adapter)
    plan_tbl = {}
    for kv in args.plan:
        name, lams = kv.split("=", 1)
        plan_tbl[name] = [float(x) for x in lams.split(",")]
    unknown = set(plan_tbl) - set(adapters)
    if unknown:
        ap.error(f"--plan arms not in adapters: {sorted(unknown)}")
    if not plan_tbl:
        ap.error("empty plan — pass --plan NAME=LAM[,LAM...] for each --adapter")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.resume and out.exists():
        with open(out) as f:
            for line in f:
                try: done.add(json.loads(line)["id"])
                except: pass
        print(f"Resuming — {len(done)} done")

    records = []
    with open(args.gen_input) as handle:
        for line in handle:
            row = json.loads(line)
            if row["id"] not in done:
                records.append(row)
    total_responses = sum(len(row["responses"]) for row in records)
    print(f"To score: {len(records)} prompts × {total_responses} total responses")

    device = "cuda"
    cfg = ExperimentConfig()
    is_hub_rm = not os.path.isdir(args.base)  # a hub RM without an adapter (fairx/skywork, etc.)
    base_name = (args.base if is_hub_rm
                 else RewardModel.get_base_model_from_checkpoint(args.base, cfg.base_model_name))
    tokenizer = AutoTokenizer.from_pretrained(base_name)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"Loading base RM: {args.base}")
    rm = RewardModel.from_pretrained(base_model_name=base_name,
                                     lora_path=(None if is_hub_rm else args.base), device=device)
    if not is_hub_rm:
        rm.model = rm.model.merge_and_unload()

    print("Attaching adapters:", list(adapters.keys()))
    first = True
    for name, path in adapters.items():
        if first:
            rm.model = PeftModel.from_pretrained(rm.model, path, adapter_name=name)
            first = False
        else:
            rm.model.load_adapter(path, adapter_name=name)
    for m in rm.model.modules():
        if hasattr(m, "lora_A") and hasattr(m, "scaling") and isinstance(m.scaling, dict):
            if all(k in m.scaling for k in adapters):
                m._active_adapter = list(adapters.keys())
    rm.model.eval()
    orig = {a: get_orig_scaling(rm.model, a) for a in adapters}
    print(f"Orig scalings: {orig}")

    # flatten all (prompt, response) into one list per config, score, reassemble
    plan = [(arm, lam) for arm, lams in plan_tbl.items() for lam in lams]
    print(f"Plan: {len(plan)} (arm, lambda) configs × {total_responses} responses")

    all_scores = {r["id"]: {} for r in records}
    for arm, lam in plan:
        tag = f"{arm}_lam{lam:.1f}"
        for a in adapters:
            set_adapter_scaling(rm.model, a, orig[a] * (-lam) if a == arm else 0.0)
        texts, index = [], []
        for ri, r in enumerate(records):
            for si, resp in enumerate(r["responses"]):
                prompt = r.get("question", r.get("prompt"))
                if prompt is None:
                    raise KeyError("each generation row needs 'question' or 'prompt'")
                msgs = [{"role": "user", "content": prompt},
                        {"role": "assistant", "content": resp}]
                texts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
                index.append((ri, si))
        print(f"\n--- {tag} ---")
        scores = batch_score(rm, tokenizer, texts, args.max_length, args.batch_size, device)
        per_prompt = {ri: [None] * len(records[ri]["responses"])
                      for ri in range(len(records))}
        for (ri, si), s in zip(index, scores):
            per_prompt[ri][si] = s
        for ri, r in enumerate(records):
            all_scores[r["id"]][tag] = per_prompt[ri]

    with open(out, "a" if args.resume else "w") as fout:
        for r in records:
            fout.write(json.dumps({"id": r["id"], "scores": all_scores[r["id"]]}) + "\n")
    print(f"\n✓ Saved {out}")


if __name__ == "__main__":
    main()
