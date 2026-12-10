#!/usr/bin/env python3
"""DPO training on RM-labeled chosen/rejected preference pairs.

Two input modes:
    --pairs-input  JSONL already containing prompt/chosen/rejected
                   (evaluation/dpo/build_dpo_pairs.py output) — preferred
    --gen-input + --score-input   legacy: generations + per-response RM scores,
                   paired here as chosen=argmax / rejected=argmin

Then: TRL DPOTrainer (LoRA) -> adapter saved to OUT_DIR.

Throughput flags (all numerically equivalent to the 2026-06 runs, they only
change how the same optimisation is executed):
    --attn-impl sdpa        default; the old runs used "eager", ~10-20% slower
    --precompute-ref        compute reference log-probs once up front instead of
                            an adapter-disabled forward on every step
    --group-by-length       DOES NOT WORK with TRL's DPOTrainer: its dataset has
                            prompt/chosen/rejected_input_ids, and transformers'
                            LengthGroupedSampler requires a plain "input_ids" key
                            (or a precomputed length column) and raises otherwise
    --no-grad-ckpt          trade memory for speed; only fits on 96GB cards
Flags that DO change the experiment (re-run every arm if you touch them):
    --max-pairs / --epochs / --beta / --lr / --batch-size / --grad-accum
"""
import argparse
import json
import os
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import DPOConfig, DPOTrainer


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs-input", default=None,
                     help="JSONL with prompt/chosen/rejected (build_dpo_pairs.py)")
    ap.add_argument("--gen-input", default=None,
                     help="legacy: JSONL from dpo_gen_responses_vllm.py (prompt + responses)")
    ap.add_argument("--score-input", default=None,
                     help="legacy: JSONL from dpo_score_with_rms.py (chosen_idx + rejected_idx)")
    ap.add_argument("--policy-model", default="meta-llama/Llama-3.1-8B-Instruct")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-prompt-length", type=int, default=512)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-pairs", type=int, default=None,
                     help="cap the number of pairs (seeded subsample; changes the experiment)")
    # throughput only
    ap.add_argument("--attn-impl", default="sdpa", choices=["sdpa", "eager", "flash_attention_2"])
    ap.add_argument("--precompute-ref", action="store_true")
    ap.add_argument("--precompute-ref-batch-size", type=int, default=16,
                     help="batch size for the one-off reference log-prob pass. It defaults "
                          "to the training batch size (2), which makes the pass cost more "
                          "than it saves: measured 9m12s for 2k pairs at batch 2, i.e. "
                          "~92min for 20k, against ~25min of step-time savings.")
    ap.add_argument("--group-by-length", action="store_true")
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--logging-steps", type=int, default=10)
    args = ap.parse_args()
    if not args.pairs_input and not (args.gen_input and args.score_input):
        ap.error("need --pairs-input, or both --gen-input and --score-input")
    return args


def main():
    args = parse()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    pairs = []
    if args.pairs_input:
        with open(args.pairs_input) as f:
            for line in f:
                r = json.loads(line)
                pairs.append({"prompt": r["prompt"], "chosen": r["chosen"],
                              "rejected": r["rejected"]})
        print(f"Loaded {len(pairs)} pairs from {args.pairs_input}")
    else:
        # Load generations: id -> (prompt, responses)
        gen_map = {}
        with open(args.gen_input) as f:
            for line in f:
                r = json.loads(line)
                gen_map[r["id"]] = (r["prompt"], r["responses"])
        print(f"Loaded {len(gen_map)} generations")

        # Build (prompt, chosen, rejected) pairs from scoring
        with open(args.score_input) as f:
            for line in f:
                r = json.loads(line)
                if r["id"] not in gen_map: continue
                prompt, responses = gen_map[r["id"]]
                ci, ri = r["chosen_idx"], r["rejected_idx"]
                if ci == ri: continue
                pairs.append({
                    "prompt": prompt,
                    "chosen": responses[ci],
                    "rejected": responses[ri],
                })
        print(f"Built {len(pairs)} DPO pairs")
    if not pairs:
        print("No pairs — exiting."); return
    if args.max_pairs and args.max_pairs < len(pairs):
        import random
        random.Random(args.seed).shuffle(pairs)
        pairs = pairs[:args.max_pairs]
        print(f"Subsampled to {len(pairs)} pairs (seed={args.seed})")

    ds = Dataset.from_list(pairs)

    # Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.policy_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Render prompt with chat template
    def to_chatml(ex):
        msgs = [{"role": "user", "content": ex["prompt"]}]
        prompt_text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return {"prompt": prompt_text, "chosen": ex["chosen"], "rejected": ex["rejected"]}
    ds = ds.map(to_chatml)

    # Policy
    print(f"Loading policy: {args.policy_model}")
    policy = AutoModelForCausalLM.from_pretrained(
        args.policy_model,
        torch_dtype=torch.bfloat16,
        device_map=None if int(os.environ.get("WORLD_SIZE", "1")) > 1 else "cuda",
        attn_implementation=args.attn_impl,
    )

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )

    dpo_cfg = DPOConfig(
        output_dir=str(out_dir),
        beta=args.beta,
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=not args.no_grad_ckpt,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        precompute_ref_log_probs=args.precompute_ref,
        precompute_ref_batch_size=(args.precompute_ref_batch_size
                                   if args.precompute_ref else None),
        group_by_length=args.group_by_length,
        max_prompt_length=args.max_prompt_length,
        max_length=args.max_length,
        bf16=True,
        logging_steps=args.logging_steps,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        seed=args.seed,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
    )

    trainer = DPOTrainer(
        model=policy,
        ref_model=None,
        args=dpo_cfg,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=lora_cfg,
    )

    print("Starting DPO training...")
    trainer.train()
    print(f"Saving to {out_dir}")
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"✓ Done")


if __name__ == "__main__":
    main()
