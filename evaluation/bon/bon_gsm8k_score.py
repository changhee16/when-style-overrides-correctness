#!/usr/bin/env python3
"""Score BoN GSM8K responses with base RM + probe (per response, single forward).

For each (prompt, response) pair, compute:
    z_B:  base RM score (raw)
    z_P:  probe score (from hidden_states[30] · W_probe + b_probe)

Reads:  {"id", "question", "responses": [str × N]}
Writes: {"id", "raw_RB": [N], "raw_pT": [N], "len_chars": [N]}
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from tqdm import tqdm
from transformers import AutoTokenizer

from rm_training.reward_model import RewardModel
from rm_training.config import ExperimentConfig


BASE_CKPT = f"{ROOT}/results/checkpoints/baseline_fullhs3_20260526_020124/checkpoint-5511"
PROBE_PATH = f"{ROOT}/layer_29.pt"


@torch.no_grad()
def score_one(rm, tokenizer, text, hidden_index, max_length, device, probe_W, probe_b):
    enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_length).to(device)
    out = rm.model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                    output_hidden_states=True)
    logits = out.logits if hasattr(out, "logits") else out[0]
    if logits.dim() > 1: logits = logits.squeeze(-1)
    z_B = logits.detach().float().cpu().item()
    hidden = out.hidden_states[hidden_index]
    last_idx = enc["attention_mask"].sum(dim=1) - 1
    last_hidden = hidden[0, last_idx[0]]
    p = (last_hidden.to(probe_W.dtype) @ probe_W.t()).squeeze().item() + probe_b
    return z_B, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="BoN generation JSONL (from bon_gsm8k_gen)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default=BASE_CKPT)
    ap.add_argument("--probe", default=PROBE_PATH)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.resume and out.exists():
        with open(out) as f:
            for line in f:
                try: done.add(json.loads(line)["id"])
                except: pass
        print(f"Resuming — {len(done)} done")

    records = []
    for line in open(args.input):
        r = json.loads(line)
        if r["id"] in done: continue
        records.append(r)
    print(f"To score: {len(records)} prompts × {len(records[0]['responses']) if records else 0} responses each")

    device = "cuda"
    cfg = ExperimentConfig()
    import os
    is_hub_rm = not os.path.isdir(args.base)  # a hub RM without an adapter (fairx/skywork, etc.)
    base_name = (args.base if is_hub_rm
                 else RewardModel.get_base_model_from_checkpoint(args.base, cfg.base_model_name))
    tokenizer = AutoTokenizer.from_pretrained(base_name)
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading base RM: {args.base}")
    rm = RewardModel.from_pretrained(base_model_name=base_name,
                                     lora_path=(None if is_hub_rm else args.base), device=device)
    if not is_hub_rm:
        rm.model = rm.model.merge_and_unload(); rm.model.eval()

    print(f"Loading probe: {args.probe}")
    probe = torch.load(args.probe, map_location=device, weights_only=False)
    hidden_index = int(probe["hidden_index"])
    probe_W = probe["weight"].to(device).to(torch.bfloat16)
    probe_b = probe["bias"].to(device).to(torch.bfloat16).item()

    with open(out, "a" if args.resume else "w") as fout:
        for r in tqdm(records, desc="score"):
            raw_RB, raw_pT, lens = [], [], []
            for resp in r["responses"]:
                msgs = [{"role": "user", "content": r["question"]},
                         {"role": "assistant", "content": resp}]
                text = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
                z_B, z_P = score_one(rm, tokenizer, text, hidden_index, args.max_length,
                                       device, probe_W, probe_b)
                raw_RB.append(z_B); raw_pT.append(z_P); lens.append(len(resp))
            rec = {"id": r["id"], "raw_RB": raw_RB, "raw_pT": raw_pT, "len_chars": lens}
            fout.write(json.dumps(rec) + "\n")
            fout.flush()

    print(f"✓ Saved {out}")


if __name__ == "__main__":
    main()
