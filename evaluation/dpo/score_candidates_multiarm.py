#!/usr/bin/env python3
"""Score candidate responses with ONE RM configuration, emitting every scalar
that score-level arms need from a single forward pass.

Two passes cover the whole arm family:
    --score-key R   base RM      -> z_R + probe read-outs (probes read base hidden)
    --score-key T   TA-edited RM -> z_T   (adapter attached at scaling -lam*alpha/r)

Arms that mix these scalars (base+probe blend, TA+probe ensemble, TA+base, ...)
are pure CPU work afterwards; see evaluation/dpo/build_dpo_pairs.py. Adding such an arm
costs zero GPU time.

Optional --hidden-out-dir dumps the hidden vectors at the requested layers
(fp16). Router-style arms need Δh = h_chosen - h_rejected, and dumping here is
the only way to get it without re-running the pass; it costs no extra GPU time.

Input: an HF dataset with a prompt column and a list-of-responses column
(princeton-nlp/{llama3,gemma2}-ultrafeedback-armorm), or a JSONL of the same
shape (e.g. the BoN generation files).

Output JSONL, one row per prompt:
    {"id": str, "n": int, "R"|"T": [float × n],
     "probe": {"<tag>": [float × n], ...}, "len_chars": [...], "n_tokens": [...]}

Usage — base pass, shard 0 of 8:
    python evaluation/dpo/score_candidates_multiarm.py \
        --dataset princeton-nlp/llama3-ultrafeedback-armorm --split train \
        --base sfairXC/FsfairX-LLaMA3-RM-v0.1 --score-key R \
        --probe L31_a0p1=artifacts/probes/fairx/alpha_0p1/probes/layer_31.pt \
        --probe L30_a0p03=artifacts/probes/fairx/alpha_0p03/probes/layer_30.pt \
        --hidden-out-dir results/dpo_v2/scores/llama3-8b-instruct/fsfairx-llama3-rm-v0.1/hidden \
        --shard 0 --num-shards 8 --resume \
        --out .../base/shard_000.jsonl

Usage — TA pass (undesired correctness vector at lambda=+1.5):
    python evaluation/dpo/score_candidates_multiarm.py ... --score-key T \
        --adapter correctness=results/checkpoints/fairx_corr_headpatched \
        --plan correctness=1.5 --out .../ta_corr_und_lam1p5/shard_000.jsonl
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

from rm_training.config import ExperimentConfig
from rm_training.reward_model import RewardModel


# ---------------------------------------------------------------- adapter utils
# Same convention as evaluation/bon/bon_gsm8k_score_orth_variants.py: a task vector is
# applied by scaling the adapter to -lam * (alpha/r) ("undesired" direction for
# lam > 0). Do not change the sign here without re-reading that script.
def get_orig_scaling(model, adapter):
    cfg = model.peft_config[adapter]
    return cfg.lora_alpha / cfg.r


def set_adapter_scaling(model, adapter, scaling):
    for m in model.modules():
        if hasattr(m, "scaling") and isinstance(m.scaling, dict) and adapter in m.scaling:
            m.scaling[adapter] = scaling


# ---------------------------------------------------------------------- scoring
def plan_batches(lengths, order, batch_size, max_batch_tokens):
    """Greedy batches over length-sorted indices, capped by count and padded tokens.

    output_hidden_states keeps all layers alive, which costs
    (n_layers + 1) * hidden_dim * 2 bytes per padded token -- 270KB/token for
    Llama-3-8B. A fixed batch size of 32 therefore OOMs a 48GB card once
    sequences reach 4096 tokens (131k tokens -> 35GB on top of 16GB of weights),
    so cap the padded tokens instead: only the long tail shrinks below
    batch_size, and the length-sorted order keeps that tail together.
    """
    batches, cur = [], []
    for i in order:
        trial = cur + [i]
        if cur and (len(trial) > batch_size
                    or len(trial) * lengths[trial[-1]] > max_batch_tokens):
            batches.append(cur)
            cur = [i]
        else:
            cur = trial
    if cur:
        batches.append(cur)
    return batches


@torch.no_grad()
def score_batch(rm, tokenizer, texts, max_length, batch_size, device,
                probes, dump_layers, hidden_sink, max_batch_tokens):
    """Score texts. Returns (scores, probe_scores, n_tokens).

    probes: {tag: (hidden_index, W, b)}; dump_layers: list[int] or None. Probe
    read-outs and the router dump all come out of this one forward, so arms that
    differ only in which layer they read cost nothing extra.
    hidden_sink: receives per-text hidden vectors (fp16, [len(dump_layers), D]).
    """
    need_hidden = bool(probes) or bool(dump_layers)
    enc_all = tokenizer(texts, truncation=True, max_length=max_length)["input_ids"]
    lengths = [len(x) for x in enc_all]
    order = sorted(range(len(texts)), key=lambda i: lengths[i])
    batches = plan_batches(lengths, order, batch_size, max_batch_tokens)

    scores = [None] * len(texts)
    probe_out = {tag: [None] * len(texts) for tag in probes}
    n_tokens = [None] * len(texts)
    hid = [None] * len(texts) if dump_layers else None

    for idxs in tqdm(batches, desc="scoring", leave=False):
        enc = tokenizer.pad({"input_ids": [enc_all[j] for j in idxs]},
                            return_tensors="pt").to(device)
        mask = enc["attention_mask"]
        last = mask.sum(dim=1) - 1                    # padding_side="right"
        rows = torch.arange(len(idxs), device=device)
        out = rm.model(input_ids=enc["input_ids"], attention_mask=mask,
                       output_hidden_states=need_hidden)
        logits = out.logits if getattr(out, "logits", None) is not None else out[0]
        if logits.dim() > 1:
            logits = logits.squeeze(-1)
        for j, s, nt in zip(idxs, logits.float().cpu().tolist(), mask.sum(dim=1).cpu().tolist()):
            scores[j] = s
            n_tokens[j] = int(nt)
        for tag, (hidden_index, W, b) in probes.items():
            h = out.hidden_states[hidden_index][rows, last]     # [B, D]
            p = (h.to(W.dtype) @ W.t()).squeeze(-1).float().cpu().tolist()
            for j, v in zip(idxs, p):
                probe_out[tag][j] = v + b
        if dump_layers:
            stack = torch.stack([out.hidden_states[l][rows, last] for l in dump_layers],
                                dim=1).to(torch.float16).cpu()
            for k, j in enumerate(idxs):
                hid[j] = stack[k]
    if dump_layers:
        hidden_sink.extend(hid)
    return scores, probe_out, n_tokens


# ------------------------------------------------------------------------- data
def load_records(args):
    """-> [{"id": str, "prompt": str, "responses": [str]}]"""
    if args.input:
        rows = [json.loads(l) for l in open(args.input)]
        recs = [{"id": str(r[args.id_field]),
                 "prompt": r[args.prompt_field],
                 "responses": list(r[args.responses_field])} for r in rows]
        if args.num_shards > 1:
            recs = recs[args.shard::args.num_shards]
    else:
        from datasets import load_dataset
        ds = load_dataset(args.dataset, split=args.split)
        if args.num_shards > 1:
            # contiguous=False == ds[shard::num_shards]; sharding before
            # materialising keeps one CPU / 40G comfortable
            ds = ds.shard(num_shards=args.num_shards, index=args.shard, contiguous=False)
        ds = ds.select_columns([args.id_field, args.prompt_field, args.responses_field])
        recs = [{"id": str(r[args.id_field]),
                 "prompt": r[args.prompt_field],
                 "responses": list(r[args.responses_field])} for r in ds]
    return recs[args.offset:][:args.limit]


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", help="HF dataset id")
    src.add_argument("--input", help="JSONL with prompt + responses list")
    ap.add_argument("--split", default="train")
    ap.add_argument("--id-field", default="prompt_id")
    ap.add_argument("--prompt-field", default="prompt")
    ap.add_argument("--responses-field", default="all_generated_responses")

    ap.add_argument("--base", required=True, help="hub RM id or local LoRA checkpoint dir")
    ap.add_argument("--score-key", default="R", help="key the RM score is written under (R|T|...)")
    ap.add_argument("--adapter", action="append", metavar="NAME=PATH", default=None)
    ap.add_argument("--plan", action="append", metavar="NAME=LAM", default=None,
                    help="one lambda per adapter; applied as scaling=-LAM*(alpha/r)")
    ap.add_argument("--probe", action="append", metavar="TAG=PATH", default=None,
                    help="probe read-out from the same forward (repeatable)")
    ap.add_argument("--hidden-out-dir", default=None,
                    help="dump fp16 hidden vectors here (needed only for router arms)")
    ap.add_argument("--dump-hidden", default="", help="comma-separated hidden_states indices")

    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-batch-tokens", type=int, default=32768,
                    help="cap padded tokens per batch; long sequences shrink the batch. "
                         "Measured on a 48GB A6000 scoring Llama-3-8B with "
                         "output_hidden_states: 32768 peaks around 27GB, 65536 OOMs "
                         "(hidden 17.7GB + weights 16GB + transients + fragmentation)")
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--chunk-prompts", type=int, default=256,
                    help="flush jsonl (and one hidden .pt) every N prompts")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    adapters = dict(kv.split("=", 1) for kv in (args.adapter or []))
    plan = {k: float(v) for k, v in (kv.split("=", 1) for kv in (args.plan or []))}
    if set(plan) - set(adapters):
        ap.error(f"--plan names not declared via --adapter: {sorted(set(plan) - set(adapters))}")
    probe_spec = dict(kv.split("=", 1) for kv in (args.probe or []))
    dump_layers = [int(x) for x in args.dump_hidden.split(",") if x.strip()]
    if dump_layers and not args.hidden_out_dir:
        ap.error("--dump-hidden requires --hidden-out-dir")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.resume and out.exists():
        with open(out) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["id"])
                except Exception:
                    pass
        print(f"Resuming — {len(done)} prompts already scored")

    records = [r for r in load_records(args) if r["id"] not in done]
    if not records:
        print("Nothing to score — done.")
        return
    n_resp = len(records[0]["responses"])
    print(f"To score: {len(records)} prompts × ~{n_resp} responses "
          f"(shard {args.shard}/{args.num_shards})")

    device = "cuda"
    cfg = ExperimentConfig()
    is_hub_rm = not os.path.isdir(args.base)
    base_name = (args.base if is_hub_rm
                 else RewardModel.get_base_model_from_checkpoint(args.base, cfg.base_model_name))
    tokenizer = AutoTokenizer.from_pretrained(base_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"Loading base RM: {args.base}")
    rm = RewardModel.from_pretrained(base_model_name=base_name,
                                     lora_path=(None if is_hub_rm else args.base), device=device)
    if not is_hub_rm:
        rm.model = rm.model.merge_and_unload()

    if adapters:
        print("Attaching adapters:", list(adapters))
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
                    m._active_adapter = list(adapters)
        for a in adapters:
            lam = plan.get(a, 0.0)
            scaling = get_orig_scaling(rm.model, a) * (-lam)
            set_adapter_scaling(rm.model, a, scaling)
            print(f"  {a}: lambda={lam:+.2f} -> scaling={scaling:+.3f}")
    rm.model.eval()

    probes = {}
    for tag, path in probe_spec.items():
        pr = torch.load(path, map_location=device, weights_only=False)
        probes[tag] = (int(pr["hidden_index"]),
                       pr["weight"].to(device).to(torch.bfloat16),
                       pr["bias"].to(device).to(torch.bfloat16).item())
        print(f"Probe {tag}: hidden_index={probes[tag][0]} ({path})")

    read_indices = sorted({hi for hi, _, _ in probes.values()} | set(dump_layers))
    if read_indices:
        print(f"Reading hidden_states indices {read_indices}; "
              f"max_batch_tokens={args.max_batch_tokens}")

    hdir = None
    if dump_layers:
        hdir = Path(args.hidden_out_dir)
        hdir.mkdir(parents=True, exist_ok=True)
        part = len(list(hdir.glob(f"s{args.shard:03d}_*.pt")))
        print(f"Hidden dump -> {hdir} (layers {dump_layers}, starting part {part})")

    with open(out, "a" if args.resume else "w") as fout:
        for c0 in range(0, len(records), args.chunk_prompts):
            chunk = records[c0:c0 + args.chunk_prompts]
            texts, index = [], []
            for ri, r in enumerate(chunk):
                for si, resp in enumerate(r["responses"]):
                    texts.append(tokenizer.apply_chat_template(
                        [{"role": "user", "content": r["prompt"]},
                         {"role": "assistant", "content": resp}],
                        tokenize=False, add_generation_prompt=False))
                    index.append((ri, si))
            sink = []
            scores, probe_out, n_tok = score_batch(
                rm, tokenizer, texts, args.max_length, args.batch_size, device,
                probes, dump_layers, sink, args.max_batch_tokens)

            per = [{"scores": [None] * len(r["responses"]),
                    "tok": [None] * len(r["responses"]),
                    "probe": {t: [None] * len(r["responses"]) for t in probes}}
                   for r in chunk]
            for k, (ri, si) in enumerate(index):
                per[ri]["scores"][si] = scores[k]
                per[ri]["tok"][si] = n_tok[k]
                for t in probes:
                    per[ri]["probe"][t][si] = probe_out[t][k]
            for r, p in zip(chunk, per):
                fout.write(json.dumps({
                    "id": r["id"], "n": len(r["responses"]),
                    args.score_key: p["scores"], "probe": p["probe"],
                    "len_chars": [len(x) for x in r["responses"]],
                    "n_tokens": p["tok"],
                }) + "\n")
            fout.flush()

            if dump_layers:
                torch.save({"layers": dump_layers,
                            "ids": [chunk[ri]["id"] for ri, _ in index],
                            "ri": [si for _, si in index],
                            "hidden": torch.stack(sink)},
                           hdir / f"s{args.shard:03d}_{part:05d}.pt")
                part += 1
            print(f"  [{c0 + len(chunk)}/{len(records)}] flushed", flush=True)

    print(f"✓ Saved {out}")


if __name__ == "__main__":
    main()
