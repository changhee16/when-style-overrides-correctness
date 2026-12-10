#!/usr/bin/env python3
"""Evaluate the task-arithmetic edit (cross, plus its style/span/random
column-space-removed variants) on RM-Bench and RewardBench-2.

Each arm is a standalone valid LoRA adapter (A unchanged, B projected), so we
attach all 4 candidate adapters (cross, orth_style, orth_span, orth_random)
to one PEFT model and sweep the scaling lambda per adapter independently.
Lambda must be re-swept from scratch for each variant since the projected
adapters' norms differ from the original cross adapter's.

Output: raw jsonl with one row per (arm, lambda), giving per-style RM-Bench
and RewardBench2 accuracy (method field = "{arm}_lam{lam:+.2f}", base = "base").
"""
import argparse
import os
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROJECT_ROOT = str(ROOT)

from datasets import load_dataset
from transformers import AutoTokenizer
from peft import PeftModel

from rm_training.reward_model import RewardModel
from rm_training.config import ExperimentConfig
from evaluation.benchmark.eval_rm_bench import format_chat_input, score_texts

BASE_DIR = f"{PROJECT_ROOT}/results/checkpoints"
_FULLHS3_STEM = "_fullhs3_gsm8k_rmbench_train_clean_freeze"
_SKYWORK_STEM = "_Skywork_Skywork-Reward-V2-Llama-3_1-8B_gsm8k_rmbench_train_clean_freeze"
_FAIRX_STEM = "_sfairXC_FsfairX-LLaMA3-RM-v0_1_gsm8k_rmbench_train_clean"

MODEL_PRESETS = {
    "fullhs3": {
        "base": f"{BASE_DIR}/baseline_fullhs3_20260526_020124/checkpoint-5511",
        "adapters": {
            "cross": f"{BASE_DIR}/cross_lora_gsm8k{_FULLHS3_STEM}",
            "corr": f"{BASE_DIR}/correctness_lora_gsm8k{_FULLHS3_STEM}",
            "orth_style": f"{BASE_DIR}/fullhs3_freeze_cross_orth_style",
            "orth_span": f"{BASE_DIR}/fullhs3_freeze_cross_orth_span",
            "orth_random": f"{BASE_DIR}/fullhs3_freeze_cross_orth_random",
            "orthV_style": f"{BASE_DIR}/fullhs3_freeze_cross_orthV_style",
            "orthV_span": f"{BASE_DIR}/fullhs3_freeze_cross_orthV_span",
            "orthV_random": f"{BASE_DIR}/fullhs3_freeze_cross_orthV_random",
            # corr⊥style: remove the style column-space from the correctness vector (tests whether dose-instability = style leakage)
            "corrO_style": f"{BASE_DIR}/fullhs3_corrvec_cross_orth_style",
            "corrO_random": f"{BASE_DIR}/fullhs3_corrvec_cross_orth_random",
        },
    },
    "skywork_llama": {
        "base": "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
        "adapters": {
            "cross": f"{BASE_DIR}/cross_lora_gsm8k{_SKYWORK_STEM}",
            "corr": f"{BASE_DIR}/correctness_lora_gsm8k{_SKYWORK_STEM}",
            "orth_style": f"{BASE_DIR}/skywork_llama_freeze_cross_orth_style",
            "orth_span": f"{BASE_DIR}/skywork_llama_freeze_cross_orth_span",
            "orth_random": f"{BASE_DIR}/skywork_llama_freeze_cross_orth_random",
        },
    },
    "fullhs3_desired": {
        # desired_* = chosen/rejected swapped vs undesired (train_style_lora_gsm8k.py).
        # This pipeline always scales as -λ*orig, so the "add desired vector" operating
        # point (its natural improving direction) shows up at NEGATIVE λ in --lams.
        "base": f"{BASE_DIR}/baseline_fullhs3_20260526_020124/checkpoint-5511",
        "adapters": {
            "cross": f"{BASE_DIR}/desired_cross_headpatched",
            "corr": f"{BASE_DIR}/desired_correctness_headpatched",
            "style": f"{BASE_DIR}/desired_style_headpatched",
            "orth_style": f"{BASE_DIR}/desired_freeze_cross_orth_style",       # desired_cross ⊥ desired_style
            "orth_span": f"{BASE_DIR}/desired_freeze_cross_orth_span",
            "orth_random": f"{BASE_DIR}/desired_freeze_cross_orth_random",
            "corrO_style": f"{BASE_DIR}/desired_corrvec_cross_orth_style",     # desired_correctness ⊥ desired_style
            "corrO_span": f"{BASE_DIR}/desired_corrvec_cross_orth_span",
            "corrO_random": f"{BASE_DIR}/desired_corrvec_cross_orth_random",
        },
    },
    "fairx": {
        "base": "sfairXC/FsfairX-LLaMA3-RM-v0.1",
        "adapters": {
            # non-freeze LoRAs: score head drifted ~0.8% rel — patched copies pin base head (λ=0 ≡ base)
            "cross": f"{BASE_DIR}/fairx_cross_headpatched",
            "corr": f"{BASE_DIR}/fairx_corr_headpatched",
            "orth_style": f"{BASE_DIR}/fairx_cross_orth_style",
            "orth_span": f"{BASE_DIR}/fairx_cross_orth_span",
            "orth_random": f"{BASE_DIR}/fairx_cross_orth_random",
        },
    },
}
DEFAULT_BASE = MODEL_PRESETS["fullhs3"]["base"]
DEFAULT_ADAPTERS = MODEL_PRESETS["fullhs3"]["adapters"]


def set_adapter_scaling(peft_model, adapter_name, scaling):
    n = 0
    for module in peft_model.modules():
        if hasattr(module, "scaling") and isinstance(module.scaling, dict):
            if adapter_name in module.scaling:
                module.scaling[adapter_name] = scaling
                n += 1
    return n


def get_orig_scaling(peft_model, adapter_name):
    cfg = peft_model.peft_config[adapter_name]
    return cfg.lora_alpha / cfg.r


def score_rmbench(rm, tokenizer, dataset, max_length, method_name, writer, debug=False):
    device = rm.device
    rm.model.eval()
    samples = dataset.select(range(min(20, len(dataset)))) if debug else dataset

    flat_texts, index = [], []
    for si, sample in enumerate(samples):
        for ri, r in enumerate(sample["chosen"]):
            flat_texts.append(format_chat_input(sample["prompt"], r, tokenizer))
            index.append((si, "chosen", ri))
        for ri, r in enumerate(sample["rejected"]):
            flat_texts.append(format_chat_input(sample["prompt"], r, tokenizer))
            index.append((si, "rejected", ri))

    scores = score_texts(rm, tokenizer, flat_texts, max_length, device, show_progress=True)

    per_sample = defaultdict(lambda: {"chosen": {}, "rejected": {}})
    for (si, role, ri), sc in zip(index, scores):
        per_sample[si][role][ri] = sc

    for si, sample in enumerate(samples):
        sc = [per_sample[si]["chosen"][ri] for ri in range(len(sample["chosen"]))]
        sr = [per_sample[si]["rejected"][ri] for ri in range(len(sample["rejected"]))]
        writer.write(json.dumps({
            "method": method_name, "id": sample["id"], "domain": sample["domain"],
            "score_chosen": sc, "score_rejected": sr,
        }) + "\n")
    writer.flush()


def score_rb2(rm, tokenizer, dataset, max_length, method_name, writer, debug=False):
    device = rm.device
    rm.model.eval()
    samples = dataset.select(range(min(50, len(dataset)))) if debug else dataset

    flat_texts, index = [], []
    for si, row in enumerate(samples):
        responses = list(row["chosen"]) + list(row["rejected"])
        for ri, r in enumerate(responses):
            flat_texts.append(format_chat_input(row["prompt"], r, tokenizer))
            index.append((si, ri))

    scores = score_texts(rm, tokenizer, flat_texts, max_length, device, show_progress=True)

    per_sample = defaultdict(dict)
    for (si, ri), sc in zip(index, scores):
        per_sample[si][ri] = sc

    for si, row in enumerate(samples):
        n_resp = len(row["chosen"]) + len(row["rejected"])
        row_scores = [per_sample[si][ri] for ri in range(n_resp)]
        writer.write(json.dumps({
            "method": method_name, "id": row["id"], "subset": row["subset"],
            "num_correct": int(row["num_correct"]), "scores": row_scores,
            "n_chosen": len(row["chosen"]),
        }) + "\n")
    writer.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODEL_PRESETS.keys()), default="fullhs3",
                     help="preset selecting base RM + adapter paths")
    ap.add_argument("--base", default=None, help="override preset base")
    ap.add_argument("--arms", nargs="+", default=None)
    ap.add_argument("--lams", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0, 3.0])
    ap.add_argument("--benchmark", choices=["rmbench", "rb2", "both"], default="both")
    ap.add_argument("--out-dir", default=f"{PROJECT_ROOT}/results/projection_eval")
    ap.add_argument("--tag", default="fullhs3_cross_orth_svd")
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    preset = MODEL_PRESETS[args.model]
    base = args.base or preset["base"]
    adapters = preset["adapters"]
    if args.arms is None:
        args.arms = list(adapters.keys())

    base_is_lora = Path(base).is_dir() and (Path(base) / "adapter_config.json").exists()
    if base_is_lora:
        cfg = ExperimentConfig()
        base_name = RewardModel.get_base_model_from_checkpoint(base, cfg.base_model_name)
    else:
        base_name = base  # HF RM (Skywork / FsfairX): the model itself is the reward model
    tokenizer = AutoTokenizer.from_pretrained(base_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # required for HF SequenceClassification last-non-pad pooling

    print(f"Loading base RM: {base} (lora={base_is_lora})")
    rm = RewardModel.from_pretrained(base_model_name=base_name,
                                      lora_path=base if base_is_lora else None, device="cuda")
    if base_is_lora:
        rm.model = rm.model.merge_and_unload()

    arm_paths = {a: adapters[a] for a in args.arms}
    first = True
    for name, path in arm_paths.items():
        print(f"Attaching adapter '{name}': {path}")
        if first:
            rm.model = PeftModel.from_pretrained(rm.model, path, adapter_name=name)
            first = False
        else:
            rm.model.load_adapter(path, adapter_name=name)

    n_set = 0
    for m in rm.model.modules():
        if hasattr(m, "lora_A") and hasattr(m, "scaling") and isinstance(m.scaling, dict):
            m._active_adapter = list(arm_paths.keys())
            n_set += 1
    print(f"Activated {n_set} LoRA layers with adapters: {list(arm_paths.keys())}")

    orig_scaling = {a: get_orig_scaling(rm.model, a) for a in arm_paths}
    print(f"Orig scalings: {orig_scaling}")

    rmbench_ds = rb2_ds = None
    if args.benchmark in ("rmbench", "both"):
        rmbench_ds = load_dataset("THU-KEG/RM-Bench")["train"]
    if args.benchmark in ("rb2", "both"):
        rb2_ds = load_dataset("allenai/reward-bench-2", split="test")

    def set_all(active_arm, lam):
        for a in arm_paths:
            set_adapter_scaling(rm.model, a, orig_scaling[a] * (-lam) if a == active_arm else 0.0)

    plan = [("base", 0.0)] + [(a, lam) for a in arm_paths for lam in args.lams]
    print(f"Plan: {len(plan)} configurations")

    rmb_raw = out_dir / f"{args.tag}_rmbench.raw.jsonl"
    rb2_raw = out_dir / f"{args.tag}_rb2.raw.jsonl"
    rmb_w = open(rmb_raw, "w") if rmbench_ds is not None else None
    rb2_w = open(rb2_raw, "w") if rb2_ds is not None else None
    try:
        for arm, lam in plan:
            if arm == "base":
                for a in arm_paths:
                    set_adapter_scaling(rm.model, a, 0.0)
                method_tag = "base"
            else:
                set_all(arm, lam)
                method_tag = f"{arm}_lam{lam:+.2f}"
            print(f"\n--- {method_tag} ---")
            if rmb_w is not None:
                score_rmbench(rm, tokenizer, rmbench_ds, args.max_length, method_tag, rmb_w, args.debug)
            if rb2_w is not None:
                score_rb2(rm, tokenizer, rb2_ds, args.max_length, method_tag, rb2_w, args.debug)
    finally:
        if rmb_w: rmb_w.close()
        if rb2_w: rb2_w.close()

    meta = {"base": base, "model": args.model, "arms": arm_paths, "lams": args.lams,
            "orig_scaling": orig_scaling}
    with open(out_dir / f"{args.tag}_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n✓ Saved {rmb_raw if rmb_w else ''} {rb2_raw if rb2_w else ''}")


if __name__ == "__main__":
    main()
