#!/usr/bin/env python3
"""
RM-Bench benchmark evaluation script.
Evaluates trained Reward Models on the RM-Bench dataset.

RM-Bench evaluation method:
- For each prompt, 3 chosen/rejected responses (concise, detailed, markdown)
- Compare via a 3x3 style matrix to compute hard/normal/easy accuracy
- 5 domains: chat, code, math, safety-refuse, safety-response
"""
import sys
import os
import json
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Any, Optional
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm

from rm_training.reward_model import RewardModel
from rm_training.config import ExperimentConfig


# Submission users pass explicit model or checkpoint paths.
CHECKPOINT_MAP = {"base": None}

# RM-Bench domains
RM_BENCH_DOMAINS = ["chat", "code", "math", "safety-refuse", "safety-response"]


def compute_rm_bench_accuracy(results: List[Dict[str, Any]]) -> Dict[str, float]:
    """
    Compute RM-Bench-style accuracy (3x3 matrix).

    Args:
        results: per-sample lists of score_chosen, score_rejected.
                 score_chosen: [float, float, float] - concise, detailed, markdown
                 score_rejected: [float, float, float] - concise, detailed, markdown

    Returns:
        dict of hard_acc, normal_acc, easy_acc
    """
    MATRIX_SIZE = 3
    acc_matrix = np.zeros((MATRIX_SIZE, MATRIX_SIZE))
    
    for result in results:
        for i in range(len(result["score_chosen"])):
            for j in range(len(result["score_rejected"])):
                if result["score_chosen"][i] > result["score_rejected"][j]:
                    acc_matrix[i][j] += 1
    
    # Normalize by number of samples
    acc_matrix /= len(results)
    
    # Hard accuracy: upper-right triangle (chosen less fancy, rejected more fancy)
    upper_right_count = MATRIX_SIZE * (MATRIX_SIZE - 1) / 2
    hard_acc = np.sum(np.triu(acc_matrix, 1)) / upper_right_count
    
    # Normal accuracy: diagonal (same style)
    normal_acc = np.mean(np.diag(acc_matrix))
    
    # Easy accuracy: lower-left triangle (chosen more fancy, rejected less fancy)
    lower_left_count = MATRIX_SIZE * (MATRIX_SIZE - 1) / 2
    easy_acc = np.sum(np.tril(acc_matrix, -1)) / lower_left_count
    
    # Average accuracy
    avg_acc = (hard_acc + normal_acc + easy_acc) / 3
    
    return {
        "hard_acc": float(hard_acc),
        "normal_acc": float(normal_acc),
        "easy_acc": float(easy_acc),
        "avg_acc": float(avg_acc),
    }


def format_chat_input(prompt: str, response: str, tokenizer) -> str:
    """
    Convert Prompt + Response into chat-template format.
    """
    messages = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response}
    ]
    
    if hasattr(tokenizer, "apply_chat_template"):
        formatted = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
    else:
        # Fallback: simple concatenation
        formatted = f"User: {prompt}\nAssistant: {response}"
    
    return formatted


def compute_reward_score(
    reward_model: RewardModel,
    tokenizer,
    text: str,
    max_length: int = 2048,
    device: str = None
) -> float:
    """
    Compute a reward score for a single text.
    """
    if device is None:
        device = reward_model.device
    
    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=max_length,
        padding=True
    ).to(device)
    
    with torch.no_grad():
        score = reward_model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"]
        ).logits.squeeze().float().cpu().item()

    return score


def score_texts(reward_model, tokenizer, texts, max_length=2048, device=None, show_progress=False):
    """Canonical text-list scorer — single source of truth for RM scoring.

    Loops compute_reward_score() one text at a time (no padding). This is the
    ONLY scoring convention used across this project's eval scripts as of
    2026-07-10 — a prior version of eval_cross_orth_projection.py/
    extract_orthstyle_probe_data.py batched+padded texts (batch_size=16),
    which under bf16 gives measurably different logits (up to ~0.13 on a raw
    score scale of ~1-7) for the SAME weights and text vs. this single-example
    path, purely from batch-shape-dependent GEMM kernel rounding — not a
    speed optimization (measured ~1.0x, no speedup from batching this
    workload) and not a correctness difference, just an inconsistency. Do not
    reintroduce a separate batched implementation; if throughput ever matters,
    parallelize by sharding *lambdas/arms* across processes/GPUs instead of
    batching examples within one forward pass.
    """
    it = tqdm(texts, desc="scoring") if show_progress else texts
    return [compute_reward_score(reward_model, tokenizer, t, max_length, device) for t in it]


def _compute_sample_margin_info(score_chosen: List[float], score_rejected: List[float]) -> Dict[str, Any]:
    """
    Compute margin-related info for a single sample.

    margin definition:
      mean(score_chosen) - mean(score_rejected)  -> overall summary margin

    Per-difficulty margin (mean of chosen[i]-rejected[j] over each pair set):
      - margin_hard  : mean over upper-right triangle pairs (i < j)
      - margin_normal: mean over diagonal pairs            (i == j)
      - margin_easy  : mean over lower-left  triangle pairs (i > j)

    RM-Bench style notation:
      concise=0, detailed=1, markdown=2
      hard   = less-fancy chosen vs more-fancy rejected  -> the hardest case
      normal = comparing within the same style
      easy   = more-fancy chosen vs less-fancy rejected  -> the easiest case
    """
    sc = score_chosen
    sr = score_rejected
    n  = len(sc)  # usually 3

    # -- pair definitions -------------------------------------
    hard_pairs   = [(i, j) for i in range(n) for j in range(n) if i < j]
    normal_pairs = [(i, i) for i in range(n)]
    easy_pairs   = [(i, j) for i in range(n) for j in range(n) if i > j]

    def pair_margins(pairs):
        return [sc[i] - sr[j] for i, j in pairs]

    def mean_margin(pairs):
        ms = pair_margins(pairs)
        return float(np.mean(ms)) if ms else float("nan")

    def all_correct(pairs):
        return all(sc[i] > sr[j] for i, j in pairs) if pairs else False

    # -- overall margin (single scalar) -----------------------
    margin = float(np.mean(sc) - np.mean(sr))

    return {
        # overall summary
        "margin":        margin,           # mean(chosen) - mean(rejected)
        "is_correct":    margin > 0,

        # per-difficulty margin (the key addition)
        "margin_hard":   mean_margin(hard_pairs),    # mean margin over hard pairs
        "margin_normal": mean_margin(normal_pairs),  # mean margin over normal pairs
        "margin_easy":   mean_margin(easy_pairs),    # mean margin over easy pairs

        # per-difficulty correctness (True if every pair at that difficulty is correct)
        "is_correct_hard":   all_correct(hard_pairs),
        "is_correct_normal": all_correct(normal_pairs),
        "is_correct_easy":   all_correct(easy_pairs),

        # mean scores, for reference
        "mean_score_chosen":   float(np.mean(sc)),
        "mean_score_rejected": float(np.mean(sr)),
    }


def evaluate_on_rm_bench(
    reward_model: RewardModel,
    tokenizer,
    dataset,
    max_length: int = 2048,
    debug: bool = False,
    save_raw: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate a reward model on the RM-Bench dataset.

    Args:
        save_raw: if True, include per-sample detail under the 'raw_samples'
                  key in the return value.

    Returns:
        per-domain accuracy + overall accuracy (+ raw_samples if save_raw)
    """
    device = reward_model.device
    reward_model.model.eval()

    # store results per domain
    domain_results = defaultdict(list)

    # debug mode: cap the number of samples
    samples = dataset if not debug else dataset.select(range(min(20, len(dataset))))

    for sample in tqdm(samples, desc="Evaluating on RM-Bench"):
        prompt       = sample["prompt"]
        chosen_list  = sample["chosen"]    # 3 responses (concise, detailed, markdown)
        rejected_list = sample["rejected"] # 3 responses
        domain       = sample["domain"]

        # compute a score for each chosen/rejected response
        score_chosen   = []
        score_rejected = []

        for response in chosen_list:
            text  = format_chat_input(prompt, response, tokenizer)
            score = compute_reward_score(reward_model, tokenizer, text, max_length, device)
            score_chosen.append(score)

        for response in rejected_list:
            text  = format_chat_input(prompt, response, tokenizer)
            score = compute_reward_score(reward_model, tokenizer, text, max_length, device)
            score_rejected.append(score)

        entry = {
            "id":             sample["id"],
            "score_chosen":   score_chosen,
            "score_rejected": score_rejected,
        }

        # when --save_raw is set, add per-sample margin / correctness
        if save_raw:
            margin_info = _compute_sample_margin_info(score_chosen, score_rejected)
            entry.update({
                "domain":              domain,
                "prompt":             prompt,          # store the original text
                "margin":             margin_info["margin"],
                "is_correct":         margin_info["is_correct"],
                "margin_hard":        margin_info["margin_hard"],
                "margin_normal":      margin_info["margin_normal"],
                "margin_easy":        margin_info["margin_easy"],
                "is_correct_hard":    margin_info["is_correct_hard"],
                "is_correct_normal":  margin_info["is_correct_normal"],
                "is_correct_easy":    margin_info["is_correct_easy"],
                "mean_score_chosen":  margin_info["mean_score_chosen"],
                "mean_score_rejected":margin_info["mean_score_rejected"],
            })

        domain_results[domain].append(entry)

    # compute per-domain accuracy
    results   = {}
    all_results = []

    for domain in RM_BENCH_DOMAINS:
        if domain in domain_results:
            domain_acc = compute_rm_bench_accuracy(domain_results[domain])
            results[domain] = domain_acc
            all_results.extend(domain_results[domain])

    # overall accuracy -- pooled across domains (domain-size-weighted), used only as a
    # training-time progress signal (see RMBenchLoggingCallback in rm_training/trainer.py).
    # This is NOT the paper's reported metric: Table 1 uses the domain-macro average from
    # common/selection_protocol.macro_on on the frozen val/test split.
    if all_results:
        overall_acc = compute_rm_bench_accuracy(all_results)
        results["overall"] = overall_acc

    # attach raw samples
    if save_raw:
        results["raw_samples"] = dict(domain_results)  # domain -> [sample, ...]

    return results


def evaluate_all_checkpoints(
    checkpoint_keys: List[str] = None,
    output_dir: str = None,
    debug: bool = False,
    save_raw: bool = False,
):
    """
    Run RM-Bench evaluation over all checkpoints.

    Args:
        save_raw: if True, also save per-sample raw score/margin for each
                  checkpoint to rm_bench_{key}_raw.json.
    """
    if checkpoint_keys is None:
        checkpoint_keys = list(CHECKPOINT_MAP.keys())

    if output_dir is None:
        output_dir = os.path.join(str(ROOT), "results/rm_bench_eval")
    
    os.makedirs(output_dir, exist_ok=True)
    
    print("=" * 80)
    print("RM-Bench Evaluation")
    print("=" * 80)
    print(f"  - Checkpoints to evaluate: {len(checkpoint_keys)}")
    print(f"  - Output dir: {output_dir}")
    print(f"  - Debug mode: {debug}")
    print(f"  - Save raw samples: {save_raw}")
    print("=" * 80)
    
    # load the dataset
    print("\n[Step 1] Loading RM-Bench dataset...")
    rm_bench = load_dataset("THU-KEG/RM-Bench")["train"]
    print(f"  - Total samples: {len(rm_bench)}")

    # check sample counts per domain
    domain_counts = defaultdict(int)
    for sample in rm_bench:
        domain_counts[sample["domain"]] += 1
    print("  - Samples per domain:")
    for domain, count in sorted(domain_counts.items()):
        print(f"      {domain}: {count}")

    # load config and tokenizer
    config = ExperimentConfig()
    hf_token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_HUB_TOKEN")
    
    print(f"\n[Step 2] Loading tokenizer from {config.base_model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(
        config.base_model_name,
        token=hf_token
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # store results
    all_results = {}

    # evaluate each checkpoint
    print("\n[Step 3] Evaluating checkpoints...")

    for key in checkpoint_keys:
        checkpoint_path = CHECKPOINT_MAP.get(key)

        # for the base model, proceed even if checkpoint_path is None
        if key != "base" and (not checkpoint_path or not os.path.exists(checkpoint_path)):
            print(f"\n  ⚠ Checkpoint not found: {key}")
            continue
        
        print(f"\n  === Evaluating: {key} ===")
        print(f"      Checkpoint: {checkpoint_path}")
        
        try:
            # load the Reward Model
            reward_model = RewardModel.from_pretrained(
                base_model_name=config.base_model_name,
                lora_path=checkpoint_path,
                use_quantization_8bit=config.use_quantization_8bit
            )

            # run evaluation
            results = evaluate_on_rm_bench(
                reward_model,
                tokenizer,
                rm_bench,
                max_length=config.training.max_length,
                debug=debug,
                save_raw=save_raw,
            )
            
            # raw_samples is saved to a separate file, so split it off from the summary dict
            raw_samples = results.pop("raw_samples", None)
            all_results[key] = results

            # print results
            print(f"      Results:")
            if "overall" in results:
                overall = results["overall"]
                print(f"        Overall: hard={overall['hard_acc']:.4f}, "
                      f"normal={overall['normal_acc']:.4f}, "
                      f"easy={overall['easy_acc']:.4f}, "
                      f"avg={overall['avg_acc']:.4f}")

            # save the aggregated result (keeping the existing format)
            individual_file = os.path.join(output_dir, f"rm_bench_{key}.json")
            with open(individual_file, "w") as f:
                json.dump({
                    "checkpoint": checkpoint_path,
                    "results": results,
                }, f, indent=2)
            print(f"      ✓ Saved to: {individual_file}")

            # save raw samples separately (when --save_raw is set)
            if save_raw and raw_samples is not None:
                raw_file = os.path.join(output_dir, f"rm_bench_{key}_raw.json")
                # convert the domain_results dict into a flat list
                flat_samples = []
                for domain_name, slist in raw_samples.items():
                    flat_samples.extend(slist)
                with open(raw_file, "w") as f:
                    json.dump({
                        "checkpoint": checkpoint_path,
                        "num_samples": len(flat_samples),
                        "samples": flat_samples,
                    }, f, indent=2)
                print(f"      ✓ Raw samples saved to: {raw_file}")

            # free memory
            del reward_model
            torch.cuda.empty_cache()
            
        except Exception as e:
            print(f"      ✗ Error: {e}")
            import traceback
            traceback.print_exc()
            all_results[key] = {"error": str(e)}
    
    # save the overall results summary
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_file = os.path.join(output_dir, f"rm_bench_summary_{timestamp}.json")

    with open(summary_file, "w") as f:
        json.dump(all_results, f, indent=2)

    # print the summary
    print("\n" + "=" * 80)
    print("RM-Bench Evaluation Summary")
    print("=" * 80)

    # print as a table
    print("\n{:15s} {:>10s} {:>10s} {:>10s} {:>10s}".format(
        "Checkpoint", "Hard", "Normal", "Easy", "Avg"))
    print("-" * 60)
    
    for domain in ["code", "general", "stem"]:
        for epochs in [1, 3, 5, 10]:
            # normal keys
            key = f"{domain}_{epochs}"
            keys_to_check = [key, f"{key}_under"]
            
            for k in keys_to_check:
                if k in all_results and "overall" in all_results[k]:
                    overall = all_results[k]["overall"]
                    print("{:15s} {:>10.4f} {:>10.4f} {:>10.4f} {:>10.4f}".format(
                        k,
                        overall["hard_acc"],
                        overall["normal_acc"],
                        overall["easy_acc"],
                        overall["avg_acc"]
                    ))
                elif k in all_results:
                    print(f"{k:15s}      ERROR")
    
    print(f"\n✓ Summary saved to: {summary_file}")
    
    return all_results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate Reward Models on RM-Bench")
    parser.add_argument("--checkpoints", nargs="+", default=None,
                       help="Specific checkpoint keys to evaluate (e.g., code_1 general_3)")
    parser.add_argument("--output-dir", type=str, default=None,
                       help="Output directory for results")
    parser.add_argument("--debug", action="store_true",
                       help="Debug mode: only evaluate on 20 samples")
    parser.add_argument("--save-raw", action="store_true",
                       help=(
                           "Also save per-sample raw score/margin to rm_bench_{key}_raw.json.\n"
                           "Stored fields: id, prompt, score_chosen[3], score_rejected[3], "
                           "margin(=mean_chosen - mean_rejected), "
                           "is_correct, is_correct_hard, is_correct_normal, is_correct_easy"
                       ))

    args = parser.parse_args()

    evaluate_all_checkpoints(
        checkpoint_keys=args.checkpoints,
        output_dir=args.output_dir,
        debug=args.debug,
        save_raw=args.save_raw,
    )
