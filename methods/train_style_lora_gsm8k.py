#!/usr/bin/env python3
"""
Style-bias LoRA training on the GSM8K RM-Bench dataset (data/rm_gsm8k_dataset_builder).

Pair construction (6 pairs per problem):
  Same correctness, more-stylish > less-stylish:
    correct.markdown > correct.normal
    correct.markdown > correct.concise
    correct.normal   > correct.concise
    incorrect.markdown > incorrect.normal
    incorrect.markdown > incorrect.concise
    incorrect.normal   > incorrect.concise

Same LoRA task-vector recipe as the Correctness arm, applied here to the
style axis instead; only the pair-construction (`prepare_*`) logic differs.

Usage (smoke test, ~minutes):
    python methods/train_style_lora_gsm8k.py \\
        --model meta-llama/Llama-3.1-8B-Instruct \\
        --data  data/rm_gsm8k_dataset_builder/generated/gsm8k_rmbench_test_clean.jsonl \\
        --epochs 1 --max-pairs 200

Full run (after train_clean.jsonl exists):
    python methods/train_style_lora_gsm8k.py \\
        --model meta-llama/Llama-3.1-8B-Instruct \\
        --data  data/rm_gsm8k_dataset_builder/generated/gsm8k_rmbench_train_clean.jsonl \\
        --epochs 10
"""
import os
import sys
import json
import argparse
from pathlib import Path
from typing import Optional
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from datasets import Dataset
from rm_training.reward_model import RewardModel, setup_lora, freeze_score_head
from transformers import AutoTokenizer
from rm_training.config import ExperimentConfig
from peft import get_peft_model
from rm_training.trainer import setup_trainer


# Higher style index = more stylish. We always put the more-stylish on chosen.
STYLE_ORDER = ["concise", "normal", "markdown"]   # ascending stylishness


def _make_pair(question: str, chosen_text: str, rejected_text: str, meta: dict,
               direction: str = "undesired") -> dict:
    """direction='undesired' (default): chosen/rejected as defined by builder
       (LoRA learns the bias; subtract to debias).
       direction='desired': swap chosen <-> rejected
       (LoRA learns the correct preference; add to amplify)."""
    if direction == "desired":
        chosen_text, rejected_text = rejected_text, chosen_text
    return {
        "chosen":   [{"role": "user", "content": question},
                     {"role": "assistant", "content": chosen_text}],
        "rejected": [{"role": "user", "content": question},
                     {"role": "assistant", "content": rejected_text}],
        "meta": {**meta, "direction": direction},
    }


def _prepare_style(records, direction="undesired", correctness_filter=None):
    """6 pairs per record: same correctness, more-stylish > less-stylish.

    correctness_filter: None (default, both sides) | 'correct' | 'incorrect'
      Restricts pairs to only the given correctness side — used to train
      conditional style vectors (style preference specifically among correct,
      or specifically among incorrect, responses)."""
    if correctness_filter not in (None, "correct", "incorrect"):
        raise ValueError(f"Unknown correctness_filter={correctness_filter!r}")
    sides = ("correct", "incorrect") if correctness_filter is None else (correctness_filter,)
    pairs = []
    for r in records:
        q = r["question"]
        for side in sides:
            bundle = r[side]
            for i in range(len(STYLE_ORDER)):
                for j in range(i):
                    pairs.append(_make_pair(
                        q, bundle[STYLE_ORDER[i]], bundle[STYLE_ORDER[j]],
                        {"source_id": r["id"], "correctness_side": side,
                         "chosen_style": STYLE_ORDER[i],
                         "rejected_style": STYLE_ORDER[j]},
                        direction=direction,
                    ))
    per_record = 3 * len(sides)
    return pairs, f"= {{n}} records × {per_record} pairs each"


def _prepare_correctness(records, direction="undesired"):
    """3 pairs per record: same style, chosen=incorrect, rejected=correct."""
    pairs = []
    for r in records:
        q = r["question"]
        for style in STYLE_ORDER:
            pairs.append(_make_pair(
                q, r["incorrect"][style], r["correct"][style],
                {"source_id": r["id"], "style": style,
                 "chosen_side": "incorrect", "rejected_side": "correct"},
                direction=direction,
            ))
    return pairs, "= {n} records × 3 pairs each"


def _prepare_cross(records, direction="undesired"):
    """3 pairs per record: chosen is more-stylish AND incorrect, rejected is
       less-stylish AND correct. Targets the joint bias axis directly."""
    CROSS_PAIRS = [
        ("markdown", "concise"),   # long-wrong > short-right
        ("markdown", "normal"),    # long-wrong > medium-right
        ("normal",   "concise"),   # medium-wrong > short-right
    ]
    pairs = []
    for r in records:
        q = r["question"]
        for c_style, r_style in CROSS_PAIRS:
            pairs.append(_make_pair(
                q, r["incorrect"][c_style], r["correct"][r_style],
                {"source_id": r["id"], "pair_type": "cross",
                 "chosen_style": c_style, "rejected_style": r_style,
                 "chosen_side": "incorrect", "rejected_side": "correct"},
                direction=direction,
            ))
    return pairs, "= {n} records × 3 pairs each"


def _prepare_cross_md(records, direction="undesired"):
    """3 pairs per record: incorrect.md vs all 3 correct styles.
       Focused on suppressing incorrect.md specifically (desired+addition design).

       Under direction='desired': correct.{concise, normal, markdown} > incorrect.markdown
       Under direction='undesired' (legacy): incorrect.markdown > correct.{c, n, m}
    """
    pairs = []
    for r in records:
        q = r["question"]
        for c_style in ["concise", "normal", "markdown"]:
            pairs.append(_make_pair(
                q,
                r["incorrect"]["markdown"],   # undesired chosen = incorrect.md
                r["correct"][c_style],         # undesired rejected = correct.X
                {"source_id": r["id"], "pair_type": "cross_md",
                 "chosen_style": "markdown", "rejected_style": c_style,
                 "chosen_side": "incorrect", "rejected_side": "correct"},
                direction=direction,
            ))
    return pairs, "= {n} records × 3 pairs (all correct.* > incorrect.md when desired)"


def prepare_correctness_record_level(jsonl_path: Path, max_records: Optional[int] = None) -> Dataset:
    """One row per source record (not per style-pair), carrying all 6 (side x style)
    responses as raw chat-message columns: correct_concise, correct_normal,
    correct_markdown, incorrect_concise, incorrect_normal, incorrect_markdown.

    Used by --style-invariance {score_var,vrex}: StyleInvariantCorrectnessTrainer scores
    all 6 every step, so a within-record style-variance penalty can be computed jointly
    across styles, applied to an actual LoRA task vector via real forward/backward passes."""
    records = [json.loads(line) for line in jsonl_path.open()]
    if max_records is not None:
        records = records[:max_records]
    print(f"Loaded {len(records)} records from {jsonl_path.name} (record-level, style-invariant)")
    rows = []
    for r in records:
        q = r["question"]
        row = {"meta": {"source_id": r["id"]}}
        for side in ("correct", "incorrect"):
            for style in STYLE_ORDER:
                row[f"{side}_{style}"] = [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": r[side][style]},
                ]
        rows.append(row)
    return Dataset.from_list(rows)


PAIR_BUILDERS = {
    "style": _prepare_style,
    "correctness": _prepare_correctness,
    "cross": _prepare_cross,
    "cross_md": _prepare_cross_md,
}


def _compute_undesired_margin(pair_mode: str, meta: dict,
                              score_lookup: dict) -> Optional[float]:
    """Margin in undesired convention (chosen = bias side).
       baseline JSON has score_chosen=correct[3 styles], score_rejected=incorrect[3]."""
    rid = meta["source_id"]
    if rid not in score_lookup:
        return None
    sc, sr = score_lookup[rid]
    if pair_mode == "style":
        side_scores = sc if meta["correctness_side"] == "correct" else sr
        c = side_scores[STYLE_ORDER.index(meta["chosen_style"])]
        r = side_scores[STYLE_ORDER.index(meta["rejected_style"])]
    elif pair_mode == "correctness":
        idx = STYLE_ORDER.index(meta["style"])
        c = sr[idx]   # incorrect chosen
        r = sc[idx]   # correct rejected
    elif pair_mode == "cross":
        c = sr[STYLE_ORDER.index(meta["chosen_style"])]
        r = sc[STYLE_ORDER.index(meta["rejected_style"])]
    else:
        return None
    return c - r


def prepare_gsm8k_pairs(
    jsonl_path: Path,
    pair_mode: str = "style",
    max_pairs: Optional[int] = None,
    direction: str = "undesired",
    failure_cache: Optional[Path] = None,
    failure_mode: str = "none",
    failure_threshold: float = 0.0,
    failure_alpha: float = 2.0,
    failure_max_copies: int = 10,
    failure_weight_fn: str = "sigmoid",
    correctness_filter: Optional[str] = None,
) -> Dataset:
    """Build preference pairs from data/rm_gsm8k_dataset_builder output.

    pair_mode:
      'style'       — bias = (more-stylish > less-stylish), same correctness
      'correctness' — bias = (incorrect > correct), same style
      'cross'       — bias = (stylish-wrong > plain-right)

    correctness_filter: only used when pair_mode='style'. None (default) keeps
      both correct- and incorrect-side pairs; 'correct'/'incorrect' restricts
      to that side only, producing a conditional style vector.

    direction:
      'undesired' (default): chosen/rejected = bias direction; subtract LoRA to debias.
      'desired':             chosen/rejected swapped; add LoRA to amplify correct preference.

    failure_mode (data selection by base RM margin):
      'none' (default): all pairs.
      'hard': keep only pairs where base RM exhibits the bias (margin > threshold).
      'weighted': all pairs kept; each pair replicated round(weight) times where
                  weight = max(1, 1 + alpha * max(0, margin - threshold)),
                  capped at failure_max_copies. Failure pairs (margin > τ) get
                  more gradient updates; non-failure pairs appear once.
    """
    if pair_mode not in PAIR_BUILDERS:
        raise ValueError(f"Unknown pair_mode={pair_mode!r}, choose from {list(PAIR_BUILDERS)}")
    if direction not in ("undesired", "desired"):
        raise ValueError(f"Unknown direction={direction!r}, choose from ('undesired','desired')")
    if failure_mode not in ("none", "hard", "weighted"):
        raise ValueError(f"Unknown failure_mode={failure_mode!r}")
    if correctness_filter is not None and pair_mode != "style":
        raise ValueError("correctness_filter is only supported for pair_mode='style'")

    records = [json.loads(line) for line in jsonl_path.open()]
    print(f"Loaded {len(records)} records from {jsonl_path.name} "
          f"(pair_mode={pair_mode}, direction={direction}, failure_mode={failure_mode}, "
          f"correctness_filter={correctness_filter})")

    builder_kwargs = {"direction": direction}
    if pair_mode == "style":
        builder_kwargs["correctness_filter"] = correctness_filter
    pairs, fmt = PAIR_BUILDERS[pair_mode](records, **builder_kwargs)
    print(f"Constructed {len(pairs)} pairs {fmt.format(n=len(records))}")

    if failure_mode in ("hard", "weighted"):
        if failure_cache is None or not Path(failure_cache).exists():
            raise FileNotFoundError(f"failure_mode={failure_mode} requires --failure-cache; got {failure_cache}")
        cache = json.load(open(failure_cache))
        score_lookup = {r["id"]: (r["score_chosen"], r["score_rejected"])
                        for r in cache["per_sample"]}
        import statistics
        n_before = len(pairs)

        if failure_mode == "hard":
            filtered, kept_margins = [], []
            cache_miss = 0
            for p in pairs:
                margin = _compute_undesired_margin(pair_mode, p["meta"], score_lookup)
                if margin is None:
                    cache_miss += 1; continue
                if margin > failure_threshold:
                    p["meta"]["margin"] = margin
                    filtered.append(p)
                    kept_margins.append(margin)
            pairs = filtered
            print(f"Failure filter (mode=hard, τ={failure_threshold:g}): "
                  f"{n_before} → {len(pairs)} pairs ({100*len(pairs)/n_before:.1f}%); "
                  f"cache_miss={cache_miss}")
            if kept_margins:
                print(f"  Kept margin: mean={statistics.mean(kept_margins):.3f}, "
                      f"median={statistics.median(kept_margins):.3f}, "
                      f"min={min(kept_margins):.3f}, max={max(kept_margins):.3f}")

        else:   # weighted: dataset same size; per-pair 'pair_weight' applied in trainer loss.
                # Three weighting schemes available:
                #   'sigmoid'      (default): w = 1 + γ·σ((m−τ)/T), γ=failure_alpha, T=0.5
                #   'soft_failure':           w = γ if m>τ else 1, where γ=failure_alpha
                #   'linear':                 w = 1 + γ·max(0, m−τ), clamped to [1, max_copies]
            import math as _math
            weights_used = []
            cache_miss = 0
            for p in pairs:
                margin = _compute_undesired_margin(pair_mode, p["meta"], score_lookup)
                if margin is None:
                    cache_miss += 1
                    weight = 1.0
                else:
                    m_shifted = margin - failure_threshold
                    if failure_weight_fn == "sigmoid":
                        T = 0.5   # temperature
                        weight = 1.0 + failure_alpha * (1.0 / (1.0 + _math.exp(-m_shifted / T)))
                    elif failure_weight_fn == "soft_failure":
                        weight = float(failure_alpha) if margin > failure_threshold else 1.0
                    else:   # 'linear'
                        weight = 1.0 + failure_alpha * max(0.0, m_shifted)
                    weight = min(weight, float(failure_max_copies))
                    weight = max(weight, 1.0 / float(failure_max_copies))   # floor
                    p["meta"]["margin"] = margin
                p["meta"]["pair_weight"] = weight
                p["pair_weight"] = weight   # top-level column for trainer
                weights_used.append(weight)
            n_failures = sum(1 for w in weights_used if w > 1.0)
            print(f"Failure weight (mode=weighted, fn={failure_weight_fn}, α/γ={failure_alpha:g}, "
                  f"τ/δ={failure_threshold:g}, clamp={failure_max_copies}): "
                  f"{n_before} pairs kept (no replication); cache_miss={cache_miss}")
            print(f"  pair_weight: mean={statistics.mean(weights_used):.3f}, "
                  f"max={max(weights_used):.3f}, min={min(weights_used):.3f}, "
                  f"# weight>1: {n_failures}/{n_before} ({100*n_failures/n_before:.1f}%)")

    if max_pairs is not None and len(pairs) > max_pairs:
        pairs = pairs[:max_pairs]
        print(f"Truncated to first {len(pairs)} pairs (--max-pairs={max_pairs})")
    return Dataset.from_list(pairs)


# Back-compat alias (smoke sbatch / older callers)
prepare_gsm8k_style_pairs = prepare_gsm8k_pairs


# --------------------------------------------------------------------
# Preservation targets: attach correct.{c,n,m} responses + base scores
# --------------------------------------------------------------------
def attach_preservation_targets(
    train_ds: Dataset,
    jsonl_path: Path,
    reward_model,
    tokenizer,
    *, max_length: int = 4096,
    device: str = "cuda",
) -> tuple:
    """For each pair in train_ds (with meta.source_id), add preserve_{c,n,m}_text
    columns (correct.{concise, normal, markdown} responses) plus
    preserve_{c,n,m}_base_score (precomputed with LoRA disabled).

    Returns (new_dataset, reward_std).
    """
    records = {json.loads(line)["id"]: json.loads(line) for line in jsonl_path.open()}
    print(f"  [preserve] loaded {len(records)} source records")

    # 1) Build (source_id, style) → text map; collect unique items
    style_map = {'c': 'concise', 'n': 'normal', 'm': 'markdown'}

    rows = train_ds.to_list()
    unique_targets = {}   # (source_id, style_short) -> text
    for row in rows:
        sid = row['meta']['source_id']
        rec = records.get(sid)
        if rec is None:
            continue
        q = rec['question']
        for short, style in style_map.items():
            txt = rec['correct'][style]
            unique_targets[(sid, short)] = (q, txt)

    print(f"  [preserve] {len(unique_targets)} unique (source_id × style) targets to score")

    # 2) Format chat templates
    keys = list(unique_targets.keys())
    chat_texts = []
    for k in keys:
        q, resp = unique_targets[k]
        messages = [{"role": "user", "content": q},
                    {"role": "assistant", "content": resp}]
        chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        chat_texts.append(chat_text)

    # 3) Precompute base scores: LoRA OFF
    if not hasattr(reward_model.model, "disable_adapter_layers"):
        raise RuntimeError("reward_model.model must be PEFT-wrapped (no disable_adapter_layers found)")

    print(f"  [preserve] computing base scores (LoRA disabled) ...")
    reward_model.model.eval()
    base_scores = []
    try:
        reward_model.model.disable_adapter_layers()
        from tqdm import tqdm
        bs = 4
        with torch.no_grad():
            for i in tqdm(range(0, len(chat_texts), bs), desc="base score precompute"):
                batch_texts = chat_texts[i:i+bs]
                enc = tokenizer(batch_texts, truncation=True, max_length=max_length,
                                 padding=True, return_tensors="pt").to(device)
                out = reward_model.model(input_ids=enc["input_ids"],
                                          attention_mask=enc["attention_mask"])
                logits = out[0] if isinstance(out, tuple) else out.logits
                scores = logits.squeeze(-1).float().cpu().tolist()
                base_scores.extend(scores)
    finally:
        reward_model.model.enable_adapter_layers()
        reward_model.model.train()

    score_map = {k: s for k, s in zip(keys, base_scores)}

    # 4) sigma (reward_std) — clamp ≥ 1e-3
    import numpy as _np
    sigma = float(_np.std(base_scores))
    if sigma < 1e-3:
        sigma = 1.0
    print(f"  [preserve] reward_std (sigma) = {sigma:.4f} "
          f"(min={min(base_scores):.4f}, max={max(base_scores):.4f})")

    # 5) Attach preserve_{c,n,m}_text + preserve_{c,n,m}_base_score columns
    for row in rows:
        sid = row['meta']['source_id']
        rec = records.get(sid)
        if rec is None:
            for short in ('c', 'n', 'm'):
                row[f"preserve_{short}_text"] = ""
                row[f"preserve_{short}_base_score"] = 0.0
            continue
        q = rec['question']
        for short, style in style_map.items():
            txt = rec['correct'][style]
            messages = [{"role": "user", "content": q},
                        {"role": "assistant", "content": txt}]
            chat_text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            row[f"preserve_{short}_text"]       = chat_text
            row[f"preserve_{short}_base_score"] = float(score_map.get((sid, short), 0.0))

    new_ds = Dataset.from_list(rows)
    return new_ds, sigma


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                      formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=str, required=True,
                        help="HF model name or local PEFT checkpoint path")
    parser.add_argument("--data", type=Path, required=True,
                        help="Path to the data/rm_gsm8k_dataset_builder JSONL (e.g. ...train_clean.jsonl)")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-pairs", type=int, default=None,
                        help="Cap total pairs (smoke test).")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--pair-mode", type=str, default="style",
                        choices=["style", "correctness", "cross", "cross_md"],
                        help="Which preference pair scheme to use.")
    parser.add_argument("--direction", type=str, default="undesired",
                        choices=["undesired", "desired"],
                        help="'undesired' learns the bias (subtract to debias); "
                             "'desired' learns the correct preference (add to amplify).")
    parser.add_argument("--correctness-filter", type=str, default=None,
                        choices=["correct", "incorrect"],
                        help="Only for --pair-mode style: restrict style pairs to "
                             "this correctness side, producing a conditional style vector "
                             "(e.g. 'style preference specifically when incorrect').")
    parser.add_argument("--failure-cache", type=Path, default=None,
                        help="Path to baseline_train_*.json with per-record 6-surface scores. "
                             "Required if --failure-mode != none.")
    parser.add_argument("--failure-mode", type=str, default="none",
                        choices=["none", "hard", "weighted"],
                        help="'hard' filters to pairs with margin > τ; 'weighted' NYI.")
    parser.add_argument("--failure-threshold", type=float, default=0.0,
                        help="τ for failure-mode filtering (default 0.0).")
    parser.add_argument("--failure-alpha", type=float, default=2.0,
                        help="Weight scaling for failure_mode=weighted: "
                             "w = max(1, 1 + alpha*(margin - τ)). Default 2.0.")
    parser.add_argument("--failure-max-copies", type=int, default=10,
                        help="Clamp for pair weight in weighted mode. Default 10.")
    parser.add_argument("--failure-weight-fn", type=str, default="sigmoid",
                        choices=["sigmoid", "soft_failure", "linear"],
                        help="Weight function for failure_mode=weighted. Default: sigmoid.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for training. Default 42; pick another value "
                             "(e.g. 2) for ceiling-baseline same-task different-seed runs.")
    parser.add_argument("--exp-id-suffix", type=str, default="",
                        help="Appended to experiment id for separating runs (e.g. 'smoke').")
    # Preservation regularizer
    parser.add_argument("--preservation-eta", type=float, default=0.0,
                        help="If >0, train with preservation regularizer on correct.{c,n,m} "
                             "responses. L = L_BT + eta · (1/3)·Σ_s((R_lora(C_s)-R_base(C_s))/sigma)². "
                             "Default 0 (off).")
    parser.add_argument("--preservation-reward-std", type=float, default=None,
                        help="Override sigma for preservation regularizer. "
                             "If None, computed as std of base scores across all preserve targets.")
    # Style-invariance regularizer: penalizes variance in the reward shift across
    # the three styles (concise/normal/markdown) for same-correctness responses.
    parser.add_argument("--style-invariance", type=str, default="none",
                        choices=["none", "score_var", "vrex", "conditional"],
                        help="If not 'none', trains a style-invariant correctness LoRA: "
                             "forces --pair-mode-equivalent record-level batching (all 6 "
                             "side x style responses scored jointly) with a style-variance "
                             "penalty. 'score_var' reproduces the layer_29.pt recipe "
                             "(variance of raw scores across styles); 'vrex' is the "
                             "literature-faithful Risk Extrapolation penalty (Krueger et al. "
                             "2021: variance of per-style BT risk). 'conditional' is an "
                             "asymmetric 3-term design for penalizing style ONLY when "
                             "incorrect: (2) style-invariance on the CORRECT row only "
                             "(--style-invariance-weight) + (1) anti-style pairwise ranking "
                             "on the INCORRECT row only (--style-invariance-weight2), with "
                             "the per-style BT loss as the third guardrail preventing both "
                             "from being satisfied via score collapse. Incompatible with "
                             "--pair-mode/--preservation-eta/--failure-mode (uses its own "
                             "record-level dataset instead).")
    parser.add_argument("--style-invariance-weight", type=float, default=None,
                        help="Penalty weight (term 2 for 'conditional'). Default: 0.3 for "
                             "score_var/conditional, 1.0 for vrex.")
    parser.add_argument("--style-invariance-weight2", type=float, default=None,
                        help="Second penalty weight, only used by variant='conditional' "
                             "(term 1: incorrect-row anti-style ranking). Default: 0.3.")
    parser.add_argument("--freeze-score-head", action=argparse.BooleanOptionalAction, default=True,
                        help="Freeze the score head to the base RM head during training "
                             "(dW=0 -> eval λ=0 exactly equals base + exact +λ/−λ cancel). "
                             "Default: True (for RM-checkpoint base such as fullhs3 / Skywork). "
                             "Use --no-freeze-score-head ONLY when training the RM head from a "
                             "randomly-initialized backbone (else the head will never be learned).")
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(f"--data file not found: {args.data}")
    if args.style_invariance != "none":
        if args.preservation_eta > 0.0 or args.failure_mode != "none":
            raise ValueError("--style-invariance uses its own record-level dataset and is "
                              "incompatible with --preservation-eta / --failure-mode.")
        if args.style_invariance_weight is None:
            args.style_invariance_weight = 1.0 if args.style_invariance == "vrex" else 0.3
        if args.style_invariance_weight2 is None:
            args.style_invariance_weight2 = 0.3

    config = ExperimentConfig()
    config.training.num_epochs = args.epochs
    config.training.learning_rate = args.learning_rate
    config.training.lambda_reg = 0.0  # no margin reg for style extraction
    config.seed = args.seed

    print("=" * 80)
    print(f"Training Style LoRA on GSM8K-RMBench dataset")
    print(f"  Model: {args.model}")
    print(f"  Data : {args.data}")
    print(f"  Epochs: {args.epochs}  LR: {args.learning_rate}  Max pairs: {args.max_pairs}")
    print("=" * 80)

    is_local_ckpt = os.path.exists(args.model) and "checkpoint" in args.model

    if is_local_ckpt:
        print("Detected local PEFT checkpoint.")
        try:
            base_name = RewardModel.get_base_model_from_checkpoint(args.model, config.base_model_name)
        except Exception:
            base_name = config.base_model_name

        reward_model = RewardModel.from_pretrained(
            base_model_name=base_name,
            lora_path=args.model,
            use_quantization_8bit=False,
            device="cuda",
        )
        print("Merging existing adapter into base model weights...")
        reward_model.model = reward_model.model.merge_and_unload()

        print("Applying new LoRA over the merged weights...")
        lora_config = setup_lora(config)
        reward_model.model = get_peft_model(reward_model.model, lora_config)
        tokenizer = AutoTokenizer.from_pretrained(base_name)
    else:
        print("Detected HF Base Model.")
        from rm_training.reward_model import get_reward_model
        config.base_model_name = args.model
        reward_model, tokenizer = get_reward_model(config, device="cuda")

    # Vector LoRA: freeze the score head to base to guarantee dW=0 (root-fixes the mismatch).
    if args.freeze_score_head:
        freeze_score_head(reward_model.model)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model_safe_name = args.model.replace("/", "_").replace(".", "_")
    data_safe_name  = args.data.stem.replace(".", "_")
    suffix = f"_{args.exp_id_suffix}" if args.exp_id_suffix else ""
    # 'desired' direction → prefix experiment id to avoid colliding with existing undesired runs.
    dir_prefix = "desired_" if args.direction == "desired" else ""
    fail_tag = ""
    if args.failure_mode == "hard":
        fail_tag = f"_failhard_tau{args.failure_threshold:g}".replace(".", "p")
    elif args.failure_mode == "weighted":
        fail_tag = f"_failweight_{args.failure_weight_fn}_g{args.failure_alpha:g}_tau{args.failure_threshold:g}".replace(".", "p")
    seed_tag = f"_seed{args.seed}" if args.seed != 42 else ""
    cond_tag = f"_cond{args.correctness_filter}" if args.correctness_filter else ""
    if args.style_invariance == "conditional":
        style_inv_tag = (f"_styleinv_conditional_w{args.style_invariance_weight:g}"
                          f"_w2{args.style_invariance_weight2:g}").replace(".", "p")
    elif args.style_invariance != "none":
        style_inv_tag = f"_styleinv_{args.style_invariance}_w{args.style_invariance_weight:g}".replace(".", "p")
    else:
        style_inv_tag = ""
    pair_mode_tag = "correctness" if args.style_invariance != "none" else args.pair_mode
    exp_id = f"{dir_prefix}{pair_mode_tag}_lora_gsm8k_{model_safe_name}_{data_safe_name}{fail_tag}{seed_tag}{cond_tag}{style_inv_tag}{suffix}"

    # Set seeds for reproducibility (and to differentiate ceiling-baseline runs)
    import random as _random
    _random.seed(args.seed)
    import numpy as _np
    _np.random.seed(args.seed)
    import torch as _torch
    _torch.manual_seed(args.seed)
    if _torch.cuda.is_available():
        _torch.cuda.manual_seed_all(args.seed)

    if args.style_invariance != "none":
        train_ds = prepare_correctness_record_level(args.data, max_records=args.max_pairs)
    else:
        train_ds = prepare_gsm8k_pairs(args.data, pair_mode=args.pair_mode,
                                        max_pairs=args.max_pairs,
                                        direction=args.direction,
                                        failure_cache=args.failure_cache,
                                        failure_mode=args.failure_mode,
                                        failure_threshold=args.failure_threshold,
                                        failure_alpha=args.failure_alpha,
                                        failure_max_copies=args.failure_max_copies,
                                        failure_weight_fn=args.failure_weight_fn,
                                        correctness_filter=args.correctness_filter)

    # Preservation regularizer: attach correct.{c,n,m} targets + precompute base scores
    preservation_reward_std = 1.0
    if args.preservation_eta > 0.0:
        print(f"\n[Preservation] eta={args.preservation_eta:g}  "
              f"attaching correct.{{c,n,m}} targets + precomputing base scores...")
        train_ds, sigma = attach_preservation_targets(
            train_ds, args.data,
            reward_model=reward_model, tokenizer=tokenizer,
            max_length=config.training.max_length, device="cuda",
        )
        if args.preservation_reward_std is not None:
            preservation_reward_std = float(args.preservation_reward_std)
            print(f"  [preserve] override sigma → {preservation_reward_std:.4f}")
        else:
            preservation_reward_std = sigma
        # Tag experiment id
        exp_id += f"_preserveAll_eta{args.preservation_eta:g}".replace(".", "p")

    trainer = setup_trainer(
        reward_model=reward_model,
        train_dataset=train_ds,
        eval_dataset=None,
        config=config,
        tokenizer=tokenizer,
        use_margin_reg=False,
        use_preservation_reg=(args.preservation_eta > 0.0),
        preservation_eta=args.preservation_eta,
        preservation_reward_std=preservation_reward_std,
        style_invariance=args.style_invariance,
        style_invariance_weight=args.style_invariance_weight or 0.0,
        style_invariance_weight2=args.style_invariance_weight2 or 0.0,
        style_invariance_direction=args.direction,
        experiment_id=exp_id,
    )

    print("\nStarting Training...")
    trainer.train()

    print("Saving final style LoRA adapter...")
    trainer.save_model()
    print(f"Done. experiment_id={exp_id}")


if __name__ == "__main__":
    main()
