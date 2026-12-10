#!/usr/bin/env python3
"""Jointly select probe alpha, layer, and blend weight on frozen RM-Bench val20.

The first run scores each unique RM-Bench response once with the base RM and
every imported GSM8K probe, then caches the resulting tensors. Selection is
CPU-only after that cache exists. The frozen split and selection rule are read
from ``selection_protocol.py``; test80 never participates in selection or
normalization.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from common.chat_format import format_chat_input  # noqa: E402
from common.selection_protocol import (  # noqa: E402
    SPLIT_PATH,
    format_pres,
    load_split,
    macro_on,
    prompt_cells,
    select as protocol_select,
)


MODEL_IDS = {
    "fullhs3": os.getenv("HELPSTEER3_MODEL"),
    "fairx": "sfairXC/FsfairX-LLaMA3-RM-v0.1",
    "skywork_llama": "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
    "skywork_qwen": "Skywork/Skywork-Reward-V2-Qwen3-8B",
}
LAMBDA_GRID = tuple(round(step * 0.05, 2) for step in range(1, 20))
ALPHA_RE = re.compile(r"^alpha_(.+)$")
LAYER_RE = re.compile(r"^layer_(\d+)\.pt$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(MODEL_IDS))
    parser.add_argument("--model-id", default=None,
                        help="Model id/local path override; required for fullhs3 "
                             "unless HELPSTEER3_MODEL is set.")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument(
        "--probe-only",
        action="store_true",
        help="Select alpha/layer with the standalone probe score (lambda=1.0).",
    )
    return parser.parse_args()


def lambda_candidates(probe_only: bool) -> tuple[float, ...]:
    """Return the fusion weights evaluated by the selected search mode."""
    return (1.0,) if probe_only else LAMBDA_GRID


def alpha_value(tag: str) -> float:
    return float(tag.replace("p", "."))


def discover_probes(model: str) -> list[dict[str, Any]]:
    root = ROOT / "artifacts" / "probes" / model
    nested = root / "style_invariant_probes"
    if nested.is_dir():
        raise ValueError(
            f"Probe directory has an extra style_invariant_probes level: {nested}. "
            f"Move alpha_* directories directly under {root}."
        )
    if not root.is_dir():
        raise FileNotFoundError(f"Probe root does not exist: {root}")

    probes = []
    for alpha_dir in root.iterdir():
        alpha_match = ALPHA_RE.match(alpha_dir.name)
        if not alpha_dir.is_dir() or alpha_match is None:
            continue
        tag = alpha_match.group(1)
        checkpoint_dir = alpha_dir / "probes"
        for path in checkpoint_dir.glob("layer_*.pt"):
            layer_match = LAYER_RE.match(path.name)
            if layer_match is None:
                continue
            payload = torch.load(path, map_location="cpu", weights_only=False)
            if "weight" not in payload or "bias" not in payload:
                raise ValueError(f"Checkpoint must contain weight and bias: {path}")
            probes.append(
                {
                    "alpha_tag": tag,
                    "alpha": alpha_value(tag),
                    "layer": int(layer_match.group(1)),
                    "path": str(path.relative_to(ROOT)),
                    "weight": payload["weight"].reshape(-1).float(),
                    "bias": payload["bias"].reshape(()).float(),
                }
            )
    probes.sort(key=lambda item: (item["alpha"], item["layer"]))
    if not probes:
        raise ValueError(f"No probe checkpoints found under {root}")

    dimensions = {int(probe["weight"].numel()) for probe in probes}
    if len(dimensions) != 1:
        raise ValueError(f"Probe hidden dimensions are inconsistent: {dimensions}")
    return probes


def build_rmbench_candidates(tokenizer) -> tuple[list[str], list[dict[str, Any]]]:
    dataset = load_dataset("THU-KEG/RM-Bench", split="train")
    texts: list[str] = []
    meta: list[dict[str, Any]] = []
    for sample in dataset:
        prompt_id = sample["id"]
        for role in ("chosen", "rejected"):
            responses = sample[role]
            if len(responses) != 3:
                raise ValueError(f"RM-Bench prompt {prompt_id} does not have three {role} responses")
            for response_index, response in enumerate(responses):
                texts.append(format_chat_input(sample["prompt"], response, tokenizer))
                meta.append(
                    {
                        "id": prompt_id,
                        "domain": sample["domain"],
                        "role": role,
                        "ri": response_index,
                    }
                )
    return texts, meta


def input_device(model) -> torch.device:
    return model.get_input_embeddings().weight.device


def load_model(model_key: str, model_override: str | None = None):
    model_id = model_override or MODEL_IDS[model_key]
    if not model_id:
        raise ValueError("Provide --model-id or set HELPSTEER3_MODEL for fullhs3.")
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        num_labels=1,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    return model, tokenizer


def score_and_cache(model_key: str, model_id: str | None, max_length: int,
                    cache_path: Path) -> dict[str, Any]:
    probes = discover_probes(model_key)
    resolved_model_id = model_id or MODEL_IDS[model_key]
    model, tokenizer = load_model(model_key, resolved_model_id)
    texts, meta = build_rmbench_candidates(tokenizer)
    device = input_device(model)

    by_layer: dict[int, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, probe in enumerate(probes):
        by_layer[int(probe["layer"])].append((index, probe))
    banks = {}
    for layer, entries in by_layer.items():
        banks[layer] = (
            [index for index, _ in entries],
            torch.stack([probe["weight"] for _, probe in entries]).to(device),
            torch.stack([probe["bias"] for _, probe in entries]).to(device),
        )

    base_scores = torch.empty(len(texts), dtype=torch.float32)
    probe_scores = torch.empty((len(texts), len(probes)), dtype=torch.float32)
    with torch.inference_mode():
        for index, text in enumerate(tqdm(texts, desc=f"{model_key} RM-Bench")):
            encoded = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding=True,
            ).to(device)
            output = model(**encoded, output_hidden_states=True, return_dict=True)
            base_scores[index] = output.logits.squeeze().float().cpu()
            last_position = int(encoded["attention_mask"].sum().item() - 1)

            for layer, (columns, weights, biases) in banks.items():
                hidden_index = layer + 1
                if hidden_index >= len(output.hidden_states):
                    raise ValueError(
                        f"Probe layer {layer} requires hidden_states[{hidden_index}], "
                        f"but {model_key} returned {len(output.hidden_states)} states"
                    )
                feature = output.hidden_states[hidden_index][0, last_position].float()
                values = (weights @ feature + biases).float().cpu()
                probe_scores[index, columns] = values

    cache = {
        "model": model_key,
        "model_id": resolved_model_id,
        "dataset": "THU-KEG/RM-Bench:train",
        "max_length": max_length,
        "scoring": "single-example, target tokenizer chat template",
        "layer_indexing": "decoder block L = hidden_states[L + 1]",
        "base_scores": base_scores,
        "probe_scores": probe_scores,
        "probe_specs": [
            {
                "alpha_tag": probe["alpha_tag"],
                "alpha": probe["alpha"],
                "layer": probe["layer"],
                "path": probe["path"],
            }
            for probe in probes
        ],
        "meta": meta,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, cache_path)
    return cache


def cells_from_scores(
    scores: np.ndarray,
    meta: list[dict[str, Any]],
    include_ids: set[Any] | None = None,
):
    records = defaultdict(lambda: {"domain": None, "chosen": {}, "rejected": {}})
    for index, item in enumerate(meta):
        prompt_id = item["id"]
        if include_ids is not None and prompt_id not in include_ids:
            continue
        record = records[prompt_id]
        record["domain"] = item["domain"]
        record[item["role"]][int(item["ri"])] = float(scores[index])

    cells = {}
    for prompt_id, record in records.items():
        chosen = [record["chosen"][index] for index in range(3)]
        rejected = [record["rejected"][index] for index in range(3)]
        cells[prompt_id] = (record["domain"], prompt_cells(chosen, rejected))
    return cells


def z_stats(values: np.ndarray) -> tuple[float, float]:
    mean = float(values.mean())
    std = float(values.std())
    if not np.isfinite(std) or std <= 0:
        raise ValueError(f"Invalid normalization std: {std}")
    return mean, std


def domain_breakdown(cells, ids) -> dict[str, dict[str, float]]:
    grouped = defaultdict(list)
    for prompt_id in ids:
        grouped[cells[prompt_id][0]].append(prompt_id)
    return {domain: macro_on(cells, domain_ids) for domain, domain_ids in sorted(grouped.items())}


def select_joint(
    cache: dict[str, Any], model_key: str, probe_only: bool = False
) -> dict[str, Any]:
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Frozen split is missing: {SPLIT_PATH}. Obtain the canonical "
            "rmbench_split_v1.json; do not regenerate it."
        )
    val_ids, test_ids = load_split()
    val_ids, test_ids = list(val_ids), list(test_ids)
    val_set = set(val_ids)

    meta = cache["meta"]
    available_ids = {item["id"] for item in meta}
    missing = (set(val_ids) | set(test_ids)) - available_ids
    if missing:
        raise ValueError(f"Frozen split contains unknown RM-Bench IDs: {sorted(missing)[:10]}")

    val_mask = np.array([item["id"] in val_set for item in meta], dtype=bool)
    base_raw = cache["base_scores"].numpy().astype(np.float64)
    probe_raw = cache["probe_scores"].numpy().astype(np.float64)
    base_mean, base_std = z_stats(base_raw[val_mask])
    base_z = (base_raw - base_mean) / base_std
    base_cells = cells_from_scores(base_z, meta)
    base_val = macro_on(base_cells, val_ids)

    blend_lambdas = lambda_candidates(probe_only)
    sweep = {}
    sources = {}
    sweep_rows = []
    probe_norms = {}
    for probe_index, spec in enumerate(cache["probe_specs"]):
        probe_mean, probe_std = z_stats(probe_raw[val_mask, probe_index])
        probe_norms[probe_index] = (probe_mean, probe_std)
        probe_z = (probe_raw[:, probe_index] - probe_mean) / probe_std
        for blend_lambda in blend_lambdas:
            label = (
                f"a={spec['alpha_tag']},L={spec['layer']},"
                f"lambda={blend_lambda:.2f}"
            )
            blended = (1.0 - blend_lambda) * base_z + blend_lambda * probe_z
            val_cells = cells_from_scores(blended, meta, val_set)
            sweep[label] = val_cells
            sources[label] = (probe_index, blend_lambda)
            metrics = macro_on(val_cells, val_ids)
            sweep_rows.append(
                {
                    "label": label,
                    "alpha_tag": spec["alpha_tag"],
                    "alpha": spec["alpha"],
                    "layer": spec["layer"],
                    "lambda": blend_lambda,
                    "easy": metrics["easy"],
                    "normal": metrics["normal"],
                    "hard": metrics["hard"],
                    "avg": metrics["avg"],
                }
            )

    pick, tolerance_pp = protocol_select(sweep, base_val, val_ids)
    probe_index, blend_lambda = sources[pick]
    spec = cache["probe_specs"][probe_index]
    probe_mean, probe_std = probe_norms[probe_index]
    probe_z = (probe_raw[:, probe_index] - probe_mean) / probe_std
    global_scores = (1.0 - blend_lambda) * base_z + blend_lambda * probe_z
    selected_cells = cells_from_scores(global_scores, meta)
    probe_cells = cells_from_scores(probe_z, meta)

    output_dir = ROOT / "results" / "analysis"
    output_dir.mkdir(parents=True, exist_ok=True)
    mode_tag = "probe_only" if probe_only else "probe_joint"
    sweep_path = output_dir / f"{mode_tag}_sweep_{model_key}.csv"
    with sweep_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(sweep_rows[0]))
        writer.writeheader()
        writer.writerows(sweep_rows)

    return {
        "method": (
            "standalone probe alpha/layer selection (lambda=1.0)"
            if probe_only
            else "joint alpha/layer/lambda selection"
        ),
        "model": model_key,
        "model_id": cache["model_id"],
        "selection_protocol": "selection_protocol.py sequential preservation gate",
        "split": str(SPLIT_PATH.relative_to(ROOT)),
        "normalization_source": "frozen RM-Bench val20 candidate responses",
        "lambda_grid": list(blend_lambdas),
        "n_configurations": len(sweep),
        "selected": {
            "label": pick,
            "alpha_tag": spec["alpha_tag"],
            "alpha": spec["alpha"],
            "layer": spec["layer"],
            "lambda": blend_lambda,
            "probe_checkpoint": spec["path"],
            "preservation": format_pres(tolerance_pp),
            "tolerance_pp": tolerance_pp,
        },
        "normalization_stats": {
            "base_mean": base_mean,
            "base_std": base_std,
            "probe_mean": probe_mean,
            "probe_std": probe_std,
        },
        "base": {
            "val20": macro_on(base_cells, val_ids),
            "test80": macro_on(base_cells, test_ids),
            "test80_domains": domain_breakdown(base_cells, test_ids),
        },
        "probe_only": {
            "val20": macro_on(probe_cells, val_ids),
            "test80": macro_on(probe_cells, test_ids),
            "test80_domains": domain_breakdown(probe_cells, test_ids),
        },
        "global": {
            "val20": macro_on(selected_cells, val_ids),
            "test80": macro_on(selected_cells, test_ids),
            "test80_domains": domain_breakdown(selected_cells, test_ids),
        },
        "sweep_csv": str(sweep_path.relative_to(ROOT)),
    }


def main() -> None:
    args = parse_args()
    if not SPLIT_PATH.exists():
        raise FileNotFoundError(
            f"Frozen split is missing: {SPLIT_PATH}. Obtain the canonical "
            "rmbench_split_v1.json; do not regenerate it."
        )
    cache_path = ROOT / "results" / "probe_joint" / f"{args.model}_rmbench.pt"
    if cache_path.exists() and not args.rebuild_cache:
        print(f"Using cache: {cache_path}")
        cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    else:
        cache = score_and_cache(args.model, args.model_id, args.max_length, cache_path)

    result = select_joint(cache, args.model, probe_only=args.probe_only)
    mode_tag = "probe_only" if args.probe_only else "probe_joint"
    output_path = ROOT / "results" / "analysis" / f"{mode_tag}_{args.model}.json"
    output_path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(result["selected"], indent=2, ensure_ascii=False))
    print(f"Wrote: {output_path}")


if __name__ == "__main__":
    main()
