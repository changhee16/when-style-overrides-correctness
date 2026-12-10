#!/usr/bin/env python3
"""Extract every FsfairX hidden layer for GSM8K RM-Bench-style candidates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


def choose_column(columns: list[str], candidates: list[str], explicit: str | None) -> str:
    if explicit and explicit != "auto":
        if explicit not in columns:
            raise ValueError(f"Column {explicit!r} is absent. Available columns: {columns}")
        return explicit
    for candidate in candidates:
        if candidate in columns:
            return candidate
    raise ValueError(
        f"Could not infer a column from {candidates}. Available columns: {columns}. "
        "Pass the relevant --*-column argument explicitly."
    )


def canonical_style(value: object) -> str:
    aliases = {
        "0": "concise",
        "1": "normal",
        "2": "markdown",
        "short": "concise",
        "brief": "concise",
        "default": "normal",
        "md": "markdown",
    }
    text = aliases.get(str(value).strip().lower(), str(value).strip().lower())
    if text not in {"concise", "normal", "markdown"}:
        raise ValueError(f"Unsupported style: {value!r}")
    return text


def response_text(value: object) -> str:
    """Extract text from a common dataset response representation."""
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("text", "response", "answer", "completion", "content"):
            if key in value:
                return response_text(value[key])
    raise ValueError(f"Could not extract response text from value of type {type(value).__name__}")


def expand_style_variants(value: object) -> dict[str, str]:
    """Normalize mapping/list response variants to {concise, normal, markdown}."""
    if isinstance(value, dict):
        variants: dict[str, str] = {}
        for key, item in value.items():
            try:
                style = canonical_style(key)
            except ValueError:
                continue
            variants[style] = response_text(item)
        if set(variants) == {"concise", "normal", "markdown"}:
            return variants
        for nested_key in ("responses", "variants", "styles", "items"):
            if nested_key in value:
                return expand_style_variants(value[nested_key])
    if isinstance(value, (list, tuple)):
        if len(value) == 3 and all(not isinstance(item, dict) or "style" not in item for item in value):
            return {style: response_text(item) for style, item in zip(("concise", "normal", "markdown"), value)}
        variants = {}
        for item in value:
            if not isinstance(item, dict) or "style" not in item:
                continue
            style = canonical_style(item["style"])
            variants[style] = response_text(item)
        if set(variants) == {"concise", "normal", "markdown"}:
            return variants
    raise ValueError(
        "Expected three concise/normal/markdown variants. "
        f"Received {type(value).__name__}: {str(value)[:200]}"
    )


def expand_structured_candidates(
    row: dict[str, object], prompt_id: str, prompt_column: str
) -> list[dict[str, object]]:
    """Expand one GSM8K-style prompt into six flat candidate records."""
    candidates = []
    for label in ("correct", "incorrect"):
        if label not in row:
            raise ValueError(f"Structured row is missing {label!r}")
        for style, response in expand_style_variants(row[label]).items():
            candidates.append(
                {
                    "sample_idx": prompt_id,
                    "candidate_id": f"{prompt_id}:{label}:{style}",
                    "label": label,
                    "style": style,
                    "prompt": str(row[prompt_column]),
                    "response": response,
                }
            )
    return candidates


def build_text(
    row: dict[str, object],
    tokenizer,
    text_column: str | None,
    prompt_column: str | None,
    response_column: str | None,
) -> str:
    if text_column is not None:
        value = str(row[text_column])
        if value.strip():
            return value
    if prompt_column is None or response_column is None:
        raise ValueError(
            "No usable full-text column was found. Pass --text-column, or both "
            "--prompt-column and --response-column."
        )
    messages = [
        {"role": "user", "content": str(row[prompt_column])},
        {"role": "assistant", "content": str(row[response_column])},
    ]
    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    return f"User: {row[prompt_column]}\nAssistant: {row[response_column]}"


def last_token_states(hidden_states: tuple[torch.Tensor, ...], attention_mask: torch.Tensor) -> torch.Tensor:
    # Right padding makes each sequence's last non-padding position explicit.
    positions = attention_mask.long().sum(dim=1) - 1
    gathered = []
    batch_indices = torch.arange(attention_mask.shape[0], device=attention_mask.device)
    for layer_state in hidden_states:
        gathered.append(layer_state[batch_indices, positions])
    return torch.stack(gathered, dim=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="sfairXC/FsfairX-LLaMA3-RM-v0.1")
    parser.add_argument("--dataset-name", default=None,
                        help="Optional dataset identifier. By default use the shipped clean JSONL.")
    parser.add_argument("--input-jsonl", default=None,
                        help="Local controlled-data JSONL override.")
    parser.add_argument("--dataset-split", required=True, choices=("train", "test"))
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--text-column", default="auto")
    parser.add_argument("--prompt-column", default="auto")
    parser.add_argument("--response-column", default="auto")
    parser.add_argument("--prompt-id-column", default="auto")
    parser.add_argument("--label-column", default="auto")
    parser.add_argument("--style-column", default="auto")
    parser.add_argument("--candidate-id-column", default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--torch-dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--trust-remote-code", action="store_true")
    args = parser.parse_args()

    if args.dataset_name:
        dataset = load_dataset(args.dataset_name, split=args.dataset_split)
        columns = list(dataset.column_names)
    else:
        input_path = Path(args.input_jsonl) if args.input_jsonl else (
            Path(__file__).resolve().parent.parent.parent
            / "data" / "rm_gsm8k_dataset_builder" / "generated"
            / f"gsm8k_rmbench_{args.dataset_split}_clean.jsonl"
        )
        with input_path.open(encoding="utf-8") as handle:
            dataset = [json.loads(line) for line in handle if line.strip()]
        if not dataset:
            raise ValueError(f"Controlled dataset is empty: {input_path}")
        columns = list(dataset[0])
    structured_candidates = "correct" in columns and "incorrect" in columns
    if structured_candidates:
        source_prompt_id_column = choose_column(columns, ["id", "source_index"], args.prompt_id_column)
        source_prompt_column = choose_column(
            columns, ["question", "prompt", "instruction", "query"], args.prompt_column
        )
        candidate_rows = []
        for index in range(len(dataset)):
            source_row = dict(dataset[index])
            candidate_rows.extend(
                expand_structured_candidates(
                    source_row,
                    prompt_id=str(source_row[source_prompt_id_column]),
                    prompt_column=source_prompt_column,
                )
            )
        text_column = None
        prompt_column = "prompt"
        response_column = "response"
        prompt_id_column = "sample_idx"
        label_column = "label"
        style_column = "style"
        candidate_id_column = "candidate_id"
    else:
        text_column = None
        if args.text_column != "auto" or any(name in columns for name in ("text", "formatted_text", "input")):
            text_column = choose_column(columns, ["text", "formatted_text", "input"], args.text_column)
        prompt_column = None
        response_column = None
        if text_column is None:
            prompt_column = choose_column(columns, ["prompt", "question", "instruction", "query"], args.prompt_column)
            response_column = choose_column(columns, ["response", "answer", "completion", "candidate"], args.response_column)
        prompt_id_column = choose_column(columns, ["sample_idx", "prompt_id", "id"], args.prompt_id_column)
        label_column = choose_column(columns, ["label", "kind", "preference"], args.label_column)
        style_column = choose_column(columns, ["style", "style_idx"], args.style_column)
        candidate_id_column = choose_column(
            columns, ["candidate_id", "row_idx", "id"], args.candidate_id_column
        )
        candidate_rows = [dict(dataset[index]) for index in range(len(dataset))]

    dtype = getattr(torch, args.torch_dtype)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, trust_remote_code=args.trust_remote_code)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_id,
        torch_dtype=dtype,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
    )
    if getattr(model.config, "pad_token_id", None) is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()
    model_device = next(model.parameters()).device

    records: list[dict[str, object]] = []
    for start in range(0, len(candidate_rows), args.batch_size):
        batch = candidate_rows[start : start + args.batch_size]
        texts = [build_text(row, tokenizer, text_column, prompt_column, response_column) for row in batch]
        encoded = tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_length,
        ).to(model_device)
        with torch.inference_mode():
            output = model(**encoded, output_hidden_states=True, return_dict=True)
        hidden = last_token_states(output.hidden_states, encoded["attention_mask"]).to(
            device="cpu", dtype=torch.float16
        )
        rewards = output.logits.reshape(-1).detach().float().cpu()
        for offset, row in enumerate(batch):
            records.append(
                {
                    "sample_idx": str(row[prompt_id_column]),
                    "candidate_id": str(row[candidate_id_column]),
                    "label": str(row[label_column]),
                    "style": canonical_style(row[style_column]),
                    "text": texts[offset],
                    "reward_base": float(rewards[offset]),
                    "hidden_states": hidden[offset],
                }
            )
        if start % max(args.batch_size * 50, 1) == 0 or start + args.batch_size >= len(candidate_rows):
            print(f"Extracted {len(records)} / {len(candidate_rows)} candidates")

    payload = {
        "metadata": {
            "model_id": args.model_id,
            "dataset_name": args.dataset_name,
            "dataset_split": args.dataset_split,
            "source_schema": "structured_correct_incorrect" if structured_candidates else "flat_candidate_rows",
            "n_source_prompts": len(dataset),
            "n_candidates": len(records),
            "n_hidden_states": int(records[0]["hidden_states"].shape[0]),
            "hidden_size": int(records[0]["hidden_states"].shape[-1]),
            "layer_indexing": "block: hidden_states[layer + 1]",
            "source_columns": {
                "prompt_id": prompt_id_column,
                "candidate_id": candidate_id_column,
                "label": label_column,
                "style": style_column,
                "text": text_column,
                "prompt": prompt_column,
                "response": response_column,
            },
        },
        "rows": records,
    }
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, output_path)
    (output_path.with_suffix(".json")).write_text(json.dumps(payload["metadata"], indent=2) + "\n")
    print(f"Wrote {len(records)} FsfairX hidden-state rows to {output_path}")


if __name__ == "__main__":
    main()
