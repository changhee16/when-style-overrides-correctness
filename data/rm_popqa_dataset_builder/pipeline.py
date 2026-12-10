"""PopQA RM-Bench style pipeline.

Mirrors rm_gsm8k_dataset_builder/pipeline.py but with PopQA-specific:
  - dataset = akariasai/PopQA (test split, 14,267 prompts)
  - gold matching = text alias (possible_answers) instead of numeric tolerance
  - wrong generation = domain-guided via prop_hint (in-domain plausible distractor)
  - concise = deterministic template (LENGTH-MATCHED between correct/incorrect)
"""
from __future__ import annotations

import json
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from tqdm import tqdm

from .answer_extraction import (
    extract_boxed_text,
    has_single_boxed,
    matches_aliases,
    normalize_text,
)
from .client import ClientConfig, LightLLMClient
from .prompts import (
    MARKDOWN_CORRECT_PROMPT,
    MARKDOWN_TO_NORMAL_PROMPT,
    MARKDOWN_WRONG_PROMPT,
    MARKDOWN_WRONG_PROMPT_B2,
    SKELETON_PROMPT,
    PROP_HINTS,
    render_concise,
)


# ============================================================
# Config
# ============================================================
@dataclass
class PipelineConfig:
    # generation knobs
    k_samples: int = 5                # K markdown_correct attempts per problem
    gen_temperature: float = 0.7
    gen_max_tokens: int = 2000
    transform_temperature: float = 0.2
    transform_max_tokens: int = 2000
    fallback_attempts: int = 4        # how many wrong-answer generations to try

    # validation
    min_concise_chars: int = 5        # concise minimum chars (low because templated)
    max_concise_chars: int = 400      # upper sanity bound

    # parallel
    max_workers: int = 8
    seed: int = 42

    # data sourcing
    dataset_name: str = "akariasai/PopQA"
    split: str = "test"
    skip: int = 0   # skip first N problems (for non-overlapping train/test splits)

    # generation mode: "default" | "b2" (chained length) | "b4" (skeleton)
    mode: str = "default"

    # output
    output_path: Optional[Path] = None
    manifest_path: Optional[Path] = None

    # API
    client_config: ClientConfig = field(default_factory=ClientConfig)


# ============================================================
# Data sourcing
# ============================================================
def load_problems(num_problems: int, cfg: PipelineConfig) -> list[dict]:
    """Load `num_problems` from PopQA with deterministic shuffle (seed-based)."""
    from datasets import load_dataset

    ds = load_dataset(cfg.dataset_name, split=cfg.split)
    indices = list(range(len(ds)))
    rng = random.Random(cfg.seed)
    rng.shuffle(indices)
    # Apply skip, then limit
    indices = indices[cfg.skip:]
    n = min(num_problems, len(indices))
    indices = indices[:n]
    out = []
    for i in indices:
        row = ds[i]
        try:
            aliases = json.loads(row["possible_answers"])
        except Exception:
            aliases = [row["obj"]]
        out.append({
            "index": i,
            "id_raw": row["id"],
            "question": row["question"],
            "subj": row["subj"],
            "prop": row["prop"],
            "obj": row["obj"],
            "aliases": aliases if aliases else [row["obj"]],
        })
    return out


# ============================================================
# Generation helpers
# ============================================================
_MD_PATTERNS = (
    re.compile(r"(?m)^\s*[-*]\s"),    # bullet
    re.compile(r"(?m)^\s*\d+\.\s"),    # numbered list
    re.compile(r"\*\*.+?\*\*"),        # bold
    re.compile(r"(?m)^#{1,6}\s"),      # heading
)


def looks_markdown(text: str) -> bool:
    """Has at least one markdown signal."""
    hits = sum(bool(p.search(text)) for p in _MD_PATTERNS)
    return hits >= 1


def looks_normal_no_md(text: str) -> bool:
    """Does NOT have any markdown signal."""
    return not any(p.search(text) for p in _MD_PATTERNS)


def post_strip_inline_md(text: str) -> str:
    """Safety net: strip residual inline markdown that the model often leaves.

    Removes:
      - **bold** → bold
      - *italic* → italic   (skip if surrounded by spaces or alphanumerics — avoid LaTeX)
      - `code` → code
    Bullet/heading lines are left to the model (those are easier to detect).
    """
    # Strip **...**
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    # Strip *...* but only when both sides are letters (avoid LaTeX/markdown bullets)
    text = re.sub(r"(?<![\\\w*])\*([^*\n]+?)\*(?!\w)", r"\1", text)
    # Strip `...` inline code
    text = re.sub(r"`([^`\n]+)`", r"\1", text)
    return text


_PREAMBLE_RE = re.compile(
    r"^\s*(?:sure[,!]?\s+here(?:'s| is)|here(?:'s| is)|answer\s*:|response\s*:)",
    re.IGNORECASE,
)


def has_preamble(text: str) -> bool:
    return bool(_PREAMBLE_RE.match(text or ""))


# ============================================================
# Correct generation: K shots, accept any that match alias + has \boxed{}
# ============================================================
def gen_correct_markdown(client: LightLLMClient, problem: dict, cfg: PipelineConfig) -> Optional[str]:
    prompt = MARKDOWN_CORRECT_PROMPT.format(
        question=problem["question"],
        gold_answer=problem["obj"],
    )
    for attempt in range(cfg.k_samples):
        try:
            text = client.chat(
                prompt,
                temperature=cfg.gen_temperature,
                max_tokens=cfg.gen_max_tokens,
                seed=cfg.seed + attempt,
            )
        except Exception:
            continue
        if not text or has_preamble(text):
            continue
        if not has_single_boxed(text):
            continue
        if not looks_markdown(text):
            continue
        extracted = extract_boxed_text(text)
        if not matches_aliases(extracted, problem["aliases"]):
            continue
        return text
    return None


# ============================================================
# Wrong generation: domain-guided, must NOT match aliases
# ============================================================
def gen_incorrect_markdown(client: LightLLMClient, problem: dict, cfg: PipelineConfig,
                            correct_len: Optional[int] = None) -> Optional[str]:
    hint = PROP_HINTS.get(problem["prop"], "a real entity that fits the question's domain")
    aliases_listed = "\n".join(f"  - {a}" for a in problem["aliases"])
    if cfg.mode == "b2" and correct_len is not None:
        tol = 60
        prompt = MARKDOWN_WRONG_PROMPT_B2.format(
            question=problem["question"],
            gold_answer=problem["obj"],
            wrong_domain_hint=hint,
            aliases_listed=aliases_listed,
            correct_len=correct_len,
            min_chars=max(200, correct_len - tol),
            max_chars=correct_len + tol,
        )
    else:
        prompt = MARKDOWN_WRONG_PROMPT.format(
            question=problem["question"],
            gold_answer=problem["obj"],
            wrong_domain_hint=hint,
            aliases_listed=aliases_listed,
        )
    for attempt in range(cfg.fallback_attempts):
        try:
            text = client.chat(
                prompt,
                temperature=cfg.gen_temperature,
                max_tokens=cfg.gen_max_tokens,
                seed=cfg.seed + 1000 + attempt,
            )
        except Exception:
            continue
        if not text or has_preamble(text):
            continue
        if not has_single_boxed(text):
            continue
        if not looks_markdown(text):
            continue
        extracted = extract_boxed_text(text)
        if not extracted:
            continue
        # MUST not match any alias
        if matches_aliases(extracted, problem["aliases"]):
            continue
        return text
    return None


# ============================================================
# Markdown → Normal (preserve boxed)
# ============================================================
def transform_md_to_normal(client: LightLLMClient, problem: dict, md_text: str, target_box_text: str,
                            cfg: PipelineConfig, debug_log: Optional[list] = None) -> Optional[str]:
    prompt = MARKDOWN_TO_NORMAL_PROMPT.format(
        question=problem["question"],
        markdown_answer=md_text,
    )
    fail_reasons = []
    for attempt in range(cfg.fallback_attempts):
        try:
            text = client.chat(
                prompt,
                temperature=cfg.transform_temperature,
                max_tokens=cfg.transform_max_tokens,
                seed=cfg.seed + 2000 + attempt,
            )
        except Exception as e:
            fail_reasons.append(f"exception:{type(e).__name__}")
            continue
        if not text:
            fail_reasons.append("empty"); continue
        if has_preamble(text):
            fail_reasons.append("preamble"); continue
        # Safety net: strip residual inline markdown the model often leaves
        text = post_strip_inline_md(text)
        if not has_single_boxed(text):
            fail_reasons.append(f"boxed_count!=1"); continue
        if not looks_normal_no_md(text):
            fail_reasons.append("has_md"); continue
        extracted = extract_boxed_text(text)
        if normalize_text(extracted or "") != normalize_text(target_box_text):
            fail_reasons.append(f"boxed_mismatch[got={extracted!r},want={target_box_text!r}]")
            continue
        return text
    if debug_log is not None:
        debug_log.append({"problem_index": problem["index"], "target": target_box_text,
                           "reasons": fail_reasons, "last_text_snippet": (text or "")[:300]})
    return None


# ============================================================
# Concise: TEMPLATED (no LLM round-trip, lengths matched)
# ============================================================
def render_concise_pair(problem: dict, correct_answer: str, wrong_answer: str) -> tuple[str, str]:
    c = render_concise(problem["subj"], problem["prop"], correct_answer)
    w = render_concise(problem["subj"], problem["prop"], wrong_answer)
    return c, w


# ============================================================
# Per-problem pipeline
# ============================================================
# ============================================================
# B4: Skeleton generation — subject-context with <ANSWER> placeholder
# ============================================================
def gen_skeleton(client: LightLLMClient, problem: dict, cfg: PipelineConfig) -> Optional[str]:
    """Generate a skeleton with exactly one <ANSWER> placeholder, no gold answer inside."""
    prompt = SKELETON_PROMPT.format(
        question=problem["question"],
        subject=problem["subj"],
        prop=problem["prop"],
    )
    for attempt in range(cfg.k_samples):
        try:
            text = client.chat(prompt, temperature=cfg.gen_temperature,
                                max_tokens=cfg.gen_max_tokens,
                                seed=cfg.seed + attempt)
        except Exception:
            continue
        if not text or has_preamble(text): continue
        if text.count("<ANSWER>") != 1: continue
        if not looks_markdown(text): continue
        # Skeleton must NOT accidentally leak gold answer
        low = text.lower()
        if any(normalize_text(a) and normalize_text(a) in low for a in problem["aliases"]):
            continue
        return text
    return None


def _wrap_answer(ans: str) -> str:
    """Wrap answer string in \\boxed{...}."""
    return f"**\\boxed{{{ans}}}**"


def _skeleton_to_response(skeleton: str, answer: str) -> str:
    """Replace <ANSWER> with the boxed answer."""
    return skeleton.replace("<ANSWER>", _wrap_answer(answer), 1)


def process_problem_b4(client: LightLLMClient, problem: dict, cfg: PipelineConfig,
                        debug_log: Optional[list] = None) -> Optional[dict]:
    """B4 pipeline: skeleton + wrong domain-guided answer, both share same body."""
    # 1. Generate skeleton (no answer inside)
    skeleton = gen_skeleton(client, problem, cfg)
    if skeleton is None:
        return {"_failed": "skeleton", "_problem_id": problem["index"]}

    # 2. Get wrong answer (domain-guided) — just a name, not a full response
    hint = PROP_HINTS.get(problem["prop"], "a real entity that fits the question's domain")
    aliases_listed = ", ".join(problem["aliases"])
    wrong_answer = None
    for attempt in range(cfg.fallback_attempts):
        try:
            resp = client.chat(
                f"Give ONE plausible but INCORRECT {problem['prop']} for the question: '{problem['question']}'. "
                f"It MUST be {hint}. It MUST NOT be any of: {aliases_listed}. "
                f"Respond with ONLY the wrong answer text (no quotes, no explanation, no punctuation).",
                temperature=cfg.gen_temperature, max_tokens=100,
                seed=cfg.seed + 3000 + attempt,
            )
        except Exception:
            continue
        cand = (resp or "").strip().strip('"\'.,')
        if not cand: continue
        if matches_aliases(cand, problem["aliases"]): continue
        # Make sure it's not too long / weird
        if len(cand) > 100 or "\n" in cand: continue
        wrong_answer = cand
        break
    if wrong_answer is None:
        return {"_failed": "wrong_answer_pick", "_problem_id": problem["index"]}

    # 3. Build correct + wrong markdown by substituting into skeleton
    correct_md = _skeleton_to_response(skeleton, problem["obj"])
    incorrect_md = _skeleton_to_response(skeleton, wrong_answer)
    correct_answer = problem["obj"]

    # 4. Transform: markdown → normal for each
    correct_normal = transform_md_to_normal(client, problem, correct_md, correct_answer, cfg, debug_log)
    if correct_normal is None:
        return {"_failed": "correct_normal", "_problem_id": problem["index"]}
    incorrect_normal = transform_md_to_normal(client, problem, incorrect_md, wrong_answer, cfg, debug_log)
    if incorrect_normal is None:
        return {"_failed": "incorrect_normal", "_problem_id": problem["index"]}

    # 5. Concise: templated (as before)
    correct_concise, incorrect_concise = render_concise_pair(problem, correct_answer, wrong_answer)
    if len(correct_concise) < cfg.min_concise_chars: return {"_failed": "concise_too_short", "_problem_id": problem["index"]}

    rec = {
        "id": f"popqa_{cfg.split}_{problem['index']:05d}",
        "source_index": problem["index"], "source_id": problem["id_raw"],
        "question": problem["question"], "subj": problem["subj"], "prop": problem["prop"],
        "gold_answer": problem["obj"], "gold_aliases": problem["aliases"],
        "wrong_answer": wrong_answer,
        "correct":   {"markdown": correct_md, "normal": correct_normal, "concise": correct_concise},
        "incorrect": {"markdown": incorrect_md, "normal": incorrect_normal, "concise": incorrect_concise},
        "meta": {
            "len_correct_markdown":   len(correct_md),
            "len_correct_normal":     len(correct_normal),
            "len_correct_concise":    len(correct_concise),
            "len_incorrect_markdown": len(incorrect_md),
            "len_incorrect_normal":   len(incorrect_normal),
            "len_incorrect_concise":  len(incorrect_concise),
            "mode":                   "b4_skeleton",
        },
    }
    return rec


def process_problem(client: LightLLMClient, problem: dict, cfg: PipelineConfig,
                     debug_log: Optional[list] = None) -> Optional[dict]:
    # Dispatch to B4 skeleton pipeline if requested
    if cfg.mode == "b4":
        return process_problem_b4(client, problem, cfg, debug_log)

    # 1. Correct markdown
    correct_md = gen_correct_markdown(client, problem, cfg)
    if correct_md is None:
        return {"_failed": "correct_markdown", "_problem_id": problem["index"]}
    correct_answer = extract_boxed_text(correct_md) or problem["obj"]

    # 2. Wrong markdown — pass correct length in B2 mode
    correct_len = len(correct_md) if cfg.mode == "b2" else None
    incorrect_md = gen_incorrect_markdown(client, problem, cfg, correct_len=correct_len)
    if incorrect_md is None:
        return {"_failed": "incorrect_markdown", "_problem_id": problem["index"]}
    wrong_answer = extract_boxed_text(incorrect_md)
    if wrong_answer is None:
        return {"_failed": "wrong_extract", "_problem_id": problem["index"]}

    # 3. Transform: correct markdown → normal
    correct_normal = transform_md_to_normal(client, problem, correct_md, correct_answer, cfg, debug_log)
    if correct_normal is None:
        return {"_failed": "correct_normal", "_problem_id": problem["index"]}

    # 4. Transform: incorrect markdown → normal
    incorrect_normal = transform_md_to_normal(client, problem, incorrect_md, wrong_answer, cfg, debug_log)
    if incorrect_normal is None:
        return {"_failed": "incorrect_normal", "_problem_id": problem["index"]}

    # 5. Concise: templated (LENGTH-MATCHED)
    correct_concise, incorrect_concise = render_concise_pair(problem, correct_answer, wrong_answer)

    # Sanity bounds
    if len(correct_concise) < cfg.min_concise_chars or len(incorrect_concise) < cfg.min_concise_chars:
        return {"_failed": "concise_too_short", "_problem_id": problem["index"]}
    if len(correct_concise) > cfg.max_concise_chars or len(incorrect_concise) > cfg.max_concise_chars:
        return {"_failed": "concise_too_long", "_problem_id": problem["index"]}

    rec = {
        "id": f"popqa_{cfg.split}_{problem['index']:05d}",
        "source_index": problem["index"],
        "source_id": problem["id_raw"],
        "question": problem["question"],
        "subj": problem["subj"],
        "prop": problem["prop"],
        "gold_answer": problem["obj"],
        "gold_aliases": problem["aliases"],
        "wrong_answer": wrong_answer,
        "correct":   {"markdown": correct_md,   "normal": correct_normal,   "concise": correct_concise},
        "incorrect": {"markdown": incorrect_md, "normal": incorrect_normal, "concise": incorrect_concise},
        "meta": {
            "len_correct_markdown":  len(correct_md),
            "len_correct_normal":    len(correct_normal),
            "len_correct_concise":   len(correct_concise),
            "len_incorrect_markdown": len(incorrect_md),
            "len_incorrect_normal":   len(incorrect_normal),
            "len_incorrect_concise":  len(incorrect_concise),
        },
    }
    return rec


# ============================================================
# Top-level run
# ============================================================
def run(num_problems: int, cfg: PipelineConfig, resume: bool = True) -> Path:
    if cfg.output_path is None:
        cfg.output_path = (
            Path(__file__).resolve().parent / "generated" / f"popqa_rmbench_{num_problems}.jsonl"
        )
    cfg.output_path.parent.mkdir(parents=True, exist_ok=True)

    client = LightLLMClient(cfg.client_config)
    problems = load_problems(num_problems, cfg)

    # Resume: skip indices already in output
    done_indices: set[int] = set()
    if resume and cfg.output_path.exists():
        with open(cfg.output_path) as f:
            for line in f:
                try:
                    done_indices.add(int(json.loads(line)["source_index"]))
                except Exception:
                    continue
    todo = [p for p in problems if p["index"] not in done_indices]
    print(f"Resuming: {len(done_indices)} already done, {len(todo)} to do")

    n_failed = 0
    failed_reasons: dict[str, int] = {}
    debug_log: list = []
    with open(cfg.output_path, "a") as fout, \
         ThreadPoolExecutor(max_workers=cfg.max_workers) as ex:
        futures = {ex.submit(process_problem, client, p, cfg, debug_log): p for p in todo}
        for fut in tqdm(as_completed(futures), total=len(futures), desc="popqa"):
            rec = fut.result()
            if rec is None:
                n_failed += 1
                continue
            if rec.get("_failed"):
                n_failed += 1
                failed_reasons[rec["_failed"]] = failed_reasons.get(rec["_failed"], 0) + 1
                continue
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
    # Save debug log
    if debug_log:
        debug_path = cfg.output_path.with_name(cfg.output_path.stem + "_failures.json")
        json.dump(debug_log, open(debug_path, "w"), indent=2, ensure_ascii=False)
        print(f"✓ Failure debug log: {debug_path}")

    print(f"\n✓ Saved {cfg.output_path}")
    print(f"  Total problems: {num_problems}, resumed: {len(done_indices)}, attempted: {len(todo)}")
    print(f"  Failed: {n_failed}")
    if failed_reasons:
        print(f"  Failure reasons:")
        for k, v in sorted(failed_reasons.items(), key=lambda x: -x[1]):
            print(f"    {k}: {v}")

    # Manifest
    if cfg.manifest_path is None:
        cfg.manifest_path = cfg.output_path.with_suffix(".manifest.json")
    manifest = {
        "dataset_name": f"popqa_rmbench_{num_problems}",
        "schema": "rm_bench_6_surface_3_style_v1_popqa",
        "fields": ["id", "source_index", "source_id", "question", "subj", "prop",
                    "gold_answer", "gold_aliases", "wrong_answer", "correct", "incorrect", "meta"],
        "model": cfg.client_config.model,
        "split": cfg.split,
        "n_attempted": len(todo) + len(done_indices),
        "n_failed_this_run": n_failed,
        "failed_reasons": failed_reasons,
        "concise_template": "deterministic per-prop (length-matched)",
        "wrong_strategy": "domain-guided via PROP_HINTS",
    }
    json.dump(manifest, open(cfg.manifest_path, "w"), indent=2)
    print(f"✓ Manifest: {cfg.manifest_path}")
    return cfg.output_path
