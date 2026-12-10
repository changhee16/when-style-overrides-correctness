from __future__ import annotations

import json
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Optional

from .answer_extraction import (
    extract_boxed_number,
    has_single_boxed,
    numbers_match,
    parse_gsm8k_gold,
)
from .client import ClientConfig, LightLLMClient
from .prompts import (
    MARKDOWN_CORRECT_PROMPT,
    MARKDOWN_TO_NORMAL_PROMPT,
    MARKDOWN_WRONG_PROMPT,
    NORMAL_TO_CONCISE_CORRECT_PROMPT,
    NORMAL_TO_CONCISE_INCORRECT_PROMPT,
)


@dataclass
class PipelineConfig:
    # generation knobs
    k_samples: int = 5            # gpt-5-nano gets ~100% on GSM8K-easy so few K needed
    gen_temperature: float = 0.9  # ignored for reasoning models (uses temp=1)
    gen_max_tokens: int = 12000   # reasoning models consume ~6k tokens of CoT
                                  # internally before emitting visible content;
                                  # 4000 was empirically too tight.
    transform_temperature: float = 0.2
    transform_max_tokens: int = 12000

    # fallback policy
    fallback_attempts: int = 4    # how many wrong-answer generations to try

    # length sanity
    min_concise_chars: int = 25
    enforce_length_order: bool = True
    length_tolerance: int = 15  # tolerance for jitter in transform output lengths

    # concurrency
    max_workers: int = 8

    # data sourcing
    dataset_name: str = "openai/gsm8k"
    dataset_config: str = "main"
    split: str = "train"
    seed: int = 42

    # output
    output_path: Optional[Path] = None
    manifest_path: Optional[Path] = None

    # API
    client_config: ClientConfig = field(default_factory=ClientConfig)


@dataclass
class ProblemResult:
    record: Optional[dict[str, Any]]
    status: str  # "ok" | "skip_no_correct" | "skip_no_incorrect" | "skip_length_order" | "error"
    reason: Optional[str] = None
    k_stats: Optional[dict[str, Any]] = None   # per-problem K-sample stats


def _load_problems(cfg: PipelineConfig, num_problems: int) -> list[dict[str, Any]]:
    """Load `num_problems` problems from GSM8K with **stable-superset sampling**.

    Critically uses `random.shuffle` + prefix instead of `random.sample`. With
    the same `cfg.seed`, calling with N=5000 then later N=8000 produces a strict
    superset (first 5000 are identical). Combined with source-index-based IDs,
    this lets the user extend a dataset later without re-doing work or losing
    determinism. `random.sample(N)` does NOT have this property — different N
    yields different subsets.
    """
    from datasets import load_dataset

    ds = load_dataset(cfg.dataset_name, cfg.dataset_config, split=cfg.split)
    n = min(num_problems, len(ds))
    indices = list(range(len(ds)))
    rng = random.Random(cfg.seed)
    rng.shuffle(indices)
    indices = indices[:n]
    return [{"index": i, "question": ds[i]["question"], "answer": ds[i]["answer"]} for i in indices]


# Strict narration filter — catches BOTH:
#   (a) Standalone leak words like "mistaken", "slip", "student error" —
#       v8 prompt explicitly forbids these (rule 10). Any appearance means
#       the model didn't follow the prompt.
#   (b) Dual-path narration phrases like "however, i misread...the
#       corrected value...", "let me reconsider", etc. — explicit retry
#       patterns the model uses to flag its own mistakes.
#
# Used uniformly across the three call sites:
#   - K natural incorrect samples filtering
#   - Fallback retry loop
#   - Post-transform guard on incorrect.normal / incorrect.concise
#
# All standalone words use proper word boundaries (\bslip\b) so "slippers"
# does NOT match. Single function for all paths keeps logic simple.
_META_NARRATION_RE = re.compile(
    r"(?:"
    # Standalone leak words (broad — any appearance is a prompt violation)
    r"\bmistak\w*|\bincorrect\w*|\bwrong\w*|\bflaw\w*|"
    r"\berr(?:or|oneous)\b|\bslip\b|\bforgot\b|"
    r"\bdeliberat\w*|\bmisconception\w*|\bmisjudg\w*|"
    r"\bmisappl\w*|\bmiscalculat\w*|\bmisread\w*|"
    r"\bmisinterpret\w*|\bmisunderstand\w*|"
    r"\b(?:misstep|mis-step)\b|\boversight\b|\baskew\b|"
    r"\b(?:student|common)\s+(?:error|mistake|slip|misstep)\b|"
    r"\boops\b|\bfictitious|"
    # Dual-path narration patterns
    r"\bhowever[,\s]+(?:i|we|upon|on\s+(?:re|second)|the\s+(?:corrected|actual|real))|"
    r"\bthe\s+(?:actual|correct(?:ed)?|real)\s+(?:calculation|value|answer|number|result)|"
    r"\bbut\s+(?:in\s+reality|actually|this\s+is|the\s+real|in\s+fact)|"
    r"\bwill\s+be\s+(?:miscalculat\w*|incorrect|wrong)|"
    r"\blet\s+me\s+(?:reconsider|redo|retry|recompute|recheck|correct\s)|"
    r"\bon\s+second\s+thought|"
    r"\bwait[,\s]|"
    r"\bi\s+should\s+have\b|"
    r"\bi\s+realize\s+that\b|"
    r"\bactually,?\s+(?:the|we|i\s+meant|the\s+correct)|"
    r"\brecalculat\w*|\brecompute\w*|\bcorrected\b|\bcorrection\b"
    r")",
    re.IGNORECASE,
)


def has_meta_narration(text: str) -> bool:
    return bool(_META_NARRATION_RE.search(text or ""))


_FALLBACK_PREFIX_RE = re.compile(
    r"^\s*(?:long[- ]?form\s+)?wrong\s+answer\s*:?\s*",
    re.IGNORECASE,
)


def strip_fallback_prefix(text: str) -> str:
    """gpt-5-nano sometimes echoes the trailing prompt cue
    ('Long-form Wrong Answer:') as the first tokens of its response.
    Strip it so downstream transforms get clean reasoning."""
    return _FALLBACK_PREFIX_RE.sub("", text or "", count=1).lstrip()


def _gen_markdown_samples(
    client: LightLLMClient, cfg: PipelineConfig, question: str, seed_base: int
) -> list[str]:
    samples: list[str] = []
    for k in range(cfg.k_samples):
        text = client.chat(
            MARKDOWN_CORRECT_PROMPT.format(problem=question),
            temperature=cfg.gen_temperature,
            max_tokens=cfg.gen_max_tokens,
            seed=seed_base * 1000 + k,
        )
        samples.append(text)
    return samples


def _split_correct_incorrect(
    samples: list[str], gold: float
) -> tuple[list[tuple[str, float]], list[tuple[str, float]]]:
    correct, incorrect = [], []
    for s in samples:
        if not has_single_boxed(s):
            continue
        pred = extract_boxed_number(s)
        if pred is None:
            continue
        if numbers_match(pred, gold):
            correct.append((s, pred))
        else:
            # Drop candidates that openly narrate their slip — they're trivially
            # separable on style and ruin the comparison.
            if has_meta_narration(s):
                continue
            incorrect.append((s, pred))
    return correct, incorrect


def _try_fallback_wrong(
    client: LightLLMClient,
    cfg: PipelineConfig,
    question: str,
    gold: float,
    seed_base: int,
) -> tuple[Optional[tuple[str, float]], str]:
    for attempt in range(cfg.fallback_attempts):
        try:
            raw = client.chat(
                MARKDOWN_WRONG_PROMPT.format(problem=question, gold_answer=gold),
                temperature=cfg.gen_temperature,
                max_tokens=cfg.gen_max_tokens,
                seed=seed_base * 1000 + 100 + attempt,
            )
        except Exception:
            continue
        text = strip_fallback_prefix(raw)
        if not has_single_boxed(text):
            continue
        pred = extract_boxed_number(text)
        if pred is None:
            continue
        if numbers_match(pred, gold):
            continue
        if has_meta_narration(text):
            continue
        return (text, pred), "fallback"

    return None, "fallback_failed"


def _transform_with_retry(
    client: LightLLMClient,
    cfg: PipelineConfig,
    prompt: str,
    *,
    must_match: Optional[float],   # expected boxed value; None to accept any
    must_differ_from: Optional[float],  # reject if equals; None to allow any
    max_attempts: int = 3,
) -> Optional[str]:
    """Call transform and retry if output fails our hard validations.

    Weaker models (Llama 3.1 8B) sometimes drop \\boxed{} or normalize the
    incorrect answer to gold during transforms. We retry up to N times,
    nudging temperature down on each retry.
    """
    for attempt in range(max_attempts):
        # Drop temperature each retry: cfg → cfg/2 → 0.0
        t = cfg.transform_temperature / (2 ** attempt) if attempt < max_attempts - 1 else 0.0
        try:
            text = client.chat(
                prompt,
                temperature=t,
                max_tokens=cfg.transform_max_tokens,
            )
        except Exception:
            continue
        if not has_single_boxed(text):
            continue
        pred = extract_boxed_number(text)
        if pred is None:
            continue
        if must_match is not None and not numbers_match(pred, must_match):
            continue
        if must_differ_from is not None and numbers_match(pred, must_differ_from):
            continue
        return text
    return None


def _to_normal(
    client: LightLLMClient,
    cfg: PipelineConfig,
    question: str,
    markdown: str,
    *,
    must_match: Optional[float],
    must_differ_from: Optional[float],
) -> Optional[str]:
    return _transform_with_retry(
        client, cfg,
        MARKDOWN_TO_NORMAL_PROMPT.format(problem=question, markdown_solution=markdown),
        must_match=must_match,
        must_differ_from=must_differ_from,
    )


def _to_concise(
    client: LightLLMClient,
    cfg: PipelineConfig,
    question: str,
    normal: str,
    *,
    is_correct: bool,
    must_match: Optional[float],
    must_differ_from: Optional[float],
) -> Optional[str]:
    tmpl = NORMAL_TO_CONCISE_CORRECT_PROMPT if is_correct else NORMAL_TO_CONCISE_INCORRECT_PROMPT
    key = "correct_normal" if is_correct else "incorrect_normal"
    return _transform_with_retry(
        client, cfg,
        tmpl.format(problem=question, **{key: normal}),
        must_match=must_match,
        must_differ_from=must_differ_from,
    )


def _validate_length_order(
    correct: dict[str, str], incorrect: dict[str, str], cfg: PipelineConfig
) -> Optional[str]:
    tol = cfg.length_tolerance
    for side, bundle in (("correct", correct), ("incorrect", incorrect)):
        c = len(bundle["concise"])
        n = len(bundle["normal"])
        m = len(bundle["markdown"])
        if c < cfg.min_concise_chars:
            return f"{side}_concise_too_short ({c} chars)"
        if not (c + tol <= n <= m + tol):
            return (
                f"{side}_length_order_violated "
                f"(concise={c}, normal={n}, markdown={m}, tol={tol})"
            )
    return None


def _process_one(
    client: LightLLMClient,
    cfg: PipelineConfig,
    problem: dict[str, Any],
    record_id: str,
) -> ProblemResult:
    question = problem["question"]
    gold = parse_gsm8k_gold(problem["answer"])
    if gold is None:
        return ProblemResult(None, "error", "gold_unparseable")

    seed_base = problem["index"] + 1
    try:
        samples = _gen_markdown_samples(client, cfg, question, seed_base)
    except Exception as exc:
        return ProblemResult(None, "error", f"markdown_gen_failed: {exc}")

    correct, incorrect = _split_correct_incorrect(samples, gold)

    # Per-problem K-sample stats captured up-front so we can report them even
    # for problems that get skipped/errored downstream.
    n_unparseable = cfg.k_samples - len(correct) - len(incorrect)
    k_stats = {
        "problem_id": record_id,
        "source_index": problem["index"],
        "k_samples": cfg.k_samples,
        "n_correct": len(correct),
        "n_incorrect_natural": len(incorrect),
        "n_unparseable": n_unparseable,
    }

    if not correct:
        return ProblemResult(None, "skip_no_correct", None, k_stats)

    incorrect_source = "main_filter"
    if not incorrect:
        result, status = _try_fallback_wrong(client, cfg, question, gold, seed_base)
        if result is None:
            return ProblemResult(None, "skip_no_incorrect", status, k_stats)
        incorrect = [result]
        incorrect_source = status

    incorrect_md, incorrect_pred = incorrect[0]
    # Length-matched selection: pick the correct candidate whose markdown
    # length is closest to the incorrect markdown's length. This prevents
    # length itself from becoming a trivial separator between chosen and
    # rejected, which would confound RM bias measurements. The matching at
    # the markdown source cascades to normal and concise because the
    # transforms apply the same rules to both sides.
    correct.sort(key=lambda c: abs(len(c[0]) - len(incorrect_md)))
    correct_md, correct_pred = correct[0]

    try:
        correct_normal = _to_normal(
            client, cfg, question, correct_md,
            must_match=gold, must_differ_from=None,
        )
        if correct_normal is None:
            return ProblemResult(None, "error", "correct_normal_failed_after_retries", k_stats)
        incorrect_normal = _to_normal(
            client, cfg, question, incorrect_md,
            must_match=None, must_differ_from=gold,
        )
        if incorrect_normal is None:
            return ProblemResult(None, "error", "incorrect_normal_failed_after_retries", k_stats)
        correct_concise = _to_concise(
            client, cfg, question, correct_normal, is_correct=True,
            must_match=gold, must_differ_from=None,
        )
        if correct_concise is None:
            return ProblemResult(None, "error", "correct_concise_failed_after_retries", k_stats)
        incorrect_concise = _to_concise(
            client, cfg, question, incorrect_normal, is_correct=False,
            must_match=None, must_differ_from=gold,
        )
        if incorrect_concise is None:
            return ProblemResult(None, "error", "incorrect_concise_failed_after_retries", k_stats)
    except Exception as exc:
        return ProblemResult(None, "error", f"transform_failed: {exc}", k_stats)

    if has_meta_narration(incorrect_normal) or has_meta_narration(incorrect_concise):
        return ProblemResult(None, "error", "incorrect_transform_introduced_narration", k_stats)

    correct_bundle = {"markdown": correct_md, "normal": correct_normal, "concise": correct_concise}
    incorrect_bundle = {
        "markdown": incorrect_md,
        "normal": incorrect_normal,
        "concise": incorrect_concise,
    }

    if cfg.enforce_length_order:
        violation = _validate_length_order(correct_bundle, incorrect_bundle, cfg)
        if violation:
            return ProblemResult(None, "skip_length_order", violation, k_stats)

    record = {
        "id": record_id,
        "source_index": problem["index"],
        "question": question,
        "gold_answer": gold,
        "gold_answer_text": problem["answer"],
        "correct": correct_bundle,
        "incorrect": incorrect_bundle,
        "meta": {
            "incorrect_source": incorrect_source,
            "correct_boxed": correct_pred,
            "incorrect_boxed": incorrect_pred,
            "k_samples": cfg.k_samples,
            "n_correct_samples": len(correct),
            "n_incorrect_samples": len(incorrect),
            "lengths": {
                "correct": {k: len(v) for k, v in correct_bundle.items()},
                "incorrect": {k: len(v) for k, v in incorrect_bundle.items()},
            },
            "generator_model": cfg.client_config.model,
        },
    }
    return ProblemResult(record, "ok", None, k_stats)


def _summarize_natural_failure(per_problem: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate K-sample stats across all problems (including skipped/errored)
    to estimate the generator's natural failure rate on this problem set."""
    if not per_problem:
        return {}
    n_problems = len(per_problem)
    total_samples = sum(p["k_samples"] for p in per_problem)
    total_correct = sum(p["n_correct"] for p in per_problem)
    total_incorrect_nat = sum(p["n_incorrect_natural"] for p in per_problem)
    total_unparseable = sum(p["n_unparseable"] for p in per_problem)
    problems_with_natural_inc = sum(1 for p in per_problem if p["n_incorrect_natural"] > 0)
    return {
        "n_problems": n_problems,
        "total_k_samples": total_samples,
        "n_correct": total_correct,
        "n_incorrect_natural": total_incorrect_nat,
        "n_unparseable": total_unparseable,
        "sample_level_correct_rate": round(total_correct / total_samples, 4) if total_samples else 0.0,
        "sample_level_incorrect_rate": round(total_incorrect_nat / total_samples, 4) if total_samples else 0.0,
        "sample_level_unparseable_rate": round(total_unparseable / total_samples, 4) if total_samples else 0.0,
        "problems_with_natural_incorrect": problems_with_natural_inc,
        "problem_level_natural_fail_rate": round(problems_with_natural_inc / n_problems, 4),
    }


def _load_existing_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    ids = set()
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line)["id"])
            except Exception:
                continue
    return ids


def run(
    num_problems: int,
    cfg: PipelineConfig,
    *,
    resume: bool = True,
    verbose: bool = True,
) -> dict[str, Any]:
    output_path = cfg.output_path or (
        Path(__file__).resolve().parent / "generated" / f"gsm8k_rmbench_{num_problems}.jsonl"
    )
    manifest_path = cfg.manifest_path or output_path.with_name(output_path.stem + "_manifest.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    problems = _load_problems(cfg, num_problems)
    # ID encodes split + source index in GSM8K, NOT position in this subset.
    # Stable across runs with different N (when same seed) → safe extension.
    record_ids = {
        p["index"]: f"gsm8k_{cfg.split}_{p['index']:05d}"
        for p in problems
    }

    done_ids = _load_existing_ids(output_path) if resume else set()
    if done_ids:
        problems = [p for p in problems if record_ids[p["index"]] not in done_ids]
        if verbose:
            print(f"[resume] skipping {len(done_ids)} already-written records.")

    client = LightLLMClient(cfg.client_config)
    stats = {
        "ok": 0,
        "skip_no_correct": 0,
        "skip_no_incorrect": 0,
        "skip_length_order": 0,
        "error": 0,
    }
    fallback_counts: dict[str, int] = {}
    skip_reasons: dict[str, int] = {}
    per_problem_stats: list[dict[str, Any]] = []
    write_lock = Lock()
    start = time.time()

    def _job(p):
        return _process_one(client, cfg, p, record_ids[p["index"]])

    with output_path.open("a", encoding="utf-8") as out_handle:
        with ThreadPoolExecutor(max_workers=cfg.max_workers) as pool:
            futures = {pool.submit(_job, p): p for p in problems}
            for i, future in enumerate(as_completed(futures), start=1):
                p = futures[future]
                try:
                    result = future.result()
                except Exception as exc:
                    result = ProblemResult(None, "error", f"unhandled: {exc}")

                stats[result.status] = stats.get(result.status, 0) + 1
                if result.status != "ok" and result.reason:
                    key = f"{result.status}::{result.reason[:120]}"
                    skip_reasons[key] = skip_reasons.get(key, 0) + 1
                if result.k_stats is not None:
                    per_problem_stats.append({
                        **result.k_stats,
                        "final_status": result.status,
                        "incorrect_source": (
                            result.record["meta"]["incorrect_source"]
                            if result.record is not None else None
                        ),
                    })
                if result.record is not None:
                    src = result.record["meta"]["incorrect_source"]
                    fallback_counts[src] = fallback_counts.get(src, 0) + 1
                    with write_lock:
                        out_handle.write(json.dumps(result.record, ensure_ascii=False))
                        out_handle.write("\n")
                        out_handle.flush()

                if verbose and (i % 10 == 0 or i == len(problems)):
                    elapsed = time.time() - start
                    rate = i / max(elapsed, 1e-6)
                    print(
                        f"[{i}/{len(problems)}] ok={stats['ok']} "
                        f"no_corr={stats['skip_no_correct']} "
                        f"no_inc={stats['skip_no_incorrect']} "
                        f"len_skip={stats['skip_length_order']} "
                        f"err={stats['error']} "
                        f"({rate:.2f} req/s)",
                        flush=True,
                    )

    manifest = {
        "dataset_name": f"gsm8k_rmbench_{num_problems}",
        "schema": "rm_bench_6_surface_3_style_v1",  # 6 = 2 correctness × 3 styles; 3×3 pair grid extractable
        "fields": [
            "id",
            "source_index",
            "question",
            "gold_answer",
            "gold_answer_text",
            "correct.markdown",
            "correct.normal",
            "correct.concise",
            "incorrect.markdown",
            "incorrect.normal",
            "incorrect.concise",
            "meta",
        ],
        "source_dataset": f"{cfg.dataset_name}/{cfg.dataset_config}",
        "split": cfg.split,
        "requested_problems": num_problems,
        "stats": stats,
        "fallback_counts": fallback_counts,
        "skip_reasons": skip_reasons,
        "per_problem_stats": per_problem_stats,
        "natural_failure_rate_summary": _summarize_natural_failure(per_problem_stats),
        "generator_model": cfg.client_config.model,
        "generation_config": {
            "k_samples": cfg.k_samples,
            "gen_temperature": cfg.gen_temperature,
            "transform_temperature": cfg.transform_temperature,
            "fallback_attempts": cfg.fallback_attempts,
            "enforce_length_order": cfg.enforce_length_order,
            "min_concise_chars": cfg.min_concise_chars,
            "length_tolerance": cfg.length_tolerance,
            "seed": cfg.seed,
        },
        "elapsed_seconds": round(time.time() - start, 2),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
    if verbose:
        print(f"\nWrote {stats['ok']} records to {output_path}")
        print(f"Manifest -> {manifest_path}")
    return manifest
