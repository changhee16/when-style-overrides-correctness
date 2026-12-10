from __future__ import annotations

import argparse
from pathlib import Path

from .client import ClientConfig
from .pipeline import PipelineConfig, run


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m rm_popqa_dataset_builder",
        description="Build an RM-Bench style PopQA dataset with markdown/normal/concise variants.",
    )
    p.add_argument("--num-problems", type=int, default=10)
    p.add_argument("--output-path", type=Path, default=None)
    p.add_argument("--manifest-path", type=Path, default=None)

    p.add_argument("--model", type=str, default="gpt-4o-mini")
    p.add_argument("--base-url", type=str, default=None,
                   help="Optional OpenAI-compatible endpoint. Omit for the SDK default.")
    p.add_argument("--api-key-env", type=str, default="OPENAI_API_KEY")
    p.add_argument("--no-verify-ssl", dest="verify_ssl", action="store_false")
    p.set_defaults(verify_ssl=True)

    p.add_argument("--k-samples", type=int, default=5)
    p.add_argument("--gen-temperature", type=float, default=0.7)
    p.add_argument("--gen-max-tokens", type=int, default=2000)
    p.add_argument("--transform-temperature", type=float, default=0.2)
    p.add_argument("--transform-max-tokens", type=int, default=2000)

    p.add_argument("--fallback-attempts", type=int, default=4)
    p.add_argument("--min-concise-chars", type=int, default=5)
    p.add_argument("--max-concise-chars", type=int, default=400)

    p.add_argument("--max-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dataset-split", type=str, default="test")
    p.add_argument("--skip", type=int, default=0,
                    help="Skip first N problems of the shuffled list (for non-overlapping train/test splits).")
    p.add_argument("--mode", choices=["default", "b2", "b4"], default="default",
                    help="Generation mode: default | b2 (chained length) | b4 (skeleton)")

    p.add_argument("--no-resume", action="store_true")
    return p


def main() -> None:
    args = build_parser().parse_args()

    client_config = ClientConfig(
        model=args.model,
        base_url=args.base_url,
        api_key_env=args.api_key_env,
        verify_ssl=args.verify_ssl,
    )

    cfg = PipelineConfig(
        k_samples=args.k_samples,
        gen_temperature=args.gen_temperature,
        gen_max_tokens=args.gen_max_tokens,
        transform_temperature=args.transform_temperature,
        transform_max_tokens=args.transform_max_tokens,
        fallback_attempts=args.fallback_attempts,
        min_concise_chars=args.min_concise_chars,
        max_concise_chars=args.max_concise_chars,
        max_workers=args.max_workers,
        seed=args.seed,
        split=args.dataset_split,
        skip=args.skip,
        mode=args.mode,
        output_path=args.output_path,
        manifest_path=args.manifest_path,
        client_config=client_config,
    )

    if args.no_resume and cfg.output_path and cfg.output_path.exists():
        cfg.output_path.unlink()

    run(args.num_problems, cfg, resume=not args.no_resume)


if __name__ == "__main__":
    main()
