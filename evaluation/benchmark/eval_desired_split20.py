#!/usr/bin/env python3
"""Two-phase 20/80 evaluation for the desired-direction arm -- a val-only sweep to save GPU time.

The existing (fullhs3 desired) run scored the full RM-Bench x full lambda
grid, but here:
  phase 1: score **only RM-Bench val 20%** over the full lambda grid (same
           as the other arms: -0.3...-2.0)
  select : selection_protocol.select (the sequential-relaxation gate, the
           single canonical rule) -- base is also scored on val in the same
           run and used as the gate's reference
  phase 2: score only the selected lambda on RM-Bench test 80% + all of
           RewardBench-2

The adapter is a head-patched copy ({model}_desired_{arm}_headpatched --
replaces the score head with base's, guaranteeing lambda=0 == base. The
one-off script that produced this checkpoint is not part of this release;
only the resulting checkpoint is consumed here).

Output (matches split20_table.py's des-arm convention):
  results/projection_eval/{model}_desired_cross_orth_svd_{arm}_rmbench_rmbench.raw.jsonl
    -- base(val) + all lambdas(val) + the selected lambda(test) rows
  results/projection_eval/{model}_desired_cross_orth_svd_{arm}_rb2_rb2.raw.jsonl
    -- rows for the selected lambda
  .../{model}_desired_cross_orth_svd_selection.json -- pick/tolerance summary

Usage:
  python evaluation/benchmark/eval_desired_split20.py --model skywork_llama
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
PROJECT_ROOT = str(ROOT)

from datasets import load_dataset
from peft import PeftModel
from transformers import AutoTokenizer

from rm_training.reward_model import RewardModel
from evaluation.benchmark.eval_cross_orth_projection import (
    get_orig_scaling, score_rb2, score_rmbench, set_adapter_scaling,
)
from common.selection_protocol import format_pres, load_split, macro_on, prompt_cells, select

PE = Path(PROJECT_ROOT) / "results/projection_eval"
CKPT = Path(PROJECT_ROOT) / "results/checkpoints"

_QWEN_STEM = "_Skywork_Skywork-Reward-V2-Qwen3-8B_gsm8k_rmbench_train_clean_freeze"
_SKYWORK_STEM = "_Skywork_Skywork-Reward-V2-Llama-3_1-8B_gsm8k_rmbench_train_clean_freeze"
_FULLHS3_STEM = "_fullhs3_gsm8k_rmbench_train_clean_freeze"

# preset: base HF RM + per-arm adapter path + lambda grid + output stem.
# The des preset uses headpatched desired adapters (negative lambda = add desired);
# the und preset uses freeze adapters (positive lambda = subtract undesired) -- the
# sign convention matches eval_cross_orth.
PRESETS = {
    "grm_gemma2_des": {
        # desired-route adapters were trained with the score head already frozen,
        # so no headpatch copy is needed here (unlike the undesired-route presets below).
        "base": "Ray2333/GRM-Gemma2-2B-rewardmodel-ft",
        "arms": {
            "style": str(CKPT / "desired_style_lora_gsm8k_Ray2333_GRM-Gemma2-2B-rewardmodel-ft_gsm8k_rmbench_train_clean"),
            "corr": str(CKPT / "desired_correctness_lora_gsm8k_Ray2333_GRM-Gemma2-2B-rewardmodel-ft_gsm8k_rmbench_train_clean"),
            "cross": str(CKPT / "desired_cross_lora_gsm8k_Ray2333_GRM-Gemma2-2B-rewardmodel-ft_gsm8k_rmbench_train_clean"),
            "orth_style": str(CKPT / "grm_gemma2_desired_cross_orth_style"),
        },
        "lams": [-0.1, -0.2, -0.3, -0.5, -0.7, -1.0, -1.5, -2.0, -3.0, -4.0, -5.0, -6.0],
        "stem": "grm_gemma2_desired_cross_orth_svd",
    },
    "fairx": {
        "base": "sfairXC/FsfairX-LLaMA3-RM-v0.1",
        "arms": {**{a: str(CKPT / f"fairx_desired_{a}_headpatched") for a in ("style", "corr", "cross")},
                  "orth_style": str(CKPT / "fairx_desired_cross_orth_style")},
        "lams": [-0.1, -0.2, -0.3, -0.5, -0.7, -1.0, -1.5, -2.0, -3.0, -4.0, -5.0, -6.0],
        "stem": "fairx_desired_cross_orth_svd",
    },
    "skywork_llama": {
        "base": "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
        "arms": {**{a: str(CKPT / f"skywork_llama_desired_{a}_headpatched") for a in ("style", "corr", "cross")},
                  "orth_style": str(CKPT / "skywork_llama_desired_cross_orth_style")},
        "lams": [-0.1, -0.2, -0.3, -0.5, -0.7, -1.0, -1.5, -2.0, -3.0, -4.0, -5.0, -6.0],
        "stem": "skywork_llama_desired_cross_orth_svd",
    },
    "skywork_qwen": {
        "base": "Skywork/Skywork-Reward-V2-Qwen3-8B",
        "arms": {**{a: str(CKPT / f"skywork_qwen_desired_{a}_headpatched") for a in ("style", "corr", "cross")},
                  "orth_style": str(CKPT / "skywork_qwen_desired_cross_orth_style")},
        "lams": [-0.1, -0.2, -0.3, -0.5, -0.7, -1.0, -1.5, -2.0, -3.0, -4.0, -5.0, -6.0],
        "stem": "skywork_qwen_desired_cross_orth_svd",
    },
    "grm_gemma2_und": {
        # A non-Llama backbone (Gemma2-2B), trained with the score head frozen;
        # orth = compute_lora_svd_projection(grm_gemma2_freeze)
        "base": "Ray2333/GRM-Gemma2-2B-rewardmodel-ft",
        "arms": {
            "corr": str(CKPT / "correctness_lora_gsm8k_Ray2333_GRM-Gemma2-2B-rewardmodel-ft_gsm8k_rmbench_train_clean"),
            "cross": str(CKPT / "cross_lora_gsm8k_Ray2333_GRM-Gemma2-2B-rewardmodel-ft_gsm8k_rmbench_train_clean"),
            "orth_style": str(CKPT / "grm_gemma2_freeze_cross_orth_style"),
            "style": str(CKPT / "style_lora_gsm8k_Ray2333_GRM-Gemma2-2B-rewardmodel-ft_gsm8k_rmbench_train_clean"),
        },
        "lams": [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0],
        "stem": "grm_gemma2_cross_orth_svd",
    },
    "skywork_qwen_und": {
        "base": "Skywork/Skywork-Reward-V2-Qwen3-8B",
        "arms": {
            "corr": str(CKPT / f"correctness_lora_gsm8k{_QWEN_STEM}"),
            "cross": str(CKPT / f"cross_lora_gsm8k{_QWEN_STEM}"),
            "orth_style": str(CKPT / "skywork_qwen_freeze_cross_orth_style"),
            "orth_span": str(CKPT / "skywork_qwen_freeze_cross_orth_span"),
            "style": str(CKPT / f"style_lora_gsm8k{_QWEN_STEM}"),
        },
        "lams": [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0],
        "stem": "skywork_qwen_cross_orth_svd",
    },
    "fairx_und": {
        # The existing und raw data (204710-13/204794-99) was entirely scored on the
        # master (4090) -> re-scoring on A6000. The lambda grid matches the existing
        # 4090 full-sweep (keeps the candidate space unchanged).
        "base": "sfairXC/FsfairX-LLaMA3-RM-v0.1",
        "arms": {
            "corr": str(CKPT / "fairx_corr_headpatched"),
            "cross": str(CKPT / "fairx_cross_headpatched"),
            "orth_style": str(CKPT / "fairx_cross_orth_style"),
            "orth_span": str(CKPT / "fairx_cross_orth_span"),
            # style is a copy of the non-frozen-head checkpoint with its score head
            # replaced by the base model's (negligible drift, max|delta| ~7e-4), so it is
            # directly comparable to the frozen-head corr/cross checkpoints above.
            "style": str(CKPT / "fairx_style_headpatched"),
        },
        "lams": [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0],
        "stem": "fairx_cross_orth_svd",
    },
    "skywork_llama_und": {
        # The existing und raw data (204706-08/204794-98) was entirely scored on the
        # master (4090) -> re-scoring on A6000
        "base": "Skywork/Skywork-Reward-V2-Llama-3.1-8B",
        "arms": {
            "corr": str(CKPT / f"correctness_lora_gsm8k{_SKYWORK_STEM}"),
            "cross": str(CKPT / f"cross_lora_gsm8k{_SKYWORK_STEM}"),
            "orth_style": str(CKPT / "skywork_llama_freeze_cross_orth_style"),
            "orth_span": str(CKPT / "skywork_llama_freeze_cross_orth_span"),
            "style": str(CKPT / f"style_lora_gsm8k{_SKYWORK_STEM}"),
        },
        "lams": [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0],
        "stem": "skywork_llama_cross_orth_svd",
    },
    "fullhs3_des": {
        # The existing fullhs3 des rows are full-sweep raw data (scored on a mix of
        # 4090/PRO6000) -- replaced by this two-phase A6000 run. base is a LoRA
        # checkpoint (loaded by merging); the des adapter is headpatched (lambda=0 == base)
        "base": str(CKPT / "baseline_fullhs3_20260526_020124/checkpoint-5511"),
        "arms": {
            "style": str(CKPT / "desired_style_headpatched"),
            "corr": str(CKPT / "desired_correctness_headpatched"),
            "cross": str(CKPT / "desired_cross_headpatched"),
            # desired cross is orthogonal to desired style (head confirmed bit-identical to base, 2026-07-13)
            "orth_style": str(CKPT / "desired_freeze_cross_orth_style"),
        },
        "lams": [-0.1, -0.2, -0.3, -0.5, -0.7, -1.0, -1.5, -2.0, -3.0, -4.0, -5.0, -6.0],
        "stem": "fullhs3_desired_cross_orth_svd",
    },
    "fullhs3_und": {
        # base is a LoRA checkpoint (loaded by merging). The lambda grid matches the
        # earlier full sweep on a different GPU so the selected operating point's
        # candidate space is unchanged across re-scoring runs.
        "base": str(CKPT / "baseline_fullhs3_20260526_020124/checkpoint-5511"),
        "arms": {
            "corr": str(CKPT / f"correctness_lora_gsm8k{_FULLHS3_STEM}"),
            "cross": str(CKPT / f"cross_lora_gsm8k{_FULLHS3_STEM}"),
            "orth_style": str(CKPT / "fullhs3_freeze_cross_orth_style"),
            "style": str(CKPT / f"style_lora_gsm8k{_FULLHS3_STEM}"),
        },
        "lams": [-2.0, -1.5, -1.0, -0.7, -0.5, -0.3, 0.1, 0.2, 0.3,
                 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0],
        "stem": "fullhs3_cross_orth_svd",
    },
}


def cells_from_raw(path, tag):
    out = {}
    for l in open(path):
        r = json.loads(l)
        if r["method"] == tag:
            out[r["id"]] = (r["domain"], prompt_cells(r["score_chosen"], r["score_rejected"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(PRESETS), required=True)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--arms", nargs="+", default=None,
                    help="only a subset of the preset's arms (for splitting across parallel jobs)")
    ap.add_argument("--out-dir", default=str(PE),
                    help="raw output folder (for storing results separately per GPU type, e.g. results/a6000/projection_eval)")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preset = PRESETS[args.model]
    stem = preset["stem"]
    ARMS = tuple(args.arms) if args.arms else tuple(preset["arms"])
    unknown = set(ARMS) - set(preset["arms"])
    if unknown:
        sys.exit(f"unknown arms {unknown}; preset has {list(preset['arms'])}")
    LAMS = preset["lams"]
    val_ids, test_ids = load_split()
    val_set, test_set = set(val_ids), set(test_ids)

    rmb = load_dataset("THU-KEG/RM-Bench")["train"]
    val_ds = rmb.filter(lambda s: s["id"] in val_set)
    test_ds = rmb.filter(lambda s: s["id"] in test_set)
    rb2_ds = load_dataset("allenai/reward-bench-2", split="test")
    print(f"RM-Bench val {len(val_ds)} / test {len(test_ds)}; RB2 {len(rb2_ds)}")

    base = preset["base"]
    base_is_lora = Path(base).is_dir() and (Path(base) / "adapter_config.json").exists()
    if base_is_lora:
        from rm_training.config import ExperimentConfig
        base_name = RewardModel.get_base_model_from_checkpoint(base, ExperimentConfig().base_model_name)
    else:
        base_name = base
    tokenizer = AutoTokenizer.from_pretrained(base_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    print(f"Loading base RM: {base} (lora={base_is_lora})")
    rm = RewardModel.from_pretrained(base_model_name=base_name,
                                     lora_path=base if base_is_lora else None, device="cuda")
    if base_is_lora:
        rm.model = rm.model.merge_and_unload()
    arm_paths = {a: preset["arms"][a] for a in ARMS}
    first = True
    for name, path in arm_paths.items():
        print(f"Attaching adapter '{name}': {path}")
        if first:
            rm.model = PeftModel.from_pretrained(rm.model, path, adapter_name=name)
            first = False
        else:
            rm.model.load_adapter(path, adapter_name=name)
    for m in rm.model.modules():
        if hasattr(m, "lora_A") and hasattr(m, "scaling") and isinstance(m.scaling, dict):
            m._active_adapter = list(arm_paths.keys())
    orig_scaling = {a: get_orig_scaling(rm.model, a) for a in ARMS}
    print(f"Orig scalings: {orig_scaling}")

    def set_all(active_arm, lam):
        for a in ARMS:
            set_adapter_scaling(rm.model, a, orig_scaling[a] * (-lam) if a == active_arm else 0.0)

    rmb_paths = {a: out_dir / f"{stem}_{a}_rmbench_rmbench.raw.jsonl" for a in ARMS}
    rb2_paths = {a: out_dir / f"{stem}_{a}_rb2_rb2.raw.jsonl" for a in ARMS}
    rmb_w = {a: open(p, "w") for a, p in rmb_paths.items()}

    # -- phase 1: base + all lambdas, val 20% only --
    print("\n=== phase 1: val 20% sweep ===")
    set_all(None, 0.0)   # all adapter scalings 0 = base
    score_rmbench(rm, tokenizer, val_ds, args.max_length, "base", rmb_w[ARMS[0]])
    # copy the base rows into all three arm files (so each file is self-contained)
    rmb_w[ARMS[0]].flush()
    base_lines = [l for l in open(rmb_paths[ARMS[0]]) if json.loads(l)["method"] == "base"]
    for a in ARMS[1:]:
        rmb_w[a].writelines(base_lines)
        rmb_w[a].flush()

    for arm in ARMS:
        for lam in LAMS:
            set_all(arm, lam)
            tag = f"{arm}_lam{lam:+.2f}"
            print(f"--- val: {tag} ---")
            score_rmbench(rm, tokenizer, val_ds, args.max_length, tag, rmb_w[arm])

    # -- select (the canonical selection_protocol rule) --
    picks = {}
    base_cells = cells_from_raw(rmb_paths[ARMS[0]], "base")
    bv = macro_on(base_cells, val_ids)
    for arm in ARMS:
        sweep = {f"{arm}_lam{lam:+.2f}": cells_from_raw(rmb_paths[arm], f"{arm}_lam{lam:+.2f}")
                 for lam in LAMS}
        pick, tol_pp = select(sweep, bv, val_ids)
        picks[arm] = {"pick": pick, "tol_pp": tol_pp, "pres": format_pres(tol_pp),
                      "val": macro_on(sweep[pick], val_ids)}
        print(f"[select] {arm}: {pick} ({picks[arm]['pres']})")

    sel_suffix = ("_" + "_".join(ARMS)) if args.arms else ""
    sel_path = out_dir / f"{stem}_selection{sel_suffix}.json"
    sel_path.write_text(json.dumps({"base_val": bv, "picks": picks, "lams": LAMS,
                                     "adapters": arm_paths}, ensure_ascii=False, indent=1))

    # -- phase 2: only the selected lambda on test 80% + all of RB2 --
    print("\n=== phase 2: picked λ on test 80% + full RB2 ===")
    for arm in ARMS:
        pick = picks[arm]["pick"]
        lam = float(pick.split("lam")[1])
        set_all(arm, lam)
        print(f"--- test: {pick} ---")
        score_rmbench(rm, tokenizer, test_ds, args.max_length, pick, rmb_w[arm])
        with open(rb2_paths[arm], "w") as rb2_w:
            print(f"--- rb2: {pick} ---")
            score_rb2(rm, tokenizer, rb2_ds, args.max_length, pick, rb2_w)

    for w in rmb_w.values():
        w.close()
    meta = {"base": base, "model": args.model, "arms": arm_paths,
            "lams": LAMS, "orig_scaling": orig_scaling,
            "protocol": "two-phase: val20 sweep -> selection_protocol.select -> test80+RB2 at pick"}
    (out_dir / f"{stem}_meta{sel_suffix}.json").write_text(json.dumps(meta, indent=2))
    print(f"\n✓ done: {sel_path}")
    for arm in ARMS:
        print(f"  {arm}: {picks[arm]['pick']} ({picks[arm]['pres']})")


if __name__ == "__main__":
    main()
