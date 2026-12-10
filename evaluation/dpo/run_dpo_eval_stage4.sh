#!/bin/bash
#SBATCH --job-name=dpo_eval_stage4
#SBATCH --nodes=1
#SBATCH --exclude=master
#SBATCH --time=0-08:00:00
#SBATCH --output=${REPO_ROOT}/logs/%j_%x.out
#SBATCH --error=${REPO_ROOT}/logs/%j_%x.err
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#
# AlpacaEval 2 + MT-Bench generation and judging for one DPO arm, written into
# the results/dpo_v2 tree. Same scripts as the 2026-06 stage 4 run, so the
# numbers stay comparable; only the paths and the policy model differ.
#
# Judge stays gpt-4o on purpose: the AlpacaEval metric is logprob-weighted, and
# the gpt-5 / o-series models on the gateway do not return logprobs (which would
# silently degrade the weighted win rate to a discrete one). It also keeps the
# arms comparable with the June run, which used gpt-4o.
#
# Env vars:
#   DATASET      llama3 | gemma2                (required; selects the policy)
#   RM           fairx                          (default fairx)
#   ARM          arm directory name, or "sft" for the untuned policy
#   JUDGE_MODEL  judge id on the gateway        (default gpt-4o)
#   SKIP_GEN     1 = reuse existing generations (default 1)
#   PARALLEL     judge concurrency              (default 8)
#
# Example:
#   DATASET=llama3 ARM=base sbatch --gres=gpu:PRO6000:1 evaluation/dpo/run_dpo_eval_stage4.sh
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
set -euo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
source ${CONDA_SH}
conda activate reward_model
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
[ -f .env ] && { set -a; source .env; set +a; }

: "${DATASET:?Need DATASET=llama3|gemma2}"
: "${ARM:?Need ARM=<arm directory name>|sft}"
RM="${RM:-fairx}"
JUDGE_MODEL="${JUDGE_MODEL:-gpt-4o}"
SKIP_GEN="${SKIP_GEN:-1}"
PARALLEL="${PARALLEL:-8}"

case "$DATASET" in
  llama3) POLICY="llama3-8b-instruct"; POLICY_MODEL="meta-llama/Meta-Llama-3-8B-Instruct" ;;
  gemma2) POLICY="gemma2-9b-it";       POLICY_MODEL="google/gemma-2-9b-it" ;;
  *) echo "unknown DATASET=$DATASET" >&2; exit 1 ;;
esac
case "$RM" in
  fairx)   RM_DIR="fsfairx-llama3-rm-v0.1" ;;
  skyqwen) RM_DIR="skywork-reward-v2-qwen3-8b" ;;
  *) echo "unknown RM=$RM" >&2; exit 1 ;;
esac

OUT_DIR="results/dpo_v2/eval/${POLICY}/${RM_DIR}/${ARM}"
mkdir -p "$OUT_DIR"
ALPACA_ANS="$OUT_DIR/alpaca_eval_answers.json"
MT_ANS="$OUT_DIR/mt_bench_answers.jsonl"

LORA_ARG=()
if [ "$ARM" != "sft" ]; then
    LORA="results/dpo_v2/trained/${POLICY}/${RM_DIR}/${ARM}"
    [ -f "$LORA/adapter_model.safetensors" ] || { echo "missing adapter: $LORA" >&2; exit 1; }
    LORA_ARG=(--lora-path "$LORA")
fi

# === 1. generate ===
SKIP_FLAGS=()
if [ "$SKIP_GEN" = "1" ]; then
    [ -f "$ALPACA_ANS" ] && SKIP_FLAGS+=(--skip-alpaca)
    [ -f "$MT_ANS" ]     && SKIP_FLAGS+=(--skip-mtbench)
fi
if [ "${#SKIP_FLAGS[@]}" -eq 2 ]; then
    echo "both generation files exist; skipping generation"
else
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
    python evaluation/dpo/dpo_eval_gen_answers.py \
        --base-model "$POLICY_MODEL" \
        "${LORA_ARG[@]}" \
        --run-name "$ARM" \
        --out-dir "$OUT_DIR" \
        --gpu-memory-utilization 0.85 \
        "${SKIP_FLAGS[@]}"
fi

# === 2. judge AlpacaEval 2 (logprob-weighted, gpt4 baseline reference) ===
echo ""
echo "=== judging AlpacaEval ($JUDGE_MODEL) ==="
python evaluation/dpo/dpo_eval_judge_alpaca.py \
    --answer-file "$ALPACA_ANS" \
    --out-file "$OUT_DIR/alpaca_eval_judged.jsonl" \
    --summary-file "$OUT_DIR/alpaca_eval_summary.json" \
    --model "$JUDGE_MODEL" \
    --parallel "$PARALLEL"

# === 3. judge MT-Bench ===
echo ""
echo "=== judging MT-Bench ($JUDGE_MODEL) ==="
python evaluation/dpo/dpo_eval_judge_mtbench.py \
    --answer-file "$MT_ANS" \
    --out-file "$OUT_DIR/mt_bench_judged.jsonl" \
    --model "$JUDGE_MODEL" \
    --parallel "$PARALLEL"

echo ""
echo "✓ stage 4 done for $ARM ($JUDGE_MODEL) -> $OUT_DIR"
