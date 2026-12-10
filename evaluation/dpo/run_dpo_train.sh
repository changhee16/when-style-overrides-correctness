#!/bin/bash
#SBATCH --job-name=dpo_v2_train
#SBATCH --nodes=1
#SBATCH --exclude=master
#SBATCH --time=1-00:00:00
#SBATCH --output=${REPO_ROOT}/logs/%j_%x.out
#SBATCH --error=${REPO_ROOT}/logs/%j_%x.err
#SBATCH --mem=16G
#SBATCH --cpus-per-task=2
#
# DPO training for one arm.  Storage layout:
#   pairs   results/dpo_v2/pairs/<policy>/<rm>/<arm>/pairs_*.jsonl
#   output  results/dpo_v2/trained/<policy>/<rm>/<arm>/
#
# Env vars:
#   DATASET   llama3 | gemma2        (required; selects the matching policy model)
#   RM        fairx | skyqwen | hs3   (default fairx; no skywork_llama arm was trained)
#   ARM       arm directory name     (required, e.g. blend_lb0p7_L30_a0p03)
#   PAIRS     pairs file basename    (default pairs_n20000_seed42.jsonl)
#   MAXPAIRS  extra cap on pairs     (default empty)
#   BETA/LR/EPOCHS/BATCH/ACCUM       DPO hyperparameters (defaults = 2026-06 run)
#   NGPU      >1 launches torchrun DDP (default 1)
#   NO_GRAD_CKPT  1 = disable gradient checkpointing (96GB cards only)
#   PRE_BS    batch size of the reference log-prob precompute pass (default 16)
#
# Example:
#   DATASET=llama3 ARM=base sbatch --gres=gpu:PRO6000:1 evaluation/dpo/run_dpo_train.sh
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
set -euo pipefail
PROJECT_ROOT="${REPO_ROOT}"
cd "$PROJECT_ROOT"
source ${CONDA_SH}
conda activate reward_model
export PYTHONPATH="$PROJECT_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
[ -f .env ] && { set -a; source .env; set +a; }

: "${DATASET:?Need DATASET=llama3|gemma2}"
: "${ARM:?Need ARM=<arm directory name>}"
RM="${RM:-fairx}"
PAIRS="${PAIRS:-pairs_n20000_seed42.jsonl}"
BETA="${BETA:-0.1}"; LR="${LR:-5e-6}"; EPOCHS="${EPOCHS:-1.0}"
BATCH="${BATCH:-2}"; ACCUM="${ACCUM:-8}"
NGPU="${NGPU:-1}"
MAXPAIRS="${MAXPAIRS:-}"
NO_GRAD_CKPT="${NO_GRAD_CKPT:-0}"
PRE_BS="${PRE_BS:-16}"

# policy model = the model that generated the responses in that dataset (on-policy)
case "$DATASET" in
  llama3) POLICY="llama3-8b-instruct"; POLICY_MODEL="meta-llama/Meta-Llama-3-8B-Instruct"
          ATTN="sdpa" ;;
  # Gemma-2 uses attention logit soft-capping, so it needs eager attention.
  # That plus 9B parameters puts it over a 48GB card even with gradient
  # checkpointing on (observed: OOM asking for a further 12-14GB), so submit
  # gemma2 arms with --gres=gpu:PRO6000:1 (96GB), never a bare --gres=gpu:1.
  gemma2) POLICY="gemma2-9b-it";       POLICY_MODEL="google/gemma-2-9b-it"
          ATTN="eager" ;;
  *) echo "unknown DATASET=$DATASET" >&2; exit 1 ;;
esac
case "$RM" in
  fairx)   RM_DIR="fsfairx-llama3-rm-v0.1" ;;
  skyqwen) RM_DIR="skywork-reward-v2-qwen3-8b" ;;
  hs3)     RM_DIR="helpsteer3-llama-3.1-8b" ;;
  *) echo "unknown RM=$RM" >&2; exit 1 ;;
esac

PAIRS_FILE="results/dpo_v2/pairs/${POLICY}/${RM_DIR}/${ARM}/${PAIRS}"
OUT_DIR="results/dpo_v2/trained/${POLICY}/${RM_DIR}/${ARM}"
[ -f "$PAIRS_FILE" ] || { echo "missing pairs file: $PAIRS_FILE" >&2; exit 1; }
mkdir -p "$OUT_DIR"

ARGS=(--pairs-input "$PAIRS_FILE"
      --policy-model "$POLICY_MODEL"
      --out-dir "$OUT_DIR"
      --beta "$BETA" --lr "$LR" --epochs "$EPOCHS"
      --batch-size "$BATCH" --grad-accum "$ACCUM"
      --lora-r 16 --lora-alpha 32
      --attn-impl "$ATTN" --precompute-ref
      --precompute-ref-batch-size "$PRE_BS")
# NOTE: --group-by-length is unusable here. TRL's DPO dataset stores
# prompt_input_ids / chosen_input_ids / rejected_input_ids, while
# transformers' LengthGroupedSampler insists on an "input_ids" key and raises.
[ -n "$MAXPAIRS" ] && ARGS+=(--max-pairs "$MAXPAIRS")
[ "$NO_GRAD_CKPT" = "1" ] && ARGS+=(--no-grad-ckpt)

echo "policy=$POLICY_MODEL rm=$RM_DIR arm=$ARM pairs=$PAIRS_FILE ngpu=$NGPU"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

if [ "$NGPU" -gt 1 ]; then
    torchrun --nproc_per_node="$NGPU" evaluation/dpo/dpo_train.py "${ARGS[@]}"
else
    python evaluation/dpo/dpo_train.py "${ARGS[@]}"
fi
