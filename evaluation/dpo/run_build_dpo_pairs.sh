#!/bin/bash
#SBATCH --job-name=build_pairs
#SBATCH --nodes=1
#SBATCH --exclude=master
#SBATCH --time=0-02:00:00
#SBATCH --output=${REPO_ROOT}/logs/%j_%x.out
#SBATCH --error=${REPO_ROOT}/logs/%j_%x.err
#SBATCH --mem=60G
#SBATCH --cpus-per-task=2
#
# Build per-arm DPO preference pairs from scored candidates (CPU only).
# The arm registry below is the single place where an arm's formula lives.
#
# Env vars:
#   DATASET   llama3 | gemma2      (required)
#   RM        fairx                (default fairx)
#   ARMS       base | ta | all | baselines | router   (default all)
#               base      = arms that need only the base pass (base/probe/blend)
#               ta        = arms that additionally need the TA pass
#               baselines = published length-debiasing arms only (LP / RC-LWR)
#               router    = one Copeland router arm, chosen by ROUTER_GATE
#   ROUTER_GATE blend | probe      (default blend; ARMS=router only)
#   NPROMPTS  subsample size       (default 20000)
#   SEED      subsample seed       (default 42)
#
# The LP / RC-LWR baselines are derived from the raw reward and the response
# length alone, so they are per-RM constants rather than per-arm formulas and
# live in the same registry. Alphas are the authors' defaults plus the RM-Bench
# val20 optimum for that RM -- never tuned on anything downstream.
#
# The prompt subset is frozen in pairs/<policy>/<rm>/prompt_ids_n<N>_seed<S>.txt on
# the first run and reused afterwards, so arms built at different times (base-pass
# arms before the TA pass finishes) are trained on identical prompts.
#
# Example — run as soon as the TA scoring array finishes:
#   DATASET=llama3 ARMS=ta sbatch --dependency=afterok:213524 evaluation/dpo/run_build_dpo_pairs.sh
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
RM="${RM:-fairx}"
ARMS="${ARMS:-all}"
NPROMPTS="${NPROMPTS:-20000}"
SEED="${SEED:-42}"
ROUTER_GATE="${ROUTER_GATE:-blend}"

case "$DATASET" in
  llama3) HF_DS="princeton-nlp/llama3-ultrafeedback-armorm"; POLICY="llama3-8b-instruct" ;;
  gemma2) HF_DS="princeton-nlp/gemma2-ultrafeedback-armorm"; POLICY="gemma2-9b-it" ;;
  *) echo "unknown DATASET=$DATASET" >&2; exit 1 ;;
esac
case "$RM" in
  fairx) RM_DIR="fsfairx-llama3-rm-v0.1"; TA_TAG="ta_corr_und_lam1p5"
         # arm formulas (z = pool z-score over the scored responses of this subset)
         ARM_BASE=(--arm "base=zR"
                   --arm "probe_L31_a0p1=zP_L31_a0p1"
                   --arm "blend_lb0p7_L30_a0p03=0.3*zR + 0.7*zP_L30_a0p03")
         ARM_TA=(--arm "ta_corr_und_lam1p5=zT"
                 --arm "ta_probe_ens_lb0p7=0.3*zT + 0.7*zP_L30_a0p03")
         # LP default alpha; LWR default 1.0 plus val20 optimum 0.5 for FsfairX
         BASE_LP=(0.001); BASE_LWR=(1.0 0.5)
         # routers (TA und lam=+1.5 vs the gated method). Feature layer follows
         # the gated method's probe: blend -> hidden_states[31], probe -> [32].
         ROUTER_BLEND_ARM="router_ta_blend_lb0p7"
         ROUTER_BLEND_PT="artifacts/routers/fairx_ta_blend_und_router.pt"
         ROUTER_BLEND_SECOND="0.3*zR + 0.7*zP_L30_a0p03"
         ROUTER_PROBE_ARM="router_ta_probe_L31_a0p1"
         ROUTER_PROBE_PT="artifacts/routers/fairx_ta_probe_und_router.pt"
         ROUTER_PROBE_SECOND="zP_L31_a0p1" ;;
  skyqwen) RM_DIR="skywork-reward-v2-qwen3-8b"; TA_TAG="ta_corr_des_lam0p7"
         # split20-selected for this RM: lambda_b=0.2 (probe carries far less
         # weight than on the weak RMs), lambda_e=0.5, TA desired lambda=-0.7
         ARM_BASE=(--arm "base=zR"
                   --arm "probe_L35_a0p1=zP_L35_a0p1"
                   --arm "blend_lb0p2_L35_a0=0.8*zR + 0.2*zP_L35_a0")
         ARM_TA=(--arm "ta_corr_des_lam0p7=zT"
                 --arm "ta_probe_ens_lb0p5=0.5*zT + 0.5*zP_L35_a0")
         # LP: the coefficient inherited through prior work. LWR: gamma=1 is the
         # published method (RC-LWR subtracts the estimated bias with unit
         # coefficient) and is the row the main tables report; 0.7 is this RM's
         # val20 optimum for the appendix calibration constant, kept as an
         # ablation. Both reward models must carry gamma=1 or the published
         # setting would be missing from one panel.
         BASE_LP=(0.001); BASE_LWR=(1.0 0.7)
         # routers gated against the DESIRED TA (lam=-0.7), which is the TA these
         # arms use and the canonical `auto` direction for this RM. The router's
         # feature sign and label are both defined by whichever TA it gates, so a
         # router fit against the undesired vector is not reusable here.
         # Note the blend-gated router loses to the fixed TA+probe combination on
         # RM-Bench for this RM (87.86 vs 88.28); the probe-gated one wins (88.43).
         ROUTER_BLEND_ARM="router_ta_blend_lb0p2"
         ROUTER_BLEND_PT="artifacts/routers/skywork_qwen_ta_blend_des_router.pt"
         ROUTER_BLEND_SECOND="0.8*zR + 0.2*zP_L35_a0"
         ROUTER_PROBE_ARM="router_ta_probe_L35_a0p1"
         ROUTER_PROBE_PT="artifacts/routers/skywork_qwen_ta_probe_des_router.pt"
         ROUTER_PROBE_SECOND="zP_L35_a0p1" ;;
  *) echo "unknown RM=$RM" >&2; exit 1 ;;
esac

S="results/dpo_v2/scores/${POLICY}/${RM_DIR}"
P="results/dpo_v2/pairs/${POLICY}/${RM_DIR}"
DIRS=(--scores-dir "$S/base")
SEL=()
# LP / RC-LWR are functions of the raw reward and the length, so they need only
# the base pass -- build them alongside the base-pass arms, and on their own when
# ARMS=baselines.
BASELINE_FLAGS=()
add_baselines() {
  for a in "${BASE_LP[@]}";  do BASELINE_FLAGS+=(--length-penalty-alpha "$a"); done
  for a in "${BASE_LWR[@]}"; do BASELINE_FLAGS+=(--lwr-alpha "$a"); done
  local t
  for a in "${BASE_LP[@]}";  do t="${a//./p}"; SEL+=(--arm "lp_a${t}=zLP_${t}"); done
  for a in "${BASE_LWR[@]}"; do t="${a//./p}"; SEL+=(--arm "lwr_official_a${t}=zLWR_${t}"); done
}
# The router arm is not an expression: it decides every candidate pair with the
# frozen val20 router from methods/router/fit_router.py and aggregates the wins
# (Copeland). It needs the TA pass and the base-pass hidden dump. One router per
# invocation, selected by ROUTER_GATE, because build_dpo_pairs.py takes a single
# --router-arm; run it twice to build both.
ROUTER_FLAGS=()
add_router() {
  local arm pt second
  case "$ROUTER_GATE" in
    blend) arm="$ROUTER_BLEND_ARM"; pt="$ROUTER_BLEND_PT"; second="$ROUTER_BLEND_SECOND" ;;
    probe) arm="$ROUTER_PROBE_ARM"; pt="$ROUTER_PROBE_PT"; second="$ROUTER_PROBE_SECOND" ;;
    *) echo "unknown ROUTER_GATE=$ROUTER_GATE (blend|probe)" >&2; exit 1 ;;
  esac
  echo "router gate=$ROUTER_GATE arm=$arm"
  ROUTER_FLAGS=(--router-arm "$arm" --router-pt "$pt"
                --router-ta zT --router-second "$second"
                --hidden-dir "$S/hidden")
  DIRS+=(--scores-dir "$S/$TA_TAG")
}
case "$ARMS" in
  base)      SEL=("${ARM_BASE[@]}"); add_baselines ;;
  baselines) add_baselines ;;
  ta)        SEL=("${ARM_TA[@]}");   DIRS+=(--scores-dir "$S/$TA_TAG") ;;
  router)    add_router ;;
  all)       SEL=("${ARM_BASE[@]}" "${ARM_TA[@]}"); add_baselines
             DIRS+=(--scores-dir "$S/$TA_TAG") ;;
  *) echo "unknown ARMS=$ARMS (base|ta|all|baselines|router)" >&2; exit 1 ;;
esac

echo "dataset=$HF_DS policy=$POLICY rm=$RM_DIR arms=$ARMS n=$NPROMPTS seed=$SEED"
echo "baselines: LP=(${BASE_LP[*]:-none}) LWR=(${BASE_LWR[*]:-none})"
python evaluation/dpo/build_dpo_pairs.py \
    --dataset "$HF_DS" --split train \
    "${DIRS[@]}" "${SEL[@]+"${SEL[@]}"}" \
    "${BASELINE_FLAGS[@]+"${BASELINE_FLAGS[@]}"}" \
    "${ROUTER_FLAGS[@]+"${ROUTER_FLAGS[@]}"}" \
    --n-prompts "$NPROMPTS" --seed "$SEED" \
    --ids-file "$P/prompt_ids_n${NPROMPTS}_seed${SEED}.txt" \
    --out-root "$P"
