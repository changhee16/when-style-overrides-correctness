# Short commands for the reproduction pipeline described in README.md.
# Every target below is a thin wrapper around one of the pipeline commands
# documented there -- run `make help` to see the invocation itself, or read
# README.md for why each one exists and what it is sensitive to.
#
# Defaults below (MODEL=fairx, probe/TA picks, lambdas) are the fairx
# operating point used in the paper's examples. The validation-selected
# picks differ per RM (see configs/paper/aaai2027/table1_sources.json) --
# override the variables on the command line for another model, e.g.:
#   make ta-train MODEL=skywork_qwen DIRECTION=desired MODEL_PATH=...

SHELL := /bin/bash
PY ?= python

# ---- common ----
MODEL        ?= fairx
MODEL_PATH   ?=
BASE_RM      ?= sfairXC/FsfairX-LLaMA3-RM-v0.1
POLICY_MODEL ?= meta-llama/Llama-3.1-8B-Instruct
ADAPTER_DIR  ?=
SEED         ?= 42

# ---- stage 2: task arithmetic ----
PAIR_MODE ?= correctness
DIRECTION ?= undesired
TA_LAMS   ?= 0.1 0.3 0.5 0.7 1.0 1.5 3.0
TA_TAG    ?= $(MODEL)_task_arithmetic

# ---- stage 3: probes ----
HIDDEN_DUMP ?= results/hidden/gsm8k_train_all_layers.pt

# ---- stage 4: CIRM ----
EVAL_PROMPTS   ?=
CIRM_PRESET    ?= grm
CIRM_ARTIFACT  ?= results/cirm/example/calibration
CIRM_OUT       ?= results/cirm/example/rmbench

# ---- stage 5: figures ----
ROUTER_TABLE ?= results/analysis/router_canonical_table_auto.json

# ---- stage 6: router ----
ROUTER_GATE      ?= blend
ROUTER_DIRECTION ?= auto
TA_RAW           ?= results/projection_eval/$(MODEL)_corr_rmbench.raw.jsonl
TA_METHOD        ?= corr_lam+1.50
ROUTER_OUT       ?= artifacts/routers/$(MODEL)_ta_blend_router.pt
ROUTER_MODEL_TAG ?= FairX

# ---- stage 7: Best-of-64 ----
PROBE_PATH    ?= artifacts/probes/$(MODEL)/alpha_0p1/probes/layer_31.pt
PROBE_PATH2   ?= artifacts/probes/$(MODEL)/alpha_0p03/probes/layer_30.pt
POPQA_PROMPTS ?=
BON_N         ?= 64
BON_TEMP      ?= 1.0

# ---- stage 8: DPO ----
DPO_DATASET ?= princeton-nlp/llama3-ultrafeedback-armorm
DPO_NPROMPT ?= 20000

.PHONY: help data-check data-build \
	ta-train ta-eval ta-select \
	probe-extract probe-train probe-select \
	lp cirm-fit cirm-eval \
	router-table figures \
	router-fit router-eval \
	bon-gen-gsm8k bon-gen-popqa bon-score-base bon-score-ta bon-sweep \
	dpo-score-base dpo-score-ta dpo-pairs dpo-train dpo-gen

help: ## Show this list.
	@grep -E '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*## "}{printf "  %-16s %s\n", $$1, $$2}'

# ---------------------------------------------------------------- stage 1 --
data-check: ## Sanity-check the shipped controlled GSM8K data.
	$(PY) -m data.rm_gsm8k_dataset_builder.report_length_stats

data-build: ## Regenerate controlled data from an OpenAI-compatible API (needs API_BASE/API_KEY_ENV).
	$(PY) -m data.rm_gsm8k_dataset_builder \
	  --num-problems 5000 --dataset-split train --seed $(SEED) \
	  --model gpt-5-nano --base-url $(API_BASE) --api-key-env $(API_KEY_ENV) \
	  --output-path results/new_controlled_train.jsonl

# ---------------------------------------------------------------- stage 2 --
ta-train: ## Train a task-vector adapter (needs MODEL_PATH).
	@test -n "$(MODEL_PATH)" || { echo "MODEL_PATH is required, e.g. make ta-train MODEL_PATH=meta-llama/Llama-3.1-8B-Instruct"; exit 1; }
	$(PY) methods/train_style_lora_gsm8k.py \
	  --model $(MODEL_PATH) \
	  --data data/rm_gsm8k_dataset_builder/generated/gsm8k_rmbench_train_clean.jsonl \
	  --pair-mode $(PAIR_MODE) --direction $(DIRECTION) --freeze-score-head \
	  --epochs 3 --learning-rate 1e-5 --seed $(SEED)

ta-eval: ## RM-Bench / RewardBench2 sweep for the trained TA adapter.
	@mkdir -p results/projection_eval
	$(PY) evaluation/benchmark/eval_cross_orth_projection.py \
	  --model $(MODEL) --benchmark both --lams $(TA_LAMS) \
	  --out-dir results/projection_eval --tag $(TA_TAG)

ta-select: ## Canonical validation-gated operating-point table for the TA sweep.
	$(PY) evaluation/benchmark/split20_table.py --model $(MODEL)

# ---------------------------------------------------------------- stage 3 --
probe-extract: ## Dump per-layer hidden states for probe training (needs MODEL_PATH).
	@test -n "$(MODEL_PATH)" || { echo "MODEL_PATH is required"; exit 1; }
	@mkdir -p $(dir $(HIDDEN_DUMP))
	$(PY) methods/probe/extract_gsm8k_style_hidden_states.py \
	  --model-id $(MODEL_PATH) --dataset-split train --output-path $(HIDDEN_DUMP)

probe-train: ## Train the layer x alpha probe grid from a hidden-state dump.
	@mkdir -p artifacts/probes/$(MODEL)
	$(PY) methods/probe/train_probe_grid.py \
	  --dump $(HIDDEN_DUMP) --model $(MODEL) --out-dir artifacts/probes/$(MODEL)

probe-select: ## Joint alpha/layer/blend selection on the frozen validation split.
	$(PY) methods/probe/probe_joint_search_rmbench.py --model $(MODEL) --rebuild-cache

# ---------------------------------------------------------------- stage 4 --
lp: ## Canonical Length Penalty (Table 1) reproduction -- CPU-only, needs already-scored data.
	$(PY) baselines/length_penalty.py

cirm-fit: ## Fit the CIRM baseline's calibration artifact.
	@mkdir -p $(dir $(CIRM_ARTIFACT))
	$(PY) -m baselines.cirm fit --preset $(CIRM_PRESET) --seed $(SEED) --split-unit prompt \
	  --max-length 2048 --truncate --attention sdpa \
	  --exclude-prompts $(EVAL_PROMPTS) --output $(CIRM_ARTIFACT)

cirm-eval: ## Evaluate the fitted CIRM artifact on RM-Bench.
	@mkdir -p $(dir $(CIRM_OUT))
	$(PY) -m baselines.cirm evaluate --preset $(CIRM_PRESET) --max-length 2048 --truncate --attention sdpa \
	  --artifact $(CIRM_ARTIFACT) --benchmark rmbench --output $(CIRM_OUT)

# ---------------------------------------------------------------- stage 5 --
router-table: ## Direction-correct router table (required before `figures` for Skywork RMs).
	$(PY) methods/router/router_canonical_table.py --models $(ROUTER_MODEL_TAG) --direction auto

figures: ## Regenerate the aggregation/figure outputs (Figures 1 and 3, edit-strength table).
	$(PY) figures_src/build_complementarity_figure.py --router-table $(ROUTER_TABLE)
	$(PY) figures_src/plot_edit_shift_profiles.py
	$(PY) figures_src/plot_reward_geometry_edit_profile.py
	$(PY) figures_src/plot_fix_rate_by_deficit.py
	$(PY) evaluation/benchmark/make_ta_edit_strength_table.py

# ---------------------------------------------------------------- stage 6 --
router-fit: ## Fit the adaptive Router on validation disagreement pairs.
	@mkdir -p $(dir $(ROUTER_OUT))
	$(PY) methods/router/fit_router.py \
	  --model $(MODEL) --gate $(ROUTER_GATE) --direction $(ROUTER_DIRECTION) \
	  --ta-raw $(TA_RAW) --ta-method $(TA_METHOD) --out $(ROUTER_OUT)

router-eval: ## AUROC and canonical-table report for the fitted Router.
	$(PY) methods/router/router_auroc_report.py --models $(ROUTER_MODEL_TAG) --direction $(ROUTER_DIRECTION)
	$(PY) methods/router/router_canonical_table.py --models $(ROUTER_MODEL_TAG) --direction $(ROUTER_DIRECTION)

# ---------------------------------------------------------------- stage 7 --
bon-gen-gsm8k: ## Generate the shared 64-candidate GSM8K pool (needs vllm).
	@mkdir -p results/bon_gsm8k
	$(PY) evaluation/bon/bon_gsm8k_gen.py \
	  --model $(POLICY_MODEL) --n-responses $(BON_N) --temperature $(BON_TEMP) \
	  --out results/bon_gsm8k/gsm8k_n64.jsonl

bon-gen-popqa: ## Generate the shared 64-candidate PopQA pool (needs vllm; uses the shipped controlled prompts unless POPQA_PROMPTS is set).
	@mkdir -p results/bon_popqa
	$(PY) evaluation/bon/bon_popqa_gen.py \
	  $(if $(POPQA_PROMPTS),--prompts $(POPQA_PROMPTS),) \
	  --model $(POLICY_MODEL) --n-responses $(BON_N) --temperature 1.1 \
	  --out results/bon_popqa/popqa_n64.jsonl

bon-score-base: ## Score the shared pool with the base RM and probe.
	$(PY) evaluation/bon/bon_gsm8k_score.py \
	  --input results/bon_gsm8k/gsm8k_n64.jsonl --base $(BASE_RM) --probe $(PROBE_PATH) \
	  --out results/bon_gsm8k/gsm8k_n64_base_probe.jsonl

bon-score-ta: ## Score the shared pool with the TA-edited RM (needs ADAPTER_DIR).
	@test -n "$(ADAPTER_DIR)" || { echo "ADAPTER_DIR is required"; exit 1; }
	$(PY) evaluation/bon/bon_gsm8k_score_orth_variants.py \
	  --gen-input results/bon_gsm8k/gsm8k_n64.jsonl --base $(BASE_RM) \
	  --adapter correctness=$(ADAPTER_DIR) --plan correctness=1.5 \
	  --out results/bon_gsm8k/gsm8k_n64_ta.jsonl

bon-sweep: ## Best-of-N sweep (N in 1..64) over the scored pool.
	$(PY) evaluation/bon/bon_n_sweep.py \
	  --dataset gsm8k --gen results/bon_gsm8k/gsm8k_n64.jsonl \
	  --scored results/bon_gsm8k/gsm8k_n64_base_probe.jsonl \
	  --scored-blend results/bon_gsm8k/gsm8k_n64_blend_probe.jsonl \
	  --scored-corr results/bon_gsm8k/gsm8k_n64_ta.jsonl \
	  --corr-tag correctness_lam1.5 --lam-blend 0.7 --lam-ta-ensemble 0.4 \
	  --n-values 1 2 4 8 16 32 64 --n-bootstrap 200 --query-bootstrap \
	  --out results/bon_gsm8k/n_sweep.json

# ---------------------------------------------------------------- stage 8 --
dpo-score-base: ## Score the UltraFeedback pool with the base RM + probes (dumps hidden states).
	@mkdir -p results/dpo_v2/scores/$(MODEL)/base results/dpo_v2/scores/$(MODEL)/hidden
	$(PY) evaluation/dpo/score_candidates_multiarm.py \
	  --dataset $(DPO_DATASET) --split train --base $(BASE_RM) --score-key R \
	  --probe L31_a0p1=$(PROBE_PATH) --probe L30_a0p03=$(PROBE_PATH2) \
	  --dump-hidden 31,32 --hidden-out-dir results/dpo_v2/scores/$(MODEL)/hidden \
	  --out results/dpo_v2/scores/$(MODEL)/base/shard_000.jsonl

dpo-score-ta: ## Score the same pool with the TA-edited RM (needs ADAPTER_DIR).
	@test -n "$(ADAPTER_DIR)" || { echo "ADAPTER_DIR is required"; exit 1; }
	@mkdir -p results/dpo_v2/scores/$(MODEL)/ta
	$(PY) evaluation/dpo/score_candidates_multiarm.py \
	  --dataset $(DPO_DATASET) --split train --base $(BASE_RM) --score-key T \
	  --adapter correctness=$(ADAPTER_DIR) --plan correctness=1.5 \
	  --out results/dpo_v2/scores/$(MODEL)/ta/shard_000.jsonl

dpo-pairs: ## Build every DPO arm (base/blend/ta/ta_probe) from the frozen prompt subset.
	@mkdir -p results/dpo_v2/pairs/$(MODEL)
	$(PY) evaluation/dpo/build_dpo_pairs.py \
	  --dataset $(DPO_DATASET) --split train \
	  --scores-dir results/dpo_v2/scores/$(MODEL)/base --scores-dir results/dpo_v2/scores/$(MODEL)/ta \
	  --arm base=zR --arm 'blend=0.3*zR+0.7*zP_L30_a0p03' --arm ta=zT \
	  --arm 'ta_probe=0.3*zT+0.7*zP_L30_a0p03' \
	  --n-prompts $(DPO_NPROMPT) --seed $(SEED) \
	  --ids-file results/dpo_v2/pairs/$(MODEL)/prompt_ids_n$(DPO_NPROMPT)_seed$(SEED).txt \
	  --out-root results/dpo_v2/pairs/$(MODEL)

dpo-train: ## DPO-train the policy on one arm (ARM=base|blend|ta|ta_probe).
	$(eval ARM ?= base)
	@mkdir -p results/dpo_v2/trained/$(MODEL)/$(ARM)
	$(PY) evaluation/dpo/dpo_train.py \
	  --pairs-input results/dpo_v2/pairs/$(MODEL)/$(ARM)/pairs_n$(DPO_NPROMPT)_seed$(SEED).jsonl \
	  --policy-model $(POLICY_MODEL) --out-dir results/dpo_v2/trained/$(MODEL)/$(ARM) \
	  --epochs 1 --beta 0.1 --lr 5e-6 --batch-size 2 --grad-accum 8 --seed $(SEED)

dpo-gen: ## (Optional) generate a fresh on-policy candidate pool with vllm.
	$(PY) evaluation/dpo/dpo_gen_responses_vllm.py \
	  --limit $(DPO_NPROMPT) --n-responses 5 --seed $(SEED) \
	  --out results/dpo_v2/candidates_seed$(SEED)_n5.jsonl
