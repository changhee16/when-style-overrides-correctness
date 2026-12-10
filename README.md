# When Style Overrides Correctness: Post-Hoc Correctness Strengthening in Reward Models

<!-- TODO (release): swap in an arXiv/proceedings badge once a link exists, e.g.
[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b.svg)](https://arxiv.org/abs/XXXX.XXXXX) -->
**AAAI 2027**

Official code release for **"When Style Overrides Correctness: Post-Hoc
Correctness Strengthening in Reward Models"**, to appear at the 41st AAAI
Conference on Artificial Intelligence (AAAI 2027).

**Project page:** https://changhee16.github.io/when-style-overrides-correctness/
(source in [`docs/`](docs/))

A polished but wrong answer can outscore a plain correct one: scalar reward
models compress cues such as correctness and style into a single score, and
when those cues conflict, style wins. This repository implements two
post-hoc, training-data-free interventions that strengthen correctness
without retraining the reward model — a weight-space task-arithmetic edit,
and a score-space style-regularized linear probe — plus an adaptive Router
that composes them per example, and the Best-of-N / DPO downstream
evaluations and figure programs used for the reported results.

---

## Method

![Method overview: edit the backbone with a correctness task vector, and probe a middle layer, then mix the two into a corrected reward](figures/method_overview.svg)

(a) **Correctness TA** edits the backbone with a correctness task vector
(LoRA) while leaving the reward head untouched. (b) **Base+Probe** reads a
linear correctness probe off a frozen middle-layer hidden state and mixes it
with the original reward. **TA+Probe** combines both: mix the edited
backbone's reward with the probe score.

---

## Repository layout

```
.
├── rm_training/               # HelpSteer3 RM, trained from scratch (LoRA + TRL RewardTrainer).
├── data/                      # Controlled response variants (correctness x style).
│   ├── rm_gsm8k_dataset_builder/
│   └── rm_popqa_dataset_builder/
├── common/                    # Shared helpers (selection rule, RB2 metrics, chat formatting).
├── methods/                   # Task arithmetic + style-regularized probes + adaptive Router.
│   ├── train_style_lora_gsm8k.py
│   ├── probe/
│   └── router/
├── baselines/                 # The two Table 1 baselines we reimplement.
│   ├── length_penalty.py
│   └── cirm/                  # see cirm/README.md
├── evaluation/                # RM-Bench / RewardBench2 scoring, selection, aggregation.
│   ├── benchmark/
│   ├── bon/
│   └── dpo/
├── figures_src/, figures/, artifacts/probes/, configs/, results/analysis/, docs/
├── environment.yml, requirements.txt, DATA_MANIFEST.sha256
└── Makefile                   # `make help` for short pipeline commands.
```

Every module imports its dependencies by package (e.g. `from common.selection_protocol
import ...`); run everything from the repository root so those imports resolve.

---

## Results

### Figure 1 — how each edit reshapes the reward

![Task-vector edits induce distinct reward-shift profiles](figures/fig1_edit_shift_profiles.png)

Within-prompt centered reward change, averaged over the 1,061 held-out
RM-Bench test prompts and all four RMs (solid lines: correct responses,
dashed: incorrect). Correctness TA raises correct responses and lowers
incorrect ones at every style, widening the correct/incorrect separation;
Style and Cross TA instead redistribute reward from markdown toward concise
responses largely independent of correctness.

### Table 1 — RM-Bench and RewardBench2 (macro-averaged over 4 RMs)

| Method              | RM-Bench Hard | RM-Bench Avg. | RB2       |
|----------------------|:---:|:---:|:---:|
| Base RM              | 62.95 | 79.19 | 68.86 |
| Length Penalty       | 70.45 | 80.67 | 70.16 |
| RC-LWR               | **79.28** | 80.68 | 70.78 |
| Correctness TA (ours)| 68.94 | 81.73 | 70.81 |
| Base+Probe (ours)    | 72.36 | 82.35 | 71.52 |
| **TA+Probe (ours)**  | 73.87 | **83.03** | **72.81** |

RC-LWR reaches the single highest Hard accuracy but, on FsfairX for example,
gets there by improving Hard 29.43 points while giving up 28.96 points of
Easy accuracy. TA+Probe keeps Easy accuracy within 2.95 points of the base
RM on every model while still cutting RM-Bench Hard error by 23-40%
(relative) across all four RMs, and improves RewardBench2 over the base RM
on three of the four. Full per-model Easy/Normal/Hard/Avg./RB2 numbers are
in the paper's Table 1 and Appendix.

### Figure 2 — what the probe recovers at each layer

![Probe accuracy across layers](figures/fig2_probe_layers.png)

Linear-probe accuracy for Correctness, by layer, on the held-out RM-Bench
Easy/Hard subsets, using the style-invariance coefficient alpha*_inv
selected on the validation split (dotted line: the selected layer l*).
Probes at the middle and later layers exceed 60% accuracy for HelpSteer3 and
FsfairX, and 80% for the two Skywork RMs — correctness stays linearly
decodable from frozen representations well above the dashed Base-RM-Hard
line, which is what the score-space probe correction (Base+Probe / TA+Probe)
exploits.

### Figure 3 — static composition, adaptive routing, and the route oracle

![Static composition, adaptive routing, and route-oracle performance](figures/fig3_complementarity.png)

Domain-macro RM-Bench accuracy gains over the base RM, for HelpSteer3,
FsfairX, Skywork-Qwen, and Skywork-Llama (left to right in each panel). Blue
bars: the static TA+Probe composition. Diamonds: an adaptive Router that
picks between Correctness TA and Base+Probe per response pair, trained only
on validation-set disagreements. Gray markers: a non-realizable oracle upper
bound. The Router recovers part of the static-to-oracle gap without access
to ground-truth labels at test time.

### Downstream transfer: Best-of-64 and DPO

Best-of-64 selection on verbose-trap GSM8K/PopQA queries (paper Table 2)
shows the same Hard-accuracy-vs-robustness trade-off as above: RC-LWR
*declines* on all eight RM x dataset settings (by up to 15.24 points)
despite its RM-Bench Hard gains, while each of our three interventions
improves six of the eight settings.

DPO (paper Table 3) relabels an on-policy UltraFeedback set for
Llama-3.1-8B-Instruct using FsfairX and its corrections, then trains
identical DPO runs that differ only in preference labels:

| Method | AlpacaEval 2 (LC) | MT-Bench | IFEval-P | TriviaQA | MMLU-Pro |
|---|:---:|:---:|:---:|:---:|:---:|
| Initial policy | 26.68 | 7.21 | 69.32 | 60.47 | 66.72 |
| Base RM (FsfairX) | **35.27** | **7.60** | 66.36 | 58.13 | 66.93 |
| Length Penalty | 35.14 | 7.51 | 64.70 | 59.90 | 66.99 |
| RC-LWR | 35.62 | 7.44 | 66.36 | 59.70 | 66.95 |
| Correctness TA (ours) | 34.87 | 7.38 | **68.39** | 59.63 | 66.88 |
| Base+Probe (ours) | 33.13 | 7.43 | 68.21 | 60.43 | 66.90 |
| TA+Probe (ours) | 31.23 | 7.24 | 68.02 | **60.53** | 66.92 |

The unmodified RM and the length-based baselines give the largest preference
gains but cost 2.96-4.62 IFEval-P points relative to the initial policy; our
interventions limit that degradation to 0.93-1.30 points while still
improving preference over the initial policy. Correctness TA gives the most
balanced transfer here, staying within 0.40 AlpacaEval-2 and 0.22 MT-Bench
points of the unmodified RM's policy while recovering most of the
IFEval-P/TriviaQA loss.

---

## Included fixed inputs

- `data/rm_gsm8k_dataset_builder/generated/gsm8k_rmbench_train_clean.jsonl`:
  3,854 controlled prompts with six responses each.
- `data/rm_gsm8k_dataset_builder/generated/gsm8k_rmbench_test_clean.jsonl`:
  1,022 controlled prompts with six responses each.
- `data/rm_popqa_dataset_builder/generated/popqa_rmbench_test_1450.jsonl`: 1,365
  controlled PopQA prompts with six responses each (downstream Best-of-64
  only; PopQA is not used for TA/probe training).
- `results/analysis/rmbench_split_v1.json`: frozen domain-stratified validation
  20% / test 80% split. Do not regenerate this file.
- `artifacts/probes/`: all 792 layer-by-alpha probe checkpoints for the four
  reward models, plus training summaries.
- `DATA_MANIFEST.sha256`: checksums for the controlled data and frozen split.

## Not included: large derived outputs

To keep the repository lightweight, 8B model weights, LoRA adapters, raw
per-response scores, 64-candidate pools, Router checkpoints, and DPO
checkpoints are **not** committed. They can all be regenerated with the
programs below. Full numerical reproduction therefore requires GPU resources
and access to the model and benchmark identifiers used in the paper.

No development-machine path or private endpoint is embedded in this
directory; public model and dataset identifiers remain as command-line
values so the standard libraries can resolve the resources selected by the
user.

---

## Installation

```bash
conda env create -f environment.yml
conda activate reward_model
```

Tested with Python 3.10 and CUDA with bfloat16 support. `vllm` is optional
and needed only to generate candidate pools; install the version noted in
`requirements.txt` when generation is required.

Every step below is given as a short `make` target (`make help` lists them
all) — that is the command to actually run. Each target is a thin wrapper
around one `python module/file.py --flag ...` call; `make -n <target>
VAR=...` prints that full expanded command, with every flag, without
running it (e.g. `make -n ta-train MODEL_PATH=...`) if you want to see or
copy the underlying invocation.

---

## Reproduction pipeline

### 1. Controlled data

Use the shipped JSONL files for paper reproduction. API generation is
provided only for method transparency; it is not deterministic for the
reasoning model used to create the released clean set.

```bash
make data-check

# Optional construction of a new dataset (needs API_BASE/API_KEY_ENV; the
# endpoint is supplied at runtime, never stored in this package):
make data-build API_BASE=... API_KEY_ENV=...
```

### 2. Weight-space task arithmetic

`methods/train_style_lora_gsm8k.py` (wrapped by `make ta-train`) is the
task-vector trainer.

```bash
make ta-train MODEL_PATH=meta-llama/Llama-3.1-8B-Instruct \
  PAIR_MODE=correctness DIRECTION=undesired
```

`PAIR_MODE` accepts `style`, `correctness`, and `cross`. `DIRECTION` accepts
`undesired` and `desired`. The undesired adapter is subtracted with a
positive lambda; the separately trained desired adapter is added with a
negative lambda. The reward head is frozen by default.

RM-Bench and RewardBench2 sweeps use:

```bash
make ta-eval MODEL=fairx
make ta-select MODEL=fairx
```

Adapter locations may be overridden through the evaluator arguments or by
placing them under `results/checkpoints/` using the generic names defined in
the evaluator presets.

### 3. Score-space probes

All published probe checkpoints are included. To retrain them:

```bash
make probe-extract MODEL_PATH=meta-llama/Llama-3.1-8B-Instruct
make probe-train MODEL=fairx
```

Joint alpha/layer/blend selection uses only the frozen validation split:

```bash
make probe-select MODEL=fairx
```

For the local HelpSteer3 model, pass `--model-id MODEL_OR_LOCAL_PATH` or set
`HELPSTEER3_MODEL`.

### 4. Length-correction and CIRM baselines (Table 1)

`baselines/length_penalty.py` is the canonical reproduction of the Length
Penalty row reported in Table 1: `raw_reward - lambda * character_length`,
no z-normalization, published coefficient lambda=0.001. It is CPU-only and
reads already-scored responses; it does not retrain or rescore anything.

```bash
make lp
```

RC-LWR in Table 1 uses the published LOWESS coefficient directly; no
raw-formula reproduction script for it is released in this package.

CIRM is our own reimplementation of the method described in Shinoda,
Nishida, and Nishida (2026, ACL), since no official implementation was
available at the time of writing. It is included under `baselines/cirm/` for
transparency about how the Table 1 baseline was computed; see
`baselines/cirm/README.md` for the algorithm, its assumptions, and its explicitly
stated reproduction limitations (it does not claim to reproduce the original
paper's exact numbers). Minimal usage:

```bash
make cirm-fit CIRM_PRESET=grm EVAL_PROMPTS=EVAL_PROMPTS_JSONL
make cirm-eval CIRM_PRESET=grm
```

### 5. Preservation selection, reward-model evaluation, and figures

`common/selection_protocol.py` is the canonical selection rule. It loads the
frozen split from `results/analysis/rmbench_split_v1.json`, estimates
operating points on validation 20%, and reports test 80%. RM-Bench values
are domain-macro averages; RewardBench2 uses the subset-macro mean
implemented in `common/rb2_metrics.py`.

The principal aggregation and figure programs, under `evaluation/benchmark/` and
`figures_src/`, are:

- `evaluation/benchmark/probe_combined_table.py`, `evaluation/benchmark/compute_metrics_rb2.py`:
  reward-model tables.
- `evaluation/benchmark/make_ta_edit_strength_table.py`: per-model edit shifts.
- `figures_src/plot_edit_shift_profiles.py` (Figure 1): aggregates each
  model's reward-shift profile. It calls into
  `figures_src/plot_reward_geometry_edit_profile.py` for the underlying
  per-model data loading (`collect()`), which reads the small per-model
  artifact-path table in `common/model_paths.py`.
- `figures_src/plot_fix_rate_by_deficit.py`: correction/regression by base
  margin.
- `figures_src/build_complementarity_figure.py` (Figure 3): correction
  overlap and router comparison.

```bash
make router-table ROUTER_MODEL_TAG=FairX   # regenerate the direction-correct router table
make figures                               # Figures 1 and 3, plus the edit-strength table
```

`build_complementarity_figure.py` defaults `--router-table` to
`results/analysis/router_canonical_table.json`. That file uses the
undesired-direction convention for every RM; for the Skywork models the
paper's router figure uses the desired-direction convention instead, so run
`make router-table` first (it regenerates the file with `--direction auto`)
— `make figures`'s default `ROUTER_TABLE` already points at that
direction-corrected output, but building it in the wrong order will
silently reproduce the wrong Skywork router-gain numbers.

### 6. Router

Router fitting needs the RM-Bench base hidden dump, the selected probe, the
selected TA raw score file, and the fixed split. It fits only validation
disagreement pairs and freezes the logistic-regression parameters before any
target-pool application.

```bash
make router-fit MODEL=fairx ROUTER_GATE=blend ROUTER_DIRECTION=auto \
  TA_RAW=results/projection_eval/fairx_corr_rmbench.raw.jsonl TA_METHOD=corr_lam+1.50
make router-eval ROUTER_MODEL_TAG=FairX ROUTER_DIRECTION=auto
```

### 7. Best-of-64

Generate each candidate pool once and reuse the same JSONL for every scorer.

```bash
make bon-gen-gsm8k POLICY_MODEL=meta-llama/Llama-3.1-8B-Instruct
make bon-gen-popqa POLICY_MODEL=meta-llama/Llama-3.1-8B-Instruct
```

`bon-gen-popqa` defaults to the shipped
`data/rm_popqa_dataset_builder/generated/popqa_rmbench_test_1450.jsonl`; pass
`POPQA_PROMPTS=...` only to use a different prompt pool.

Score Base/Probe and TA on the shared pool:

```bash
make bon-score-base BASE_RM=REWARD_MODEL_OR_LOCAL_PATH \
  PROBE_PATH=artifacts/probes/fairx/alpha_0p1/probes/layer_31.pt
make bon-score-ta BASE_RM=REWARD_MODEL_OR_LOCAL_PATH ADAPTER_DIR=CORRECTNESS_ADAPTER_DIR
```

Combine scores and evaluate N in 1, 2, 4, 8, 16, 32, 64:

```bash
make bon-sweep
```

`evaluation/bon/bon_method_scores.py` is a shared library, not a command-line entry point.
`evaluation/bon/bon_canonical_report.py` and `evaluation/bon/bon_verbose_trap_table.py` consume the score
files described in their module-level registries.

### 8. DPO

The reported pipeline uses the five-candidate UltraFeedback pool identified
in the command below. Score all candidates first, freeze the seed-42 prompt
subset, then build every arm from that identical subset.

```bash
make dpo-score-base MODEL=fairx BASE_RM=sfairXC/FsfairX-LLaMA3-RM-v0.1 \
  PROBE_PATH=artifacts/probes/fairx/alpha_0p1/probes/layer_31.pt \
  PROBE_PATH2=artifacts/probes/fairx/alpha_0p03/probes/layer_30.pt

make dpo-score-ta MODEL=fairx BASE_RM=sfairXC/FsfairX-LLaMA3-RM-v0.1 \
  ADAPTER_DIR=CORRECTNESS_ADAPTER_DIR

make dpo-pairs MODEL=fairx

make dpo-train MODEL=fairx ARM=base POLICY_MODEL=meta-llama/Llama-3.1-8B-Instruct
```

`evaluation/dpo/dpo_gen_responses_vllm.py` (`make dpo-gen`) is provided for generating a
new on-policy JSONL pool; its paper-style deterministic invocation is:

```bash
make dpo-gen DPO_NPROMPT=20000
```

Judge programs do not contain an endpoint. Supply `--api-base` and
`--api-key` at runtime if those optional evaluations are run.

---

## Citation

If you use this code or the released data, please cite:

```bibtex
@inproceedings{cho2027style,
  title     = {When Style Overrides Correctness: Post-Hoc Correctness
               Strengthening in Reward Models},
  author    = {Cho, Changhee and Yun, Donghyun and Park, Seoyoung and Lee, Jay-Yoon},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Authors and contact

Changhee Cho<sup>1</sup>, Donghyun Yun<sup>2</sup>, Seoyoung Park<sup>2</sup>,
Jay-Yoon Lee<sup>1</sup> (corresponding author) — <sup>1</sup>Seoul National
University, <sup>2</sup>Hanyang University, Seoul, Republic of Korea.

<!-- TODO (release): fill in once available. -->
**Paper:** TODO — arXiv / proceedings link (not yet posted)
**License:** [MIT](LICENSE)

Questions: **changhee1016@snu.ac.kr**
