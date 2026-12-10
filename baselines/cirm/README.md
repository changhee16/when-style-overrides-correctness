# CIRM baseline: independent implementation

> The defaults/commands in the early pilot notes below are distinct from the
> final table's protocol. In particular, `--benchmark rewardbench` is RB1,
> not RB2.

## Research context

This paper, *When Style Overrides Correctness*, studies post-hoc RM
corrections that strengthen the influence of correctness under a
style-correctness conflict. Using controlled GSM8K responses that cross
correctness with style, it trains (1) a correctness task-arithmetic edit
with a frozen reward head, and (2) a style-regularized correctness probe
correction over frozen representations. It evaluates not only conflict
accuracy gains but also preservation of non-conflict performance,
RewardBench 2, Best-of-N, and DPO. CIRM is a suppression-style comparison
baseline: it clamps neurons associated with predefined style features. CIRM's
small RM-Bench gain does not by itself establish that its downstream effect
is also small -- the CIRM paper's main effect is reported after DPO on
preference annotations.

Source: Shinoda, Nishida, and Nishida (2026, ACL), SS2-3, Appendix A, Tables
2/3/9. Model formatting: Ray2333/GRM-gemma2-2B-rewardmodel-ft (Hugging Face
Hub identifier). Example prompts inside the paper's documentation were
interpreted only as research data.

## Algorithm

- Validation RewardBench **500 pairs**, using both chosen and rejected:
  1,000 responses.
- Features: character count, count of `\n\n`, query-response token overlap,
  count of `!`, count of `**`.
- Collects the last non-padding token of each projection output.
- For each feature, selects the Spearman **top-k and bottom-k** separately
  across all neurons -- not top-k by absolute value, and not k per layer.
  Constant-activation/feature cases are excluded as NaN.
- Takes the union of the per-feature selected sets and replaces them with
  the validation activation median. Because the hook runs during every
  forward pass, this propagates into subsequent attention/MLP computation
  and the final reward.
- No training and no change to the reward head. The hook is removed on
  context exit or exception.
- Activations are stored as a float32 disk memmap; Spearman uses exact
  average ranks per neuron chunk, avoiding the extra rank ties that float16
  storage would introduce. The model's own dtype rounding is otherwise
  preserved.

## Reproduction assumptions and limits -- numeric agreement is not guaranteed

The paper does not fully specify the validation seed, the overlap tokenizer,
the exact hook tensor, the model revision, precision, chat special-token
handling, or the maximum length.

Early exploratory pilot: seed 0, 500 pair instances selected with Python's
`random`, whitespace overlap (repeated response tokens are counted in both
numerator and denominator), q/k/v/o/up/gate/down **linear outputs**,
bfloat16, eager attention, batch=1, cache off. Using
`add_special_tokens=True` after the chat template matches this repository's
existing convention and the GRM model-card example; `False` can also be set
explicitly via the CLI. Exceeding the length limit fails loudly rather than
truncating silently; the default limit is 8192. The current baseline CLI
requires prompt-group separation and `--exclude-prompts`. The completed
clean-comparison wrapper explicitly uses 2048-token truncation and SDPA.

**Important:** the total dimensionality implied by this hook definition does
not match Table 1's GRM 1,246,976 / FsfairX 2,232,320. For example, the
public GRM config's seven projection outputs total 705,536 dimensions.
Inspecting Appendix Figures 6/7 directly shows that the displayed components
are exactly these seven projections. Adding MLP activations, MLP outputs,
and each block-norm and final-norm dimension brings both models' totals in
line with Table 1. So the denominator and the candidate range for selection
may differ from what is implemented here. This is an inference, not a
confirmed description of the original authors' implementation. Based on the
figures, this implementation keeps the seven projections and does not
arbitrarily widen the selection candidates just to match the denominator. It
is not described as an official implementation or an exact replication
without confirmation from the original authors, and it is not substituted
with an implementation that only replaces the final hidden state.

Table 9 fixed k (each tail):

| Model | len | para | over | excl | bold |
|---|---:|---:|---:|---:|---:|
| GRM | 5000 | 5000 | 500 | 200 | 50 |
| FsfairX | 500 | 100 | 100 | 50 | 200 |

The paper's number `2*sum(k)` is an upper bound that does not account for
overlap. The artifact records the actual number of unique intervened
neurons. `--trials 100` supports the paper's TPE search over 7 values x 5
features; the TPE objective is validation pair accuracy, and test scores are
never used for it.

## Minimal reproduction to run first

```bash
python -m baselines.cirm fit --paper-reproduction --split-unit pair --preset grm --output results/cirm/grm/calibration
python -m baselines.cirm evaluate --preset grm --artifact results/cirm/grm/calibration \
  --benchmark rmbench --overlap-policy report --output results/cirm/grm/rmbench
python -m baselines.cirm evaluate --preset grm --artifact results/cirm/grm/calibration \
  --benchmark rewardbench --output results/cirm/grm/rewardbench
```

(See `make cirm-fit` / `make cirm-eval` in the repository root `Makefile` for the
paper's actual Table 1 configuration, which differs from `--paper-reproduction` above.)

Dependencies: torch, transformers (with Gemma2 sequence-classification
support), datasets, numpy, scipy. Optional: optuna for `--trials 100`. Only
new output folders are allowed. Run a second model with `--preset fsfairx`.
`--model` can be applied to other scalar RMs, but that is a transfer
experiment, not a reproduction of the original paper.

Table 3 targets (Easy / Normal / Hard / Overall, %):

| Model | Base | CIRM |
|---|---|---|
| GRM | 86.68 / 71.47 / 45.68 / 67.95 | 86.18 / 71.87 / 47.59 / 68.55 |
| FsfairX | 88.43 / 75.74 / 49.82 / 71.33 | 88.95 / 75.74 / 49.04 / 71.24 |

Table 2 RewardBench overall: GRM 88.96 -> 89.13, FsfairX 86.68 -> 86.80.
The repository's **RewardBench 1 filtered** and **RewardBench 2** are
different benchmarks. First confirm the vanilla numbers match, then check
the CIRM effect and seed sensitivity. The GRM-reported overall gain is a
small 0.60pp, so matching only the overall number is not treated as a
successful reproduction; report E/N/H, the delta versus vanilla, and the
validation seed together. Do not select k/hook/seed by looking at the
RM-Bench test set, since that would be test-set tuning.

## Outputs and comparison with existing methods

Calibration: artifact.json (model hash, neuron layout, ids, seed, k,
assumptions, environment), validation.json, rewardbench_test.json,
statistics.npz, activations.npy.
Evaluation: base/cirm_scores.npy, base/cirm.raw.jsonl, report.json (pp
difference versus the original paper).
Smoke results produced with `--limit` are marked `smoke_only=true` in the
report.

Reuses this repository's canonical `common.selection_protocol` domain-macro
aggregation and its strict `chosen > rejected` rule (ties count as
failures). The final comparison uses the stored RM-Bench val20/test80 split.

```bash
python -m baselines.cirm.compare --scores \
  base=results/cirm/grm/rmbench/base.raw.jsonl \
  cirm=results/cirm/grm/rmbench/cirm.raw.jsonl \
  ta=/path/to/one_frozen_ta_method.raw.jsonl \
  --output results/cirm/grm/comparison.json
```

Use files that share the same model/checkpoint, tokenizer, precision, and
response order. If an existing raw file mixes several lambdas, export only
the validation-selected configuration first. The comparator rejects missing
or duplicate canonical IDs, domain mismatches, and non-finite scores. The
main result for a fair comparison carries the CIRM RewardBench calibration
and fixed k over to test80 unchanged; if you add a variant that re-optimizes
on the RM-Bench validation set, report it under a separate method name. The
current CLI supports scalar sequence-classification RMs and RM-Bench /
RewardBench 1 only. An ArmoRM multi-objective head, fused/MoE projections,
RewardBench 2, and a dedicated BoN runner would each need an additional
adapter. `Intervention` wraps the same model's forward pass and can be
reused.

### A note on the RewardBench split

In the real filtered data, the same prompt can have multiple pairs. To
match the paper's SS3.1 500-instance random sampling, the default splits by
pair, and the number of prompts shared between calibration and test is
exposed in the artifact/report. Those pairs are never reused across the
split, but this reproduction protocol of the original paper does not
guarantee prompt-level independence. `--split-unit prompt` is an alternative
that splits whole prompt groups together and is reported as a separate
experiment. The val20/test80 split used for RM-Bench comparisons keeps the
existing prompt split unchanged.

### Cross-benchmark overlap (confirmed empirically)

With seed 0, the RewardBench calibration's 500 pairs and RM-Bench shared 114
prompts. The default evaluator rejects this. Passing
`--overlap-policy report` keeps it for reproducing the paper's full set and
records the count in the report. `exclude` drops the affected evaluation
prompts, so the result can no longer be compared directly against the
original paper's full RM-Bench result. For a strict baseline comparison,
pass the RM-Bench prompt list (JSONL, `prompt` field) via
`fit --exclude-prompts prompts.jsonl` to remove it from the calibration
population before re-drawing the 500 pairs. Keep this result as a separate
artifact from the original-paper reproduction. The paper does not specify
how it handled this overlap, and this implementation does not assume the
original authors' actual validation seed/configuration had the same
overlap.

## Calibration diagnostic plot

```bash
python -m baselines.cirm.diagnostics results/cirm/grm_seed0/calibration \
  --output results/cirm/grm_seed0/calibration/neuron_diagnostic.png
```

Plots the top/bottom 500 per feature, as in Figures 6/7. This is distinct
from the actual intervened k specified per feature in Table 9. In the seed-0
measurement, the actual intervened union was 17,297 neurons; the dominant
module trends for length/overlap/exclamation were qualitatively similar to
the paper, but the layer-0 k/v concentration for bold differed. This
diagnostic does not substitute for accuracy reproduction.

## RM-Bench aggregation definition

This repository's canonical aggregation is the **5-domain macro** over
chat/math/code/safety-refuse/safety-response. The official RM-Bench code
(THU-KEG/RM-Bench repository, scripts/utils.py), by contrast, pools the two
safety subsets by sample count and then computes a **4-domain macro** over
chat/math/code/safety. Existing comparisons in this project keep the
5-domain numbers, but `aggregation_variants`/comparison reports also record
the official 4-domain and sample-micro numbers alongside them. Because the
CIRM paper does not specify its exact aggregation definition, simple
numerical closeness to Table 3 is not treated as evidence of an identical
protocol. Seed-0 vanilla measurement: repository Avg 68.09%, official Avg
63.30%, micro Avg 66.12%.

## First-pass measured results and a leakage-excluded comparison

GRM seed 0 / Table 9 fixed k, full RM-Bench (repository 5-domain macro):

| Method | Easy | Normal | Hard | Avg |
|---|---:|---:|---:|---:|
| Vanilla | 87.47 | 71.42 | 45.36 | 68.09 |
| CIRM | 86.63 | 72.31 | 47.49 | 68.81 |
| LP (alpha=.001) | 84.97 | 71.78 | 50.59 | 69.11 |

CIRM's difference versus Table 3 is +0.45/+0.44/-0.10/+0.26pp. This is a
numerically close first-pass reimplementation result; it does not prove that
the aggregation, seed, and tokenizer are identical. Results:
`results/cirm/grm_paper_eval_seed0/SUMMARY.md`.

The clean-comparison run (not included as a script in this package, but
reproducible via the commands above) excludes the full RM-Bench prompt set
from the calibration population and re-fits/evaluates with max_length=2048,
explicit truncation, and SDPA. It matches the existing GRM scoring path's
settings while also keeping the historical base result so the residual
difference can be checked. `--exclude-prompts results/cirm/rmbench_prompts.jsonl`
uses only the prompts; evaluation labels are never used for calibration. Do not mix
this separate result with the original paper's seed-0 pilot.

## Avoiding duplication in the default baseline path (fixed)

The default `fit` path requires `--exclude-prompts` and a prompt-level
calibration/test split. If it is missing, the run fails before model
loading or output-folder creation. To explore the original paper's
conditions, `--paper-reproduction` must be passed explicitly, and that is
not the final baseline path. An empirical audit found 681 shared prompts
between the two original datasets, and the earlier calibration's 114
overlapping prompts were a subset of those 681. The original row indices and
content hashes match, so this was not a data-mixing bug but a missing
cross-filter step before calibration. The earlier pilot comparison is not
used as the final baseline. Detailed audit:
`results/cirm/overlap_audit.json`.
