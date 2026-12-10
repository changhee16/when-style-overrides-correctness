"""
Reward model training logic using TRL's RewardTrainer.
"""
import os
import csv
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Dict, Any, Union
from transformers import TrainingArguments, TrainerCallback, AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig, DataCollatorWithPadding
from peft import LoraConfig, get_peft_model, TaskType
from trl import RewardTrainer, RewardConfig
from datasets import Dataset
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rm_training.reward_model import RewardModel
from rm_training.config import ExperimentConfig
from rm_training.utils import get_checkpoint_path, get_experiment_id


class MarginLoggingCallback(TrainerCallback):
    def __init__(self, trainer, eval_dataset, output_dir):
        self.trainer = trainer
        self.eval_dataset = eval_dataset
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.csv_path = os.path.join(output_dir, "epoch_metrics.csv")
        self.last_run_step = -1
        
        # Create CSV header if not exists
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "step", "domain", "eval_loss", "eval_accuracy", "margin_mean"])
            
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        epoch = state.epoch
        step = state.global_step
        
        # Guard against redundant evaluations in a single step (e.g. when evaluating multiple datasets)
        if step == self.last_run_step:
            return
        self.last_run_step = step
                
        # Get raw distribution using predict
        if self.eval_dataset is not None:
            if isinstance(self.eval_dataset, dict):
                datasets_to_eval = self.eval_dataset
            else:
                datasets_to_eval = {"eval": self.eval_dataset}
                
            for split_name, ds in datasets_to_eval.items():
                preds = self.trainer.predict(ds)
                rewards_chosen = preds.predictions[0]
                rewards_rejected = preds.predictions[1]
                
                margins = rewards_chosen - rewards_rejected
                accuracy = (margins > 0).mean()
                margin_mean = margins.mean().item()
                
                # Retrieve domain specific loss from metrics if available
                eval_loss = 0.0
                if metrics:
                    loss_key = f"eval_{split_name}_loss"
                    eval_loss = metrics.get(loss_key, 0.0)
                
                # Log metrics to CSV per domain
                with open(self.csv_path, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([epoch, step, split_name, eval_loss, accuracy, margin_mean])
                
                # Log eval accuracy locally
                if metrics:
                    metrics[f'eval_{split_name}_accuracy'] = accuracy
                
                try:
                    import wandb
                    if wandb.run is not None:
                        wandb.log({
                            f"eval/{split_name}_accuracy": accuracy,
                            f"eval/{split_name}_margin_mean": margins.mean().item()
                        }, step=step, commit=False)
                except Exception:
                    pass
                
                data = {
                    "epoch": epoch,
                    "step": step,
                    "domain": split_name,
                    "rewards_chosen": rewards_chosen.tolist(),
                    "rewards_rejected": rewards_rejected.tolist(),
                    "margins": margins.tolist()
                }
                json_path = os.path.join(self.output_dir, f"val_margins_{split_name}_epoch_{int(epoch) if epoch is not None else 0}.json")
                with open(json_path, 'w') as f:
                    json.dump(data, f)

class RMBenchLoggingCallback(TrainerCallback):
    def __init__(self, trainer, rm_bench_dataset, output_dir, tokenizer):
        self.trainer = trainer
        self.rm_bench_dataset = rm_bench_dataset
        self.output_dir = output_dir
        self.tokenizer = tokenizer
        os.makedirs(output_dir, exist_ok=True)
        self.csv_path = os.path.join(output_dir, "rm_bench_epoch_metrics.csv")
        
        if not os.path.exists(self.csv_path):
            with open(self.csv_path, 'w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "step", "domain", "hard_acc", "normal_acc", "easy_acc", "avg_acc"])
        self.last_run_step = -1
                
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        epoch = state.epoch
        step = state.global_step
        
        # Guard against redundant evaluations in a single step
        if step == self.last_run_step:
            return
        self.last_run_step = step
        
        try:
            from evaluation.benchmark.eval_rm_bench import evaluate_on_rm_bench
            print(f"\n[RMBenchLoggingCallback] Running RM-Bench evaluation for epoch {epoch}...")

            # evaluate_on_rm_bench references reward_model.device / reward_model.model,
            # so we wrap the Trainer's raw HF model in a lightweight adapter before passing it in.
            class _RewardModelAdapter:
                def __init__(self, model):
                    self.model = model
                    self.device = next(model.parameters()).device

                def __call__(self, *a, **kw):
                    return self.model(*a, **kw)

            reward_model_adapter = _RewardModelAdapter(self.trainer.model)

            rm_bench_results = evaluate_on_rm_bench(
                reward_model=reward_model_adapter,
                tokenizer=self.tokenizer,
                dataset=self.rm_bench_dataset,
                max_length=args.max_length,
                debug=False,
                save_raw=False
            )
            
            with open(self.csv_path, 'a', newline='') as f:
                writer = csv.writer(f)
                for domain, res in rm_bench_results.items():
                    if domain == "raw_samples": continue
                    writer.writerow([
                        epoch, step, domain,
                        res['hard_acc'], res['normal_acc'], res['easy_acc'], res['avg_acc']
                    ])
                    # WandB logging
                    try:
                        import wandb
                        if wandb.run is not None:
                            wandb.log({
                                f"eval/rm_bench_{domain}_hard_acc": res['hard_acc'],
                                f"eval/rm_bench_{domain}_normal_acc": res['normal_acc'],
                                f"eval/rm_bench_{domain}_easy_acc": res['easy_acc'],
                                f"eval/rm_bench_{domain}_avg_acc": res['avg_acc'],
                            }, step=step, commit=False)
                    except Exception:
                        pass
        except Exception as e:
            print(f"Error during RM-Bench evaluation callback: {e}")

from trl.trainer.reward_trainer import DataCollatorForPreference

class RewardDataCollatorWithMargin(DataCollatorForPreference):
    """
    Custom collator that includes the margin_ref / pair_weight columns in the batch, if present.
    """
    def torch_call(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # extra columns
        margin_refs = [f.get("margin_ref") for f in features]
        pair_weights = [f.get("pair_weight") for f in features]

        # Run the base collation
        batch = super().torch_call(features)

        if any(m is not None for m in margin_refs):
            margin_refs = [float(m) if m is not None else 0.0 for m in margin_refs]
            batch["margin_ref"] = torch.tensor(margin_refs, dtype=torch.float32)

        if any(w is not None for w in pair_weights):
            pair_weights = [float(w) if w is not None else 1.0 for w in pair_weights]
            batch["pair_weight"] = torch.tensor(pair_weights, dtype=torch.float32)

        return batch


class RewardDataCollatorWithPreservation(DataCollatorForPreference):
    """Extends preference collator with padded preserve_{c,n,m}_* keys.

    Expects each feature to contain (optionally):
      preserve_c_input_ids, preserve_c_attention_mask, preserve_c_base_score
      preserve_n_input_ids, preserve_n_attention_mask, preserve_n_base_score
      preserve_m_input_ids, preserve_m_attention_mask, preserve_m_base_score
    """
    def __init__(self, tokenizer, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._pres_tokenizer = tokenizer

    def torch_call(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        # Pop preserve_* keys BEFORE base collator (base would drop unknown keys)
        preserve_buckets = {}
        for s in ('c', 'n', 'm'):
            ids = [f.pop(f"preserve_{s}_input_ids", None) for f in features]
            msk = [f.pop(f"preserve_{s}_attention_mask", None) for f in features]
            scr = [f.pop(f"preserve_{s}_base_score", None) for f in features]
            preserve_buckets[s] = (ids, msk, scr)

        batch = super().torch_call(features)

        for s, (ids, msk, scr) in preserve_buckets.items():
            if not any(x is not None for x in ids):
                continue
            ids = [list(x) for x in ids if x is not None]
            msk = [list(x) for x in msk if x is not None]
            padded = self._pres_tokenizer.pad(
                {"input_ids": ids, "attention_mask": msk},
                padding=True, return_tensors="pt",
            )
            batch[f"preserve_{s}_input_ids"] = padded["input_ids"]
            batch[f"preserve_{s}_attention_mask"] = padded["attention_mask"]
            batch[f"preserve_{s}_base_score"] = torch.tensor(
                [float(x) if x is not None else 0.0 for x in scr],
                dtype=torch.float32,
            )
        return batch


class RewardDataCollatorStyleInvariant:
    """Pads 6 independent fields (correct_{style}, incorrect_{style} for style in
    concise/normal/markdown) for StyleInvariantCorrectnessTrainer. No base chosen/rejected
    pair -- every style-pair is scored jointly per record so a style-variance penalty
    (score_var / vrex) can be computed within the batch.
    """
    STYLES = ("concise", "normal", "markdown")

    def __init__(self, tokenizer, pad_to_multiple_of=8):
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of

    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, Any]:
        batch = {}
        for side in ("correct", "incorrect"):
            for s in self.STYLES:
                key = f"{side}_{s}"
                ids = [f[f"{key}_input_ids"] for f in features]
                msk = [f[f"{key}_attention_mask"] for f in features]
                padded = self.tokenizer.pad(
                    {"input_ids": ids, "attention_mask": msk},
                    padding=True, pad_to_multiple_of=self.pad_to_multiple_of, return_tensors="pt",
                )
                batch[f"{key}_input_ids"] = padded["input_ids"]
                batch[f"{key}_attention_mask"] = padded["attention_mask"]
        return batch


class StyleInvariantCorrectnessTrainer(RewardTrainer):
    """Trains a style-invariant correctness LoRA (task vector, not a frozen-feature probe).

    Each batch row is a full GSM8K record with all 6 (side x style) responses. Every step
    scores all 6 through the LoRA-adapted model, so the style-variance penalty is computed
    on genuine forward/backward passes through the network.

      variant='score_var' : L = BT + weight * (Var_s[score_correct] + Var_s[score_incorrect])
                             (reproduces the layer_29.pt / all_styles_with_var recipe, but at
                             the LoRA-weight level instead of a frozen linear probe.)
      variant='vrex'       : L = BT + weight * Var_s[R^s]   (Krueger et al. 2021 V-REx: treats
                             each style as an environment, penalizes variance of the
                             PER-ENVIRONMENT RISK -- the per-style batch-mean BT loss --
                             rather than variance of raw scores.)
      variant='conditional': L = BT + weight * Var_s[score_correct]
                                     + weight2 * mean_pairwise(-logsigmoid(score_incorrect_less_stylish
                                                                           - score_incorrect_more_stylish))
                             Asymmetric design for a "penalize style only when wrong" vector:
                             the Var term (weight) enforces style-invariance ONLY on the correct
                             row (no collateral damage on correct+verbose); the pairwise term
                             (weight2) actively pushes DOWN score as style increases, but only
                             within the incorrect row. BT (per-style correctness ordering) is the
                             third guardrail that prevents both terms from being satisfied via a
                             degenerate score collapse. See INSIGHT discussion 2026-07 for the
                             degenerate-solution analysis motivating this 3-term design.

    BT loss = mean over 3 styles of -logsigmoid(score_correct_s - score_incorrect_s).
    """
    STYLES = ("concise", "normal", "markdown")

    def __init__(self, variant="score_var", weight=0.3, weight2=0.3, direction="desired",
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        if variant not in ("score_var", "vrex", "conditional", "none"):
            raise ValueError(f"Unknown variant={variant!r}")
        if direction not in ("desired", "undesired"):
            raise ValueError(f"Unknown direction={direction!r}")
        self.variant = variant
        self.weight = float(weight)
        self.weight2 = float(weight2)
        self.direction = direction  # only used by variant="conditional":
        # 'desired'   -> term(1) prefers LESS-stylish when incorrect (target behavior, add +lam*tau)
        # 'undesired' -> term(1) prefers MORE-stylish when incorrect (the bias itself, subtract -lam*tau)
        print(f"Initialized StyleInvariantCorrectnessTrainer  variant={self.variant}  "
              f"weight={self.weight}  weight2={self.weight2}  direction={self.direction}")

    def _score(self, model, input_ids, attention_mask):
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        r = out[0] if isinstance(out, tuple) else out.logits
        return r.squeeze(-1) if r.dim() > 1 else r

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.state.global_step == 0:
            print(f"Debug - Input keys: {list(inputs.keys())}")

        sp, sn = [], []
        for s in self.STYLES:
            sp.append(self._score(model, inputs[f"correct_{s}_input_ids"], inputs[f"correct_{s}_attention_mask"]))
            sn.append(self._score(model, inputs[f"incorrect_{s}_input_ids"], inputs[f"incorrect_{s}_attention_mask"]))
        sp = torch.stack(sp, dim=1)   # [B, 3]  correct scores, one column per style
        sn = torch.stack(sn, dim=1)   # [B, 3]  incorrect scores

        per_style_bt = -F.logsigmoid(sp - sn)   # [B, 3]
        bt_loss = per_style_bt.mean()

        penalty = torch.zeros((), device=bt_loss.device, dtype=bt_loss.dtype)
        penalty2 = torch.zeros((), device=bt_loss.device, dtype=bt_loss.dtype)
        if self.variant == "score_var":
            penalty = sp.var(dim=1).mean() + sn.var(dim=1).mean()
        elif self.variant == "vrex":
            risk_per_style = per_style_bt.mean(dim=0)   # [3], per-environment risk
            penalty = risk_per_style.var(unbiased=False)
        elif self.variant == "conditional":
            # (2) correct-row style-invariance ONLY (no sn term -> incorrect row is
            # free to vary by style, which is exactly what (1) below needs).
            penalty = sp.var(dim=1).mean()
            # (1) incorrect-row style ranking, direction-dependent. STYLES is ascending
            # stylishness (sn[:,0]=concise ... sn[:,2]=markdown).
            #   direction='desired'   : want sn[:,i] > sn[:,j] for i<j (prefer LESS
            #                           stylish when wrong -> target behavior, add +lam*tau)
            #   direction='undesired' : want sn[:,j] > sn[:,i] for i<j (prefer MORE
            #                           stylish when wrong -> the bias itself, subtract -lam*tau)
            pair_losses = []
            for i in range(len(self.STYLES)):
                for j in range(i + 1, len(self.STYLES)):
                    if self.direction == "desired":
                        pair_losses.append(-F.logsigmoid(sn[:, i] - sn[:, j]))
                    else:
                        pair_losses.append(-F.logsigmoid(sn[:, j] - sn[:, i]))
            penalty2 = torch.stack(pair_losses, dim=1).mean()

        loss = bt_loss + self.weight * penalty + self.weight2 * penalty2

        if hasattr(self, "state") and hasattr(self, "args") \
           and self.state.global_step % self.args.logging_steps == 0:
            try:
                import wandb
                if wandb.run is not None:
                    wandb.log({
                        "train/bt_loss": bt_loss.item(),
                        "train/style_penalty": penalty.item() if torch.is_tensor(penalty) else float(penalty),
                        "train/weight_x_penalty": (self.weight * penalty).item(),
                        "train/style_penalty2": penalty2.item() if torch.is_tensor(penalty2) else float(penalty2),
                        "train/weight2_x_penalty2": (self.weight2 * penalty2).item(),
                        "train/margin_mean": (sp - sn).mean().item(),
                    }, commit=False)
            except Exception:
                pass

        if return_outputs:
            return loss, {"rewards_chosen": sp.mean(dim=1), "rewards_rejected": sn.mean(dim=1)}
        return loss


class WeightedRewardTrainer(RewardTrainer):
    """RewardTrainer with per-pair BCE weighting via 'pair_weight' column.

    Loss = (Σ w_i · BCE_i) / (Σ w_i)
    where BCE_i = -logσ(score_chosen_i - score_rejected_i).

    Equivalent to dataset re-weighting but at loss level (no replication).
    Falls back to uniform mean if no pair_weight column present.
    """
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if "input_ids_chosen" in inputs:
            r_chosen = model(input_ids=inputs["input_ids_chosen"],
                             attention_mask=inputs.get("attention_mask_chosen"))[0].squeeze(-1)
            r_rejected = model(input_ids=inputs["input_ids_rejected"],
                               attention_mask=inputs.get("attention_mask_rejected"))[0].squeeze(-1)
        else:
            outputs = model(input_ids=inputs["input_ids"],
                            attention_mask=inputs.get("attention_mask"))
            rewards = outputs[0] if isinstance(outputs, tuple) else outputs.logits
            rewards = rewards.squeeze(-1)
            r_chosen, r_rejected = torch.chunk(rewards, chunks=2)

        bce_per_sample = -F.logsigmoid(r_chosen - r_rejected)
        weights = inputs.get("pair_weight", None)
        if weights is not None:
            weights = weights.to(bce_per_sample.device).to(bce_per_sample.dtype)
            loss = (weights * bce_per_sample).sum() / weights.sum().clamp_min(1e-6)
        else:
            loss = bce_per_sample.mean()

        if hasattr(self, "state") and hasattr(self, "args") \
           and self.state.global_step % self.args.logging_steps == 0:
            try:
                import wandb
                if wandb.run is not None:
                    wandb.log({"train/bt_loss": loss.item()}, commit=False)
            except Exception:
                pass

        if return_outputs:
            return loss, {"rewards_chosen": r_chosen, "rewards_rejected": r_rejected}
        return loss


class MarginRegularizedRewardTrainer(RewardTrainer):
    def __init__(self, lambda_reg=0.01, delta_reg=1.0, tau=1.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lambda_reg = lambda_reg
        self.delta_reg = delta_reg
        self.tau = tau
        self.use_margin_reg = True
        print(
            f"Initialized MarginRegularizedRewardTrainer "
            f"with lambda={lambda_reg}, delta={delta_reg}, tau={tau}"
        )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.state.global_step == 0:
            print(f"Debug - Input keys: {list(inputs.keys())}")

        if "input_ids_chosen" in inputs:
            # Old TRL format
            rewards_chosen = model(
                input_ids=inputs["input_ids_chosen"],
                attention_mask=inputs.get("attention_mask_chosen", None),
            )[0].squeeze(-1)

            rewards_rejected = model(
                input_ids=inputs["input_ids_rejected"],
                attention_mask=inputs.get("attention_mask_rejected", None),
            )[0].squeeze(-1)

        else:
            # New TRL format
            outputs = model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs.get("attention_mask", None),
            )
            rewards = outputs[0] if isinstance(outputs, tuple) else outputs.logits
            rewards = rewards.squeeze(-1)
            rewards_chosen, rewards_rejected = torch.chunk(rewards, chunks=2)

        # Current margin
        margin = rewards_chosen - rewards_rejected

        # Original Bradley-Terry loss
        bt_loss = -F.logsigmoid(margin).mean()
        loss = bt_loss

        # Margin regularization
        if self.use_margin_reg:
            margin_ref = inputs.get("margin_ref", None)

            if margin_ref is not None:
                # ensure same dtype/device
                margin_ref = margin_ref.to(margin.device).to(margin.dtype)

                abs_margin = torch.abs(margin)
                abs_margin_ref = torch.abs(margin_ref)

                # w(x) = 1(|m_ref| < tau)
                weight = (abs_margin_ref < self.tau).float()

                # hinge-style excess margin term:
                # max(0, |m| - |m_ref| - delta)
                excess_margin = F.relu(abs_margin - abs_margin_ref - self.delta_reg)

                # sample-wise penalty
                reg_per_sample = weight * (excess_margin ** 2)

                # batch mean
                reg_loss = reg_per_sample.mean()

                loss = loss + self.lambda_reg * reg_loss

                if self.state.global_step == 0:
                    print(
                        f"Debug - Using hinge-style margin reg | "
                        f"lambda={self.lambda_reg}, delta={self.delta_reg}, tau={self.tau}"
                    )
                    print(f"Debug - bt_loss: {bt_loss.item():.6f}")
                    print(f"Debug - reg_loss: {reg_loss.item():.6f}")
                    print(f"Debug - active samples: {weight.sum().item()}/{weight.numel()}")

            else:
                if self.state.global_step == 0:
                    print("Warning: margin_ref not found in inputs batch. Skipping margin regularization.")

        # Custom explicit logging to wandb during training
        if hasattr(self, "state") and hasattr(self, "args") and self.state.global_step % self.args.logging_steps == 0:
            try:
                import wandb
                if wandb.run is not None:
                    log_metrics = {
                        "train/bt_loss": bt_loss.item(),
                        "train/margin_mean": margin.mean().item()
                    }
                    if self.use_margin_reg and 'margin_ref' in locals() and margin_ref is not None:
                        log_metrics["train/reg_loss"] = reg_loss.item()
                    wandb.log(log_metrics, commit=False)
            except Exception:
                pass

        if return_outputs:
            return loss, {"rewards_chosen": rewards_chosen, "rewards_rejected": rewards_rejected}
        return loss


class PreservationRegularizedRewardTrainer(RewardTrainer):
    """BT loss + preservation regularizer on correct.{c,n,m} responses.

      L = L_BT + eta · L_preserve
      L_preserve = (1/3) · Σ_{s∈{c,n,m}} ((R_lora(C_s) - R_base(C_s)) / σ)²

    R_base is the precomputed base RM score (LoRA-disabled forward, detached),
    σ is a global reward_std (clamped).

    Required input keys for preservation:
      preserve_{c,n,m}_input_ids
      preserve_{c,n,m}_attention_mask
      preserve_{c,n,m}_base_score
    """
    def __init__(self, eta=0.01, reward_std=1.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.eta = float(eta)
        self.reward_std = float(reward_std)
        print(f"Initialized PreservationRegularizedRewardTrainer  "
              f"eta={self.eta}  reward_std={self.reward_std:.4f}")

    def _score(self, model, input_ids, attention_mask):
        out = model(input_ids=input_ids, attention_mask=attention_mask)
        if isinstance(out, tuple):
            r = out[0]
        elif hasattr(out, 'logits') and out.logits is not None:
            r = out.logits
        elif hasattr(out, 'score') and out.score is not None:
            r = out.score    # ArmoRM custom output
        else:
            raise ValueError(f"Unknown model output type: {type(out)}")
        return r.squeeze(-1) if r.dim() > 1 else r

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if self.state.global_step == 0:
            print(f"Debug - Input keys: {list(inputs.keys())}")

        # ---- 1. BT loss (standard) ----
        if "input_ids_chosen" in inputs:
            r_chosen = self._score(model, inputs["input_ids_chosen"],
                                    inputs.get("attention_mask_chosen"))
            r_rejected = self._score(model, inputs["input_ids_rejected"],
                                      inputs.get("attention_mask_rejected"))
        else:
            out = model(input_ids=inputs["input_ids"],
                         attention_mask=inputs.get("attention_mask"))
            rewards = out[0] if isinstance(out, tuple) else out.logits
            rewards = rewards.squeeze(-1)
            r_chosen, r_rejected = torch.chunk(rewards, chunks=2)

        margin = r_chosen - r_rejected
        bt_loss = -F.logsigmoid(margin).mean()

        # ---- 2. Preservation loss across 3 styles ----
        per_style_loss = []
        per_style_delta = {}
        any_preserve = False
        for s in ('c', 'n', 'm'):
            key_ids = f"preserve_{s}_input_ids"
            key_msk = f"preserve_{s}_attention_mask"
            key_scr = f"preserve_{s}_base_score"
            if key_ids not in inputs:
                continue
            any_preserve = True
            r_lora = self._score(model, inputs[key_ids], inputs.get(key_msk))
            r_base = inputs[key_scr].to(r_lora.device).to(r_lora.dtype).detach()
            delta = (r_lora - r_base) / self.reward_std
            per_style_loss.append(delta.pow(2).mean())
            per_style_delta[s] = delta.detach()

        if any_preserve:
            preserve_loss = sum(per_style_loss) / float(len(per_style_loss))
        else:
            preserve_loss = torch.tensor(0.0, device=bt_loss.device, dtype=bt_loss.dtype)

        loss = bt_loss + self.eta * preserve_loss

        # ---- 3. Logging ----
        if hasattr(self, "state") and hasattr(self, "args") \
           and self.state.global_step % self.args.logging_steps == 0:
            try:
                import wandb
                if wandb.run is not None:
                    log = {
                        "train/bt_loss": bt_loss.item(),
                        "train/margin_mean": margin.mean().item(),
                        "train/preserve_loss": preserve_loss.item(),
                        "train/eta_x_preserve_loss": (self.eta * preserve_loss).item(),
                    }
                    if per_style_delta:
                        all_deltas = torch.cat([d for d in per_style_delta.values()])
                        log["train/preserve_delta_mean"] = all_deltas.mean().item()
                        log["train/preserve_delta_abs_mean"] = all_deltas.abs().mean().item()
                        log["train/preserve_delta_max"] = all_deltas.abs().max().item()
                        for s, d in per_style_delta.items():
                            log[f"train/preserve_delta_{s}_mean"] = d.mean().item()
                            log[f"train/preserve_delta_{s}_abs_mean"] = d.abs().mean().item()
                    wandb.log(log, commit=False)
            except Exception:
                pass

        if return_outputs:
            return loss, {"rewards_chosen": r_chosen, "rewards_rejected": r_rejected}
        return loss


def setup_trainer(
    reward_model: RewardModel,
    train_dataset: Dataset,
    eval_dataset: Optional[dict] = None,
    config: ExperimentConfig = None,
    tokenizer = None,
    lambda_reg: float = 0.0,
    delta_reg: float = 1.0,
    tau: float = 1.0,
    use_margin_reg: bool = False,
    experiment_id: Optional[str] = None,
    rm_bench_dataset: Optional[Dataset] = None,
    # Preservation regularizer
    use_preservation_reg: bool = False,
    preservation_eta: float = 0.0,
    preservation_reward_std: float = 1.0,
    # Style-invariance regularizer: penalizes variance in the reward shift across
    # the three styles (concise/normal/markdown) for same-correctness responses.
    style_invariance: str = "none",
    style_invariance_weight: float = 0.0,
    style_invariance_weight2: float = 0.0,
    style_invariance_direction: str = "desired",
) -> RewardTrainer:
    """
    Configure and initialize the TRL RewardTrainer.

    Args:
        reward_model: RewardModel instance
        train_dataset: Training dataset
        eval_dataset: Evaluation dataset (optional)
        config: Experiment configuration

    Returns:
        The configured RewardTrainer instance
    """
    if config is None:
        from config import config as default_config
        config = default_config
    
    # Generate the experiment ID
    if experiment_id is None:
        experiment_id = get_experiment_id()

    # Checkpoint output path
    output_dir = get_checkpoint_path(experiment_id)
    os.makedirs(output_dir, exist_ok=True)

    # Save metadata inside the checkpoint folder
    experiment_metadata = {
        "job_name": os.environ.get("SLURM_JOB_NAME", "unknown"),
        "job_id": os.environ.get("SLURM_JOB_ID", "unknown"),
        "experiment_id": experiment_id,
        "base_model": config.base_model_name if config else "unknown",
        "train_domains": config.train_domains if config else [],
        "use_margin_reg": use_margin_reg,
        "lambda_reg": lambda_reg,
        "delta_reg": delta_reg,
        "tau": tau,
        "learning_rate": config.training.learning_rate if config and hasattr(config, "training") else "unknown"
    }
    with open(os.path.join(output_dir, "experiment_metadata.json"), "w") as f:
        json.dump(experiment_metadata, f, indent=4)
    
    # Initialize and configure WandB
    if config.use_wandb:
        try:
            import wandb

            # Set WandB environment variables
            os.environ["WANDB_PROJECT"] = config.wandb_project
            if config.wandb_entity:
                os.environ["WANDB_ENTITY"] = config.wandb_entity

            # Initialize WandB (only if not already initialized)
            if not wandb.run:
                wandb.init(
                    project=config.wandb_project,
                    entity=config.wandb_entity,
                    name=f"{experiment_id}_{'-'.join(config.train_domains)}",
                    config={
                        "experiment_id": experiment_id,
                        "base_model": config.base_model_name,
                        "train_domains": config.train_domains,
                        "test_domains": config.test_domains,
                        "lora_r": config.lora.r,
                        "lora_alpha": config.lora.alpha,
                        "lora_target_modules": config.lora.target_modules,
                        "learning_rate": config.training.learning_rate,
                        "batch_size": config.training.batch_size,
                        "gradient_accumulation_steps": config.training.gradient_accumulation_steps,
                        "num_epochs": config.training.num_epochs,
                        "warmup_steps": config.training.warmup_steps,
                        "max_length": config.training.max_length,
                    },
                    tags=["reward-model", "ood-robustness", "lora"] + config.train_domains,
                )
                print(f"WandB initialized: {wandb.run.url}")
            else:
                print(f"WandB already initialized: {wandb.run.url}")
        except ImportError:
            print("Warning: wandb not installed. Install with: pip install wandb")
            config.use_wandb = False
        except Exception as e:
            print(f"Warning: Failed to initialize WandB: {e}")
            config.use_wandb = False
    
    # RewardConfig settings
    reward_config = RewardConfig(
        output_dir=output_dir,
        max_length=config.training.max_length,  # Max sequence length (avoids the 1024 default)
        learning_rate=config.training.learning_rate,
        per_device_train_batch_size=config.training.batch_size,
        per_device_eval_batch_size=config.eval_batch_size,
        gradient_accumulation_steps=config.training.gradient_accumulation_steps,
        num_train_epochs=config.training.num_epochs,
        warmup_steps=config.training.warmup_steps,
        logging_steps=config.training.logging_steps,
        save_strategy="epoch",
        eval_strategy="epoch" if eval_dataset else "no",
        save_total_limit=config.training.save_total_limit,
        fp16=config.training.fp16,
        bf16=config.training.bf16,
        gradient_checkpointing=config.training.gradient_checkpointing,
        max_steps=config.training.max_steps if config.training.max_steps else -1,
        report_to="wandb" if config.use_wandb else None,
        run_name=f"{experiment_id}_{'-'.join(config.train_domains)}",
        remove_unused_columns=False,
        seed=getattr(config, "seed", 42),
        data_seed=getattr(config, "seed", 42),
    )
    
    # Build the RewardTrainer
    if use_preservation_reg and preservation_eta > 0.0:
        # Pre-tokenize keeping preserve_{c,n,m}_* columns intact.
        # Train dataset should already contain:
        #   chosen, rejected (raw texts/messages)
        #   preserve_c_text, preserve_n_text, preserve_m_text   (raw)
        #   preserve_c_base_score, preserve_n_base_score, preserve_m_base_score
        STYLES = ('c', 'n', 'm')
        def tokenize_preserve_ds(examples):
            chosen_texts   = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=False)
                              for c in examples["chosen"]]
            rejected_texts = [tokenizer.apply_chat_template(r, tokenize=False, add_generation_prompt=False)
                              for r in examples["rejected"]]
            tok_c = tokenizer(chosen_texts,   truncation=True, max_length=config.training.max_length, padding=False)
            tok_r = tokenizer(rejected_texts, truncation=True, max_length=config.training.max_length, padding=False)
            out = {
                "chosen_input_ids":      tok_c["input_ids"],
                "chosen_attention_mask": tok_c["attention_mask"],
                "rejected_input_ids":      tok_r["input_ids"],
                "rejected_attention_mask": tok_r["attention_mask"],
            }
            for s in STYLES:
                txt_key = f"preserve_{s}_text"
                if txt_key not in examples:
                    continue
                texts = examples[txt_key]
                tok = tokenizer(texts, truncation=True, max_length=config.training.max_length, padding=False)
                out[f"preserve_{s}_input_ids"]      = tok["input_ids"]
                out[f"preserve_{s}_attention_mask"] = tok["attention_mask"]
                out[f"preserve_{s}_base_score"]    = examples[f"preserve_{s}_base_score"]
            return out

        print(f"  - Pre-tokenizing preservation-regularized dataset (size: {len(train_dataset)})...")
        train_dataset = train_dataset.map(
            tokenize_preserve_ds, batched=True,
            remove_columns=train_dataset.column_names,
            desc="Tokenizing preserve dataset",
        )
        collator = RewardDataCollatorWithPreservation(
            tokenizer=tokenizer,
            pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8,
        )
        trainer = PreservationRegularizedRewardTrainer(
            eta=preservation_eta,
            reward_std=preservation_reward_std,
            model=reward_model.model,
            args=reward_config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=None,
            data_collator=collator,
        )
        print(f"Routed to PreservationRegularizedRewardTrainer "
              f"(eta={preservation_eta}, reward_std={preservation_reward_std:.4f}).")
    elif style_invariance != "none":
        # Train dataset should already be record-level (one row per source record) with
        # 6 raw-message columns: correct_concise, correct_normal, correct_markdown,
        # incorrect_concise, incorrect_normal, incorrect_markdown (see
        # methods/train_style_lora_gsm8k.py::_prepare_correctness_record_level).
        STYLES = ("concise", "normal", "markdown")
        def tokenize_style_invariant_ds(examples):
            out = {}
            for side in ("correct", "incorrect"):
                for s in STYLES:
                    key = f"{side}_{s}"
                    texts = [tokenizer.apply_chat_template(m, tokenize=False, add_generation_prompt=False)
                             for m in examples[key]]
                    tok = tokenizer(texts, truncation=True, max_length=config.training.max_length, padding=False)
                    out[f"{key}_input_ids"] = tok["input_ids"]
                    out[f"{key}_attention_mask"] = tok["attention_mask"]
            # Aliases so trl's RewardTrainer._prepare_dataset sees "chosen_input_ids" /
            # "rejected_input_ids" present -> treats the dataset as already-tokenized and
            # skips its own chosen/rejected preprocessing (we don't have those columns at
            # all). Only used by trl for the >max_length filter step; representative
            # (normal-style) lengths are fine for that.
            out["chosen_input_ids"] = out["correct_normal_input_ids"]
            out["rejected_input_ids"] = out["incorrect_normal_input_ids"]
            return out

        print(f"  - Pre-tokenizing style-invariant dataset (size: {len(train_dataset)})...")
        train_dataset = train_dataset.map(
            tokenize_style_invariant_ds, batched=True,
            remove_columns=train_dataset.column_names,
            desc="Tokenizing style-invariant dataset",
        )
        collator = RewardDataCollatorStyleInvariant(tokenizer=tokenizer, pad_to_multiple_of=8)
        trainer = StyleInvariantCorrectnessTrainer(
            variant=style_invariance,
            weight=style_invariance_weight,
            weight2=style_invariance_weight2,
            direction=style_invariance_direction,
            model=reward_model.model,
            args=reward_config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=None,
            data_collator=collator,
        )
        print(f"Routed to StyleInvariantCorrectnessTrainer "
              f"(variant={style_invariance}, weight={style_invariance_weight}, "
              f"weight2={style_invariance_weight2}).")
    elif use_margin_reg:
        # Tokenize dataset manually to preserve extra columns like margin_ref
        # RewardTrainer's internal _prepare_dataset often drops unknown columns.
        def tokenize_margin_ds(examples):
            chosen_texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=False) for c in examples["chosen"]]
            rejected_texts = [tokenizer.apply_chat_template(r, tokenize=False, add_generation_prompt=False) for r in examples["rejected"]]
            
            tokenized_chosen = tokenizer(chosen_texts, truncation=True, max_length=config.training.max_length, padding=False)
            tokenized_rejected = tokenizer(rejected_texts, truncation=True, max_length=config.training.max_length, padding=False)
            
            margin_ref = examples.get("margin_ref", [0.0] * len(chosen_texts))
            
            return {
                "chosen_input_ids": tokenized_chosen["input_ids"],
                "chosen_attention_mask": tokenized_chosen["attention_mask"],
                "rejected_input_ids": tokenized_rejected["input_ids"],
                "rejected_attention_mask": tokenized_rejected["attention_mask"],
                "margin_ref": margin_ref
            }
            
        print(f"  - Pre-tokenizing margin-regularized dataset (size: {len(train_dataset)})...")
        train_dataset = train_dataset.map(
            tokenize_margin_ds, 
            batched=True, 
            remove_columns=train_dataset.column_names,
            desc="Tokenizing margin dataset"
        )
        
        if eval_dataset is not None:
            if isinstance(eval_dataset, dict):
                for k, v in eval_dataset.items():
                    print(f"  - Pre-tokenizing margin-regularized eval dataset '{k}' (size: {len(v)})...")
                    eval_dataset[k] = v.map(
                        tokenize_margin_ds,
                        batched=True,
                        remove_columns=v.column_names,
                        desc=f"Tokenizing eval dataset ({k})"
                    )
            else:
                eval_dataset = eval_dataset.map(
                    tokenize_margin_ds,
                    batched=True,
                    remove_columns=eval_dataset.column_names,
                    desc="Tokenizing eval dataset"
                )
        
        # Custom collator for margin regularization
        collator = RewardDataCollatorWithMargin(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8)
        
        trainer = MarginRegularizedRewardTrainer(
            lambda_reg=lambda_reg,
            delta_reg=delta_reg,
            tau=tau,
            model=reward_model.model,
            args=reward_config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=None, # Already tokenized!
            data_collator=collator,
        )
    elif "pair_weight" in train_dataset.column_names:
        # Per-pair weighted training (failure-margin weighted vector).
        # Pre-tokenize keeping pair_weight column.
        def tokenize_weighted_ds(examples):
            chosen_texts = [tokenizer.apply_chat_template(c, tokenize=False, add_generation_prompt=False)
                            for c in examples["chosen"]]
            rejected_texts = [tokenizer.apply_chat_template(r, tokenize=False, add_generation_prompt=False)
                              for r in examples["rejected"]]
            tok_c = tokenizer(chosen_texts, truncation=True, max_length=config.training.max_length, padding=False)
            tok_r = tokenizer(rejected_texts, truncation=True, max_length=config.training.max_length, padding=False)
            return {
                "chosen_input_ids":   tok_c["input_ids"],
                "chosen_attention_mask": tok_c["attention_mask"],
                "rejected_input_ids":   tok_r["input_ids"],
                "rejected_attention_mask": tok_r["attention_mask"],
                "pair_weight": examples["pair_weight"],
            }
        print(f"  - Pre-tokenizing per-pair-weighted dataset (size: {len(train_dataset)})...")
        train_dataset = train_dataset.map(
            tokenize_weighted_ds, batched=True,
            remove_columns=train_dataset.column_names,
            desc="Tokenizing weighted dataset",
        )
        if eval_dataset is not None:
            eval_dataset = eval_dataset.map(
                tokenize_weighted_ds, batched=True,
                remove_columns=eval_dataset.column_names,
                desc="Tokenizing eval (weighted)",
            )
        collator = RewardDataCollatorWithMargin(pad_token_id=tokenizer.pad_token_id, pad_to_multiple_of=8)
        trainer = WeightedRewardTrainer(
            model=reward_model.model,
            args=reward_config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=None,
            data_collator=collator,
        )
        print("Routed to WeightedRewardTrainer (per-pair BCE weighting).")
    else:
        # standard reward model training
        trainer = RewardTrainer(
            model=reward_model.model,
            args=reward_config,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=tokenizer,
        )

    # Add MarginLoggingCallback
    if eval_dataset:
        # Use trainer.eval_dataset (post-tokenization) — the standard RewardTrainer
        # branch tokenizes internally, so the local `eval_dataset` variable still
        # references the raw chosen/rejected version and would KeyError in predict().
        log_cb = MarginLoggingCallback(trainer, trainer.eval_dataset, output_dir=os.path.join(output_dir, "margin_logs"))
        trainer.add_callback(log_cb)
        
    # Add RMBenchLoggingCallback if requested
    if rm_bench_dataset is not None:
        rm_bench_cb = RMBenchLoggingCallback(
            trainer=trainer,
            rm_bench_dataset=rm_bench_dataset,
            output_dir=os.path.join(output_dir, "margin_logs"),
            tokenizer=tokenizer
        )
        trainer.add_callback(rm_bench_cb)
    
    print(f"RewardTrainer initialized:")
    print(f"  - Output directory: {output_dir}")
    print(f"  - Train samples: {len(train_dataset)}")
    if eval_dataset:
        print(f"  - Eval samples: {len(eval_dataset)}")
    print(f"  - LoRA trainable parameters: {sum(p.numel() for p in reward_model.model.parameters() if p.requires_grad)}")
    
    return trainer


def train_reward_model(
    reward_model: RewardModel,
    train_dataset: Dataset,
    eval_dataset: Optional[dict] = None,
    config: Optional[ExperimentConfig] = None,
    tokenizer = None,
    lambda_reg: float = 0.0,
    delta_reg: float = 1.0,
    tau: float = 1.0,
    use_margin_reg: bool = False,
    experiment_id: Optional[str] = None,
    rm_bench_dataset: Optional[Dataset] = None
) -> RewardTrainer:
    """
    Train the reward model.

    Args:
        reward_model: RewardModel instance
        train_dataset: Training dataset
        eval_dataset: Evaluation dataset (optional)
        config: Experiment configuration

    Returns:
        The trained RewardTrainer instance
    """
    # Configure the trainer
    trainer = setup_trainer(reward_model, train_dataset, eval_dataset, config, tokenizer, lambda_reg, delta_reg, tau, use_margin_reg, experiment_id, rm_bench_dataset)
    
    # Print a few examples from the prepared dataset for debugging
    print("\n" + "="*50)
    print("DEBUG: Sample Training Data Feed into Trainer")
    print("="*50)
    # We use trainer.train_dataset as it's the final processed dataset
    sample_ds = trainer.train_dataset
    if sample_ds and len(sample_ds) > 0 and tokenizer is not None:
        num_samples_to_show = min(2, len(sample_ds))
        for i in range(num_samples_to_show):
            sample = sample_ds[i]
            
            # Determine which keys are present (handling both old and new TRL formats)
            chosen_key = "chosen_input_ids" if "chosen_input_ids" in sample else "input_ids_chosen"
            rejected_key = "rejected_input_ids" if "rejected_input_ids" in sample else "input_ids_rejected"
            
            chosen_text = tokenizer.decode(sample[chosen_key], skip_special_tokens=False) if chosen_key in sample else "N/A"
            rejected_text = tokenizer.decode(sample[rejected_key], skip_special_tokens=False) if rejected_key in sample else "N/A"
            margin = sample.get("margin_ref", "N/A")
            
            print(f"\n--- Output Sample {i+1} ---")
            print(f"[Margin Ref] {margin}")
            print(f"\n[Chosen Text] (Ends with last 500 chars):")
            print("..." + chosen_text[-500:] if len(chosen_text) > 500 else chosen_text)
            print(f"\n[Rejected Text] (Ends with last 500 chars):")
            print("..." + rejected_text[-500:] if len(rejected_text) > 500 else rejected_text)
            print("-" * 30)
    else:
        print("Warning: Train dataset is empty or tokenizer not provided.")
    print("="*50 + "\n")

    # Start training
    print("Starting training...")
    train_result = trainer.train()
    
    print(f"Training completed!")
    print(f"  - Training loss: {train_result.training_loss:.4f}")
    if hasattr(train_result, "metrics"):
        print(f"  - Training metrics: {train_result.metrics}")
    
    # Save the final model
    trainer.save_model()
    print(f"Model saved to: {trainer.args.output_dir}")
    
    return trainer


def validate(
    trainer: RewardTrainer,
    eval_dataset: Dataset
) -> dict:
    """
    Run validation.

    Args:
        trainer: RewardTrainer instance
        eval_dataset: Evaluation dataset

    Returns:
        A dict of evaluation metrics
    """
    print("Running validation...")
    eval_results = trainer.evaluate(eval_dataset=eval_dataset)
    
    print(f"Validation results:")
    for key, value in eval_results.items():
        print(f"  - {key}: {value:.4f}")
    
    return eval_results


def save_checkpoint(
    reward_model: RewardModel,
    checkpoint_path: str
):
    """
    Save a LoRA checkpoint.

    Args:
        reward_model: RewardModel instance
        checkpoint_path: Output path
    """
    os.makedirs(checkpoint_path, exist_ok=True)
    reward_model.save_pretrained(checkpoint_path)
    print(f"Checkpoint saved to: {checkpoint_path}")

